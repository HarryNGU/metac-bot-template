import asyncio
import math
from datetime import datetime, timezone

from forecasting_tools import (
    BinaryQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.binary_report import BinaryReport

from calibration import (
    aggregate_and_calibrate_binary,
    aggregate_and_calibrate_multiple_choice,
    aggregate_and_calibrate_numeric,
    try_parse_binary_fast,
    try_parse_multiple_choice_fast,
    try_parse_numeric_fast,
)
from free_research import (
    _parse_queries_from_llm,
    _search_bing_news_rss,
    _search_manifold,
    _search_metaculus_related,
    _search_polymarket,
    _search_wikipedia,
    sanitize_markdown_headings,
)
from gemini_free import (
    FORECASTER_MODEL_CHAINS,
    UTILITY_GEMINI_MODEL,
    FreeGeminiLlm,
    RequestBudget,
)


def test_binary_calibration():
    # Extreme overconfident ensemble -> shrunk and clamped
    p_high = aggregate_and_calibrate_binary([0.99, 0.995, 0.98])
    assert 0.90 <= p_high <= 0.98, f"Expected clamped high prob, got {p_high}"
    p_low = aggregate_and_calibrate_binary([0.005, 0.01, 0.02])
    assert 0.02 <= p_low <= 0.10, f"Expected clamped low prob, got {p_low}"
    # Balanced ensemble -> stays near 0.50
    p_mid = aggregate_and_calibrate_binary([0.40, 0.50, 0.60])
    assert abs(p_mid - 0.50) < 0.02, f"Expected ~0.50, got {p_mid}"
    # Moderate signal -> gently shrunk toward 0.50
    p_70 = aggregate_and_calibrate_binary([0.70, 0.70, 0.70])
    assert 0.65 < p_70 < 0.70, f"Expected gentle shrinkage, got {p_70}"
    print("PASS test_binary_calibration:", p_low, p_mid, p_70, p_high)


def test_multiple_choice_calibration():
    q = MultipleChoiceQuestion(
        question_text="Who wins?",
        options=["A", "B", "C"],
    )
    preds = [
        PredictedOptionList(predicted_options=[
            PredictedOption(option_name="A", probability=0.98),
            PredictedOption(option_name="B", probability=0.02),
            PredictedOption(option_name="C", probability=0.00),
        ]),
        PredictedOptionList(predicted_options=[
            PredictedOption(option_name="A", probability=0.80),
            PredictedOption(option_name="B", probability=0.15),
            PredictedOption(option_name="C", probability=0.05),
        ]),
    ]
    agg = aggregate_and_calibrate_multiple_choice(preds, q)
    probs = {o.option_name: o.probability for o in agg.predicted_options}
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-6)
    assert probs["C"] >= 0.01, f"Option C must be floored >= 0.01, got {probs['C']}"
    assert probs["A"] > probs["B"] > probs["C"]
    print("PASS test_multiple_choice_calibration:", probs)


def test_numeric_calibration():
    for open_low, open_high in [(True, True), (False, False), (False, True)]:
        q = NumericQuestion(
            question_text="How many units?",
            upper_bound=100.0,
            lower_bound=0.0,
            open_upper_bound=open_high,
            open_lower_bound=open_low,
            unit_of_measure="units",
        )
        d1 = NumericDistribution.from_question(
            [Percentile(value=v, percentile=p) for p, v in [(0.1, 30), (0.2, 35), (0.4, 42), (0.6, 48), (0.8, 55), (0.9, 60)]],
            q,
        )
        d2 = NumericDistribution.from_question(
            [Percentile(value=v, percentile=p) for p, v in [(0.1, 45), (0.2, 50), (0.4, 58), (0.6, 65), (0.8, 72), (0.9, 78)]],
            q,
        )
        agg = aggregate_and_calibrate_numeric([d1, d2], q)
        cdf = agg.get_cdf()
        assert len(cdf) == 201
        for i in range(1, len(cdf)):
            assert cdf[i].percentile >= cdf[i - 1].percentile
        if not open_low:
            assert cdf[0].percentile == 0.0
        if not open_high:
            assert cdf[-1].percentile == 1.0
    print("PASS test_numeric_calibration (open/closed bounds)")


def test_heading_sanitization_and_first_rationale():
    bad_research = "# Top Heading\n## Sub Heading\nSome fact\n```\n# code comment\n```"
    clean = sanitize_markdown_headings(bad_research)
    assert not any(l.startswith("# ") for l in clean.splitlines() if "code comment" not in l)
    assert "// code comment" in clean  # Code fence heading neutralized for MarkdownTree!

    # Verify ForecastReport.first_rationale parses cleanly with sanitized content
    q = BinaryQuestion(question_text="Test Q?")
    explanation = (
        "# SUMMARY\n" + clean + "\n\n"
        "# RESEARCH\n" + clean + "\n\n"
        "# FORECASTS\n## Forecast 1\n" + sanitize_markdown_headings("# Inside rationale\nProbability: 60%")
    )
    report = BinaryReport(
        question=q,
        explanation=explanation,
        prediction=0.60,
    )
    fr = report.first_rationale
    assert "Probability: 60%" in fr
    print("PASS test_heading_sanitization_and_first_rationale")


def test_budget_fallback_logic():
    b = RequestBudget()
    chain = FORECASTER_MODEL_CHAINS[0]
    assert b.pick_available_model(chain) == chain[0]
    b.disable_model(chain[0], "404 test")
    assert b.pick_available_model(chain) == chain[1]
    b.requests_by_model[chain[1]] = 18
    assert b.pick_available_model(chain) == chain[2]
    b.disable_model(chain[2], "RPD test")
    assert b.pick_available_model(chain) == UTILITY_GEMINI_MODEL
    print("PASS test_budget_fallback_logic:", b.summary())


def test_query_parser_and_live_free_sources():
    q = _parse_queries_from_llm(
        "NEWS: Federal Reserve interest rate decision 2027\nMARKET: Fed rate cut\nBASE_RATE: Federal Reserve historical rate cuts",
        "Fallback",
    )
    assert q["news"].startswith("Federal Reserve")
    assert q["market"] == "Fed rate cut"
    kws = {"federal", "reserve", "rate", "cut"}
    bing = _search_bing_news_rss(q["news"], max_items=3)
    poly = _search_polymarket(q["market"], kws, max_items=3)
    mani = _search_manifold(q["market"], kws, max_items=3)
    meta = _search_metaculus_related(q["market"], None, kws, max_items=2)
    wiki = _search_wikipedia("Federal Reserve", max_items=1)
    assert "1." in bing, f"Bing failed: {bing}"
    assert "Odds:" in poly or "No matching" in poly
    assert "Prob:" in mani or "No matching" in mani
    assert "forecasters" in meta or "No related" in meta
    assert len(wiki) > 10
    print("PASS test_live_free_sources:")
    print("  Bing:", bing.splitlines()[0][:90])
    print("  Polymarket:", poly.splitlines()[0][:90])
    print("  Manifold:", mani.splitlines()[0][:90])
    print("  Metaculus:", meta.splitlines()[0][:90])
    print("  Wikipedia:", wiki.splitlines()[0][:90])


if __name__ == "__main__":
    test_binary_calibration()
    test_multiple_choice_calibration()
    test_numeric_calibration()
    test_heading_sanitization_and_first_rationale()
    test_budget_fallback_logic()
    assert try_parse_binary_fast("Reasoning...\nProbability: 62.5%") == 0.625
    mc_q = MultipleChoiceQuestion(question_text="Q", options=["Democratic Party", "Republican Party", "Other"])
    mc_fast = try_parse_multiple_choice_fast("Democratic Party: 52%\nRepublican Party: 45%\nOther: 3%", mc_q)
    assert mc_fast is not None and abs(sum(o.probability for o in mc_fast.predicted_options) - 1.0) < 1e-6
    num_q = NumericQuestion(question_text="N", upper_bound=100, lower_bound=0, open_upper_bound=True, open_lower_bound=True, unit_of_measure="u")
    num_fast = try_parse_numeric_fast("Percentile 10: 10\nPercentile 20: 20\nPercentile 40: 40\nPercentile 60: 60\nPercentile 80: 80\nPercentile 90: 90", num_q)
    assert num_fast is not None and len(num_fast.get_cdf()) == 201
    print("PASS test_fast_local_parsers")
    test_query_parser_and_live_free_sources()
    print("\nALL OFFLINE + LIVE-SOURCE TESTS PASSED!")
