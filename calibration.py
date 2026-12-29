import logging
import math
import statistics
from typing import Sequence

import numpy as np
from forecasting_tools import (
    DateQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

logger = logging.getLogger(__name__)

# Empirically grounded calibration parameters from Metaculus FutureEval
# 2025-2026 analyses:
# - Logit shrinkage (0.90) + [0.02, 0.98] clamping avoids catastrophic log-score
#   penalties from LLM overconfidence while preserving strong signals.
# - Numeric/discrete CDF tail-protection mixture (8% uniform) directly counters
#   the #1 loss mode of LLM bots (overly narrow numeric/discrete intervals).
BINARY_LOGIT_SHRINKAGE = 0.90
BINARY_MIN_PROB = 0.02
BINARY_MAX_PROB = 0.98

MC_UNIFORM_MIX = 0.08
MC_MIN_PROB = 0.01

NUMERIC_TAIL_UNIFORM_MIX = 0.08


def _logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def aggregate_and_calibrate_binary(predictions: Sequence[float]) -> float:
    """
    Combine binary predictions via logit-mean blended with median, then apply
    gentle logit shrinkage toward 50% and [0.02, 0.98] clamping.
    """
    if not predictions:
        raise ValueError("Cannot aggregate empty binary predictions")
    cleaned = [max(0.001, min(0.999, float(p))) for p in predictions]
    if len(cleaned) == 1:
        raw_logit = _logit(cleaned[0])
    else:
        mean_logit = sum(_logit(p) for p in cleaned) / len(cleaned)
        median_logit = _logit(statistics.median(cleaned))
        # 70% logit-mean (efficient information pooling) + 30% median (outlier guard)
        raw_logit = 0.70 * mean_logit + 0.30 * median_logit

    calibrated = _sigmoid(BINARY_LOGIT_SHRINKAGE * raw_logit)
    return round(max(BINARY_MIN_PROB, min(BINARY_MAX_PROB, calibrated)), 4)


def aggregate_and_calibrate_multiple_choice(
    predictions: Sequence[PredictedOptionList],
    question: MultipleChoiceQuestion,
) -> PredictedOptionList:
    """
    Average multiple-choice probabilities across ensemble runs, shrink slightly
    toward uniform, floor each option to avoid 0% log-score blowups, and
    renormalize to sum to 1.0.
    """
    if not predictions:
        raise ValueError("Cannot aggregate empty multiple-choice predictions")

    option_names = list(question.options)
    if not option_names:
        option_names = [o.option_name for o in predictions[0].predicted_options]

    k = len(option_names)
    uniform = 1.0 / k
    floor = min(MC_MIN_PROB, 0.5 / k)

    per_option: dict[str, list[float]] = {name: [] for name in option_names}
    for option_list in predictions:
        by_name = {o.option_name: float(o.probability) for o in option_list.predicted_options}
        for name in option_names:
            if name in by_name:
                per_option[name].append(max(0.0, min(1.0, by_name[name])))

    raw_probs: list[float] = []
    for name in option_names:
        vals = per_option[name]
        avg = (sum(vals) / len(vals)) if vals else uniform
        shrunk = (1.0 - MC_UNIFORM_MIX) * avg + MC_UNIFORM_MIX * uniform
        raw_probs.append(max(floor, shrunk))

    total = sum(raw_probs)
    norm_probs = [p / total for p in raw_probs]

    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=name, probability=prob)
            for name, prob in zip(option_names, norm_probs)
        ]
    )


def aggregate_and_calibrate_numeric(
    predictions: Sequence[NumericDistribution],
    question: NumericQuestion | DateQuestion,
) -> NumericDistribution:
    """
    Combine numeric/discrete/date distributions via linear pool (mean CDF)
    instead of median CDF—naturally widening uncertainty when models disagree—
    and mix with a gentle uniform tail-protection distribution to guard against
    overconfident narrow intervals.
    """
    if not predictions:
        raise ValueError("Cannot aggregate empty numeric predictions")

    cdfs = [pred.get_cdf() for pred in predictions]
    x_axis = [pt.value for pt in cdfs[0]]
    n_points = len(x_axis)

    for cdf in cdfs[1:]:
        if len(cdf) != n_points or any(cdf[i].value != x_axis[i] for i in range(n_points)):
            raise ValueError("CDF x-axes do not match across predictions")

    cdf_matrix = np.array([[pt.percentile for pt in cdf] for cdf in cdfs], dtype=float)
    mean_cdf = np.mean(cdf_matrix, axis=0)

    # Uniform tail-protection CDF respecting open/closed bounds.
    u_start = 0.01 if question.open_lower_bound else 0.0
    u_end = 0.99 if question.open_upper_bound else 1.0
    uniform_cdf = np.linspace(u_start, u_end, n_points)

    blended = (1.0 - NUMERIC_TAIL_UNIFORM_MIX) * mean_cdf + NUMERIC_TAIL_UNIFORM_MIX * uniform_cdf

    # Enforce strict non-decreasing monotonicity and valid bounds.
    lower_cap = 0.001 if question.open_lower_bound else 0.0
    upper_cap = 0.999 if question.open_upper_bound else 1.0
    blended = np.clip(blended, lower_cap, upper_cap)
    blended = np.maximum.accumulate(blended)

    # Respect exact closed endpoints if bounds are closed.
    if not question.open_lower_bound:
        blended[0] = 0.0
    if not question.open_upper_bound:
        blended[-1] = 1.0

    # Ensure strictly positive interior step sizes so Metaculus CDF validation passes.
    eps = 1e-4
    for i in range(1, n_points):
        if blended[i] <= blended[i - 1]:
            blended[i] = min(upper_cap, blended[i - 1] + eps)
    # Re-clamp from the right if needed.
    if not question.open_upper_bound:
        blended[-1] = 1.0
    for i in range(n_points - 2, 0, -1):
        if blended[i] >= blended[i + 1]:
            blended[i] = max(lower_cap, blended[i + 1] - eps)

    calibrated_cdf = [
        Percentile(value=float(x), percentile=float(p))
        for x, p in zip(x_axis, blended.tolist())
    ]
    return NumericDistribution.from_question(calibrated_cdf, question)


def try_parse_binary_fast(reasoning: str) -> float | None:
    """Fast local parser for 'Probability: ZZ%' to save a parser LLM call."""
    import re
    matches = re.findall(r"Probability\s*:\s*(\d+(?:\.\d+)?)\s*%", reasoning, re.IGNORECASE)
    if not matches:
        return None
    val = float(matches[-1])
    if 0.0 <= val <= 100.0:
        return max(0.01, min(0.99, val / 100.0))
    return None


def try_parse_multiple_choice_fast(
    reasoning: str,
    question: MultipleChoiceQuestion,
) -> PredictedOptionList | None:
    """Fast local parser for 'Option_Name: XX%' lines; falls back to LLM parser if ambiguous."""
    import re
    options = list(question.options)
    if not options:
        return None
    tail = "\n".join(reasoning.splitlines()[-max(len(options) + 8, 15):])
    found: dict[str, float] = {}
    for opt in options:
        pattern = re.compile(
            r"(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?(?:Option\s+)?"
            + re.escape(opt)
            + r"(?:\*\*)?\s*:\s*(\d+(?:\.\d+)?)\s*%?",
            re.IGNORECASE,
        )
        m = list(pattern.finditer(tail))
        if not m:
            return None
        found[opt] = float(m[-1].group(1))
    total = sum(found.values())
    if total <= 0:
        return None
    # Accept either 0-100 percentages or 0-1 decimals.
    scale = 100.0 if total > 1.5 else 1.0
    probs = {k: max(0.0, v / scale) for k, v in found.items()}
    s = sum(probs.values())
    if not (0.85 <= s <= 1.15):
        return None
    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=opt, probability=probs[opt] / s)
            for opt in options
        ]
    )


def try_parse_numeric_fast(
    reasoning: str,
    question: NumericQuestion,
) -> NumericDistribution | None:
    """Fast local parser for 'Percentile XX: value' lines; falls back to LLM parser on any ambiguity."""
    import re
    tail = "\n".join(reasoning.splitlines()[-20:])
    target_pcts = (10, 20, 40, 60, 80, 90)
    parsed: list[Percentile] = []
    for p in target_pcts:
        m = list(
            re.finditer(
                rf"Percentile\s+{p}\s*:\s*([+-]?\d[\d,]*(?:\.\d+)?)",
                tail,
                re.IGNORECASE,
            )
        )
        if not m:
            return None
        val = float(m[-1].group(1).replace(",", ""))
        parsed.append(Percentile(percentile=p / 100.0, value=val))
    # Must be strictly increasing and within reasonable range.
    for i in range(1, len(parsed)):
        if parsed[i].value <= parsed[i - 1].value:
            return None
    try:
        return NumericDistribution.from_question(parsed, question)
    except Exception:
        return None
