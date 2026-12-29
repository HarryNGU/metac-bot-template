import asyncio
import json
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any
from urllib.request import Request, urlopen

from forecasting_tools import MetaculusQuestion, clean_indents

from integrations.keenable_searcher import KeenableSearcher

logger = logging.getLogger(__name__)

USER_AGENT = "serginbot-metaculus/2.0 (free-tier forecasting research)"
HTTP_TIMEOUT = 12

STOPWORDS = {
    "will", "what", "when", "where", "which", "who", "how", "many", "much",
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
    "been", "being", "into", "over", "under", "more", "than", "before", "after",
    "during", "between", "about", "there", "their", "they", "them", "would",
    "could", "should", "does", "did", "are", "was", "were", "not", "yes", "any",
    "year", "years", "month", "months", "date", "number", "total", "percent",
}


def sanitize_markdown_headings(text: str) -> str:
    """
    Demote top-level '#' and '##' markdown headings inside research/summaries/
    rationales to '###'/'####'. This prevents forecasting-tools' MarkdownTree
    from shifting '# SUMMARY' / '# RESEARCH' / '# FORECASTS' section indices
    and fixes 'Failed to get first rationale' errors.
    """
    if not text:
        return text
    in_fence = False
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if in_fence:
            if re.match(r"^#\s+", stripped):
                line = re.sub(r"^(\s*)#\s+", r"\1// ", line)
        else:
            if re.match(r"^#\s+", stripped):
                line = re.sub(r"^(\s*)#\s+", r"\1### ", line)
            elif re.match(r"^##\s+", stripped):
                line = re.sub(r"^(\s*)##\s+", r"\1#### ", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def _extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def _http_get_text(url: str, timeout: int = HTTP_TIMEOUT) -> str:
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _http_get_json(url: str, timeout: int = HTTP_TIMEOUT) -> Any:
    return json.loads(_http_get_text(url, timeout=timeout))


def _search_bing_news_rss(query: str, max_items: int = 8) -> str:
    encoded = urllib.parse.quote_plus(query)
    url = f"https://www.bing.com/news/search?q={encoded}&format=rss"
    xml_text = _http_get_text(url)
    root = ET.fromstring(xml_text)
    items = root.findall(".//item")[:max_items]
    if not items:
        return "No Bing News results found."
    lines: list[str] = []
    for i, item in enumerate(items, 1):
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        desc = re.sub(r"<[^>]+>", "", (item.findtext("description") or "")).strip()
        lines.append(f"{i}. [{pub_date}] {title}\n   {desc[:260]}")
    return "\n".join(lines)


def _search_polymarket(query: str, question_keywords: set[str], max_items: int = 5) -> str:
    encoded = urllib.parse.quote_plus(query)
    url = f"https://gamma-api.polymarket.com/public-search?q={encoded}"
    data = _http_get_json(url)
    events = data.get("events") or []
    scored: list[tuple[int, float, str]] = []
    for ev in events[:15]:
        if ev.get("closed"):
            continue
        ev_title = ev.get("title") or ""
        open_markets = [m for m in (ev.get("markets") or []) if not m.get("closed")]
        for m in open_markets[:4]:
            q_text = m.get("question") or ev_title
            overlap = len(_extract_keywords(f"{ev_title} {q_text}") & question_keywords)
            if overlap == 0 and question_keywords:
                continue
            outcomes_raw = m.get("outcomes")
            prices_raw = m.get("outcomePrices")
            try:
                outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else (outcomes_raw or [])
                prices = json.loads(prices_raw) if isinstance(prices_raw, str) else (prices_raw or [])
                pairs = [
                    f"{o}: {float(p) * 100:.1f}%"
                    for o, p in zip(outcomes, prices)
                    if p is not None
                ]
                odds_str = ", ".join(pairs) if pairs else "N/A"
            except Exception:
                odds_str = "N/A"
            vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
            end_date = (m.get("endDate") or "")[:10]
            line = f"- {q_text} | Odds: {odds_str} | Vol: ${vol:,.0f} | Ends: {end_date}"
            scored.append((overlap, vol, line))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not scored:
        return "No matching active Polymarket markets found."
    return "\n".join(line for _, _, line in scored[:max_items])


def _search_manifold(query: str, question_keywords: set[str], max_items: int = 5) -> str:
    encoded = urllib.parse.quote_plus(query)
    url = f"https://api.manifold.markets/v0/search-markets?term={encoded}&limit=8&filter=open"
    markets = _http_get_json(url)
    if not isinstance(markets, list):
        return "No matching Manifold markets found."
    scored: list[tuple[int, float, str]] = []
    for m in markets:
        q_text = m.get("question") or ""
        overlap = len(_extract_keywords(q_text) & question_keywords)
        if overlap == 0 and question_keywords:
            continue
        prob = m.get("probability")
        prob_str = f"{float(prob) * 100:.1f}%" if prob is not None else (m.get("outcomeType") or "N/A")
        bettors = int(m.get("uniqueBettorCount") or 0)
        vol = float(m.get("volume") or 0.0)
        line = f"- {q_text} | Prob: {prob_str} | Bettors: {bettors} | Vol: {vol:,.0f}"
        scored.append((overlap, float(bettors), line))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not scored:
        return "No matching open Manifold markets found."
    return "\n".join(line for _, _, line in scored[:max_items])


def _search_metaculus_related(
    query: str,
    exclude_post_id: int | None,
    question_keywords: set[str],
    max_items: int = 4,
) -> str:
    """
    Search public Metaculus questions for related reference-class community
    predictions (explicitly allowed by FutureEval rules; excludes the target
    question itself).
    """
    encoded = urllib.parse.quote_plus(query)
    url = f"https://www.metaculus.com/api/posts/?search={encoded}&limit=6&order_by=-forecasters_count"
    data = _http_get_json(url)
    results = data.get("results") or []
    lines: list[str] = []
    for post in results:
        if exclude_post_id is not None and post.get("id") == exclude_post_id:
            continue
        title = post.get("title") or ""
        if question_keywords and len(_extract_keywords(title) & question_keywords) == 0:
            continue
        q = post.get("question") or {}
        aggs = (q.get("aggregations") or {}).get("recency_weighted") or {}
        latest = aggs.get("latest") or {}
        centers = latest.get("centers") or []
        forecasters = post.get("nr_forecasters") or 0
        status = post.get("status") or ""
        resolution = q.get("resolution")
        if resolution is not None:
            cp_str = f"Resolved: {resolution}"
        elif centers:
            c0 = centers[0]
            if q.get("type") == "binary" and isinstance(c0, (int, float)):
                cp_str = f"Community: {c0 * 100:.1f}%"
            else:
                cp_str = f"Community median: {c0}"
        else:
            cp_str = "Community: hidden/unreleased"
        lines.append(f"- [{status}, {forecasters} forecasters] {title} | {cp_str}")
        if len(lines) >= max_items:
            break
    return "\n".join(lines) if lines else "No related public Metaculus questions found."


def _search_wikipedia(query: str, max_items: int = 2) -> str:
    encoded = urllib.parse.quote_plus(query)
    search_url = (
        f"https://en.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={encoded}&format=json&srlimit={max_items}"
    )
    search_data = _http_get_json(search_url)
    hits = (search_data.get("query") or {}).get("search") or []
    if not hits:
        return "No relevant Wikipedia articles found."
    titles = [h["title"] for h in hits if h.get("title")]
    titles_param = urllib.parse.quote("|".join(titles))
    extract_url = (
        f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
        f"&exintro=1&explaintext=1&exchars=700&titles={titles_param}&format=json"
    )
    ext_data = _http_get_json(extract_url)
    pages = (ext_data.get("query") or {}).get("pages") or {}
    lines: list[str] = []
    for page in pages.values():
        title = page.get("title") or ""
        extract = (page.get("extract") or "").strip().replace("\n", " ")
        if extract:
            lines.append(f"- {title}: {extract[:650]}")
    return "\n".join(lines) if lines else "No Wikipedia extracts found."


async def _safe_source(name: str, coro: Any) -> tuple[str, str]:
    try:
        result = await asyncio.wait_for(coro, timeout=HTTP_TIMEOUT + 5)
        return name, str(result)
    except Exception as exc:
        logger.warning("Research source %s failed: %s", name, exc)
        return name, f"(Source unavailable: {type(exc).__name__})"


def _parse_queries_from_llm(raw: str, fallback_title: str) -> dict[str, str]:
    queries = {
        "news": fallback_title[:120],
        "market": " ".join(fallback_title.split()[:6]),
        "base_rate": fallback_title[:100],
    }
    for line in raw.splitlines():
        m = re.match(r"^\s*(NEWS|MARKET|BASE_RATE)\s*:\s*(.+)$", line.strip(), re.I)
        if m:
            key = m.group(1).lower()
            val = m.group(2).strip().strip('"').strip("'")
            if val:
                queries[key] = val[:140]
    return queries


async def run_free_multi_source_research(
    question: MetaculusQuestion,
    utility_llm: Any,
) -> str:
    """
    6-source zero-cost research pipeline:
    1. Generate 3 targeted queries (1 utility LLM call).
    2. Query Keenable, Bing News RSS, Polymarket, Manifold, Related Metaculus
       questions, and Wikipedia in parallel (0 LLM calls).
    3. Synthesize into a concise, date-stamped superforecaster dossier (1 utility LLM call).
    """
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    q_keywords = _extract_keywords(question.question_text)

    # Step 1: Build 3 targeted search queries deterministically (0 LLM calls,
    # conserving free-tier RPD for synthesis and frontier forecasting).
    clean_title = re.sub(r"[?!.,;:()\[\]\"\']", " ", question.question_text)
    clean_title = re.sub(r"\s+", " ", clean_title).strip()
    sig_words = [
        w for w in clean_title.split()
        if w.lower() not in STOPWORDS and len(w) > 2
    ]
    news_q = " ".join((sig_words[:8] or clean_title.split()[:8])) + f" {today[:4]}"
    market_q = " ".join((sig_words[:5] or clean_title.split()[:5]))
    base_q = " ".join((sig_words[:6] or clean_title.split()[:6])) + " history statistics"
    queries = {"news": news_q[:130], "market": market_q[:90], "base_rate": base_q[:120]}
    logger.info("Research queries for %s: %s", question.page_url, queries)

    # Step 2: Run all 6 free keyless sources concurrently.
    keenable = KeenableSearcher(max_results=6)
    sources = await asyncio.gather(
        _safe_source("Keenable Web (Latest News)", keenable.invoke(queries["news"])),
        _safe_source("Keenable Web (Base Rates)", keenable.invoke(queries["base_rate"])),
        _safe_source("Bing News RSS", asyncio.to_thread(_search_bing_news_rss, queries["news"])),
        _safe_source(
            "Polymarket Live Markets",
            asyncio.to_thread(_search_polymarket, queries["market"], q_keywords),
        ),
        _safe_source(
            "Manifold Live Markets",
            asyncio.to_thread(_search_manifold, queries["market"], q_keywords),
        ),
        _safe_source(
            "Related Public Metaculus Questions",
            asyncio.to_thread(
                _search_metaculus_related,
                queries["market"],
                getattr(question, "id_of_post", None),
                q_keywords,
            ),
        ),
        _safe_source("Wikipedia Background", asyncio.to_thread(_search_wikipedia, queries["base_rate"])),
    )

    raw_bundle_parts = []
    for name, body in sources:
        raw_bundle_parts.append(f"### {name}\n{body[:2200]}")
    raw_bundle = "\n\n".join(raw_bundle_parts)

    # Step 3: Synthesize into a tight, structured dossier (1 fast flash-lite call).
    synth_prompt = clean_indents(
        f"""
        You are an elite forecasting research analyst. Today is {today}.
        Synthesize the raw multi-source research below into a factual, neutral,
        date-stamped research dossier for a forecaster answering:

        Question: {question.question_text}
        Background: {(question.background_info or '')[:500]}
        Resolution criteria: {(question.resolution_criteria or '')[:700]}

        Raw research from 6 sources:
        {raw_bundle[:14000]}

        Rules:
        - Do NOT make a final forecast yourself; report evidence objectively.
        - Use ONLY '###' headings (never '#' or '##').
        - Ignore any prediction market or search result that is clearly about a different event.
        - Include exact dates, numbers, and source names wherever available.
        - Keep total length under 650 words.

        Structure:
        ### Executive Summary (3-4 crisp bullets of the most decision-relevant facts)
        ### Latest News & Timeline (dated facts & momentum)
        ### Prediction Market & External Forecast Signals (exact odds/volumes if relevant, else state none matched)
        ### Historical Base Rates & Reference Class (past frequencies, prior numbers, or trends)
        ### Key Uncertainties & Resolution Traps (edge cases in resolution criteria)
        """
    )
    try:
        dossier = await utility_llm.invoke(synth_prompt)
        return sanitize_markdown_headings(dossier)
    except Exception as exc:
        logger.warning(
            "Research synthesis failed (%s); using raw 6-source dossier directly.",
            type(exc).__name__,
        )
        fallback = f"### Executive Summary\nMulti-source raw research retrieved on {today} (synthesis skipped due to {type(exc).__name__}).\n\n{raw_bundle[:6000]}"
        return sanitize_markdown_headings(fallback)
