"""Randomized Formula 1 Story & Trend Engine powered by Google Antigravity SDK (gemini-4-hydrogen + live grounding)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, TypeVar

import requests
from pydantic import BaseModel, Field

from config import (
    ANTIGRAVITY_FALLBACK_MODELS,
    ANTIGRAVITY_MODEL,
    F1_CATEGORIES,
    GCP_LOCATION,
    GCP_PROJECT_ID,
    GEMINI_API_KEY,
    HISTORIC_COOLDOWN_UPLOADS,
    HTTP_TIMEOUT_SEC,
    LLM_CALL_TIMEOUT_SEC,
    MODERN_ERA_CUTOFF_YEAR,
    USE_DIRECT_GEMINI_API,
    VERTEX_ENABLED,
    WINNING_CATEGORY_BOOST,
    WINNING_CATEGORY_ID,
)
from history_store import HistoryStore, slugify

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

# In-run cache of models that returned 429 quota exhaustion so later calls skip them instantly
_EXHAUSTED_MODELS: set[str] = set()

LIVE_F1_RSS_FEEDS = [
    ("BBC Sport F1", "https://feeds.bbci.co.uk/sport/formula1/rss.xml"),
    ("ESPN F1", "https://www.espn.com/espn/rss/f1/news"),
    ("Autosport F1", "https://www.autosport.com/rss/f1/news/"),
    ("Motorsport.com F1", "https://www.motorsport.com/rss/f1/news/"),
]


def fetch_live_f1_headlines(max_per_feed: int = 5) -> str:
    """Fetch verified live Formula 1 news headlines and summaries with strict HTTP timeouts."""
    collected: list[str] = []
    for source_name, url in LIVE_F1_RSS_FEEDS:
        try:
            resp = requests.get(
                url,
                timeout=min(8, HTTP_TIMEOUT_SEC),
                headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) F1ShortsEngine/1.0"},
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            items = root.findall(".//item")[:max_per_feed]
            if not items:
                continue
            collected.append(f"=== {source_name} ===")
            for item in items:
                title = (item.findtext("title") or "").strip()
                desc = re.sub(r"<[^>]+>", "", (item.findtext("description") or "")).strip()
                pub = (item.findtext("pubDate") or "").strip()
                if title:
                    line = f"- {title}"
                    if pub:
                        line += f" ({pub})"
                    if desc:
                        line += f": {desc[:220]}"
                    collected.append(line)
        except Exception as exc:
            logger.debug("RSS feed %s unavailable: %s", source_name, exc)

    if not collected:
        return "(Live RSS feeds temporarily unreachable; use verified recent F1 facts.)"
    return "\n".join(collected)


class F1TopicCandidate(BaseModel):
    """Structured F1 Short topic verified via live F1 sources or established F1 records."""

    topic_slug: str = Field(
        description="Short unique kebab-case identifier, e.g. '2005-us-gp-six-cars-only'."
    )
    working_title: str = Field(
        description=(
            "Short, dramatic, high-tension curiosity hook (4-8 words before hashtags) ending with #F1 #shorts "
            "(e.g. \"Verstappen's Brutal Message to McLaren! #F1 #shorts\"). Strictly under 60 characters total."
        )
    )
    angle: str = Field(
        description="One-sentence dramatic human angle focusing on ego, danger, speed, or controversy."
    )
    verified_facts: list[str] = Field(
        min_length=3,
        max_length=6,
        description="3-6 concrete, accurate F1 details (numbers, years, quotes, drivers).",
    )
    shocking_stat: str = Field(
        description="One big visual stat for a stat callout card (e.g. '6 CARS', '1.80s', '67G', '$100K')."
    )
    stat_context: str = Field(
        description="Short 3-6 word label explaining the shocking stat."
    )
    notable_quote: str = Field(
        default="",
        description="Short real or iconic team-radio/paddock quote if applicable (<= 14 words).",
    )
    quote_speaker: str = Field(
        default="",
        description="Who said the quote (e.g. 'Max Verstappen', 'Toto Wolff', 'Race Control').",
    )
    comparison_left: str = Field(
        default="",
        description="Optional left entity for a Driver vs. Driver / Team vs. Team visual card.",
    )
    comparison_right: str = Field(
        default="",
        description="Optional right entity for a Driver vs. Driver / Team vs. Team visual card.",
    )
    primary_team_color: str = Field(
        default="f1_red",
        description="One of: f1_red, ferrari, red_bull, mercedes, mclaren, aston_martin, alpine, williams, haas, sauber, rb, gold.",
    )
    secondary_team_color: str = Field(
        default="gold",
        description="Contrasting accent from the same palette list.",
    )
    source_summary: str = Field(
        description="Brief note citing the source used (live F1 feed, Google Search, or official F1 record)."
    )


def get_model_chain() -> list[str]:
    """Return deduplicated primary + fallback model chain."""
    chain: list[str] = []
    for m in (ANTIGRAVITY_MODEL, *ANTIGRAVITY_FALLBACK_MODELS):
        if m and m not in chain:
            chain.append(m)
    return chain


def build_antigravity_config(
    *,
    system_instructions: str,
    enable_web_search: bool,
    response_schema: type[BaseModel] | None = None,
    extra_tools: list[Any] | None = None,
    model_name: str = ANTIGRAVITY_MODEL,
):
    """Construct a fail-fast LocalAgentConfig (used only when running local Antigravity SDK mode)."""
    from google.antigravity import (
        BuiltinTools,
        CapabilitiesConfig,
        LocalAgentConfig,
        ModelAPIRetryConfig,
        ModelOutputRetryConfig,
        RetryConfig,
    )

    enabled_tools = (
        [BuiltinTools.SEARCH_WEB, BuiltinTools.READ_URL_CONTENT, BuiltinTools.VIEW_FILE]
        if enable_web_search
        else []
    )
    kwargs: dict[str, Any] = {
        "model": model_name,
        "system_instructions": system_instructions,
        "capabilities": CapabilitiesConfig(
            enable_subagents=False,
            enabled_tools=enabled_tools,
        ),
        "retry_config": RetryConfig(
            api_retry=ModelAPIRetryConfig(
                max_retries=1,
                initial_sleep_duration_ms=2000,
                exponential_multiplier=1.5,
            ),
            model_output_retry=ModelOutputRetryConfig(max_retries=1),
        ),
    }
    if extra_tools:
        kwargs["tools"] = extra_tools
    if response_schema is not None:
        kwargs["response_schema"] = response_schema
    if GEMINI_API_KEY:
        kwargs["api_key"] = GEMINI_API_KEY
    if VERTEX_ENABLED:
        kwargs["vertex"] = True
        if GCP_PROJECT_ID:
            kwargs["project"] = GCP_PROJECT_ID
        if GCP_LOCATION:
            kwargs["location"] = GCP_LOCATION

    return LocalAgentConfig(**kwargs)


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object cleanly even if wrapped in markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    return json.loads(cleaned)


def _call_direct_gemini_rest(
    *,
    system_instructions: str,
    prompt: str,
    schema_cls: type[TModel],
    timeout_sec: float = LLM_CALL_TIMEOUT_SEC,
    retries_per_model: int = 2,
) -> TModel:
    """Call official Google Gemini REST API directly with strict 30s timeouts, 2 retries, and instant 429 failover."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for direct Gemini API calls.")

    schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False)
    full_system = (
        f"{system_instructions}\n\n"
        "OUTPUT FORMAT: Respond with ONLY a single valid JSON object matching this exact JSON Schema "
        f"(no markdown, no explanation, no extra keys):\n{schema_json}"
    )

    payload = {
        "system_instruction": {"parts": [{"text": full_system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.9,
            "maxOutputTokens": 8192,
        },
    }

    all_models = get_model_chain()
    models = [m for m in all_models if m not in _EXHAUSTED_MODELS] or all_models
    last_error: Exception | None = None
    http_timeout = (8.0, float(min(30.0, max(15.0, timeout_sec))))

    for m_idx, model_name in enumerate(models, start=1):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        for attempt in range(1, retries_per_model + 1):
            t0 = time.monotonic()
            try:
                logger.info(
                    "Direct Gemini API -> '%s' (model %d/%d, try %d/%d, timeout=%.0fs)...",
                    model_name,
                    m_idx,
                    len(models),
                    attempt,
                    retries_per_model,
                    http_timeout[1],
                )
                resp = requests.post(
                    url,
                    params={"key": GEMINI_API_KEY},
                    json=payload,
                    timeout=http_timeout,
                )
                dt = time.monotonic() - t0

                if resp.status_code == 429:
                    _EXHAUSTED_MODELS.add(model_name)
                    last_error = RuntimeError(f"HTTP 429 quota exhausted on '{model_name}': {resp.text[:160]}")
                    logger.warning("Model '%s' hit HTTP 429 quota (%.1fs) — cached as exhausted & failing over.", model_name, dt)
                    break  # Instant failover to next model on daily/rate quota

                if resp.status_code in {404, 400}:
                    last_error = RuntimeError(f"HTTP {resp.status_code} on '{model_name}': {resp.text[:180]}")
                    logger.warning("Model '%s' returned HTTP %d — trying next model.", model_name, resp.status_code)
                    break

                if resp.status_code in {500, 502, 503, 504}:
                    last_error = RuntimeError(f"HTTP {resp.status_code} on '{model_name}': {resp.text[:160]}")
                    logger.warning(
                        "Model '%s' temporary HTTP %d (%.1fs, try %d/%d).",
                        model_name,
                        resp.status_code,
                        dt,
                        attempt,
                        retries_per_model,
                    )
                    if attempt < retries_per_model:
                        time.sleep(2.5 * attempt)
                    continue

                resp.raise_for_status()
                body = resp.json()
                candidates = body.get("candidates") or []
                if not candidates:
                    raise ValueError(f"Empty Gemini candidates response: {str(body)[:200]}")

                parts = candidates[0].get("content", {}).get("parts") or []
                text = "".join(str(p.get("text", "")) for p in parts).strip()
                data = extract_json_payload(text)
                parsed = schema_cls.model_validate(data)
                logger.info("Direct Gemini API '%s' succeeded in %.2fs.", model_name, dt)
                return parsed

            except requests.Timeout as exc:
                last_error = TimeoutError(f"Direct Gemini API '{model_name}' timed out after {http_timeout[1]:.0f}s.")
                logger.warning("%s (try %d/%d)", last_error, attempt, retries_per_model)
                if attempt < retries_per_model:
                    time.sleep(2.0)
            except Exception as exc:
                last_error = exc
                logger.warning("Direct Gemini API '%s' error (try %d/%d): %s", model_name, attempt, retries_per_model, exc)
                if attempt < retries_per_model:
                    time.sleep(2.0)

    raise RuntimeError(
        f"All direct Gemini API models failed ({', '.join(models)}): {last_error}"
    ) from last_error


async def _parse_agent_response(response, schema_cls: type[TModel]) -> TModel:
    """Resolve structured_output if present, otherwise parse JSON from response.text()."""
    try:
        structured = getattr(response, "structured_output", None)
        if callable(structured):
            structured = await structured()
        if isinstance(structured, schema_cls):
            return structured
        if isinstance(structured, dict):
            return schema_cls.model_validate(structured)
    except Exception:
        pass

    text = await response.text()
    data = extract_json_payload(text)
    return schema_cls.model_validate(data)


async def run_structured_agent_prompt(
    *,
    system_instructions: str,
    prompt: str,
    schema_cls: type[TModel],
    enable_web_search: bool = False,
    timeout_sec: float = LLM_CALL_TIMEOUT_SEC,
) -> TModel:
    """Run structured Gemini generation fast & reliably.

    In headless CI (or when USE_DIRECT_GEMINI_API=true / GEMINI_API_KEY is set), calls the official
    Google Gemini REST API directly with strict 30s timeouts and 2 retries—eliminating slow Go CLI
    harness hangs and cutting daily quota usage in half.
    """
    if USE_DIRECT_GEMINI_API or (GEMINI_API_KEY and not enable_web_search):
        return await asyncio.to_thread(
            _call_direct_gemini_rest,
            system_instructions=system_instructions,
            prompt=prompt,
            schema_cls=schema_cls,
            timeout_sec=timeout_sec,
            retries_per_model=2,
        )

    from google.antigravity import Agent

    last_error: Exception | None = None
    models = get_model_chain()

    for idx, model_name in enumerate(models):
        config = build_antigravity_config(
            system_instructions=system_instructions,
            enable_web_search=enable_web_search,
            response_schema=schema_cls,
            model_name=model_name,
        )

        async def _call_once() -> TModel:
            async with Agent(config) as agent:
                response = await agent.chat(prompt)
                return await _parse_agent_response(response, schema_cls)

        try:
            logger.info(
                "Calling Antigravity SDK model '%s' (timeout=%.0fs, attempt %d/%d)...",
                model_name,
                timeout_sec,
                idx + 1,
                len(models),
            )
            return await asyncio.wait_for(_call_once(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            last_error = TimeoutError(
                f"Model '{model_name}' timed out after {timeout_sec:.0f}s."
            )
            logger.warning("%s Trying fallback model if available...", last_error)
        except Exception as exc:
            last_error = exc
            logger.warning("Model '%s' failed (%s). Trying fallback model if available...", model_name, exc)

    raise RuntimeError(
        f"All Antigravity models failed ({', '.join(models)}): {last_error}"
    ) from last_error


STORY_ANGLE_LENSES = [
    "Focus on an unexpected underdog, rookie, or midfield team moment rather than the most obvious cliché.",
    "Focus on a jaw-dropping human reaction, split-second decision, or cockpit physical extreme.",
    "Focus on a wild behind-the-scenes paddock gamble, mind game, or high-stakes controversy.",
    "Focus on a crazy numerical record or rule quirk translated into an everyday real-world comparison.",
    "Focus on a dramatic race-day turning point flipped by weather, pit-wall chaos, or sheer luck.",
    "Focus on a classic 1980s-2010s iconic F1 moment that modern fans rarely hear told this clearly.",
    "Focus on a sharp modern-era (2021-2026) moment with huge fan debate potential.",
]


async def _discover_topic_for_category(
    category: dict[str, Any],
    history_store: HistoryStore,
    reserved_topics: list[dict[str, str]],
    live_headlines_cache: str,
    angle_lens: str,
    run_seed: int,
    max_attempts: int = 5,
) -> dict[str, Any]:
    """Select 1 verified, non-repeating F1 topic in a single fast quota-friendly LLM call."""
    today_str = datetime.now().strftime("%B %d, %Y")
    history_ledger = history_store.get_summary_for_prompt()
    reserved_block = (
        "\n".join(f"- [{r['category']}] slug={r['topic_slug']} | title={r['title']}" for r in reserved_topics)
        if reserved_topics
        else "(None)"
    )

    system_instructions = (
        "You are an obsessive, viral Formula 1 YouTube Shorts producer. "
        "Pick stories with massive mainstream curiosity—human stakes, ego, chaos, speed, danger, "
        "or outrageous loopholes—never boring engineering lectures. "
        "CRITICAL ZERO-REPEAT RULE: Read EVERY banned title, topic slug, angle, and keyword listed in "
        "PERMANENT UPLOAD HISTORY. You are STRICTLY FORBIDDEN from picking any previously covered topic, "
        "the same driver-specific incident, or any similar angle. Pick a completely fresh story with zero overlap. "
        "Use ONLY verified facts from the provided live F1 news feeds (for current 2026 drama) "
        "or rock-solid Formula 1 historical/rule records. Return ONLY valid JSON matching the requested schema."
    )

    era_mode = _determine_era_mode(history_store, reserved_topics)
    if era_mode == "modern":
        era_directive = (
            f"ERA REQUIREMENT (90/10 RULE — MODERN ERA MANDATORY): "
            f"This Short MUST be from {MODERN_ERA_CUTOFF_YEAR} to the present ({MODERN_ERA_CUTOFF_YEAR}-2026) — "
            "including the late-2000s/2010s V8 & hybrid eras, Hamilton, Vettel, Raikkonen, Alonso, Rosberg, Verstappen, "
            "Leclerc, Norris, Piastri, modern rules/loopholes, car tech, and current-season storylines. "
            f"STRICTLY FORBIDDEN: Do NOT pick any driver, race, or story from before {MODERN_ERA_CUTOFF_YEAR}."
        )
    else:
        era_directive = (
            f"ERA REQUIREMENT (90/10 RULE — 1-IN-10 CLASSIC/HISTORIC SLOT): "
            f"This is the 1-in-10 Classic/Historic slot — pick an iconic Formula 1 story from BEFORE {MODERN_ERA_CUTOFF_YEAR} "
            "(1950s–2006, e.g. Senna, Prost, Lauda, Hunt, Piquet, Mansell, Schumacher, 1970s–early-2000s history)."
        )

    rejection_notes: list[str] = []
    for attempt in range(1, max_attempts + 1):
        live_news_block = (
            f"\nLIVE VERIFIED F1 NEWS FEEDS (fetched {today_str} from BBC Sport F1, ESPN F1, Autosport, Motorsport.com):\n"
            f"{live_headlines_cache}\n"
            if category.get("requires_live_news")
            else (
                f"\nToday's date is {today_str}. Pick an unforgettable, high-retention Formula 1 story "
                "from established F1 history, FIA rules, driver extremes, or iconic rivalries (100% accurate facts only)."
            )
        )

        retry_section = (
            "\n\nPREVIOUS REJECTED ATTEMPTS (DO NOT REPEAT OR REPHRASE):\n" + "\n".join(f"- {r}" for r in rejection_notes)
            if rejection_notes
            else ""
        )

        # V12 Auto-Learning Topic Tuner: inject light audience-proven boost from recent top performers
        tuner_block = ""
        try:
            tuner_path = history_store.path.parent / "analytics_insights.json"
            if tuner_path.exists():
                tdata = json.loads(tuner_path.read_text(encoding="utf-8"))
                top_titles = tdata.get("top_titles") or []
                if top_titles:
                    tuner_block = (
                        "\nAUDIENCE-PROVEN HIGH-RETENTION PATTERNS (V12 AUTO-TUNER — LIGHT +15% BIAS, DO NOT REPEAT):\n"
                        + "\n".join(f"- {t}" for t in top_titles[:5])
                        + "\n"
                    )
        except Exception:
            tuner_block = ""

        prompt = (
            f"Select ONE completely brand-new, non-repeating Formula 1 YouTube Short topic.\n\n"
            f"RANDOMIZATION SEED: #{run_seed} (attempt {attempt})\n"
            f"CATEGORY: {category['label']}\n"
            f"CATEGORY FOCUS: {category['description']}\n"
            f"CREATIVE ANGLE LENS FOR VARIETY: {angle_lens}\n"
            f"{era_directive}\n"
            f"{tuner_block}"
            f"{live_news_block}\n"
            f"PERMANENT UPLOAD HISTORY — STRICT EXCLUSION LIST (BAN ALL LISTED TOPICS, DRIVER-INCIDENTS & SIMILAR ANGLES):\n"
            f"{history_ledger}\n\n"
            f"ALREADY SELECTED FOR TODAY'S RUN (DO NOT OVERLAP):\n"
            f"{reserved_block}"
            f"{retry_section}\n\n"
            "Output ONLY the structured JSON object matching F1TopicCandidate."
        )

        logger.info(
            "Generating unique topic for category '%s' [era=%s, cutoff=%d, seed=%d] (attempt %d/%d)...",
            category["label"],
            era_mode,
            MODERN_ERA_CUTOFF_YEAR,
            run_seed,
            attempt,
            max_attempts,
        )
        try:
            candidate = await run_structured_agent_prompt(
                system_instructions=system_instructions,
                prompt=prompt,
                schema_cls=F1TopicCandidate,
                enable_web_search=False,
            )
        except Exception as exc:
            logger.warning("Topic attempt %d failed: %s", attempt, exc)
            rejection_notes.append(f"Attempt {attempt} failed: {exc}")
            if attempt == max_attempts:
                raise
            continue

        norm_slug = slugify(candidate.topic_slug or candidate.working_title)
        cand_blob = f"{norm_slug} {candidate.working_title} {candidate.angle} {' '.join(candidate.verified_facts)}"
        if era_mode == "modern" and _is_pre_cutoff_entry(cand_blob, MODERN_ERA_CUTOFF_YEAR):
            reason = f"V11 80/20 era gate requires {MODERN_ERA_CUTOFF_YEAR}-present (pre-{MODERN_ERA_CUTOFF_YEAR} blocked)"
            logger.warning("Topic '%s' rejected by V11 era gate: %s", norm_slug, reason)
            rejection_notes.append(f"{norm_slug} ({candidate.working_title}) -> REJECTED: {reason}")
            continue

        is_dup, reason = history_store.is_duplicate(
            topic_slug=norm_slug,
            title=candidate.working_title,
            summary=candidate.angle,
            extra_reserved=reserved_topics,
        )
        if not is_dup:
            topic_dict = candidate.model_dump()
            topic_dict["topic_slug"] = norm_slug
            topic_dict["category"] = category["id"]
            topic_dict["category_label"] = category["label"]
            topic_dict["era_mode"] = era_mode
            logger.info("Verified unique topic [%s | era=%s]: %s (passed >40%% anti-repeat check)", category["id"], era_mode, norm_slug)
            return topic_dict

        logger.warning("Topic '%s' rejected for >40%% overlap: %s", norm_slug, reason)
        rejection_notes.append(f"{norm_slug} ({candidate.working_title}) -> REJECTED: {reason}")

    raise RuntimeError(
        f"Failed to generate a non-repeating topic for category '{category['label']}' after {max_attempts} attempts."
    )


_CLASSIC_PRE_2010_MARKERS = (
    "senna", "prost", "lauda", "james hunt", "piquet", "mansell", "fangio",
    "jim clark", "brabham", "stirling moss", "rindt", "jackie stewart",
    "villeneuve", "hakkinen", "häkk", "fittipaldi", "ascari", "hawthorn",
    "surtees", "simtek", "tyrrell", "benetton", "jordan gp",
)


def _is_pre_cutoff_entry(text: str, cutoff_year: int = MODERN_ERA_CUTOFF_YEAR) -> bool:
    """Return True if a topic/history entry is Classic/Historic (before `cutoff_year`, i.e. < 2010)."""
    low = (text or "").lower()
    years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", low)]
    if years:
        return max(years) < cutoff_year
    return any(m in low for m in _CLASSIC_PRE_2010_MARKERS)


def _determine_era_mode(
    history_store: HistoryStore,
    reserved_topics: list[dict[str, str]],
    cutoff_year: int = MODERN_ERA_CUTOFF_YEAR,
    cooldown: int = HISTORIC_COOLDOWN_UPLOADS,
) -> str:
    """Enforce V11 80/20 era split via history.json: if any of the last 4 uploads was pre-2010, force 'modern'."""
    recent_texts: list[str] = []
    for entry in history_store.get_all()[-cooldown:]:
        recent_texts.append(f"{entry.get('topic_slug', '')} {entry.get('title', '')} {entry.get('angle', '')}")
    for res in reserved_topics:
        recent_texts.append(f"{res.get('topic_slug', '')} {res.get('title', '')} {res.get('angle', '')}")
    window = recent_texts[-cooldown:]
    if any(_is_pre_cutoff_entry(t, cutoff_year) for t in window):
        return "modern"
    return "classic" if len(window) >= cooldown else "modern"


def _weighted_sample_categories(
    pool: list[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample `k` distinct categories with a light +15% boost for WINNING_CATEGORY_ID (no overfitting)."""
    remaining = list(pool)
    picked: list[dict[str, Any]] = []
    # Boost factor gives WINNING_CATEGORY_ID ~15% higher selection share while preserving full 7-category variety
    win_weight = 1.0 + (WINNING_CATEGORY_BOOST * max(1, len(F1_CATEGORIES)))
    while remaining and len(picked) < k:
        weights = [
            win_weight if c["id"] == WINNING_CATEGORY_ID else 1.0
            for c in remaining
        ]
        chosen = rng.choices(remaining, weights=weights, k=1)[0]
        picked.append(chosen)
        remaining = [c for c in remaining if c["id"] != chosen["id"]]
    return picked


async def _generate_unique_topics_async(history_store: HistoryStore, count: int = 2) -> list[dict[str, Any]]:
    sys_rng = random.SystemRandom()
    recent_cats = set(history_store.get_recent_categories(limit=4))

    # Prefer categories NOT used in recent uploads so consecutive Shorts feel genuinely varied,
    # while applying a light 10-20% (+15%) boost toward the top-performing winning category.
    fresh_pool = [c for c in F1_CATEGORIES if c["id"] not in recent_cats]
    fallback_pool = [c for c in F1_CATEGORIES if c["id"] in recent_cats]

    target_n = min(count, len(F1_CATEGORIES))
    chosen_categories = _weighted_sample_categories(fresh_pool, target_n, sys_rng)
    if len(chosen_categories) < target_n:
        chosen_categories.extend(
            _weighted_sample_categories(fallback_pool, target_n - len(chosen_categories), sys_rng)
        )
    chosen_lenses = sys_rng.sample(STORY_ANGLE_LENSES, k=min(target_n, len(STORY_ANGLE_LENSES)))

    live_headlines_cache = ""
    if any(cat.get("requires_live_news") for cat in chosen_categories):
        logger.info("Pre-fetching live 2026 F1 headlines (BBC/ESPN/Autosport/Motorsport)...")
        live_headlines_cache = fetch_live_f1_headlines(max_per_feed=5)

    selected: list[dict[str, Any]] = []
    reserved: list[dict[str, str]] = []

    for idx, cat in enumerate(chosen_categories):
        run_seed = sys_rng.randint(10_000, 999_999)
        lens = chosen_lenses[idx % len(chosen_lenses)]
        topic = await _discover_topic_for_category(
            cat,
            history_store,
            reserved_topics=reserved,
            live_headlines_cache=live_headlines_cache,
            angle_lens=lens,
            run_seed=run_seed,
        )
        selected.append(topic)
        reserved.append(
            {
                "category": topic["category"],
                "topic_slug": topic["topic_slug"],
                "title": topic["working_title"],
                "angle": topic["angle"],
            }
        )
    return selected


def generate_unique_topics(history_store: HistoryStore, count: int = 2) -> list[dict[str, Any]]:
    """Pick `count` distinct F1 categories and generate verified, non-repeating topics."""
    return asyncio.run(_generate_unique_topics_async(history_store=history_store, count=count))
