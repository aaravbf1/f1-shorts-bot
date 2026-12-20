"""Tier 1 copyright-safe moving video fetcher & 9:16 FFmpeg normalizer for F1 Shorts.

Sources (in priority order):
  1. Pexels Videos API (when PEXELS_API_KEY is set)
  2. Pixabay Videos API (when PIXABAY_API_KEY is set)
  3. Wikimedia Commons MediaWiki API (freely licensed .webm/.mp4 motorsport clips; no API key required)

Tracks used video URLs/IDs in `used_videos.json` (capped at the last 150 entries) so clips never
repeat across consecutive Shorts. Every network and FFmpeg call is wrapped in strict timeouts and
try/except so a single bad clip never crashes a run—unmatched scenes fall back cleanly to Tier 2
real F1 photos with smooth Ken Burns motion.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from config import (
    FFMPEG_TIMEOUT_SEC,
    PEXELS_API_KEY,
    PIXABAY_API_KEY,
    USED_VIDEOS_FILE,
    USED_VIDEOS_MAX_ENTRIES,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_HTTP_TIMEOUT_SEC,
    VIDEO_MAX_BYTES,
    VIDEO_WIDTH,
    VIDEOS_DIR,
    ensure_directories,
)

logger = logging.getLogger(__name__)

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"
USER_AGENT = "F1ShortsEngine/1.0 (https://github.com/aaravbf1/f1-shorts-bot)"

# Reject off-topic, Goodwood/handshake, animated, or game clips
EXCLUDED_VIDEO_PATTERNS = (
    "goodwood",
    "handshake",
    "shaking hands",
    "shaking_hands",
    "festival of speed",
    "festival_of_speed",
    "animaci",
    "animation",
    "cartoon",
    "3d render",
    "cgi",
    "gameplay",
    "video game",
    "simulator",
    "sim racing",
    "assetto",
    "gran turismo",
    "toy",
    "lego",
    "rc car",
    "rc_car",
    "diecast",
    "friki",
    "podcast",
    "interview",
    "speech",
    "bicycle",
    "cycling",
    "horse",
    "boat",
    "airplane",
    "train",
    "drone",
    "motogp",
    "motorcycle",
    "motorbike",
    "nascar",
    "rally",
    "formula e",
    "formula_e",
    "formula drift",
    "formula_drift",
    "super formula",
    "super_formula",
    "kart",
    "go-kart",
    "gokart",
)

MOTORSPORT_REQUIRED_KEYWORDS = (
    "formula",
    "f1",
    "grand prix",
    "grand_prix",
    "racing",
    "race car",
    "race_car",
    "racecar",
    "motorsport",
    "pit stop",
    "pit_stop",
    "pitstop",
    "pit lane",
    "pit_lane",
    "circuit",
    "track",
    "speedway",
    "ferrari",
    "mclaren",
    "red bull",
    "red_bull",
    "mercedes",
    "williams",
    "renault",
    "monaco",
    "monza",
    "silverstone",
    "spa",
    "suzuka",
    "imola",
    "tyrrell",
    "sauber",
    "steering wheel",
    "helmet",
    "podium",
    "checkered",
)

# Stock-library friendly action queries mapped from scene text
ACTION_STOCK_MAP: list[tuple[tuple[str, ...], list[str]]] = [
    (
        ("pit stop", "pit-stop", "pit lane", "tire", "tyre", "mechanic", "crew", "wheel gun", "box"),
        ["formula racing pit stop", "race car mechanics garage", "motorsport pit crew"],
    ),
    (
        ("steering wheel", "cockpit", "visor", "helmet", "driver", "g-force", "neck", "sweat", "reaction"),
        ["racing driver helmet", "race car steering wheel", "motorsport cockpit driver"],
    ),
    (
        ("rain", "wet", "monsoon", "spray", "storm", "weather", "aqua", "spin"),
        ["race car rain track", "wet racing track speed", "motorsport race car"],
    ),
    (
        ("crash", "wreck", "barrier", "fire", "impact", "safety car", "red flag", "danger"),
        ["motorsport racing track", "formula race car speed", "racing circuit action"],
    ),
    (
        ("podium", "trophy", "champagne", "champion", "title", "victory", "win", "checkered"),
        ["motorsport checkered flag", "racing trophy celebration", "race car finish line"],
    ),
    (
        ("overtake", "speed", "straight", "corner", "monaco", "monza", "silverstone", "spa", "suzuka", "grid", "start"),
        ["formula race car track", "racing car speed circuit", "open wheel race car"],
    ),
]

DEFAULT_STOCK_QUERIES = [
    "formula race car",
    "motorsport racing track",
    "race car speed circuit",
    "racing car pit stop",
    "open wheel race car",
    "racing driver helmet",
]

DEFAULT_WIKIMEDIA_VIDEO_QUERIES = [
    "Formula One",
    "Formula 1",
    "Red Bull Racing Pit Stop",
    "Grand Prix Formula",
    "Formula 1 pit",
    "motorsport racing car",
]


class UsedVideosStore:
    """Cross-video clip tracker backed by used_videos.json (capped at last N entries)."""

    def __init__(
        self,
        path: Path = USED_VIDEOS_FILE,
        max_entries: int = USED_VIDEOS_MAX_ENTRIES,
    ) -> None:
        self.path = path
        self.max_entries = max(50, max_entries)
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Gracefully initialize used_videos.json if missing, empty, or malformed."""
        try:
            if not self.path.exists() or self.path.stat().st_size == 0:
                self._write_entries([])
                return
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, (dict, list)):
                self._write_entries([])
        except (OSError, json.JSONDecodeError):
            self._write_entries([])

    def _write_entries(self, entries: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps({"videos": entries}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, self.path)

    def load_entries(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return []
        if isinstance(data, list):
            return [e for e in data if isinstance(e, dict)]
        if isinstance(data, dict) and isinstance(data.get("videos"), list):
            return [e for e in data["videos"] if isinstance(e, dict)]
        return []

    def get_used_sets(self) -> tuple[set[str], set[str]]:
        """Return (used_urls, used_ids) for fast duplicate filtering."""
        urls: set[str] = set()
        ids: set[str] = set()
        for entry in self.load_entries():
            u = str(entry.get("url", "")).strip()
            vid = str(entry.get("id", "")).strip()
            if u:
                urls.add(u)
            if vid:
                ids.add(vid)
        return urls, ids

    def record_videos(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append newly used video clip records and cap the ledger to the latest `max_entries`."""
        entries = self.load_entries()
        existing_urls = {str(e.get("url", "")).strip() for e in entries}
        existing_ids = {str(e.get("id", "")).strip() for e in entries}
        now_iso = datetime.now(timezone.utc).isoformat()

        for item in items:
            url = str(item.get("url", "")).strip()
            vid = str(item.get("id", "")).strip()
            source = str(item.get("source", "")).strip()
            title = str(item.get("title", "")).strip()
            if not url or url in existing_urls or (vid and vid in existing_ids):
                continue
            entries.append(
                {
                    "id": vid,
                    "url": url,
                    "source": source,
                    "title": title[:120],
                    "used_at": now_iso,
                }
            )
            existing_urls.add(url)
            if vid:
                existing_ids.add(vid)

        capped = entries[-self.max_entries :]
        self._write_entries(capped)
        return capped


def _is_valid_motorsport_video_text(text: str, require_motorsport: bool = True) -> bool:
    low = (text or "").lower()
    if any(pat in low for pat in EXCLUDED_VIDEO_PATTERNS):
        return False
    if require_motorsport and not any(kw in low for kw in MOTORSPORT_REQUIRED_KEYWORDS):
        return False
    return True


def extract_video_search_queries(
    scene: dict[str, Any],
    topic_context: str = "",
) -> tuple[list[str], list[str]]:
    """Extract (stock_queries, wikimedia_queries) tailored to a scene's keywords."""
    vq = str(scene.get("visual_query") or scene.get("photo_query") or "").strip()
    fq = str(scene.get("fallback_query") or "").strip()
    nar = str(scene.get("narration") or scene.get("spoken_text") or "").strip()
    blob = f"{vq} {fq} {nar} {topic_context}".lower()

    # 1. Stock queries for Pexels / Pixabay (broad visual action terms work best)
    stock_queries: list[str] = []
    for triggers, queries in ACTION_STOCK_MAP:
        if any(t in blob for t in triggers):
            for q in queries:
                if q not in stock_queries:
                    stock_queries.append(q)
    for q in DEFAULT_STOCK_QUERIES:
        if q not in stock_queries:
            stock_queries.append(q)

    # 2. Wikimedia Commons queries (specific F1 / team / circuit / pit stop video searches)
    wiki_queries: list[str] = []
    # Keep concise alphanumeric keywords from visual_query/fallback_query
    cleaned_vq = re.sub(r"[^A-Za-z0-9\s]", " ", vq)
    tokens = [t for t in cleaned_vq.split() if len(t) >= 2]
    if tokens:
        short_q = " ".join(tokens[:4])
        if "formula" not in short_q.lower() and "f1" not in short_q.lower():
            wiki_queries.append(f"{short_q} Formula 1")
        else:
            wiki_queries.append(short_q)

    if any(t in blob for t in ("pit stop", "pit-stop", "pit lane", "tire", "tyre", "mechanic")):
        wiki_queries.append("Formula One pit stop")
    if any(t in blob for t in ("start", "grid", "lights out", "formation")):
        wiki_queries.append("Grand Prix start Formula One")

    for q in DEFAULT_WIKIMEDIA_VIDEO_QUERIES:
        if q not in wiki_queries:
            wiki_queries.append(q)

    return stock_queries[:4], wiki_queries[:4]


def _search_pexels_videos(
    query: str,
    api_key: str,
    skip_urls: set[str],
    skip_ids: set[str],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Search Pexels Videos API for freely licensed HD motorsport clips."""
    if not api_key:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            PEXELS_SEARCH_URL,
            headers={"Authorization": api_key, "User-Agent": USER_AGENT},
            params={"query": query, "per_page": limit},
            timeout=(10, VIDEO_HTTP_TIMEOUT_SEC),
        )
        if resp.status_code != 200:
            logger.debug("Pexels API returned HTTP %d for %r", resp.status_code, query)
            return []
        data = resp.json()
        for vid in data.get("videos") or []:
            pid = f"pexels:{vid.get('id')}"
            if pid in skip_ids:
                continue
            duration = float(vid.get("duration") or 0)
            if duration < 2.0 or duration > 90.0:
                continue
            page_url = str(vid.get("url") or "")
            slug_title = page_url.rstrip("/").split("/")[-1].replace("-", " ") if page_url else query
            if not _is_valid_motorsport_video_text(f"{slug_title} {query}", require_motorsport=False):
                continue

            # Pick cleanest HD MP4 stream (prefer 720p-1080p so downloads & FFmpeg stay fast)
            best_file: dict[str, Any] | None = None
            best_score = -1
            for vf in vid.get("video_files") or []:
                if (vf.get("file_type") or "").lower() != "video/mp4":
                    continue
                link = str(vf.get("link") or "").strip()
                if not link or link in skip_urls:
                    continue
                w = int(vf.get("width") or 0)
                h = int(vf.get("height") or 0)
                if w < 480 or h < 480 or max(w, h) > 2560:
                    continue
                # Prefer portrait or crisp 1080p/720p
                score = (100 if h >= w else 50) + (40 if 720 <= min(w, h) <= 1080 else 10)
                if score > best_score:
                    best_score = score
                    best_file = vf
            if best_file is None:
                continue
            candidates.append(
                {
                    "id": pid,
                    "url": str(best_file["link"]).strip(),
                    "source": "pexels",
                    "title": slug_title or f"Pexels {vid.get('id')}",
                    "duration": duration,
                    "ext": ".mp4",
                }
            )
    except Exception as exc:
        logger.warning("Pexels video search error for %r: %s", query, exc)
    return candidates


def _search_pixabay_videos(
    query: str,
    api_key: str,
    skip_urls: set[str],
    skip_ids: set[str],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Search Pixabay Videos API for freely licensed motorsport clips."""
    if not api_key:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            PIXABAY_SEARCH_URL,
            headers={"User-Agent": USER_AGENT},
            params={
                "key": api_key,
                "q": query,
                "video_type": "film",
                "per_page": limit,
                "safesearch": "true",
            },
            timeout=(10, VIDEO_HTTP_TIMEOUT_SEC),
        )
        if resp.status_code != 200:
            logger.debug("Pixabay API returned HTTP %d for %r", resp.status_code, query)
            return []
        data = resp.json()
        for hit in data.get("hits") or []:
            pid = f"pixabay:{hit.get('id')}"
            if pid in skip_ids:
                continue
            duration = float(hit.get("duration") or 0)
            if duration < 2.0 or duration > 90.0:
                continue
            tags = str(hit.get("tags") or "")
            if not _is_valid_motorsport_video_text(f"{tags} {query}", require_motorsport=False):
                continue

            videos_obj = hit.get("videos") or {}
            chosen_url = ""
            for tier in ("medium", "large", "small"):
                tier_info = videos_obj.get(tier) or {}
                u = str(tier_info.get("url") or "").strip()
                w = int(tier_info.get("width") or 0)
                h = int(tier_info.get("height") or 0)
                size = int(tier_info.get("size") or 0)
                if not u or u in skip_urls:
                    continue
                if w >= 640 and h >= 360 and (size == 0 or size <= VIDEO_MAX_BYTES):
                    chosen_url = u
                    break
            if not chosen_url:
                continue
            candidates.append(
                {
                    "id": pid,
                    "url": chosen_url,
                    "source": "pixabay",
                    "title": tags or f"Pixabay {hit.get('id')}",
                    "duration": duration,
                    "ext": ".mp4",
                }
            )
    except Exception as exc:
        logger.warning("Pixabay video search error for %r: %s", query, exc)
    return candidates


def _pick_wikimedia_video_stream(vi: dict[str, Any]) -> tuple[str, str] | None:
    """Pick the cleanest downloadable .mp4/.webm URL (<= VIDEO_MAX_BYTES) from Wikimedia videoinfo."""
    orig_url = str(vi.get("url") or "").strip()
    orig_mime = str(vi.get("mime") or "").lower()
    orig_size = int(vi.get("size") or 0)
    orig_w = int(vi.get("width") or 0)
    orig_h = int(vi.get("height") or 0)

    # Prefer original if it's already a cleanly sized .webm or .mp4
    if (
        orig_url
        and orig_mime in {"video/webm", "video/mp4"}
        and orig_w >= 480
        and orig_h >= 360
        and (0 < orig_size <= VIDEO_MAX_BYTES)
    ):
        ext = ".mp4" if orig_mime == "video/mp4" else ".webm"
        return orig_url, ext

    # Otherwise check Wikimedia's smaller VP9/MP4 transcoded derivatives (720p -> 480p -> 1080p)
    derivs = vi.get("derivatives") or []
    ranked: list[tuple[int, str, str]] = []
    for d in derivs:
        src = str(d.get("src") or "").strip()
        if not src:
            continue
        if src.startswith("//"):
            src = "https:" + src
        dtype = str(d.get("type") or "").lower()
        w = int(d.get("width") or 0)
        h = int(d.get("height") or 0)
        if w < 480 or h < 360:
            continue
        if "webm" in dtype or src.lower().endswith(".webm"):
            ext = ".webm"
        elif "mp4" in dtype or src.lower().endswith(".mp4"):
            ext = ".mp4"
        else:
            continue
        # Rank 720p highest (fast CI download + sharp), then 480p, then 1080p
        if 640 <= h <= 800:
            score = 100
        elif 440 <= h < 640:
            score = 80
        elif h > 800:
            score = 60
        else:
            score = 20
        ranked.append((score, src, ext))

    if ranked:
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked[0][1], ranked[0][2]

    return None


def _search_wikimedia_videos(
    query: str,
    skip_urls: set[str],
    skip_ids: set[str],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Search Wikimedia Commons MediaWiki API for freely licensed .webm/.mp4 motorsport clips."""
    candidates: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            COMMONS_API_URL,
            headers={"User-Agent": USER_AGENT},
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrnamespace": "6",
                "gsrsearch": f"{query} filetype:video -goodwood -handshake -animation -gameplay",
                "gsrlimit": str(limit),
                "prop": "videoinfo",
                "viprop": "url|size|mime|mediatype|dimensions|duration|derivatives",
            },
            timeout=(10, VIDEO_HTTP_TIMEOUT_SEC),
        )
        if resp.status_code != 200:
            logger.debug("Wikimedia video API HTTP %d for %r", resp.status_code, query)
            return []
        pages = list((resp.json().get("query") or {}).get("pages", {}).values())
        for page in pages:
            title = str(page.get("title") or "").strip()
            if not title:
                continue
            vid = f"wikimedia:{title}"
            if vid in skip_ids:
                continue
            if not _is_valid_motorsport_video_text(title, require_motorsport=True):
                continue

            vi_list = page.get("videoinfo") or []
            if not vi_list:
                continue
            vi = vi_list[0]
            duration = float(vi.get("duration") or 0)
            if duration < 2.0 or duration > 120.0:
                continue

            picked = _pick_wikimedia_video_stream(vi)
            if picked is None:
                continue
            stream_url, ext = picked
            if stream_url in skip_urls:
                continue

            candidates.append(
                {
                    "id": vid,
                    "url": stream_url,
                    "source": "wikimedia",
                    "title": title,
                    "duration": duration,
                    "ext": ext,
                }
            )
    except Exception as exc:
        logger.warning("Wikimedia video search error for %r: %s", query, exc)
    return candidates


def _download_video_clip(
    url: str,
    dest_path: Path,
    timeout_sec: int = VIDEO_HTTP_TIMEOUT_SEC,
    max_bytes: int = VIDEO_MAX_BYTES,
) -> Path | None:
    """Safely stream-download a video clip with connect/read timeout and hard max-byte cap."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            stream=True,
            timeout=(10, timeout_sec),
        ) as resp:
            if resp.status_code != 200:
                logger.debug("Video download HTTP %d: %s", resp.status_code, url[:80])
                return None
            content_len = int(resp.headers.get("Content-Length") or 0)
            if content_len > max_bytes:
                logger.debug("Skipping oversized video (%d bytes > %d): %s", content_len, max_bytes, url[:80])
                return None

            written = 0
            with part_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=128 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        logger.debug("Aborted video download exceeding %d bytes: %s", max_bytes, url[:80])
                        part_path.unlink(missing_ok=True)
                        return None
                    f.write(chunk)

        if written < 16_384:
            part_path.unlink(missing_ok=True)
            return None
        os.replace(part_path, dest_path)
        return dest_path
    except Exception as exc:
        logger.warning("Video download failed (%s): %s", url[:80], exc)
        part_path.unlink(missing_ok=True)
        return None


def normalize_clip_to_vertical_9x16(
    raw_clip: Path,
    output_mp4: Path,
    target_duration: float,
    ffmpeg_bin: str,
    source_duration: float | None = None,
) -> Path | None:
    """Mute audio, center-crop & scale cleanly to 1080x1920 30fps, and trim/loop to exact duration."""
    dur = max(0.5, float(target_duration))
    # Skip potential 1.5s intro fade/title cards when source clip is comfortably longer than needed
    start_offset = 0.0
    if source_duration and source_duration > dur + 4.0:
        start_offset = min(2.0, (source_duration - dur) * 0.25)

    vf = (
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},"
        f"fps={VIDEO_FPS},"
        f"setsar=1"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-stream_loop",
        "-1",
    ]
    if start_offset > 0.1:
        cmd.extend(["-ss", f"{start_offset:.2f}"])
    cmd.extend(
        [
            "-i",
            str(raw_clip),
            "-t",
            f"{dur:.3f}",
            "-an",
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    try:
        subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
        if output_mp4.exists() and output_mp4.stat().st_size > 16_384:
            return output_mp4
    except Exception as exc:
        logger.warning("FFmpeg 9:16 normalization failed for %s: %s", raw_clip.name, exc)
        output_mp4.unlink(missing_ok=True)
    return None


def _search_tier1_candidates_for_scene(
    scene: dict[str, Any],
    topic_context: str,
    skip_urls: set[str],
    skip_ids: set[str],
    pexels_key: str,
    pixabay_key: str,
) -> list[dict[str, Any]]:
    """Query Tier 1 sources in priority order (Pexels -> Pixabay -> Wikimedia Commons)."""
    stock_queries, wiki_queries = extract_video_search_queries(scene, topic_context)
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(items: list[dict[str, Any]]) -> None:
        for it in items:
            vid = it["id"]
            if vid not in seen_ids:
                seen_ids.add(vid)
                results.append(it)

    # 1. Pexels Videos API (if PEXELS_API_KEY configured)
    if pexels_key:
        for q in stock_queries[:2]:
            _add(_search_pexels_videos(q, pexels_key, skip_urls, skip_ids, limit=6))
            if len(results) >= 4:
                break

    # 2. Pixabay Videos API (if PIXABAY_API_KEY configured)
    if pixabay_key and len(results) < 4:
        for q in stock_queries[:2]:
            _add(_search_pixabay_videos(q, pixabay_key, skip_urls, skip_ids, limit=6))
            if len(results) >= 4:
                break

    # 3. Wikimedia Commons MediaWiki API (always available, no key required)
    if len(results) < 4:
        for q in wiki_queries[:3]:
            _add(_search_wikimedia_videos(q, skip_urls, skip_ids, limit=6))
            if len(results) >= 4:
                break

    return results


def fetch_and_prepare_scene_videos(
    script_data: dict[str, Any],
    scene_durations: list[float],
    work_dir: Path,
    ffmpeg_bin: str,
    *,
    used_videos_store: UsedVideosStore | None = None,
    persist_used: bool = True,
) -> dict[int, dict[str, Any]]:
    """Fetch, deduplicate, download, and normalize Tier 1 moving video clips to 9:16 vertical.

    Returns a mapping `{scene_idx: {"path": norm_mp4, "source": ..., "title": ..., "url": ..., "id": ...}}`
    for scenes where a valid moving clip was prepared. Any scene index missing from the returned
    dict should gracefully fall back to Tier 2 real-photo Ken Burns motion.
    """
    ensure_directories()
    t0 = time.monotonic()

    store = used_videos_store or UsedVideosStore()
    global_used_urls, global_used_ids = store.get_used_sets()

    pexels_key = os.getenv("PEXELS_API_KEY", "").strip() or PEXELS_API_KEY
    pixabay_key = os.getenv("PIXABAY_API_KEY", "").strip() or PIXABAY_API_KEY

    active_sources = []
    if pexels_key:
        active_sources.append("Pexels")
    if pixabay_key:
        active_sources.append("Pixabay")
    active_sources.append("Wikimedia Commons")

    scenes = script_data.get("scenes") or script_data.get("beats") or []
    topic_context = f"{script_data.get('title', '')} {script_data.get('angle', '')} {script_data.get('topic_slug', '')}"

    logger.info(
        "Tier 1 Video Pipeline: Searching %d scene(s) via [%s] (%d previously used clips in %s)...",
        len(scenes),
        " -> ".join(active_sources),
        len(global_used_ids),
        store.path.name,
    )

    # Step 1: Search candidate clips across scenes in parallel (capped cleanly so CI never hangs)
    candidates_by_scene: dict[int, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {
            pool.submit(
                _search_tier1_candidates_for_scene,
                sc,
                topic_context,
                global_used_urls,
                global_used_ids,
                pexels_key,
                pixabay_key,
            ): idx
            for idx, sc in enumerate(scenes)
        }
        try:
            for fut in as_completed(fut_map, timeout=45.0):
                idx = fut_map[fut]
                try:
                    candidates_by_scene[idx] = fut.result(timeout=1.0)
                except Exception as exc:
                    logger.debug("Tier 1 search failed for scene %d: %s", idx + 1, exc)
                    candidates_by_scene[idx] = []
        except Exception as exc:
            logger.warning("Tier 1 search global timeout reached (%.1fs): %s", time.monotonic() - t0, exc)

    # Step 2: Select unique unrepeated clip per scene (0 duplicates in-video AND across used_videos.json)
    used_urls: set[str] = set(global_used_urls)
    used_ids: set[str] = set(global_used_ids)
    chosen_by_scene: dict[int, dict[str, Any]] = {}

    for idx in range(len(scenes)):
        cands = list(candidates_by_scene.get(idx, []))
        # Slight shuffle among same-tier items so consecutive scenes pick diverse clips
        if len(cands) > 2:
            head, tail = cands[:2], cands[2:]
            random.shuffle(tail)
            cands = head + tail
        for cand in cands:
            if cand["url"] in used_urls or cand["id"] in used_ids:
                continue
            used_urls.add(cand["url"])
            used_ids.add(cand["id"])
            chosen_by_scene[idx] = cand
            break

    # Step 3: Download + FFmpeg normalize each chosen clip to muted 1080x1920 30fps matching exact scene duration
    prepared: dict[int, dict[str, Any]] = {}
    verified_records: list[dict[str, Any]] = []

    def _download_and_normalize(idx: int, cand: dict[str, Any], target_dur: float) -> dict[str, Any] | None:
        url_hash = hashlib.sha1(cand["url"].encode("utf-8")).hexdigest()[:12]
        raw_path = VIDEOS_DIR / f"clip_{cand['source']}_{url_hash}{cand.get('ext', '.mp4')}"
        if not raw_path.exists() or raw_path.stat().st_size < 16_384:
            dl = _download_video_clip(cand["url"], raw_path)
            if dl is None:
                return None

        norm_path = work_dir / f"scene_{idx:02d}_norm.mp4"
        norm = normalize_clip_to_vertical_9x16(
            raw_clip=raw_path,
            output_mp4=norm_path,
            target_duration=target_dur,
            ffmpeg_bin=ffmpeg_bin,
            source_duration=float(cand.get("duration") or 0),
        )
        if norm is None:
            return None
        return {
            **cand,
            "path": norm,
            "raw_path": raw_path,
        }

    if chosen_by_scene:
        with ThreadPoolExecutor(max_workers=3) as pool:
            dl_futs = {
                pool.submit(
                    _download_and_normalize,
                    idx,
                    cand,
                    scene_durations[idx] if idx < len(scene_durations) else 4.0,
                ): idx
                for idx, cand in chosen_by_scene.items()
            }
            try:
                for fut in as_completed(dl_futs, timeout=90.0):
                    idx = dl_futs[fut]
                    try:
                        res = fut.result(timeout=1.0)
                        if res is not None:
                            prepared[idx] = res
                            verified_records.append(res)
                            logger.info(
                                "  Scene %d/%d Tier 1 video locked [%s]: %s",
                                idx + 1,
                                len(scenes),
                                res["source"],
                                str(res["title"])[:64],
                            )
                    except Exception as exc:
                        logger.warning("Tier 1 prepare failed for scene %d (falling back to Tier 2 photo): %s", idx + 1, exc)
            except Exception as exc:
                logger.warning("Tier 1 download/normalize cap reached (%.1fs): %s", time.monotonic() - t0, exc)

    if persist_used and verified_records:
        total_tracked = store.record_videos(verified_records)
        logger.info(
            "Updated %s with %d new video clip(s) (total tracked: %d/%d).",
            store.path.name,
            len(verified_records),
            len(total_tracked),
            store.max_entries,
        )

    logger.info(
        "Tier 1 Video Pipeline finished in %.1fs: %d/%d scene(s) using moving video (%d falling back to Tier 2 Ken Burns photo).",
        time.monotonic() - t0,
        len(prepared),
        len(scenes),
        max(0, len(scenes) - len(prepared)),
    )
    return prepared
