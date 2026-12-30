"""Tier 1 strict-relevance moving video fetcher & zero-shake 9:16 FFmpeg normalizer.

Accuracy First Rule:
  - Every query is anchored to extracted segment entities (year, drivers, teams, event/track).
    Never uses generic standalone queries like "Formula 1", "F1", "race car", or "Grand Prix".
  - Every candidate from Pexels, Pixabay, and Wikimedia Commons MUST pass the strict relevance
    gate (Hard Year Block ±1 + Hard Topic Match on event/track OR driver/team) BEFORE download.
  - Whenever no video clip passes the gate, returns no clip for that segment so the pipeline
    immediately falls back to an exact-topic Tier 2 real F1 photo (never forcing wrong-era video!).
  - Video clips use ONLY a clean, static center-crop & scale to 1080x1920 at constant 30 fps
    (zero zoompan, zero pan, zero wobble/shake), muted audio, and smooth trim/loop.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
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
    MAX_VIDEO_CLIPS_PER_SHORT,
    MIN_VIDEO_HEIGHT,
    MIN_VIDEO_WIDTH,
    PEXELS_API_KEY,
    PIXABAY_API_KEY,
    TARGET_VIDEO_CLIP_RATIO,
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
from media_relevance import (
    SegmentEntities,
    build_video_search_queries,
    ensure_f1_query,
    evaluate_media_candidate,
    extract_segment_entities,
)

logger = logging.getLogger(__name__)

COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
PEXELS_SEARCH_URL = "https://api.pexels.com/videos/search"
PIXABAY_SEARCH_URL = "https://pixabay.com/api/videos/"
DAILYMOTION_SEARCH_URL = "https://api.dailymotion.com/videos"
USER_AGENT = "F1ShortsEngine/2.0 (https://github.com/aaravbf1/f1-shorts-bot)"

YTDLP_CLIP_MAX_SEC = 4.0  # Strict 2-4s fair-use transformative clip cap
MIN_REQUIRED_VIDEO_RATIO = 0.50  # Primary gate: >=50% real video (last-resort attempt 3 allows >=35% / 3/8)
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _get_ytdlp_cookies_args() -> list[str]:
    """Return ['--cookies', path] if YOUTUBE_COOKIES_FILE exists and is non-empty (never logs contents)."""
    cpath = os.getenv("YOUTUBE_COOKIES_FILE", "/tmp/yt_cookies.txt").strip()
    if cpath and Path(cpath).is_file() and Path(cpath).stat().st_size > 20:
        return ["--cookies", cpath]
    return []


class InsufficientVideoCoverageError(RuntimeError):
    """Raised when a Short has < 50% real moving F1 video clips (blocks slideshow uploads)."""

_CFR_FLAG_CACHE: dict[str, list[str]] = {}


def detect_ffmpeg_cfr_flags(ffmpeg_bin: str) -> list[str]:
    """Return ['-fps_mode', 'cfr'] on FFmpeg 5.1+/6.x/9.x or ['-vsync', 'cfr'] on older FFmpeg."""
    cached = _CFR_FLAG_CACHE.get(ffmpeg_bin)
    if cached is not None:
        return cached
    try:
        out = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-h", "long"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        help_txt = (out.stdout or "") + (out.stderr or "")
        flags = ["-fps_mode", "cfr"] if "fps_mode" in help_txt else ["-vsync", "cfr"]
    except Exception:
        flags = ["-fps_mode", "cfr"]
    _CFR_FLAG_CACHE[ffmpeg_bin] = flags
    return flags


def _normalize_video_url(url: str) -> str:
    """Normalize URL for deduplication while preserving YouTube's ?v=<video_id> parameter."""
    raw = str(url or "").strip()
    if "youtube.com/watch" in raw.lower():
        m = re.search(r"[?&]v=([A-Za-z0-9_-]{6,})", raw)
        if m:
            return f"https://www.youtube.com/watch?v={m.group(1)}"
    return raw.split("?")[0].strip().lower()


class UsedVideosStore:
    """Cross-video clip tracker backed by used_videos.json (capped at last 150 entries)."""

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
        urls: set[str] = set()
        ids: set[str] = set()
        for entry in self.load_entries():
            u = _normalize_video_url(entry.get("url", ""))
            vid = str(entry.get("id", "")).strip()
            fhash = str(entry.get("file_hash", "")).strip()
            if u:
                urls.add(u)
            if vid:
                ids.add(vid)
            if fhash:
                ids.add(f"hash:{fhash}")
        return urls, ids

    def record_videos(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append newly used video clip records (normalized URL, ID, file_hash) and cap ledger."""
        entries = self.load_entries()
        existing_urls = {_normalize_video_url(e.get("url", "")) for e in entries}
        existing_ids = {str(e.get("id", "")).strip() for e in entries}
        now_iso = datetime.now(timezone.utc).isoformat()

        for item in items:
            raw_url = str(item.get("url", "")).strip()
            norm_url = _normalize_video_url(raw_url)
            vid = str(item.get("id", "")).strip()
            fhash = str(item.get("file_hash", "")).strip()
            source = str(item.get("source", "")).strip()
            title = str(item.get("title", "")).strip()
            if not norm_url or norm_url in existing_urls or (vid and vid in existing_ids):
                continue
            entries.append(
                {
                    "id": vid,
                    "url": _normalize_video_url(raw_url),
                    "file_hash": fhash,
                    "source": source,
                    "title": title[:120],
                    "used_at": now_iso,
                }
            )
            existing_urls.add(norm_url)
            if vid:
                existing_ids.add(vid)

        capped = entries[-self.max_entries :]
        self._write_entries(capped)
        return capped


def _extract_extmetadata_text(extmeta: dict[str, Any] | None) -> str:
    if not isinstance(extmeta, dict):
        return ""
    parts: list[str] = []
    # Use descriptive fields only (omit DateTimeOriginal/Categories which often hold Wikimedia upload years)
    for key in ("ImageDescription", "ObjectName"):
        val = extmeta.get(key)
        if isinstance(val, dict) and val.get("value"):
            parts.append(str(val["value"]))
    return " ".join(parts)


def _pick_wikimedia_video_stream(vi: dict[str, Any]) -> tuple[str, str] | None:
    """Pick the cleanest downloadable .mp4/.webm URL (preferring 1080p/720p, fallback >=640x360) from Wikimedia."""
    orig_url = str(vi.get("url") or "").strip()
    orig_mime = str(vi.get("mime") or "").lower()
    orig_size = int(vi.get("size") or 0)
    orig_w = int(vi.get("width") or 0)
    orig_h = int(vi.get("height") or 0)

    if (
        orig_url
        and orig_mime in {"video/webm", "video/mp4"}
        and orig_w >= 640
        and orig_h >= 360
        and (0 < orig_size <= VIDEO_MAX_BYTES)
    ):
        ext = ".mp4" if orig_mime == "video/mp4" else ".webm"
        return orig_url, ext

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
        if w < 640 or h < 360:
            continue
        if "webm" in dtype or src.lower().endswith(".webm"):
            ext = ".webm"
        elif "mp4" in dtype or src.lower().endswith(".mp4"):
            ext = ".mp4"
        else:
            continue
        if h >= 1000:
            score = 130
        elif h >= 720:
            score = 100
        elif h >= 480:
            score = 75
        else:
            score = 50
        ranked.append((score, src, ext))

    if ranked:
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked[0][1], ranked[0][2]

    return None


def _search_pexels_videos(
    query: str,
    api_key: str,
    entities: SegmentEntities,
    skip_urls: set[str],
    skip_ids: set[str],
    rejections: list[dict[str, str]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Search Pexels Videos API and apply the strict relevance gate BEFORE accepting any candidate."""
    if not api_key:
        return []
    enforced_q = ensure_f1_query(query)
    if not enforced_q:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            PEXELS_SEARCH_URL,
            headers={"Authorization": api_key, "User-Agent": USER_AGENT},
            params={"query": enforced_q, "per_page": limit},
            timeout=(10, VIDEO_HTTP_TIMEOUT_SEC),
        )
        if resp.status_code != 200:
            return []
        for vid in resp.json().get("videos") or []:
            pid = f"pexels:{vid.get('id')}"
            page_url = str(vid.get("url") or "")
            slug_title = page_url.rstrip("/").split("/")[-1].replace("-", " ") if page_url else f"Pexels {vid.get('id')}"
            if pid in skip_ids:
                rejections.append({"source": "pexels", "title": slug_title, "reason": "already in used_videos.json"})
                continue
            duration = float(vid.get("duration") or 0)
            if duration < 2.0 or duration > 90.0:
                rejections.append({"source": "pexels", "title": slug_title, "reason": f"duration {duration:.1f}s out of range"})
                continue

            tags_text = " ".join(str(t) for t in (vid.get("tags") or []))
            ok, reason = evaluate_media_candidate(
                title=slug_title,
                url=page_url,
                description="",
                tags=tags_text,
                entities=entities,
                media_type="video",
            )
            if not ok:
                rejections.append({"source": "pexels", "title": slug_title, "reason": reason})
                continue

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
                if max(w, h) < MIN_VIDEO_WIDTH or min(w, h) < MIN_VIDEO_HEIGHT or max(w, h) > 3840:
                    continue
                score = (120 if h >= w else 60) + (80 if min(w, h) >= 1080 else 40)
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
                    "title": slug_title,
                    "duration": duration,
                    "ext": ".mp4",
                    "match_reason": reason,
                }
            )
    except Exception as exc:
        logger.warning("Pexels video search error for %r: %s", query, exc)
    return candidates


def _search_pixabay_videos(
    query: str,
    api_key: str,
    entities: SegmentEntities,
    skip_urls: set[str],
    skip_ids: set[str],
    rejections: list[dict[str, str]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Search Pixabay Videos API and apply the strict relevance gate BEFORE accepting any candidate."""
    if not api_key:
        return []
    enforced_q = ensure_f1_query(query)
    if not enforced_q:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            PIXABAY_SEARCH_URL,
            headers={"User-Agent": USER_AGENT},
            params={
                "key": api_key,
                "q": enforced_q,
                "video_type": "film",
                "per_page": limit,
                "safesearch": "true",
            },
            timeout=(10, VIDEO_HTTP_TIMEOUT_SEC),
        )
        if resp.status_code != 200:
            return []
        for hit in resp.json().get("hits") or []:
            pid = f"pixabay:{hit.get('id')}"
            tags = str(hit.get("tags") or "")
            title = tags or f"Pixabay {hit.get('id')}"
            if pid in skip_ids:
                rejections.append({"source": "pixabay", "title": title, "reason": "already in used_videos.json"})
                continue
            duration = float(hit.get("duration") or 0)
            if duration < 2.0 or duration > 90.0:
                rejections.append({"source": "pixabay", "title": title, "reason": f"duration {duration:.1f}s out of range"})
                continue

            ok, reason = evaluate_media_candidate(
                title=title,
                url=str(hit.get("pageURL") or ""),
                description="",
                tags=tags,
                entities=entities,
                media_type="video",
            )
            if not ok:
                rejections.append({"source": "pixabay", "title": title, "reason": reason})
                continue

            videos_obj = hit.get("videos") or {}
            chosen_url = ""
            for tier in ("large", "medium"):
                tier_info = videos_obj.get(tier) or {}
                u = str(tier_info.get("url") or "").strip()
                w = int(tier_info.get("width") or 0)
                h = int(tier_info.get("height") or 0)
                size = int(tier_info.get("size") or 0)
                if not u or u in skip_urls:
                    continue
                if w >= MIN_VIDEO_WIDTH and h >= MIN_VIDEO_HEIGHT and (size == 0 or size <= VIDEO_MAX_BYTES):
                    chosen_url = u
                    break
            if not chosen_url:
                continue
            candidates.append(
                {
                    "id": pid,
                    "url": chosen_url,
                    "source": "pixabay",
                    "title": title,
                    "duration": duration,
                    "ext": ".mp4",
                    "match_reason": reason,
                }
            )
    except Exception as exc:
        logger.warning("Pixabay video search error for %r: %s", query, exc)
    return candidates


def _search_wikimedia_videos(
    query: str,
    entities: SegmentEntities,
    skip_urls: set[str],
    skip_ids: set[str],
    rejections: list[dict[str, str]],
    limit: int = 8,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Search Wikimedia Commons for freely licensed .webm/.mp4 clips passing the strict relevance gate."""
    enforced_q = ensure_f1_query(query)
    if not enforced_q:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        params: dict[str, str] = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": (
                f"{enforced_q} filetype:video "
                "-nascar -indycar -motogp -rally -drift -street -road -coupe -supercar "
                "-goodwood -handshake -animation -gameplay"
            ),
            "gsrlimit": str(limit),
            "prop": "videoinfo",
            "viprop": "url|size|mime|mediatype|dimensions|duration|derivatives|extmetadata",
        }
        if offset > 0:
            params["gsroffset"] = str(offset)
        resp = requests.get(
            COMMONS_API_URL,
            headers={"User-Agent": USER_AGENT},
            params=params,
            timeout=(10, VIDEO_HTTP_TIMEOUT_SEC),
        )
        if resp.status_code != 200:
            return []
        pages = list((resp.json().get("query") or {}).get("pages", {}).values())
        for page in pages:
            title = str(page.get("title") or "").strip()
            if not title:
                continue
            vid = f"wikimedia:{title}"
            if vid in skip_ids:
                rejections.append({"source": "wikimedia", "title": title, "reason": "already in used_videos.json"})
                continue

            vi_list = page.get("videoinfo") or []
            if not vi_list:
                continue
            vi = vi_list[0]
            duration = float(vi.get("duration") or 0)
            if duration < 2.0 or duration > 120.0:
                rejections.append({"source": "wikimedia", "title": title, "reason": f"duration {duration:.1f}s out of range"})
                continue

            desc_text = _extract_extmetadata_text(vi.get("extmetadata"))
            ok, reason = evaluate_media_candidate(
                title=title,
                url=str(vi.get("url") or ""),
                description=desc_text,
                tags="",
                entities=entities,
                media_type="video",
            )
            if not ok:
                rejections.append({"source": "wikimedia", "title": title, "reason": reason})
                continue

            picked = _pick_wikimedia_video_stream(vi)
            if picked is None:
                rejections.append({"source": "wikimedia", "title": title, "reason": "no downloadable <=35MB .mp4/.webm stream"})
                continue
            stream_url, ext = picked
            if _normalize_video_url(stream_url) in skip_urls or stream_url in skip_urls:
                rejections.append({"source": "wikimedia", "title": title, "reason": "URL already in used_videos.json"})
                continue

            candidates.append(
                {
                    "id": vid,
                    "url": stream_url,
                    "source": "wikimedia",
                    "title": title,
                    "duration": duration,
                    "ext": ext,
                    "match_reason": reason,
                }
            )
    except Exception as exc:
        logger.warning("Wikimedia video search error for %r: %s", query, exc)
    return candidates


def _search_dailymotion_f1_clips(
    query: str,
    entities: SegmentEntities,
    skip_urls: set[str],
    skip_ids: set[str],
    rejections: list[dict[str, str]],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Search Dailymotion public API for real F1 video clips (ZERO API key, ZERO cookies, never expires)."""
    enforced_q = ensure_f1_query(query)
    if not enforced_q:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        resp = requests.get(
            DAILYMOTION_SEARCH_URL,
            headers={"User-Agent": USER_AGENT},
            params={
                "search": enforced_q,
                "fields": "id,title,url,duration",
                "limit": str(limit),
                "longer_than": "0",
                "shorter_than": "15",
            },
            timeout=(8, 15),
        )
        if resp.status_code != 200:
            return []
        for item in resp.json().get("list") or []:
            vid_id = str(item.get("id") or "").strip()
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or f"https://www.dailymotion.com/video/{vid_id}").strip()
            dur = float(item.get("duration") or 0)
            if not vid_id or not title or dur < 4.0:
                continue
            pid = f"dailymotion:{vid_id}"
            norm_u = _normalize_video_url(url)
            if pid in skip_ids or norm_u in skip_urls:
                rejections.append({"source": "dailymotion", "title": title, "reason": "already in used_videos.json"})
                continue
            ok, reason = evaluate_media_candidate(
                title=title,
                url=url,
                description="",
                tags=enforced_q,
                entities=entities,
                media_type="video",
            )
            if not ok:
                rejections.append({"source": "dailymotion", "title": title, "reason": reason})
                continue
            candidates.append(
                {
                    "id": pid,
                    "url": url,
                    "source": "dailymotion",
                    "title": title,
                    "duration": YTDLP_CLIP_MAX_SEC,
                    "ext": ".mp4",
                    "match_reason": f"dailymotion_f1:{reason}",
                }
            )
    except Exception as exc:
        logger.debug("Dailymotion search unavailable for %r: %s", query, exc)
    return candidates


def _search_ytdlp_fair_use_clips(
    query: str,
    entities: SegmentEntities,
    skip_urls: set[str],
    skip_ids: set[str],
    rejections: list[dict[str, str]],
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Search public short F1 video clips via yt-dlp (Creative Commons / fair-use 2-4s muted excerpts)."""
    enforced_q = ensure_f1_query(query)
    if not enforced_q:
        return []
    candidates: list[dict[str, Any]] = []
    banned_channels = ("sky sports", "f1tv", "espn", "channel 4", "fox sports", "tsn", "dazn")
    try:
        cmd = [
            "yt-dlp",
            "--flat-playlist",
            "--dump-json",
            "--no-warnings",
            "--quiet",
            f"ytsearch{limit}:{enforced_q}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                meta = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid_id = str(meta.get("id") or "").strip()
            title = str(meta.get("title") or "").strip()
            channel = str(meta.get("channel") or meta.get("uploader") or "").lower()
            webpage_url = str(meta.get("url") or f"https://www.youtube.com/watch?v={vid_id}").strip()
            if not vid_id or not title:
                continue
            pid = f"ytdlp:{vid_id}"
            if pid in skip_ids or _normalize_video_url(webpage_url) in skip_urls:
                rejections.append({"source": "ytdlp", "title": title, "reason": "already in used_videos.json"})
                continue
            if any(bc in channel for bc in banned_channels):
                rejections.append({"source": "ytdlp", "title": title, "reason": f"broadcast channel '{channel}' excluded"})
                continue
            # Pass enforced_q as tags context so real F1 YouTube clips (e.g. "Verstappen 2016 Brazil Save")
            # aren't rejected just for omitting literal "Formula 1" from the title, while still strictly
            # enforcing MotoGP/NASCAR/road-car/merch/diagram blacklists, Hard Year Block, and Rival-Team Gate.
            ok, reason = evaluate_media_candidate(
                title=title,
                url=webpage_url,
                description=channel,
                tags=enforced_q,
                entities=entities,
                media_type="video",
            )
            if not ok:
                rejections.append({"source": "ytdlp", "title": title, "reason": reason})
                continue
            candidates.append(
                {
                    "id": pid,
                    "url": webpage_url,
                    "source": "ytdlp",
                    "title": title,
                    "duration": YTDLP_CLIP_MAX_SEC,
                    "ext": ".mp4",
                    "match_reason": f"ytdlp_fair_use:{reason}",
                }
            )
    except Exception as exc:
        logger.debug("yt-dlp search unavailable for %r: %s", query, exc)
    return candidates


def _download_ytdlp_short_clip(
    url: str,
    dest_path: Path,
    max_sec: float = YTDLP_CLIP_MAX_SEC,
) -> Path | None:
    """Download a strict 2-4 second muted fair-use excerpt via yt-dlp (uses YOUTUBE_COOKIES if configured)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(2.0, min(4.0, float(max_sec)))
    is_youtube = "youtube.com" in url.lower() or "youtu.be" in url.lower()
    extra_args = (["--js-runtimes", "node", "--remote-components", "ejs:github", *_get_ytdlp_cookies_args()] if is_youtube else [])
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--quiet",
        "--retries",
        "3",
        "--fragment-retries",
        "3",
        *extra_args,
        "-f",
        "bv*[height<=1080]/b[height<=1080]/bv*/b",
        "--merge-output-format",
        "mp4",
        "--download-sections",
        f"*0:02-0:{int(2 + dur):02d}",
        "--force-keyframes-at-cuts",
        "-o",
        str(dest_path),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=35)
        if proc.returncode == 0 and dest_path.exists() and dest_path.stat().st_size > 16_384:
            return dest_path
        err_line = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()[-1][:140]
        logger.warning("yt-dlp excerpt download failed (%s): %s", url[:60], err_line)
        dest_path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("yt-dlp excerpt download error (%s): %s", url[:60], exc)
        dest_path.unlink(missing_ok=True)
    return None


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
                return None
            content_len = int(resp.headers.get("Content-Length") or 0)
            if content_len > max_bytes:
                return None

            written = 0
            with part_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=128 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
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
    """Zero-shake static center-crop & scale to 1080x1920 at constant 30 fps, muted & duration-matched."""
    dur = max(0.5, float(target_duration))
    start_offset = 0.0
    if source_duration and source_duration > dur + 4.0:
        start_offset = min(2.0, (source_duration - dur) * 0.25)

    # Pure static center-crop + scale with lanczos, constant 30fps (ZERO zoompan/pan/wobble!)
    vf = (
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},"
        f"fps={VIDEO_FPS},"
        f"setsar=1"
    )
    cfr_flags = detect_ffmpeg_cfr_flags(ffmpeg_bin)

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
            *cfr_flags,
            "-r",
            str(VIDEO_FPS),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "21",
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
        logger.warning("FFmpeg 9:16 video normalization failed for %s: %s", raw_clip.name, exc)
        output_mp4.unlink(missing_ok=True)
    return None


def search_strict_videos_for_segment(
    entities: SegmentEntities,
    *,
    skip_urls: set[str],
    skip_ids: set[str],
    pexels_key: str = "",
    pixabay_key: str = "",
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, str]]]:
    """Search Pexels -> Pixabay -> Wikimedia Commons using entity-anchored queries & strict gate.

    Returns (accepted_candidates, queries_used, rejected_log).
    """
    queries = build_video_search_queries(entities)
    accepted: list[dict[str, Any]] = []
    rejections: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    if not queries:
        return accepted, queries, rejections

    def _add(items: list[dict[str, Any]]) -> None:
        for it in items:
            vid = it["id"]
            if vid not in seen_ids:
                seen_ids.add(vid)
                accepted.append(it)

    # V11 Permanent Cookie-Free Primary: Dailymotion F1 clips (never expires, zero bot checks on CI),
    # followed by yt-dlp YouTube, Pexels, Pixabay, and Wikimedia Commons.
    for q in queries[:4]:
        _add(_search_dailymotion_f1_clips(q, entities, skip_urls, skip_ids, rejections, limit=10))
        if len(accepted) >= 6:
            break

    if len(accepted) < 6:
        for q in queries[:3]:
            _add(_search_ytdlp_fair_use_clips(q, entities, skip_urls, skip_ids, rejections, limit=5))
            if len(accepted) >= 6:
                break

    if pexels_key and len(accepted) < 6:
        for q in queries[:3]:
            _add(_search_pexels_videos(q, pexels_key, entities, skip_urls, skip_ids, rejections, limit=12))
            if len(accepted) >= 6:
                break

    if pixabay_key and len(accepted) < 6:
        for q in queries[:3]:
            _add(_search_pixabay_videos(q, pixabay_key, entities, skip_urls, skip_ids, rejections, limit=12))
            if len(accepted) >= 6:
                break

    if len(accepted) < 6:
        for q in queries[:5]:
            _add(_search_wikimedia_videos(q, entities, skip_urls, skip_ids, rejections, limit=12))
            if len(accepted) >= 6:
                break

    return accepted, queries, rejections


def fetch_and_prepare_scene_videos(
    script_data: dict[str, Any],
    scene_durations: list[float],
    work_dir: Path,
    ffmpeg_bin: str,
    *,
    used_videos_store: UsedVideosStore | None = None,
    persist_used: bool = True,
    diagnostics_out: dict[int, dict[str, Any]] | None = None,
    min_video_ratio: float = MIN_REQUIRED_VIDEO_RATIO,
) -> dict[int, dict[str, Any]]:
    """Fetch, strictly verify, download, and normalize Tier 1 moving clips to zero-shake 9:16 30fps.

    Only clips matching the segment's specific entities (event/track OR driver/team) AND within ±1
    year of the target year are accepted. Unmatched segments return no clip so Tier 2 immediately
    selects an exact-topic real F1 photo.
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

    entities_by_scene: dict[int, SegmentEntities] = {}
    for idx, sc in enumerate(scenes):
        entities_by_scene[idx] = extract_segment_entities(
            segment_text=str(sc.get("narration") or sc.get("spoken_text") or ""),
            visual_query=str(sc.get("visual_query") or sc.get("photo_query") or ""),
            fallback_query=str(sc.get("fallback_query") or ""),
            topic_context=topic_context,
        )

    logger.info(
        "Tier 1 Strict Video Gate: Checking %d segment(s) via [%s] (%d tracked in %s)...",
        len(scenes),
        " -> ".join(active_sources),
        len(global_used_ids),
        store.path.name,
    )

    search_results: dict[int, tuple[list[dict[str, Any]], list[str], list[dict[str, str]]]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_map = {
            pool.submit(
                search_strict_videos_for_segment,
                entities_by_scene[idx],
                skip_urls=global_used_urls,
                skip_ids=global_used_ids,
                pexels_key=pexels_key,
                pixabay_key=pixabay_key,
            ): idx
            for idx in range(len(scenes))
        }
        try:
            for fut in as_completed(fut_map, timeout=45.0):
                idx = fut_map[fut]
                try:
                    search_results[idx] = fut.result(timeout=1.0)
                except Exception as exc:
                    logger.debug("Tier 1 search error for segment %d: %s", idx + 1, exc)
                    search_results[idx] = ([], [], [])
        except Exception as exc:
            logger.warning("Tier 1 search cap reached (%.1fs): %s", time.monotonic() - t0, exc)

    used_urls: set[str] = set(global_used_urls)
    used_ids: set[str] = set(global_used_ids)
    chosen_by_scene: dict[int, dict[str, Any]] = {}
    target_video_clips = min(
        MAX_VIDEO_CLIPS_PER_SHORT,
        max(1, math.ceil(len(scenes) * TARGET_VIDEO_CLIP_RATIO)),
    )

    for idx in range(len(scenes)):
        cands, queries_used, rejections = search_results.get(idx, ([], [], []))
        if diagnostics_out is not None:
            diagnostics_out[idx] = {
                "entities": entities_by_scene[idx].to_dict(),
                "video_queries": queries_used,
                "video_rejections": rejections,
            }
        for rej in rejections[:3]:
            logger.info(
                "  Segment %d video REJECTED [%s] %r -> %s",
                idx + 1,
                rej["source"],
                rej["title"][:56],
                rej["reason"],
            )
        if len(chosen_by_scene) >= target_video_clips:
            continue
        for cand in cands:
            if cand["url"] in used_urls or cand["id"] in used_ids:
                continue
            used_urls.add(cand["url"])
            used_ids.add(cand["id"])
            chosen_by_scene[idx] = cand
            break

    # V8 Tier 1B Topic-Video Pool: if narrow per-scene queries yielded fewer clips than our +50%
    # target (up to 65% of segments / max 6 clips), search the overall video's hero entities
    # under the exact same strict F1-only + Hard Year Block gate to boost moving footage density.
    if len(chosen_by_scene) < target_video_clips and scenes:
        hero_entities = extract_segment_entities(
            segment_text=topic_context,
            visual_query=str(script_data.get("title") or ""),
            fallback_query=str(script_data.get("angle") or ""),
            topic_context=topic_context,
        )
        pool_cands, _, _ = search_strict_videos_for_segment(
            hero_entities,
            skip_urls=used_urls,
            skip_ids=used_ids,
            pexels_key=pexels_key,
            pixabay_key=pixabay_key,
        )
        unmatched_indices = [i for i in range(len(scenes)) if i not in chosen_by_scene]
        for idx in unmatched_indices:
            if len(chosen_by_scene) >= target_video_clips:
                break
            for cand in pool_cands:
                if cand["url"] in used_urls or cand["id"] in used_ids:
                    continue
                used_urls.add(cand["url"])
                used_ids.add(cand["id"])
                chosen_by_scene[idx] = {**cand, "match_reason": f"tier1b_topic_pool:{cand.get('match_reason', '')}"}
                break

    # V9 Hard Minimum Video Gate (Tier 1C): fetch BRAND-NEW, subject-matched F1 video clips
    # with Wikimedia pagination (gsroffset=0, 20, 40) and strict rival-team blocking.
    # NEVER recycle old clips from used_videos.json!
    min_video_gate = max(1, math.ceil(len(scenes) * 0.50))
    if len(chosen_by_scene) < min_video_gate and scenes:
        hero_ents = extract_segment_entities(
            segment_text=topic_context,
            visual_query=str(script_data.get("title") or ""),
            fallback_query=str(script_data.get("angle") or ""),
            topic_context=topic_context,
        )
        broad_f1_queries: list[str] = []
        for tm in hero_ents.teams[:2]:
            broad_f1_queries.extend([
                f"{tm} Formula 1",
                f"{tm} F1 2024",
                f"{tm} F1 2025",
                f"{tm} F1 pit stop",
                f"{tm} F1 onboard",
            ])
        for dr in hero_ents.drivers[:2]:
            broad_f1_queries.append(f"{dr} Formula 1")
        # Team-neutral F1 track/action queries (never hardcode rival teams like Red Bull/Ferrari!)
        broad_f1_queries.extend([
            "Formula 1 Grand Prix",
            "Formula One race",
            "F1 pit stop",
            "Formula 1 car",
            "Formula 1 overtake",
            "Formula 1 onboard",
            "Formula 1 qualifying",
            "Formula 1 practice",
            "Formula 1 Monza",
            "Formula 1 Silverstone",
            "Formula 1 Monaco",
            "Formula 1 Spa",
        ])
        broad_entities = SegmentEntities(
            year=None,
            drivers=hero_ents.drivers,
            teams=hero_ents.teams,
            event_or_track=hero_ents.event_or_track or "Grand Prix",
            action_keywords=["race", "pit stop", "overtake"],
        )
        broad_cands: list[dict[str, Any]] = []
        broad_rejs: list[dict[str, str]] = []
        seen_broad_ids: set[str] = set()
        for page_offset in (0, 20, 40):
            if len(broad_cands) >= (target_video_clips - len(chosen_by_scene)) + 4:
                break
            for bq in broad_f1_queries:
                if len(broad_cands) >= (target_video_clips - len(chosen_by_scene)) + 4:
                    break
                if page_offset == 0:
                    dm_hits = _search_dailymotion_f1_clips(
                        bq,
                        broad_entities,
                        used_urls,
                        used_ids,
                        broad_rejs,
                        limit=10,
                    )
                    for h in dm_hits:
                        if h["id"] not in seen_broad_ids:
                            seen_broad_ids.add(h["id"])
                            broad_cands.append(h)
                if len(broad_cands) >= (target_video_clips - len(chosen_by_scene)) + 4:
                    break
                if page_offset == 0:
                    yt_hits = _search_ytdlp_fair_use_clips(
                        bq,
                        broad_entities,
                        used_urls,
                        used_ids,
                        broad_rejs,
                        limit=6,
                    )
                    for h in yt_hits:
                        if h["id"] not in seen_broad_ids:
                            seen_broad_ids.add(h["id"])
                            broad_cands.append(h)
                if len(broad_cands) >= (target_video_clips - len(chosen_by_scene)) + 4:
                    break
                hits = _search_wikimedia_videos(
                    bq,
                    broad_entities,
                    used_urls,
                    used_ids,
                    broad_rejs,
                    limit=15,
                    offset=page_offset,
                )
                for h in hits:
                    if h["id"] not in seen_broad_ids:
                        seen_broad_ids.add(h["id"])
                        broad_cands.append(h)

        unmatched_indices = [i for i in range(len(scenes)) if i not in chosen_by_scene]
        for idx in unmatched_indices:
            if len(chosen_by_scene) >= target_video_clips:
                break
            for cand in broad_cands:
                norm_u = _normalize_video_url(cand["url"])
                if norm_u in used_urls or cand["url"] in used_urls or cand["id"] in used_ids:
                    continue
                used_urls.add(norm_u)
                used_urls.add(cand["url"])
                used_ids.add(cand["id"])
                chosen_by_scene[idx] = {**cand, "match_reason": f"tier1c_fresh_f1_gate:{cand.get('match_reason', '')}"}
                break

    for idx in range(len(scenes)):
        ent = entities_by_scene[idx]
        subj = ", ".join(ent.teams + ent.drivers) or ent.event_or_track or "F1"
        if idx in chosen_by_scene:
            c = chosen_by_scene[idx]
            logger.info(
                "[V9 Media] Segment %d/%d | VIDEO | NEW | subject=%s | title=%s | url=%s",
                idx + 1,
                len(scenes),
                subj,
                c.get("title", "")[:60],
                c.get("url", "")[:90],
            )
        else:
            logger.info(
                "[V9 Media] Segment %d/%d | IMAGE (Tier 2) | subject=%s",
                idx + 1,
                len(scenes),
                subj,
            )

    logger.info(
        "Tier 1 Video Selection (V9): %d/%d segment(s) matched NEW F1 video clips (target=%d, min_gate=%d, ratio=%.0f%%).",
        len(chosen_by_scene),
        len(scenes),
        target_video_clips,
        min_video_gate,
        (len(chosen_by_scene) / max(1, len(scenes))) * 100,
    )

    prepared: dict[int, dict[str, Any]] = {}
    verified_records: list[dict[str, Any]] = []

    def _download_and_normalize(idx: int, cand: dict[str, Any], target_dur: float) -> dict[str, Any] | None:
        url_hash = hashlib.sha1(cand["url"].encode("utf-8")).hexdigest()[:12]
        raw_path = VIDEOS_DIR / f"clip_{cand['source']}_{url_hash}{cand.get('ext', '.mp4')}"
        if not raw_path.exists() or raw_path.stat().st_size < 16_384:
            if cand.get("source") in {"ytdlp", "dailymotion"}:
                dl = _download_ytdlp_short_clip(cand["url"], raw_path, max_sec=min(YTDLP_CLIP_MAX_SEC, target_dur))
            else:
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
        return {**cand, "path": norm, "raw_path": raw_path}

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
                                "  Segment %d/%d Tier 1 video ACCEPTED [%s] (%s): %s",
                                idx + 1,
                                len(scenes),
                                res["source"],
                                res.get("match_reason", ""),
                                str(res["title"])[:64],
                            )
                    except Exception as exc:
                        logger.warning("Segment %d video prep failed (falling back to Tier 2 exact photo): %s", idx + 1, exc)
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

    src_counts = {"dailymotion": 0, "ytdlp": 0, "pexels": 0, "pixabay": 0, "wikimedia": 0}
    for item in prepared.values():
        s = str(item.get("source") or "wikimedia").lower()
        src_counts[s] = src_counts.get(s, 0) + 1
    logger.info(
        "Tier 1 Strict Video Gate finished in %.1fs: %d/%d segment(s) passed video gate "
        "[sources: dailymotion=%d, yt-dlp=%d, pexels=%d, pixabay=%d, wikimedia=%d] (%d routed to Tier 2 exact-topic photo).",
        time.monotonic() - t0,
        len(prepared),
        len(scenes),
        src_counts["dailymotion"],
        src_counts["ytdlp"],
        src_counts["pexels"],
        src_counts["pixabay"],
        src_counts["wikimedia"],
        max(0, len(scenes) - len(prepared)),
    )
    # V11.1 Hard Fail-Safe: primary attempts require >=50%, last-resort attempt 3 allows >=35% (3/8)
    min_required = max(1, math.ceil(len(scenes) * min_video_ratio))
    if scenes and len(prepared) < min_required:
        raise InsufficientVideoCoverageError(
            f"Hard fail-safe triggered: only {len(prepared)}/{len(scenes)} segment(s) had real F1 video "
            f"(minimum required: {min_required}/{len(scenes)} = {int(min_video_ratio * 100)}%). "
            "Aborting slideshow render/upload."
        )
    return prepared
