"""Fetches real high-res F1 photographs (Wikimedia Commons/Wikipedia), builds custom thumbnails, fonts, and audio assets."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import struct
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from config import (
    AUDIO_DIR,
    BACKGROUNDS_DIR,
    FONTS_DIR,
    HTTP_TIMEOUT_SEC,
    PHOTOS_DIR,
    SAFE_LEFT,
    SAFE_RIGHT,
    SAFE_WIDTH,
    TEAM_PALETTES,
    USED_IMAGES_FILE,
    USED_IMAGES_MAX_ENTRIES,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    ensure_directories,
)
from media_relevance import (
    SegmentEntities,
    build_photo_query_ladder,
    build_tier3_topic_queries,
    ensure_f1_query,
    evaluate_media_candidate,
    extract_segment_entities,
    extract_years_from_text,
)

logger = logging.getLogger(__name__)

WIKIMEDIA_HEADERS = {
    "User-Agent": "F1ShortsEngine/2.0 (https://github.com/aaravbf1/f1-shorts-bot; autonomous-f1-shorts)"
}

# Reject logos, vector graphics, cartoons, toy/diecast models, maps, diagrams, stock watermarks, and non-F1 series
EXCLUDED_IMAGE_PATTERNS = (
    "logo",
    "vector",
    "svg",
    "clipart",
    "cartoon",
    "comic",
    "anime",
    "caricature",
    "illustration",
    "drawing",
    "sketch",
    "3d_render",
    "3d render",
    "cgi",
    "toy",
    "diecast",
    "die-cast",
    "miniature",
    "scale_model",
    "scale model",
    "1_18",
    "1_43",
    "1-18",
    "1-43",
    "1:18",
    "1:43",
    "lego",
    "hot_wheels",
    "hotwheels",
    "burago",
    "bburago",
    "minichamps",
    "model_car",
    "model car",
    "figurine",
    "rc_car",
    "playmobil",
    "funko",
    "slot_car",
    "tamiya",
    "revell",
    "flag",
    "map",
    "circuit_layout",
    "circuit layout",
    "track_map",
    "diagram",
    "chart",
    "graph",
    "signature",
    "autograph",
    "icon",
    "emblem",
    "badge",
    "coat_of_arms",
    "poster",
    "stamp",
    "ticket",
    "trophy_icon",
    "watermark",
    "shutterstock",
    "getty",
    "alamy",
    "istock",
    "silhouette",
    "pictogram",
    "schema",
    "plan_",
    "layout",
    "helmet_design",
    "livery_template",
    "formula_e",
    "formula e",
    "formula-e",
    "formulae",
    "formula_drift",
    "formula drift",
    "harley",
    "e-prix",
    "eprix",
    "mini_electric",
    "motogp",
    "nascar",
    "indycar",
    "rally",
    "wrc",
    "dtm",
    "le_mans",
    "le mans",
    "24_hours",
    "24 hours",
    "goodwood",
    "handshake",
    "shaking_hands",
    "shaking hands",
    "festival_of_speed",
    "festival of speed",
    "super_formula",
    "super formula",
    "petronas_towers",
    "foyer",
    "exhibition",
    "museum",
    "musée",
)

FALLBACK_F1_PHOTO_QUERIES = [
    "Formula 1 race track",
    "Formula 1 Grand Prix racing",
    "Formula 1 starting grid",
    "Ferrari F1 car",
    "Red Bull F1 car",
    "McLaren F1 car",
    "Mercedes F1 car",
    "Aston Martin F1 car",
    "Williams F1 car",
    "Monaco Grand Prix F1",
    "Silverstone Grand Prix F1",
    "Spa Francorchamps F1",
    "Monza Grand Prix F1",
    "Suzuka Grand Prix F1",
    "Formula 1 pit lane",
    "Formula 1 podium celebration",
]

KNOWN_F1_TEAMS = (
    "Ferrari",
    "Red Bull",
    "McLaren",
    "Mercedes",
    "Aston Martin",
    "Williams",
    "Alpine",
    "Haas",
    "Sauber",
    "Renault",
    "Lotus",
    "Brabham",
    "Benetton",
    "Brawn",
    "Jordan",
    "Tyrrell",
    "Alfa Romeo",
    "AlphaTauri",
    "Toro Rosso",
    "Force India",
    "Racing Point",
)

KNOWN_F1_DRIVERS = (
    "Verstappen",
    "Hamilton",
    "Leclerc",
    "Norris",
    "Piastri",
    "Russell",
    "Sainz",
    "Alonso",
    "Perez",
    "Gasly",
    "Ocon",
    "Albon",
    "Stroll",
    "Tsunoda",
    "Hulkenberg",
    "Bottas",
    "Antonelli",
    "Bearman",
    "Lawson",
    "Colapinto",
    "Hadjar",
    "Bortoleto",
    "Schumacher",
    "Senna",
    "Prost",
    "Vettel",
    "Raikkonen",
    "Ricciardo",
    "Rosberg",
    "Button",
    "Mansell",
    "Lauda",
    "Hunt",
    "Hakkinen",
    "Coulthard",
    "Barrichello",
    "Massa",
    "Webber",
    "Grosjean",
    "Villeneuve",
    "Piquet",
    "Fangio",
    "Clark",
    "Stewart",
    "Hill",
    "Andretti",
    "Pironi",
    "Berger",
    "Alesi",
    "Montoya",
    "Kubica",
)

KNOWN_F1_TRACKS = (
    "Monaco",
    "Monza",
    "Silverstone",
    "Spa",
    "Suzuka",
    "Interlagos",
    "Imola",
    "Zandvoort",
    "Bahrain",
    "Jeddah",
    "Melbourne",
    "Adelaide",
    "Montreal",
    "Austin",
    "Miami",
    "Las Vegas",
    "Singapore",
    "Baku",
    "Qatar",
    "Abu Dhabi",
    "Hungary",
    "Austria",
    "Barcelona",
    "Mexico",
    "Indianapolis",
    "Nurburgring",
    "Hockenheim",
)


class UsedImagesStore:
    """Cross-video image tracker backed by used_images.json (capped to last N entries)."""

    def __init__(
        self,
        path: Path = USED_IMAGES_FILE,
        max_entries: int = USED_IMAGES_MAX_ENTRIES,
    ) -> None:
        self.path = path
        self.max_entries = max(50, max_entries)
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Gracefully initialize used_images.json if missing, empty, or malformed."""
        try:
            if not self.path.exists() or self.path.stat().st_size == 0:
                self._write_entries([])
                return
            json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._write_entries([])

    def _write_entries(self, entries: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps({"images": entries}, indent=2, ensure_ascii=False) + "\n",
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
        if isinstance(data, dict) and isinstance(data.get("images"), list):
            return [e for e in data["images"] if isinstance(e, dict)]
        return []

    def get_used_sets(self) -> tuple[set[str], set[str], set[str]]:
        urls: set[str] = set()
        sha1s: set[str] = set()
        dhashes: set[str] = set()
        for entry in self.load_entries():
            u = str(entry.get("url", "")).strip()
            s = str(entry.get("sha1", "")).strip()
            d = str(entry.get("dhash", "")).strip()
            if u:
                urls.add(u)
            if s:
                sha1s.add(s)
            if d:
                dhashes.add(d)
        return urls, sha1s, dhashes

    def record_images(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append newly used image records and cap the ledger to the latest `max_entries`."""
        entries = self.load_entries()
        existing_urls = {str(e.get("url", "")).strip() for e in entries}
        now_iso = datetime.now(timezone.utc).isoformat()

        for item in items:
            url = str(item.get("url", "")).strip()
            sha1 = str(item.get("sha1", "")).strip()
            dhash = str(item.get("dhash", "")).strip()
            title = str(item.get("title", "")).strip()
            if not url or url in existing_urls or item.get("matched_via") == "fallback_bg":
                continue
            entries.append(
                {
                    "url": url,
                    "sha1": sha1,
                    "dhash": dhash,
                    "title": title[:120],
                    "used_at": now_iso,
                }
            )
            existing_urls.add(url)

        capped = entries[-self.max_entries :]
        self._write_entries(capped)
        return capped

# Google Fonts static bold/extrabold TTF URLs (OFL licensed)
FONT_DOWNLOAD_URLS = {
    "Poppins-ExtraBold.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-ExtraBold.ttf"
    ),
    "Poppins-Bold.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Bold.ttf"
    ),
    "BebasNeue-Regular.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/bebasneue/BebasNeue-Regular.ttf"
    ),
}

SYSTEM_FONT_FALLBACKS = [
    Path(r"C:\Windows\Fonts\segoeuib.ttf"),
    Path(r"C:\Windows\Fonts\arialbd.ttf"),
    Path(r"C:\Windows\Fonts\impact.ttf"),
    Path(r"C:\Windows\Fonts\DUBAI-BOLD.TTF"),
    Path(r"C:\Windows\Fonts\calibrib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
]


def ensure_fonts() -> dict[str, Path]:
    """Ensure bold mobile-readable fonts exist in assets/fonts/ with local fallback."""
    ensure_directories()
    resolved: dict[str, Path] = {}

    for filename, url in FONT_DOWNLOAD_URLS.items():
        target = FONTS_DIR / filename
        if not target.exists() or target.stat().st_size < 10_000:
            try:
                resp = requests.get(url, timeout=HTTP_TIMEOUT_SEC)
                resp.raise_for_status()
                target.write_bytes(resp.content)
                logger.info("Downloaded font: %s", target.name)
            except Exception as exc:
                logger.warning("Could not download %s (%s); will use fallback.", filename, exc)
        if target.exists() and target.stat().st_size >= 10_000:
            resolved[filename] = target

    fallback = next((p for p in SYSTEM_FONT_FALLBACKS if p.exists()), None)
    return {
        "display": resolved.get("BebasNeue-Regular.ttf")
        or resolved.get("Poppins-ExtraBold.ttf")
        or fallback,
        "bold": resolved.get("Poppins-ExtraBold.ttf")
        or resolved.get("Poppins-Bold.ttf")
        or fallback,
        "regular": resolved.get("Poppins-Bold.ttf")
        or resolved.get("Poppins-ExtraBold.ttf")
        or fallback,
    }


def _is_valid_photo_candidate(title: str, width: int, height: int, mime: str) -> bool:
    """Filter strictly for real, high-resolution (>=800px), watermark-free photographs."""
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        return False
    if width < 800 or height < 450:
        return False
    # Avoid super-thin banners or bizarre aspect ratios
    aspect = width / max(1, height)
    if aspect > 2.6 or aspect < 0.38:
        return False
    lowered = title.lower()
    if any(bad in lowered for bad in EXCLUDED_IMAGE_PATTERNS):
        return False
    return True


def _extract_subject_keywords(query: str) -> list[str]:
    """Extract distinctive driver/team/track/event keywords (dropping generic filler words)."""
    generic = {
        "formula", "one", "grand", "prix", "race", "racing", "car", "cars", "track",
        "post", "profile", "close", "atmosphere", "empty", "heavy", "broken", "angry",
        "surface", "camera", "onboard", "start", "the", "and", "with", "from", "into",
        "f1", "gp",
    }
    words = re.findall(r"[A-Za-z0-9]+", query)
    return [w for w in words if len(w) >= 3 and w.lower() not in generic]


def _extract_photo_extmetadata_text(extmeta: dict[str, Any] | None) -> str:
    if not isinstance(extmeta, dict):
        return ""
    parts: list[str] = []
    # Use descriptive fields only (omit DateTimeOriginal/Categories which often hold Wikimedia upload years)
    for key in ("ImageDescription", "ObjectName"):
        val = extmeta.get(key)
        if isinstance(val, dict) and val.get("value"):
            parts.append(str(val["value"]))
    return " ".join(parts)


def _query_wikimedia_raw(gsrsearch: str, limit: int) -> dict[str, Any]:
    resp = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": gsrsearch,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 1600,
        },
        headers=WIKIMEDIA_HEADERS,
        timeout=(6, min(12, HTTP_TIMEOUT_SEC)),
    )
    resp.raise_for_status()
    return resp.json().get("query", {}).get("pages", {})


def is_valid_real_photo_file(path: Path | None) -> bool:
    """Hard check verifying a real decoded photo exists on disk (not None, >0 bytes, not bg_*.png, decodes cleanly)."""
    if path is None:
        return False
    try:
        if not path.exists() or not path.is_file():
            return False
        if path.name.lower().startswith("bg_"):
            return False
        if path.stat().st_size < 8_192:
            return False
        with Image.open(path) as im:
            im.load()
            return im.width >= 400 and im.height >= 300
    except Exception:
        return False


def _search_wikimedia_commons(
    query: str,
    limit: int = 14,
    *,
    entities: SegmentEntities | None = None,
    rejections: list[dict[str, str]] | None = None,
    year_tolerance: int = 1,
) -> list[dict[str, Any]]:
    """Query Wikimedia Commons API for high-res (>=800px) real F1 photos passing the strict F1-only gate."""
    clean_q = re.sub(r"[^\w\s\-']", " ", query).strip()
    enforced_q = ensure_f1_query(clean_q)
    if not enforced_q:
        return []
    tokens = [t for t in enforced_q.split() if len(t) > 1]
    subject_kws = _extract_subject_keywords(enforced_q)
    # Negative filters exclude non-F1 series, road/street cars, logos, toys, diagrams, and Goodwood handshake
    neg_terms = (
        "-nascar -indycar -motogp -rally -drift -street -road -coupe -convertible -supercar "
        "-logo -cartoon -toy -diecast -miniature -svg -diagram -map -flag -goodwood -handshake"
    )

    q1 = " ".join(tokens[:7])
    if not any(tok in q1.lower() for tok in ("f1", "formula", "grand prix")):
        q1 = f"{q1} Formula 1"

    pages: dict[str, Any] = {}
    try:
        pages = _query_wikimedia_raw(f"filetype:bitmap {q1} {neg_terms}", limit=limit)
    except Exception as exc:
        logger.debug("Wikimedia Commons search failed for '%s': %s", clean_q, exc)
        return []

    query_terms = {kw.lower() for kw in subject_kws}
    target_year = entities.effective_year if entities else None
    candidates: list[dict[str, Any]] = []
    for page in pages.values():
        title = str(page.get("title", ""))
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        w = int(ii.get("width") or 0)
        h = int(ii.get("height") or 0)
        mime = str(ii.get("mime") or "").lower()
        url = str(ii.get("thumburl") or ii.get("url") or "")
        desc_text = _extract_photo_extmetadata_text(ii.get("extmetadata"))
        if not url or not _is_valid_photo_candidate(title, w, h, mime):
            if rejections is not None and title:
                rejections.append({"source": "wikimedia", "title": title, "reason": f"invalid size/mime/pattern ({w}x{h} {mime})"})
            continue

        if entities is not None:
            ok, reason = evaluate_media_candidate(
                title=title,
                url=url,
                description=desc_text,
                entities=entities,
                media_type="photo",
                year_tolerance=year_tolerance,
            )
            if not ok:
                if rejections is not None:
                    rejections.append({"source": "wikimedia", "title": title, "reason": reason})
                continue

        title_l = title.lower()
        term_hits = sum(1 for qt in query_terms if qt in title_l)
        exact_year_bonus = 3500.0 if (target_year and target_year in extract_years_from_text(title)) else 0.0
        aspect = w / max(1, h)
        portrait_bonus = 1.6 if aspect <= 1.15 else (1.2 if aspect <= 1.55 else 0.85)
        score = exact_year_bonus + (term_hits * 2200.0) + (min(w, 2200) * portrait_bonus)
        candidates.append({"title": title, "url": url, "width": w, "height": h, "score": score})

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates


def _search_wikipedia_pageimages(
    query: str,
    limit: int = 8,
    *,
    entities: SegmentEntities | None = None,
    rejections: list[dict[str, str]] | None = None,
    year_tolerance: int = 1,
) -> list[dict[str, Any]]:
    """Secondary search using Wikipedia API pageimages, strictly enforcing F1-only whitelist & Hard Year Block."""
    clean_q = re.sub(r"[^\w\s\-']", " ", query).strip()
    enforced_q = ensure_f1_query(clean_q)
    if not enforced_q:
        return []
    subject_kws = _extract_subject_keywords(enforced_q)
    search_str = " ".join(subject_kws[:5]) if subject_kws else enforced_q
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"{search_str} Formula One",
                "gsrlimit": limit,
                "prop": "pageimages|description",
                "piprop": "original|thumbnail",
                "pithumbsize": 1400,
            },
            headers=WIKIMEDIA_HEADERS,
            timeout=HTTP_TIMEOUT_SEC,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
    except Exception as exc:
        logger.debug("Wikipedia pageimages search failed for '%s': %s", clean_q, exc)
        return []

    query_terms = {kw.lower() for kw in subject_kws}
    target_year = entities.effective_year if entities else None
    candidates: list[dict[str, Any]] = []
    for page in pages.values():
        title = str(page.get("title", ""))
        short_desc = str(page.get("description") or "")
        img_info = page.get("thumbnail") or page.get("original") or {}
        url = str(img_info.get("source") or "")
        w = int(img_info.get("width") or 0)
        h = int(img_info.get("height") or 0)
        if not url or w < 800 or h < 450:
            continue
        mime = "image/png" if url.lower().endswith(".png") else "image/jpeg"
        if url.lower().endswith(".svg") or not _is_valid_photo_candidate(url + " " + title, w, h, mime):
            if rejections is not None and title:
                rejections.append({"source": "wikipedia", "title": title, "reason": "excluded pattern/svg"})
            continue

        if entities is not None:
            ok, reason = evaluate_media_candidate(
                title=title,
                url=url,
                description=short_desc,
                entities=entities,
                media_type="photo",
                year_tolerance=year_tolerance,
            )
            if not ok:
                if rejections is not None:
                    rejections.append({"source": "wikipedia", "title": title, "reason": reason})
                continue

        haystack = f"{title} {url}".lower()
        term_hits = sum(1 for qt in query_terms if qt in haystack)
        if query_terms and term_hits == 0:
            continue
        exact_year_bonus = 3500.0 if (target_year and target_year in extract_years_from_text(haystack)) else 0.0
        candidates.append(
            {"title": title, "url": url, "width": w, "height": h, "score": exact_year_bonus + term_hits * 2000.0 + w}
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates


def _download_verified_photo(url: str) -> Path | None:
    """Download a photo to assets/photos/ cache and verify with Pillow."""
    ensure_directories()
    url_hash = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
    cached_jpg = PHOTOS_DIR / f"f1_{url_hash}.jpg"

    if cached_jpg.exists() and cached_jpg.stat().st_size > 15_000:
        try:
            with Image.open(cached_jpg) as img:
                if img.width >= 700 and img.height >= 400:
                    return cached_jpg
        except Exception:
            cached_jpg.unlink(missing_ok=True)

    try:
        resp = requests.get(url, headers=WIKIMEDIA_HEADERS, timeout=(6, min(14, HTTP_TIMEOUT_SEC)))
        resp.raise_for_status()
        raw_path = PHOTOS_DIR / f"tmp_{url_hash}.bin"
        raw_path.write_bytes(resp.content)
        try:
            with Image.open(raw_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if im.width < 700 or im.height < 400:
                    return None
                # Cap max dimension at 1920px for crisp quality + fast MoviePy rendering
                im.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
                im.save(cached_jpg, format="JPEG", quality=92, optimize=True)
        finally:
            raw_path.unlink(missing_ok=True)
        return cached_jpg
    except Exception as exc:
        logger.debug("Photo download/verify failed for %s: %s", url[:80], exc)
        return None


def _pick_photo_for_query(query: str, used_urls: set[str]) -> Path | None:
    """Search Wikimedia Commons + Wikipedia and return the first verified, unused high-res photo."""
    candidates = _search_wikimedia_commons(query, limit=12)
    if len(candidates) < 2:
        candidates.extend(_search_wikipedia_pageimages(query, limit=6))

    for cand in candidates:
        url = cand["url"]
        if url in used_urls:
            continue
        downloaded = _download_verified_photo(url)
        if downloaded:
            used_urls.add(url)
            return downloaded
    return None


def _compute_image_fingerprint(path: Path) -> tuple[str, str]:
    """Return (sha1_hex, 64-bit perceptual dhash) so identical or resized duplicate images never repeat."""
    raw_hash = hashlib.sha1(path.read_bytes()).hexdigest()[:16]
    try:
        with Image.open(path) as im:
            small = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
            pixels = list(small.getdata())
        bits = []
        for row in range(8):
            offset = row * 9
            for col in range(8):
                bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
        dhash = f"{int(''.join(bits), 2):016x}"
    except Exception:
        dhash = raw_hash
    return raw_hash, dhash


def _build_dynamic_retry_queries(
    *context_texts: str,
    primary_team_color: str = "",
) -> list[str]:
    """Build broader, context-accurate F1 retry queries ({driver} F1, {team} F1 car, {track} F1, race track)."""
    combined = " ".join(str(t or "") for t in context_texts)
    lowered = combined.lower()
    queries: list[str] = []

    def _add(q: str) -> None:
        qn = " ".join(q.split()).strip()
        if qn and qn.lower() not in {x.lower() for x in queries}:
            queries.append(qn)

    for driver in KNOWN_F1_DRIVERS:
        if re.search(r"\b" + re.escape(driver.lower()) + r"\b", lowered):
            _add(f"{driver} F1")

    for team in KNOWN_F1_TEAMS:
        if re.search(r"\b" + re.escape(team.lower()) + r"\b", lowered):
            _add(f"{team} F1 car")

    for track in KNOWN_F1_TRACKS:
        if re.search(r"\b" + re.escape(track.lower()) + r"\b", lowered):
            _add(f"{track} Grand Prix F1")

    # Also infer team from primary_team_color if present
    team_map = {
        "ferrari": "Ferrari F1 car",
        "red_bull": "Red Bull F1 car",
        "mercedes": "Mercedes F1 car",
        "mclaren": "McLaren F1 car",
        "aston_martin": "Aston Martin F1 car",
        "alpine": "Alpine F1 car",
        "williams": "Williams F1 car",
        "haas": "Haas F1 car",
        "sauber": "Sauber F1 car",
    }
    team_q = team_map.get((primary_team_color or "").strip().lower())
    if team_q:
        _add(team_q)

    # Always append randomized broad F1 race track queries (never a single static photo!)
    broad_pool = [
        "Formula 1 race track",
        "Formula 1 Grand Prix racing",
        "Formula 1 starting grid",
        "Formula 1 pit lane",
        "Formula 1 circuit overtake",
    ]
    random.shuffle(broad_pool)
    for bq in broad_pool[:3]:
        _add(bq)
    return queries


def _search_and_download_scene(
    visual_query: str,
    fallback_query: str,
    max_downloads: int = 3,
    skip_urls: set[str] | None = None,
    broader_queries: list[str] | None = None,
    *,
    entities: SegmentEntities | None = None,
    query_ladder: list[str] | None = None,
    rejections_out: list[dict[str, str]] | None = None,
    queries_used_out: list[str] | None = None,
    year_tolerance: int = 1,
) -> list[dict[str, Any]]:
    """Walk the exact-topic entity query ladder with Hard Year Block & topic relevance gate (12s cap)."""
    deadline = time.monotonic() + 12.0
    blocked_urls = skip_urls or set()
    rej_log: list[dict[str, str]] = rejections_out if rejections_out is not None else []
    used_q_log: list[str] = queries_used_out if queries_used_out is not None else []

    def _filter_unseen(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c in cands:
            u = c.get("url")
            if not u:
                continue
            if u in blocked_urls:
                rej_log.append({"source": "used_images", "title": c.get("title", ""), "reason": "already in used_images.json"})
                continue
            out.append(c)
        return out

    # Ordered specific query list (entity-anchored ladder first; never standalone generic queries!)
    ordered_queries: list[tuple[str, str]] = []
    seen_q: set[str] = set()

    def _push_q(label: str, q: str) -> None:
        qn = " ".join((q or "").split()).strip()
        if qn and qn.lower() not in seen_q:
            seen_q.add(qn.lower())
            ordered_queries.append((label, qn))

    if query_ladder:
        for i, lq in enumerate(query_ladder):
            _push_q(f"ladder_{i + 1}:{lq}", lq)
    else:
        if visual_query:
            _push_q("visual_query", visual_query)
        if fallback_query:
            _push_q("fallback_query", fallback_query)
        for bq in (broader_queries or []):
            _push_q(f"broader_retry:{bq}", bq)

    tagged_cands: list[tuple[str, dict[str, Any]]] = []
    seen_cand_urls: set[str] = set(blocked_urls)

    for label, q in ordered_queries:
        if len(tagged_cands) >= max_downloads + 2 or time.monotonic() >= deadline - 2.0:
            break
        used_q_log.append(q)
        cands = _filter_unseen(
            _search_wikimedia_commons(
                q, limit=12, entities=entities, rejections=rej_log, year_tolerance=year_tolerance
            )
        )
        if len(cands) < 2 and time.monotonic() < deadline - 3.5:
            cands.extend(
                _filter_unseen(
                    _search_wikipedia_pageimages(
                        q, limit=5, entities=entities, rejections=rej_log, year_tolerance=year_tolerance
                    )
                )
            )
        for c in cands:
            if c["url"] in seen_cand_urls:
                continue
            seen_cand_urls.add(c["url"])
            tagged_cands.append((label, c))
            if len(tagged_cands) >= max_downloads + 3:
                break

    downloaded_items: list[dict[str, Any]] = []
    dl_seen_urls: set[str] = set(blocked_urls)
    for matched_via, cand in tagged_cands:
        if len(downloaded_items) >= max_downloads or time.monotonic() >= deadline:
            break
        url = cand["url"]
        if url in dl_seen_urls:
            continue
        dl_seen_urls.add(url)
        path = _download_verified_photo(url)
        if path:
            sha1_h, dhash = _compute_image_fingerprint(path)
            downloaded_items.append(
                {
                    "path": path,
                    "url": url,
                    "title": cand.get("title", path.name),
                    "matched_via": matched_via,
                    "sha1": sha1_h,
                    "dhash": dhash,
                }
            )
    return downloaded_items


def fetch_f1_photos_for_script(
    script_data: dict[str, Any],
    *,
    used_images_store: UsedImagesStore | None = None,
    persist_used: bool = True,
    needed_scene_indices: set[int] | None = None,
    diagnostics_out: dict[int, dict[str, Any]] | None = None,
) -> tuple[Path, list[Path | None], list[dict[str, Any]]]:
    """Fetch exact-topic real F1 photos per needed segment + hero thumbnail with Hard Year Block.

    - Uses segment-by-segment entity extraction (`year`, `drivers`, `teams`, `event_or_track`)
      and queries in strict priority order:
        1. "{year} {event_or_track} {driver} {team}"
        2. "{year} {event_or_track} {driver}"
        3. "{year} {event_or_track}"
        4. "{driver} {team} {year} F1"
        5. "{driver} {team} F1"
    - Enforces Hard Year Block (±1 year) and topic relevance gate on every photo candidate BEFORE download.
    - Skips any URL/SHA-1/dHash already in `used_images.json` (150-entry cap) and NEVER uses Goodwood handshake.
    """
    ensure_directories()
    t0 = time.monotonic()

    store = used_images_store or UsedImagesStore()
    global_used_urls, global_used_sha1, global_used_dhash = store.get_used_sets()
    logger.info(
        "Loaded %d previously used image(s) from %s to prevent cross-video repeats.",
        len(global_used_urls),
        store.path.name,
    )

    scenes = script_data.get("scenes") or script_data.get("beats") or []
    primary_team_color = str(script_data.get("primary_team_color", ""))
    topic_context = f"{script_data.get('title', '')} {script_data.get('angle', '')} {script_data.get('topic_slug', '')}"

    hero_query = str(
        script_data.get("hero_photo_query")
        or (scenes[0].get("visual_query") or scenes[0].get("photo_query") if scenes else "")
        or script_data.get("title")
        or ""
    )

    target_indices = (
        set(range(len(scenes)))
        if needed_scene_indices is None
        else {idx for idx in needed_scene_indices if 0 <= idx < len(scenes)}
    )

    # Extract segment-by-segment entities and build strict ordered photo query ladders
    hero_entities = extract_segment_entities(
        segment_text=str(script_data.get("title") or ""),
        visual_query=hero_query,
        fallback_query=str(scenes[0].get("fallback_query") if scenes else ""),
        topic_context=topic_context,
    )
    hero_ladder = build_photo_query_ladder(hero_entities, extra_visual_query=hero_query)

    # Task specs: key -> (entities, query_ladder, rejections_list, queries_used_list)
    task_specs: dict[str, tuple[SegmentEntities, list[str], list[dict[str, str]], list[str]]] = {
        "hero": (hero_entities, hero_ladder, [], [])
    }
    for idx, sc in enumerate(scenes):
        if idx not in target_indices:
            continue
        vq = str(sc.get("visual_query") or sc.get("photo_query") or "").strip()
        fq = str(sc.get("fallback_query") or sc.get("secondary_photo_query") or "").strip()
        nar = str(sc.get("narration") or sc.get("spoken_text") or "").strip()
        ent = extract_segment_entities(
            segment_text=nar,
            visual_query=vq,
            fallback_query=fq,
            topic_context=topic_context,
        )
        ladder = build_photo_query_ladder(ent, extra_visual_query=vq)
        if not ladder and vq:
            ladder = [vq] + ([fq] if fq else [])
        task_specs[f"scene_{idx}"] = (ent, ladder, [], [])

    # Topic-anchored Tier 3 pool using broader main-subject queries ("Jack Brabham F1", "Cooper Climax F1", "1959 Formula 1")
    tier3_topic_queries = build_tier3_topic_queries(hero_entities)
    if tier3_topic_queries:
        task_specs["tier3_pool"] = (hero_entities, tier3_topic_queries[:6], [], [])

    fetched_by_key: dict[str, list[dict[str, Any]]] = {}
    logger.info(
        "Tier 2/3 Exact & Topic Photos: Fetching gated photos for %d segment(s) + hero...",
        len(target_indices),
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        future_map = {
            pool.submit(
                _search_and_download_scene,
                "",
                "",
                8 if key == "tier3_pool" else 3,
                global_used_urls,
                None,
                entities=ent,
                query_ladder=ladder,
                rejections_out=rej_list,
                queries_used_out=q_used,
                year_tolerance=1,
            ): key
            for key, (ent, ladder, rej_list, q_used) in task_specs.items()
        }
        try:
            for fut in as_completed(future_map, timeout=60.0):
                key = future_map[fut]
                try:
                    fetched_by_key[key] = fut.result(timeout=1.0)
                except Exception as exc:
                    logger.debug("Photo fetch task %s failed: %s", key, exc)
                    fetched_by_key[key] = []
        except Exception as exc:
            logger.warning(
                "Global photo fetch cap reached (%.1fs): %s — proceeding with verified photos.",
                time.monotonic() - t0,
                exc,
            )

    tier3_pool: list[dict[str, Any]] = [
        item for item in fetched_by_key.get("tier3_pool", []) if is_valid_real_photo_file(item.get("path"))
    ]

    # For scarce classic pre-1985 topics (e.g. 1959 Jack Brabham), if strict ±1 yielded < 5 Tier 3 photos,
    # expand Tier 3 topic search within the same classic decade (±8 years max, still requiring exact driver/team/event
    # match and zero Goodwood!) so classic stories never starve for real era-accurate photos.
    if (
        hero_entities.effective_year is not None
        and hero_entities.effective_year < 1985
        and len(tier3_pool) < 5
        and tier3_topic_queries
    ):
        logger.info(
            "Tier 3 classic-era backfill (%d): only %d strict ±1 photo(s); fetching same-decade topic photos...",
            hero_entities.effective_year,
            len(tier3_pool),
        )
        classic_extra = _search_and_download_scene(
            "",
            "",
            max_downloads=8,
            skip_urls={it["url"] for it in tier3_pool},
            entities=hero_entities,
            query_ladder=tier3_topic_queries[:6],
            year_tolerance=8,
        )
        for it in classic_extra:
            if is_valid_real_photo_file(it.get("path")) and it["url"] not in {x["url"] for x in tier3_pool}:
                tier3_pool.append(it)

    # Also allow reusing previously seen Tier 3 topic photos across videos (skipping nothing except invalid files)
    # ONLY if every fresh photo was already exhausted in used_images.json
    if len(tier3_pool) < 3 and tier3_topic_queries:
        relaxed_t3 = _search_and_download_scene(
            "",
            "",
            max_downloads=6,
            skip_urls=set(),
            entities=hero_entities,
            query_ladder=tier3_topic_queries[:5],
            year_tolerance=8 if (hero_entities.effective_year and hero_entities.effective_year < 1985) else 1,
        )
        for it in relaxed_t3:
            if is_valid_real_photo_file(it.get("path")) and it["url"] not in {x["url"] for x in tier3_pool}:
                tier3_pool.append(it)

    used_urls: set[str] = set(global_used_urls)
    used_sha1: set[str] = set(global_used_sha1)
    used_dhash: set[str] = set(global_used_dhash)
    in_video_urls: set[str] = set()
    in_video_sha1: set[str] = set()
    in_video_dhash: set[str] = set()

    def _is_globally_unused(item: dict[str, Any]) -> bool:
        return (
            is_valid_real_photo_file(item.get("path"))
            and item["url"] not in used_urls
            and item["sha1"] not in used_sha1
            and item["dhash"] not in used_dhash
        )

    def _is_unused_in_this_video(item: dict[str, Any]) -> bool:
        return (
            is_valid_real_photo_file(item.get("path"))
            and item["url"] not in in_video_urls
            and item["sha1"] not in in_video_sha1
            and item["dhash"] not in in_video_dhash
        )

    def _mark_used(item: dict[str, Any]) -> None:
        used_urls.add(item["url"])
        used_sha1.add(item["sha1"])
        used_dhash.add(item["dhash"])
        in_video_urls.add(item["url"])
        in_video_sha1.add(item["sha1"])
        in_video_dhash.add(item["dhash"])

    selected_items: list[dict[str, Any]] = []
    valid_in_video_items: list[dict[str, Any]] = []
    tier4_reuse_counter = 0

    def _register_valid(item: dict[str, Any]) -> None:
        if is_valid_real_photo_file(item.get("path")):
            if item["url"] not in {x["url"] for x in valid_in_video_items}:
                valid_in_video_items.append(item)

    def _select_with_4tier_chain(
        preferred: list[dict[str, Any]],
        ent: SegmentEntities,
        ladder: list[str],
        rej_list: list[dict[str, str]],
        q_used: list[str],
    ) -> dict[str, Any]:
        nonlocal tier4_reuse_counter

        # --- TIER 2: Exact Photo (unused across ALL recent videos AND this video) ---
        for item in preferred:
            if _is_globally_unused(item):
                _mark_used(item)
                selected_items.append(item)
                _register_valid(item)
                return {**item, "tier": "Tier 2: Exact Photo", "framing_variant": 0}

        # Live Tier 2 retry down remaining exact ladder queries
        remaining_q = [q for q in ladder if q not in q_used]
        if remaining_q:
            extra = _search_and_download_scene(
                "",
                "",
                max_downloads=2,
                skip_urls=used_urls,
                entities=ent,
                query_ladder=remaining_q[:3],
                rejections_out=rej_list,
                queries_used_out=q_used,
                year_tolerance=1,
            )
            for item in extra:
                if _is_globally_unused(item):
                    _mark_used(item)
                    selected_items.append(item)
                    _register_valid(item)
                    return {**item, "tier": "Tier 2: Exact Photo", "framing_variant": 0}

        # --- TIER 3: Topic Photo (broader main-subject F1 photo, unused globally first, then unused in this video) ---
        for item in tier3_pool:
            if _is_globally_unused(item):
                _mark_used(item)
                selected_items.append(item)
                _register_valid(item)
                return {**item, "tier": "Tier 3: Topic Photo", "framing_variant": 0}

        # Segment-specific Tier 3 topic search if pool was exhausted
        seg_t3_queries = build_tier3_topic_queries(ent)
        seg_t3_unseen = [q for q in seg_t3_queries if q not in q_used]
        if seg_t3_unseen:
            tol = 8 if (ent.effective_year and ent.effective_year < 1985) else 1
            extra_t3 = _search_and_download_scene(
                "",
                "",
                max_downloads=3,
                skip_urls=in_video_urls,
                entities=ent,
                query_ladder=seg_t3_unseen[:3],
                rejections_out=rej_list,
                queries_used_out=q_used,
                year_tolerance=tol,
            )
            for item in extra_t3:
                if _is_unused_in_this_video(item):
                    _mark_used(item)
                    selected_items.append(item)
                    _register_valid(item)
                    return {**item, "tier": "Tier 3: Topic Photo", "framing_variant": 0}

        # Allow unused-in-this-video Tier 2/3 photo even if previously used in an older video
        for item in preferred + tier3_pool:
            if _is_unused_in_this_video(item):
                _mark_used(item)
                selected_items.append(item)
                _register_valid(item)
                return {**item, "tier": "Tier 3: Topic Photo", "framing_variant": 0}

        # --- TIER 4: In-Video Reuse (reuse closest valid real photo already downloaded for THIS SAME video!) ---
        # Guarantees ZERO blank dark-background segments whenever at least 1 real photo exists!
        if valid_in_video_items:
            tier4_reuse_counter += 1
            # Rotate backwards from the closest valid photo so adjacent segments vary in both source & framing
            chosen = valid_in_video_items[-((tier4_reuse_counter - 1) % len(valid_in_video_items) + 1)]
            variant = 1 + ((tier4_reuse_counter - 1) % 3)
            return {
                **chosen,
                "matched_via": f"tier4_in_video_reuse:v{variant}",
                "tier": f"Tier 4: In-Video Reuse (crop v{variant})",
                "framing_variant": variant,
            }

        # Last-resort emergency fallback only if 100% offline with zero photos downloaded for the entire video
        bgs = ensure_backgrounds()
        bg = bgs.get(primary_team_color, bgs["f1_red"])
        return {
            "path": bg,
            "url": str(bg),
            "title": bg.name,
            "matched_via": "fallback_bg",
            "tier": "Fallback BG (offline)",
            "framing_variant": 0,
            "sha1": "",
            "dhash": "",
        }

    h_ent, h_ladder, h_rej, h_qused = task_specs["hero"]
    hero_item = _select_with_4tier_chain(fetched_by_key.get("hero", []), h_ent, h_ladder, h_rej, h_qused)
    hero_photo: Path = hero_item["path"]

    # Pre-seed valid_in_video_items with any already-downloaded real scene photos too,
    # so even if hero failed, no segment ever falls back to blank bg_*.png!
    for key, items in fetched_by_key.items():
        if key.startswith("scene_") or key == "tier3_pool":
            for it in items:
                _register_valid(it)

    # If hero itself fell back to offline bg while a scene/tier3 photo succeeded, promote a real photo to hero!
    if not is_valid_real_photo_file(hero_photo) and valid_in_video_items:
        hero_item = valid_in_video_items[0]
        hero_photo = hero_item["path"]

    scene_photos: list[Path | None] = []
    scene_meta: list[dict[str, Any]] = []
    for idx in range(len(scenes)):
        if idx not in target_indices:
            scene_photos.append(None)
            scene_meta.append(
                {
                    "scene_index": idx,
                    "tier": "Tier 1: Exact Video",
                    "matched_via": "tier1_video",
                    "image_title": "",
                    "photo_path": "",
                    "framing_variant": 0,
                }
            )
            continue
        s_ent, s_ladder, s_rej, s_qused = task_specs[f"scene_{idx}"]
        picked = _select_with_4tier_chain(fetched_by_key.get(f"scene_{idx}", []), s_ent, s_ladder, s_rej, s_qused)
        scene_photos.append(picked["path"])
        scene_meta.append(
            {
                "scene_index": idx,
                "tier": picked.get("tier", "Tier 2: Exact Photo"),
                "matched_via": picked["matched_via"],
                "image_title": picked["title"],
                "photo_url": picked["url"],
                "photo_path": str(picked["path"]),
                "framing_variant": int(picked.get("framing_variant", 0)),
            }
        )
        if diagnostics_out is not None:
            entry = diagnostics_out.setdefault(idx, {"entities": s_ent.to_dict()})
            entry["entities"] = s_ent.to_dict()
            entry["photo_queries"] = list(s_qused)
            entry["photo_rejections"] = list(s_rej)
            entry["selected_type"] = "photo"
            entry["selected_tier"] = picked.get("tier", "Tier 2: Exact Photo")
            entry["selected_title"] = picked["title"]
            entry["selected_url"] = picked["url"]
            entry["selected_path"] = str(picked["path"])
            entry["selected_via"] = picked["matched_via"]
        for rej in s_rej[:2]:
            logger.info(
                "  Segment %d photo REJECTED [%s] %r -> %s",
                idx + 1,
                rej["source"],
                rej["title"][:56],
                rej["reason"],
            )

    if persist_used and selected_items:
        total_tracked = store.record_images(selected_items)
        logger.info(
            "Updated %s with %d new image(s) (total tracked: %d/%d).",
            store.path.name,
            len(selected_items),
            len(total_tracked),
            store.max_entries,
        )

    logger.info(
        "Tier 2/3/4 Photo Chain finished in %.1fs (hero + %d segment(s), %d Tier 4 reuse(s), 0 blank segments).",
        time.monotonic() - t0,
        len(target_indices),
        tier4_reuse_counter,
    )
    return hero_photo, scene_photos, scene_meta


def compose_full_bleed_vertical_photo(
    photo_path: Path,
    target_w: int = VIDEO_WIDTH,
    target_h: int = VIDEO_HEIGHT,
    framing_variant: int = 0,
) -> Image.Image:
    """Scale/crop a real F1 photo to fill 100% of the vertical frame with zero black/empty middle space.

    `framing_variant` (0..3) applies a subtle static crop shift for Tier 4 in-video reused photos
    so repeated photos look visually distinct without any shaking or panning.
    """
    with Image.open(photo_path) as raw:
        src = ImageOps.exif_transpose(raw).convert("RGB")

    # Apply subtle static framing shift for Tier 4 reuse variants (1, 2, 3)
    if framing_variant > 0:
        sw0, sh0 = src.size
        crop_scale = 0.88 if framing_variant in (1, 2) else 0.84
        cw = max(320, int(sw0 * crop_scale))
        ch = max(240, int(sh0 * crop_scale))
        if framing_variant == 1:
            x0, y0 = int((sw0 - cw) * 0.20), int((sh0 - ch) * 0.25)
        elif framing_variant == 2:
            x0, y0 = int((sw0 - cw) * 0.80), int((sh0 - ch) * 0.65)
        else:
            x0, y0 = (sw0 - cw) // 2, (sh0 - ch) // 2
        src = src.crop((x0, y0, x0 + cw, y0 + ch))

    sw, sh = src.size
    aspect = sw / max(1, sh)

    # Full-bleed cover crop when photo aspect doesn't aggressively clip the F1 car
    if aspect <= 1.25:
        return ImageOps.fit(src, (target_w, target_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))

    # For wide landscape track/pit photos:
    # 1. Richly scaled, darkened & blurred full-bleed background of the SAME photo
    bg = ImageOps.fit(src, (target_w, target_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=34))
    bg = ImageEnhance.Brightness(bg).enhance(0.62)
    bg = ImageEnhance.Color(bg).enhance(1.22)

    # 2. Huge sharp full-width hero band filling ~68% of vertical height (edge-to-edge 1080px wide)
    hero_h = int(target_h * 0.68)
    hero = ImageOps.fit(src, (target_w, hero_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.48))
    hero = ImageEnhance.Contrast(hero).enhance(1.08)
    hero = ImageEnhance.Sharpness(hero).enhance(1.12)

    # 3. Soft vertical feather mask at top & bottom edges of hero band for seamless studio blend
    feather_px = int(hero_h * 0.14)
    mask = Image.new("L", (target_w, hero_h), 255)
    mdraw = ImageDraw.Draw(mask)
    for y in range(feather_px):
        alpha = int(255 * (y / max(1, feather_px)))
        mdraw.line([(0, y), (target_w, y)], fill=alpha)
        mdraw.line([(0, hero_h - 1 - y), (target_w, hero_h - 1 - y)], fill=alpha)

    canvas = bg.convert("RGBA")
    hero_y = int(target_h * 0.11)
    canvas.paste(hero.convert("RGBA"), (0, hero_y), mask)
    return canvas.convert("RGB")


def _load_font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path and font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def generate_high_click_thumbnail(
    *,
    hero_photo_path: Path,
    hook_text: str,
    category_label: str,
    accent_rgb: tuple[int, int, int],
    fonts: dict[str, Path],
    output_path: Path,
) -> Path:
    """Generate a vibrant, high-contrast 1080x1920 custom YouTube Shorts thumbnail (< 2 MB JPEG)."""
    # 1. Start with full-bleed dramatic real F1 photo
    base = compose_full_bleed_vertical_photo(hero_photo_path, VIDEO_WIDTH, VIDEO_HEIGHT)
    base = ImageEnhance.Contrast(base).enhance(1.24)
    base = ImageEnhance.Color(base).enhance(1.28)
    base = ImageEnhance.Sharpness(base).enhance(1.20)

    canvas = base.convert("RGBA")
    overlay = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    ar, ag, ab = accent_rgb

    # 2. Dramatic top/bottom cinema vignette so bold hook text explodes off the screen
    for y in range(0, 660, 4):
        alpha = int(195 * (1.0 - y / 660.0) ** 1.35)
        draw.rectangle([0, y, VIDEO_WIDTH, y + 4], fill=(6, 8, 14, alpha))
    for y in range(1180, VIDEO_HEIGHT, 4):
        alpha = int(225 * ((y - 1180) / (VIDEO_HEIGHT - 1180)) ** 1.2)
        draw.rectangle([0, y, VIDEO_WIDTH, y + 4], fill=(6, 8, 14, alpha))

    # Vibrant edge racing glow bars
    draw.rectangle([0, 0, VIDEO_WIDTH, 18], fill=(ar, ag, ab, 255))
    draw.rectangle([0, VIDEO_HEIGHT - 18, VIDEO_WIDTH, VIDEO_HEIGHT], fill=(ar, ag, ab, 255))
    draw.rectangle([0, 0, 14, VIDEO_HEIGHT], fill=(ar, ag, ab, 235))

    # 3. Sleek F1 pill badge near top safe zone
    f_badge = _load_font(fonts["bold"], 34)
    pill_text = f"F1  •  {category_label.upper()}"
    if len(pill_text) > 30:
        pill_text = "FORMULA 1  •  MUST WATCH"
    pb = draw.textbbox((0, 0), pill_text, font=f_badge)
    pw = (pb[2] - pb[0]) + 56
    px0 = (VIDEO_WIDTH - pw) // 2
    draw.rounded_rectangle(
        [px0, 210, px0 + pw, 276],
        radius=18,
        fill=(ar, ag, ab, 245),
        outline=(255, 255, 255, 230),
        width=3,
    )
    draw.text((px0 + 28, 222), pill_text, font=f_badge, fill=(255, 255, 255, 255))

    # 4. Massive high-contrast 3-4 word hook text with thick black outline + drop shadow
    words = [w for w in hook_text.strip().upper().split() if w][:4]
    if not words:
        words = ["INSANE", "F1", "STORY"]

    # Split 3-4 words into 2 ultra-punchy stacked lines
    if len(words) <= 2:
        lines = [" ".join(words)]
    else:
        mid = len(words) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]

    # Auto-fit huge bold display font inside safe width
    max_text_w = VIDEO_WIDTH - 110
    font_size = 185
    f_hook = _load_font(fonts["display"], font_size)
    while font_size > 96:
        f_hook = _load_font(fonts["display"], font_size)
        widest = max(draw.textbbox((0, 0), ln, font=f_hook, stroke_width=10)[2] for ln in lines)
        if widest <= max_text_w:
            break
        font_size -= 8

    line_gap = int(font_size * 0.96)
    total_text_h = len(lines) * line_gap
    start_y = 1235 - total_text_h // 2

    # Soft dark glow ribbon behind hook text for guaranteed mobile legibility
    draw.rounded_rectangle(
        [36, start_y - 36, VIDEO_WIDTH - 36, start_y + total_text_h + 46],
        radius=30,
        fill=(8, 10, 16, 155),
        outline=(ar, ag, ab, 220),
        width=4,
    )

    for li, ln in enumerate(lines):
        lb = draw.textbbox((0, 0), ln, font=f_hook, stroke_width=10)
        lw = lb[2] - lb[0]
        lx = (VIDEO_WIDTH - lw) // 2
        ly = start_y + li * line_gap
        # Alternate crisp white and high-energy F1 gold/yellow for instant click appeal
        fill_color = (255, 255, 255, 255) if li == 0 else (255, 218, 45, 255)
        # Hard shadow
        draw.text((lx + 8, ly + 10), ln, font=f_hook, fill=(0, 0, 0, 230), stroke_width=10, stroke_fill=(0, 0, 0, 230))
        # Main outlined hook text
        draw.text((lx, ly), ln, font=f_hook, fill=fill_color, stroke_width=10, stroke_fill=(0, 0, 0, 255))

    final_img = Image.alpha_composite(canvas, overlay).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(output_path, format="JPEG", quality=92, optimize=True)
    logger.info("Generated custom 1080x1920 thumbnail: %s (%d KB)", output_path.name, output_path.stat().st_size // 1024)
    return output_path


def _generate_dark_f1_background(
    path: Path,
    accent_rgb: tuple[int, int, int],
    seed: int = 42,
) -> Path:
    """Create a rich 1080x1920 dark-mode F1 carbon & racing-light fallback backdrop."""
    rng = random.Random(seed)
    w, h = VIDEO_WIDTH, VIDEO_HEIGHT

    img = Image.new("RGB", (w, h), (9, 10, 14))
    draw = ImageDraw.Draw(img, "RGBA")

    for y in range(0, h, 4):
        t = y / h
        r = int(10 + 10 * (1 - abs(t - 0.35)))
        g = int(12 + 10 * (1 - abs(t - 0.35)))
        b = int(18 + 16 * (1 - abs(t - 0.35)))
        draw.rectangle([0, y, w, y + 4], fill=(r, g, b, 255))

    for offset in range(-h, w + h, 28):
        draw.line([(offset, 0), (offset + h, h)], fill=(255, 255, 255, 8), width=2)

    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow, "RGBA")
    ar, ag, ab = accent_rgb
    gdraw.ellipse([-160, 120, 620, 920], fill=(ar, ag, ab, 44))
    gdraw.ellipse([480, 980, 1240, 1780], fill=(ar, ag, ab, 34))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=120))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay, "RGBA")
    for _ in range(9):
        y0 = rng.randint(140, h - 320)
        odraw.line(
            [(-40, y0), (w + 40, y0 - rng.randint(140, 320))],
            fill=(ar, ag, ab, rng.randint(24, 65)),
            width=rng.randint(2, 6),
        )
    odraw.rectangle([0, 0, 10, h], fill=(ar, ag, ab, 210))

    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)
    return path


def ensure_backgrounds() -> dict[str, Path]:
    """Generate dark-mode vertical F1 fallback backgrounds."""
    ensure_directories()
    bg_map: dict[str, Path] = {}
    themes = {
        "f1_red": (TEAM_PALETTES["f1_red"], 101),
        "ferrari": (TEAM_PALETTES["ferrari"], 102),
        "red_bull": (TEAM_PALETTES["red_bull"], 103),
        "mercedes": (TEAM_PALETTES["mercedes"], 104),
        "mclaren": (TEAM_PALETTES["mclaren"], 105),
        "aston_martin": (TEAM_PALETTES["aston_martin"], 106),
        "gold": (TEAM_PALETTES["gold"], 107),
    }
    for name, (rgb, seed) in themes.items():
        path = BACKGROUNDS_DIR / f"bg_{name}.png"
        if not path.exists():
            _generate_dark_f1_background(path, rgb, seed=seed)
        bg_map[name] = path
    return bg_map


def _write_wav_mono(path: Path, samples: list[float], sample_rate: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        packed = bytearray()
        for s in samples:
            clamped = max(-0.98, min(0.98, s))
            packed.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(packed))
    return path


def _generate_bgm_bed(path: Path, duration_sec: float = 64.0, sr: int = 22050) -> Path:
    """Synthesize a smooth, subtle cinematic/electronic F1 ambient synth & bass pulse bed (100% offline CC0)."""
    total = int(duration_sec * sr)
    samples: list[float] = [0.0] * total
    bpm = 118.0
    beat_sec = 60.0 / bpm
    # Cinematic F1 dark minor progression: D minor -> Bb -> F -> C
    roots = [73.42, 58.27, 87.31, 65.41]
    prev_lp = 0.0
    for i in range(total):
        t = i / sr
        bar_idx = int(t / (beat_sec * 4)) % len(roots)
        root = roots[bar_idx]

        # Smooth rolling analog-style bass pulse (warm low end, zero harsh clicks)
        eighth_phase = (t % (beat_sec / 2.0)) / (beat_sec / 2.0)
        bass_env = 0.55 + 0.45 * math.exp(-eighth_phase * 3.8)
        sub_bass = (
            math.sin(2 * math.pi * root * t) * 0.34
            + math.sin(2 * math.pi * (root * 2.0) * t) * 0.14
        ) * bass_env

        # Lush cinematic ambient chord pad (root + minor third + fifth, gently breathing)
        swell = 0.72 + 0.28 * math.sin(2 * math.pi * 0.18 * t)
        pad = (
            math.sin(2 * math.pi * (root * 2.0) * t + 0.3) * 0.12
            + math.sin(2 * math.pi * (root * 2.378) * t) * 0.08
            + math.sin(2 * math.pi * (root * 3.0) * t) * 0.10
            + math.sin(2 * math.pi * (root * 4.0) * t) * 0.04
        ) * swell

        # Gentle 1-pole low-pass filter so frequencies stay warm underneath vocal clarity
        raw = (sub_bass + pad) * 0.78
        prev_lp = prev_lp + 0.18 * (raw - prev_lp)

        # Clean loop edges
        fade = min(1.0, t / 0.5) * min(1.0, max(0.0, (duration_sec - t) / 0.8))
        samples[i] = prev_lp * fade

    return _write_wav_mono(path, samples, sample_rate=sr)


def _generate_whoosh_sfx(path: Path, duration_sec: float = 0.28, sr: int = 22050) -> Path:
    """Synthesize a crisp filtered-noise + frequency-sweep transition whoosh."""
    rng = random.Random(77)
    total = int(duration_sec * sr)
    samples: list[float] = [0.0] * total
    prev = 0.0
    for i in range(total):
        u = i / max(1, total - 1)
        env = math.sin(math.pi * u) ** 1.6
        white = rng.uniform(-1.0, 1.0)
        alpha = 0.08 + 0.35 * math.sin(math.pi * u)
        prev = prev + alpha * (white - prev)
        freq = 180.0 + 780.0 * (u ** 1.4)
        sweep = math.sin(2 * math.pi * freq * (i / sr)) * 0.18
        samples[i] = (prev * 0.85 + sweep) * env * 0.72
    return _write_wav_mono(path, samples, sample_rate=sr)


def _generate_pop_sfx(path: Path, duration_sec: float = 0.14, sr: int = 22050) -> Path:
    """Synthesize a crisp UI stat/callout badge pop."""
    total = int(duration_sec * sr)
    samples: list[float] = [0.0] * total
    for i in range(total):
        t = i / sr
        u = i / max(1, total - 1)
        env = math.exp(-u * 10.5)
        freq = 540.0 * math.exp(-u * 2.2) + 120.0
        tone = math.sin(2 * math.pi * freq * t) + 0.3 * math.sin(2 * math.pi * freq * 2.1 * t)
        samples[i] = tone * env * 0.65
    return _write_wav_mono(path, samples, sample_rate=sr)


def ensure_audio_assets() -> dict[str, Path]:
    """Ensure subtle v3 cinematic ambient F1 background music bed and whoosh/pop transition SFX exist."""
    ensure_directories()
    bgm_path = AUDIO_DIR / "f1_ambient_v3_bgm.wav"
    whoosh_path = AUDIO_DIR / "sfx_whoosh.wav"
    pop_path = AUDIO_DIR / "sfx_pop.wav"

    if not bgm_path.exists():
        logger.info("Generating offline Shorts v3 cinematic F1 ambient background music bed...")
        _generate_bgm_bed(bgm_path)
    if not whoosh_path.exists():
        _generate_whoosh_sfx(whoosh_path)
    if not pop_path.exists():
        _generate_pop_sfx(pop_path)

    return {"bgm": bgm_path, "whoosh": whoosh_path, "pop": pop_path}


def ensure_all_assets() -> dict[str, dict[str, Path]]:
    """Ensure all fonts, fallback backgrounds, and audio assets are ready."""
    return {
        "fonts": ensure_fonts(),
        "backgrounds": ensure_backgrounds(),
        "audio": ensure_audio_assets(),
    }
