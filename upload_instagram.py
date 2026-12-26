"""Instagram Reels resumable uploader via Meta Graph API (rupload.facebook.com).

Uploads the locally rendered 9:16 MP4 binary directly to Instagram Reels without external hosting:
  1. POST /{IG_USER_ID}/media (media_type=REELS, upload_type=resumable) -> creation_id + upload uri
  2. POST <rupload.facebook.com uri> with raw MP4 bytes (Authorization: OAuth <token>, offset=0, file_size)
  3. Poll GET /{creation_id}?fields=status_code,status until FINISHED
  4. POST /{IG_USER_ID}/media_publish (creation_id) -> published Reel media ID

Designed to be non-fatal: if IG_USER_ID or IG_ACCESS_TOKEN is missing, skips cleanly; if any API
call fails, raises a clear exception that main.py catches so YouTube uploads and ledger commits
are never disrupted.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from config import IG_ACCESS_TOKEN, IG_GRAPH_API_VERSION, IG_USER_ID

logger = logging.getLogger(__name__)


def _build_reels_caption(metadata: dict[str, Any]) -> str:
    """Build a clean, engaging Instagram Reels caption from Short metadata (<= 2200 chars)."""
    raw_title = str(metadata.get("title") or "").strip()
    # Strip YouTube-specific #shorts tag for Instagram while keeping #F1 and punchy headline
    clean_title = re.sub(r"(?i)#shorts?\b", "", raw_title).strip()
    clean_title = re.sub(r"\s+", " ", clean_title)

    raw_desc = str(metadata.get("description") or "").strip()
    first_para = raw_desc.split("\n\n")[0].strip() if raw_desc else ""
    first_para = re.sub(r"(?i)#shorts?\b", "", first_para).strip()

    comment_q = str(metadata.get("comment_question") or "").strip()

    hashtags = "#F1 #Formula1 #F1Reels #Motorsport #Racing #PurpleSector"
    parts = [p for p in (clean_title, first_para, comment_q, hashtags) if p]
    caption = "\n\n".join(parts)
    return caption[:2150]


def upload_reel_to_instagram(
    video_path: Path,
    metadata: dict[str, Any],
    *,
    ig_user_id: str | None = None,
    access_token: str | None = None,
    graph_version: str = IG_GRAPH_API_VERSION,
    poll_interval_sec: float = 6.0,
    max_poll_sec: float = 180.0,
) -> str | None:
    """Upload a local 9:16 MP4 video as an Instagram Reel using Meta's resumable upload API.

    Returns the published Instagram Media ID on success, or None if credentials are not configured.
    """
    uid = (ig_user_id if ig_user_id is not None else os.getenv("IG_USER_ID", "") or IG_USER_ID).strip()
    token = (
        access_token if access_token is not None else os.getenv("IG_ACCESS_TOKEN", "") or IG_ACCESS_TOKEN
    ).strip()

    if not uid or not token:
        logger.info("Instagram Reels upload skipped (IG_USER_ID or IG_ACCESS_TOKEN not configured).")
        return None

    if not video_path.exists() or video_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Instagram Reels upload failed: video file missing or empty ({video_path})")

    file_size = video_path.stat().st_size
    video_bytes = video_path.read_bytes()
    caption = _build_reels_caption(metadata)
    base_graph = f"https://graph.facebook.com/{graph_version}"

    max_attempts = 3
    last_err: Exception | None = None
    creation_id = ""

    for attempt in range(1, max_attempts + 1):
        try:
            # 1. Create resumable Reels container
            logger.info(
                "Instagram Reels: Creating resumable container for %s (%d bytes, attempt %d/%d)...",
                video_path.name,
                file_size,
                attempt,
                max_attempts,
            )
            init_resp = requests.post(
                f"{base_graph}/{uid}/media",
                data={
                    "media_type": "REELS",
                    "upload_type": "resumable",
                    "caption": caption,
                    "share_to_feed": "true",
                    "access_token": token,
                },
                timeout=(10, 30),
            )
            if init_resp.status_code >= 400:
                raise RuntimeError(
                    f"Instagram container init failed (HTTP {init_resp.status_code}): {init_resp.text[:300]}"
                )
            init_data = init_resp.json()
            creation_id = str(init_data.get("id") or "").strip()
            upload_uri = str(init_data.get("uri") or "").strip() or (
                f"https://rupload.facebook.com/ig-api-upload/{graph_version}/{creation_id}"
            )
            if not creation_id:
                raise RuntimeError(f"Instagram container init returned no id: {init_data}")

            # 2. Upload local MP4 bytes directly to rupload.facebook.com with exact Content-Length
            # (raw bytes avoids chunked-encoding HTTP 400 ProcessingFailedError on Meta's edge servers)
            logger.info(
                "Instagram Reels: Uploading MP4 binary to rupload.facebook.com (container=%s, attempt %d/%d)...",
                creation_id,
                attempt,
                max_attempts,
            )
            up_resp = requests.post(
                upload_uri,
                headers={
                    "Authorization": f"OAuth {token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Length": str(file_size),
                },
                data=video_bytes,
                timeout=(15, 180),
            )
            if up_resp.status_code >= 400:
                raise RuntimeError(
                    f"Instagram binary upload failed (HTTP {up_resp.status_code}): {up_resp.text[:300]}"
                )
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if attempt < max_attempts:
                delay = 5 * attempt
                logger.warning(
                    "Instagram Reels upload attempt %d/%d failed (%s); retrying with fresh container in %ds...",
                    attempt,
                    max_attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)
            else:
                raise RuntimeError(str(last_err)) from last_err

    # 3. Poll status_code until FINISHED
    logger.info("Instagram Reels: Polling container %s until FINISHED...", creation_id)
    deadline = time.monotonic() + max_poll_sec
    last_status = "IN_PROGRESS"
    while time.monotonic() < deadline:
        st_resp = requests.get(
            f"{base_graph}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=(10, 20),
        )
        if st_resp.status_code >= 400:
            raise RuntimeError(
                f"Instagram status poll failed (HTTP {st_resp.status_code}): {st_resp.text[:300]}"
            )
        st_data = st_resp.json()
        last_status = str(st_data.get("status_code") or "").upper()
        if last_status == "FINISHED":
            break
        if last_status in {"ERROR", "EXPIRED"}:
            raise RuntimeError(
                f"Instagram container processing failed ({last_status}): {st_data.get('status', '')}"
            )
        time.sleep(poll_interval_sec)

    if last_status != "FINISHED":
        raise RuntimeError(
            f"Instagram container {creation_id} timed out before FINISHED (last status={last_status})."
        )

    # 4. Publish the Reel
    logger.info("Instagram Reels: Publishing container %s...", creation_id)
    pub_resp = requests.post(
        f"{base_graph}/{uid}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
        timeout=(10, 30),
    )
    if pub_resp.status_code >= 400:
        raise RuntimeError(
            f"Instagram media_publish failed (HTTP {pub_resp.status_code}): {pub_resp.text[:300]}"
        )
    media_id = str(pub_resp.json().get("id") or "").strip()
    logger.info("Instagram Reels: Published successfully! Media ID: %s", media_id)
    print(f"Published Instagram Reel: {metadata.get('title', '')} -> Media ID: {media_id}", flush=True)
    return media_id
