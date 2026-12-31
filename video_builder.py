"""Vertical 9:16 YouTube Shorts video builder with 2-tier moving video + Ken Burns F1 photos, TTS-only F1 pronunciations, mid-video badges, and custom thumbnails."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from asset_generator import (
    compose_full_bleed_vertical_photo,
    ensure_all_assets,
    fetch_f1_photos_for_script,
    generate_high_click_thumbnail,
    is_valid_real_photo_file,
)
from media_relevance import split_long_scenes_for_visuals
from pronunciation import apply_pronunciation_map
from video_fetcher import detect_ffmpeg_cfr_flags, fetch_and_prepare_scene_videos
from config import (
    FFMPEG_TIMEOUT_SEC,
    INTER_BEAT_GAP_SEC,
    MAX_HARD_DURATION_SEC,
    PHOTO_SWAP_INTERVAL_SEC,
    SAFE_BOTTOM,
    SAFE_LEFT,
    SAFE_RIGHT,
    SAFE_TOP,
    SAFE_WIDTH,
    TARGET_MAX_DURATION_SEC,
    TEAM_PALETTES,
    THUMBNAIL_FLASH_SEC,
    TTS_INTER_REQUEST_DELAY_SEC,
    TTS_PITCH,
    TTS_RATE,
    TTS_TIMEOUT_SEC,
    TTS_VOICE,
    TTS_VOICE_ROTATION,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)

logger = logging.getLogger(__name__)


def _find_ffmpeg() -> str:
    """Locate ffmpeg executable on PATH, winget install folders, or imageio-ffmpeg fallback."""
    found = shutil.which("ffmpeg")
    if found:
        return found

    local_winget = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if local_winget.exists():
        for candidate in local_winget.rglob("ffmpeg.exe"):
            return str(candidate)

    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg not found on PATH or via imageio-ffmpeg.") from exc


def _find_ffprobe(ffmpeg_bin: str) -> str | None:
    found = shutil.which("ffprobe")
    if found:
        return found
    for name in ("ffprobe", "ffprobe.exe"):
        sibling = Path(ffmpeg_bin).with_name(name)
        if sibling.exists():
            return str(sibling)
    return None


def get_audio_duration(path: Path, ffmpeg_bin: str) -> float:
    """Return exact duration in seconds using ffprobe or MoviePy fallback."""
    ffprobe = _find_ffprobe(ffmpeg_bin)
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
        return float(proc.stdout.strip())

    from moviepy import AudioFileClip

    with AudioFileClip(str(path)) as clip:
        return float(clip.duration)


@dataclass
class TimedWord:
    word: str
    start: float
    end: float


@dataclass
class TimedBeat:
    index: int
    card_type: str
    callout_badge: str
    header: str
    subtext: str
    stat_value: str
    stat_label: str
    left_label: str
    right_label: str
    quote_speaker: str
    accent_rgb: tuple[int, int, int]
    secondary_rgb: tuple[int, int, int]
    start: float
    end: float
    audio_path: Path
    words: list[TimedWord]


@dataclass
class SceneShot:
    start: float
    end: float
    kind: str  # "video" (Tier 1 muted 9:16 moving clip) or "photo" (Tier 2 Ken Burns photo)
    image: Image.Image | None = None  # Pre-composed oversized full-bleed vertical F1 photo
    video_clip: Any = None  # MoviePy VideoFileClip for normalized 1080x1920 moving footage
    zoom_in: bool = True
    pan_dir: int = 0  # -1 left, +1 right, 0 center vertical


# Backward-compatible alias
PhotoShot = SceneShot


def _resolve_team_rgb(name: str, default_key: str = "f1_red") -> tuple[int, int, int]:
    key = (name or "").strip().lower().replace(" ", "_").replace("-", "_")
    if key in TEAM_PALETTES:
        return TEAM_PALETTES[key]
    for palette_key, rgb in TEAM_PALETTES.items():
        if palette_key in key or key in palette_key:
            return rgb
    return TEAM_PALETTES[default_key]


def _sanitize_tts_text(text: str) -> str:
    """Clean spoken beat text before TTS: strip markdown, emojis, and invalid control characters."""
    cleaned = str(text or "")
    # Normalize typography so TTS pronounces quotes/dashes cleanly
    cleaned = (
        cleaned.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", ", ")
        .replace("\u2013", ", ")
        .replace("\u2026", "...")
    )
    # Remove markdown symbols & bullet formatting
    cleaned = re.sub(r"[*_`~#>]+", " ", cleaned)
    # Remove emojis / pictographs / non-BMP unicode symbols
    cleaned = re.sub(r"[\U00010000-\U0010ffff]", "", cleaned)
    cleaned = re.sub(r"[\u2600-\u27bf\ufe0f]", "", cleaned)
    # Strip control characters and collapse whitespace
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _validate_tts_prosody(rate: str, pitch: str) -> tuple[str, str]:
    """Guarantee valid Edge-TTS rate (e.g. '+3%') and pitch (e.g. '+0Hz') strings."""
    r = str(rate or "").strip()
    p = str(pitch or "").strip()
    if not re.fullmatch(r"[+-]\d+%", r):
        r = "+3%"
    if not re.fullmatch(r"[+-]\d+Hz", p):
        p = "+0Hz"
    return r, p


def _build_voice_rotation(primary_voice: str) -> list[str]:
    """Build ordered Edge-TTS voice fallback rotation chain."""
    chain: list[str] = []
    for v in (primary_voice, *TTS_VOICE_ROTATION):
        v_clean = str(v or "").strip()
        if v_clean and v_clean not in chain:
            chain.append(v_clean)
    return chain


def _synthesize_fallback_tts(
    clean_text: str,
    out_mp3: Path,
    ffmpeg_bin: str,
) -> None:
    """Automatic fallback TTS (gTTS -> local espeak-ng) sped up via FFmpeg atempo=1.12 and normalized to -14 LUFS."""
    raw_fallback = out_mp3.with_name(f"{out_mp3.stem}_fallback_raw.mp3")
    raw_wav = out_mp3.with_name(f"{out_mp3.stem}_fallback_espeak.wav")
    src_audio: Path | None = None
    last_err: Exception | None = None

    # Fallback Tier 1: gTTS (reliable over HTTPS on GitHub Actions runners)
    try:
        from gtts import gTTS  # type: ignore

        logger.warning("Switching to automatic gTTS fallback for beat: %r", clean_text[:60])
        tts = gTTS(text=clean_text, lang="en", tld="com", slow=False)
        tts.save(str(raw_fallback))
        if raw_fallback.exists() and raw_fallback.stat().st_size > 1024:
            src_audio = raw_fallback
    except Exception as exc:
        last_err = exc
        logger.warning("gTTS fallback failed (%s); checking offline espeak-ng fallback...", exc)

    # Fallback Tier 2: Offline espeak-ng (installed on ubuntu-latest CI)
    if src_audio is None:
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        if espeak_bin:
            try:
                logger.warning("Switching to offline espeak-ng fallback for beat: %r", clean_text[:60])
                subprocess.run(
                    [espeak_bin, "-v", "en-us", "-s", "165", "-w", str(raw_wav), clean_text],
                    capture_output=True,
                    check=True,
                    timeout=30,
                )
                if raw_wav.exists() and raw_wav.stat().st_size > 1024:
                    src_audio = raw_wav
            except Exception as exc:
                last_err = exc
                logger.warning("espeak-ng fallback failed (%s).", exc)

    if src_audio is None:
        raise RuntimeError(f"All fallback TTS engines (gTTS, espeak-ng) failed: {last_err}") from last_err

    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_audio),
                "-af",
                "atempo=1.12,loudnorm=I=-14:TP=-1.2:LRA=8",
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "160k",
                str(out_mp3),
            ],
            capture_output=True,
            check=True,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
    finally:
        raw_fallback.unlink(missing_ok=True)
        raw_wav.unlink(missing_ok=True)

    if not out_mp3.exists() or out_mp3.stat().st_size <= 1024:
        raise RuntimeError("Fallback TTS produced empty audio output.")
    logger.info("Fallback TTS audio generated cleanly (%d bytes, atempo=1.12, -14 LUFS).", out_mp3.stat().st_size)


async def _synthesize_beat_tts(
    text: str,
    out_mp3: Path,
    voice: str,
    rate: str,
    pitch: str = TTS_PITCH,
    ffmpeg_bin: str | None = None,
    force_fallback: bool = False,
) -> list[TimedWord]:
    """Generate beat TTS via hardened edge-tts (5 retries, exponential backoff, voice rotation) + gTTS fallback."""
    clean_text = _sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Cannot synthesize empty spoken text after sanitization.")

    safe_rate, safe_pitch = _validate_tts_prosody(rate, pitch)
    voices = _build_voice_rotation(voice)
    backoffs = (1.0, 2.0, 4.0, 6.0, 8.0)

    sig = inspect.signature(edge_tts.Communicate.__init__)
    supports_boundary = "boundary" in sig.parameters

    async def _run_edge_once(active_voice: str) -> list[TimedWord]:
        kwargs: dict[str, Any] = {"voice": active_voice, "rate": safe_rate, "pitch": safe_pitch}
        if supports_boundary:
            kwargs["boundary"] = "WordBoundary"
        communicator = edge_tts.Communicate(clean_text, **kwargs)
        words: list[TimedWord] = []
        audio_bytes = 0
        with out_mp3.open("wb") as f:
            async for chunk in communicator.stream():
                ctype = chunk.get("type")
                if ctype == "audio":
                    data = chunk.get("data") or b""
                    f.write(data)
                    audio_bytes += len(data)
                elif ctype == "WordBoundary":
                    w_text = str(chunk.get("text", "")).strip()
                    if not w_text:
                        continue
                    offset_s = float(chunk.get("offset", 0)) / 10_000_000.0
                    dur_s = max(0.05, float(chunk.get("duration", 0)) / 10_000_000.0)
                    words.append(TimedWord(word=w_text, start=offset_s, end=offset_s + dur_s))
        if audio_bytes <= 1024:
            raise RuntimeError(f"No audio was received from edge-tts ({active_voice}, bytes={audio_bytes}).")
        return words

    last_err: Exception | None = None
    if not force_fallback:
        for attempt_idx, delay_sec in enumerate(backoffs, start=1):
            active_voice = voices[(attempt_idx - 1) % len(voices)]
            try:
                return await asyncio.wait_for(_run_edge_once(active_voice), timeout=TTS_TIMEOUT_SEC)
            except Exception as exc:
                last_err = exc
                out_mp3.unlink(missing_ok=True)
                logger.warning(
                    "edge-tts attempt %d/%d failed [voice=%s] (%s); backing off %.0fs...",
                    attempt_idx,
                    len(backoffs),
                    active_voice,
                    exc,
                    delay_sec,
                )
                if attempt_idx < len(backoffs):
                    await asyncio.sleep(delay_sec)

    logger.error(
        "All %d edge-tts attempts failed (last error: %s). Activating automatic fallback TTS engine.",
        len(backoffs),
        last_err,
    )
    ff = ffmpeg_bin or _find_ffmpeg()
    await asyncio.to_thread(_synthesize_fallback_tts, clean_text, out_mp3, ff)
    # Return empty word boundaries so _align_words_to_trimmed_duration maps captions smoothly by word weight
    return []


def _trim_silence_ffmpeg(raw_audio: Path, trimmed_wav: Path, ffmpeg_bin: str) -> None:
    """Strip leading/trailing dead air while preserving natural slower narration clarity."""
    filter_expr = (
        "silenceremove="
        "start_periods=1:start_duration=0.02:start_threshold=-44dB:"
        "stop_periods=-1:stop_duration=0.30:stop_threshold=-44dB"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_audio),
        "-af",
        filter_expr,
        "-ar",
        "44100",
        "-ac",
        "1",
        str(trimmed_wav),
    ]
    subprocess.run(cmd, capture_output=True, check=True, timeout=FFMPEG_TIMEOUT_SEC)


def _align_words_to_trimmed_duration(
    display_text: str,
    raw_words: list[TimedWord],
    trimmed_duration: float,
    tts_text: str | None = None,
) -> list[TimedWord]:
    """Map word boundaries cleanly onto silence-trimmed audio while keeping exact display_text spelling."""
    if trimmed_duration <= 0.05:
        return []

    display_tokens = [tok for tok in display_text.split() if tok.strip()]
    if not display_tokens:
        return []

    def _weighted_fallback(tokens: list[str], start_t: float, end_t: float) -> list[TimedWord]:
        span = max(0.05, end_t - start_t)
        weights = [max(2, len(tok)) for tok in tokens]
        total_w = sum(weights)
        cur = start_t
        out: list[TimedWord] = []
        for tok, wt in zip(tokens, weights):
            d = span * (wt / total_w)
            out.append(TimedWord(word=tok, start=cur, end=cur + d))
            cur += d
        return out

    if not raw_words:
        return _weighted_fallback(display_tokens, 0.0, trimmed_duration)

    first_start = raw_words[0].start
    last_end = max(w.end for w in raw_words)
    span = max(0.08, last_end - first_start)
    scale = trimmed_duration / span
    scaled_raw: list[TimedWord] = []
    for w in raw_words:
        s = max(0.0, (w.start - first_start) * scale)
        e = min(trimmed_duration, max(s + 0.04, (w.end - first_start) * scale))
        scaled_raw.append(TimedWord(word=w.word, start=s, end=e))

    # If no pronunciation substitution changed the text, preserve original edge-tts boundaries directly
    if tts_text is None or tts_text == display_text:
        return scaled_raw

    # Pronunciation map was applied for TTS: keep 100% accurate display_tokens for captions while
    # mapping each display token onto the exact spoken timing of its phonetic expansion in tts_text.
    tts_lower = tts_text.lower()
    raw_spans: list[tuple[int, int, TimedWord]] = []
    search_pos = 0
    for rw in scaled_raw:
        rw_clean = rw.word.strip()
        if not rw_clean:
            continue
        pos = tts_lower.find(rw_clean.lower(), search_pos)
        if pos == -1:
            pos = search_pos
        end_pos = pos + len(rw_clean)
        raw_spans.append((pos, end_pos, rw))
        search_pos = end_pos

    aligned: list[TimedWord] = []
    tok_pos = 0
    for idx, dtok in enumerate(display_tokens):
        expanded = apply_pronunciation_map(dtok)
        pos = tts_lower.find(expanded.lower(), tok_pos)
        if pos == -1:
            pos = tok_pos
        end_pos = pos + max(1, len(expanded))
        tok_pos = end_pos

        overlapping = [
            rw for (rs, re_, rw) in raw_spans if rs < end_pos and re_ > pos
        ]
        if overlapping:
            s = overlapping[0].start
            e = max(s + 0.04, overlapping[-1].end)
            aligned.append(TimedWord(word=dtok, start=s, end=min(trimmed_duration, e)))
        else:
            prev_end = aligned[-1].end if aligned else 0.0
            rem = max(1, len(display_tokens) - idx)
            est_dur = max(0.05, (trimmed_duration - prev_end) / rem)
            aligned.append(TimedWord(word=dtok, start=prev_end, end=min(trimmed_duration, prev_end + est_dur)))

    return aligned


async def _build_timed_voiceover(
    script_data: dict[str, Any],
    work_dir: Path,
    ffmpeg_bin: str,
    voice: str = TTS_VOICE,
    rate: str = TTS_RATE,
    pitch: str = TTS_PITCH,
) -> tuple[Path, list[TimedBeat], list[TimedWord], float]:
    """Generate per-scene TTS audio (-6% pace, +0Hz, 0.25s breath pauses, -14 LUFS) and measure exact scene durations."""
    beats_raw = script_data.get("scenes") or script_data.get("beats") or []
    if not beats_raw:
        raise ValueError("Script has no scenes/beats to render.")

    primary_rgb = _resolve_team_rgb(script_data.get("primary_team_color", "f1_red"))
    secondary_rgb = _resolve_team_rgb(script_data.get("secondary_team_color", "gold"), "gold")

    timed_beats: list[TimedBeat] = []
    beat_wavs: list[Path] = []
    lead_in_sec = THUMBNAIL_FLASH_SEC  # 0.15s dedicated thumbnail hook frame at t=0
    inter_beat_gap = INTER_BEAT_GAP_SEC  # 0.25s natural breath pause between scenes
    cursor = lead_in_sec

    for idx, beat in enumerate(beats_raw):
        display_spoken = _sanitize_tts_text(str(beat.get("narration") or beat.get("spoken_text") or ""))
        if not display_spoken:
            continue
        # Apply F1 pronunciation fixes ONLY to TTS input; on-screen captions keep display_spoken unchanged!
        tts_spoken = apply_pronunciation_map(display_spoken)
        if tts_spoken != display_spoken:
            logger.info(
                "  Scene %d TTS pronunciation applied (captions unchanged): %r -> %r",
                idx + 1,
                display_spoken[:70],
                tts_spoken[:70],
            )

        # Polite 0.6s delay between beat TTS requests to avoid Microsoft Edge-TTS burst throttling
        if idx > 0 and TTS_INTER_REQUEST_DELAY_SEC > 0:
            await asyncio.sleep(TTS_INTER_REQUEST_DELAY_SEC)

        raw_mp3 = work_dir / f"scene_{idx:02d}_raw.mp3"
        trimmed_wav = work_dir / f"scene_{idx:02d}_trim.wav"

        raw_words = await _synthesize_beat_tts(
            tts_spoken,
            raw_mp3,
            voice=voice,
            rate=rate,
            pitch=pitch,
            ffmpeg_bin=ffmpeg_bin,
        )
        _trim_silence_ffmpeg(raw_mp3, trimmed_wav, ffmpeg_bin)
        dur = get_audio_duration(trimmed_wav, ffmpeg_bin)

        if dur < 0.25:
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(raw_mp3), "-ar", "44100", "-ac", "1", str(trimmed_wav)],
                capture_output=True,
                check=True,
                timeout=FFMPEG_TIMEOUT_SEC,
            )
            dur = get_audio_duration(trimmed_wav, ffmpeg_bin)

        local_words = _align_words_to_trimmed_duration(
            display_spoken,
            raw_words,
            dur,
            tts_text=tts_spoken,
        )
        global_words = [
            TimedWord(word=w.word, start=cursor + w.start, end=cursor + w.end)
            for w in local_words
        ]

        accent = (
            _resolve_team_rgb(beat.get("accent_color", ""), "f1_red")
            if beat.get("accent_color")
            else primary_rgb
        )
        timed_beats.append(
            TimedBeat(
                index=idx,
                card_type=str(beat.get("card_type", "story_card")).strip().lower(),
                callout_badge=str(beat.get("stat_badge") or beat.get("callout_badge") or "").strip(),
                header=str(beat.get("card_header", "")).strip(),
                subtext=str(beat.get("card_subtext", "")).strip(),
                stat_value=str(beat.get("stat_value", "")).strip(),
                stat_label=str(beat.get("stat_label", "")).strip(),
                left_label=str(beat.get("left_label", "")).strip(),
                right_label=str(beat.get("right_label", "")).strip(),
                quote_speaker=str(beat.get("quote_speaker", "")).strip(),
                accent_rgb=accent,
                secondary_rgb=secondary_rgb,
                start=cursor,
                end=cursor + dur,
                audio_path=trimmed_wav,
                words=global_words,
            )
        )
        beat_wavs.append(trimmed_wav)
        cursor += dur + inter_beat_gap

    # Build lead-in silence (0.15s thumbnail flash) + 0.35s breathing pause separator WAVs
    lead_wav = work_dir / "lead_thumb.wav"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=44100:cl=mono:d={lead_in_sec:.3f}",
            str(lead_wav),
        ],
        capture_output=True,
        check=True,
        timeout=FFMPEG_TIMEOUT_SEC,
    )

    gap_wav = work_dir / "breath_gap.wav"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=44100:cl=mono:d={inter_beat_gap:.3f}",
            str(gap_wav),
        ],
        capture_output=True,
        check=True,
        timeout=FFMPEG_TIMEOUT_SEC,
    )

    concat_list = work_dir / "concat.txt"
    lines: list[str] = [f"file '{str(lead_wav).replace(chr(92), '/')}'"]
    for i, wav_path in enumerate(beat_wavs):
        safe_p = str(wav_path).replace("\\", "/")
        lines.append(f"file '{safe_p}'")
        if i < len(beat_wavs) - 1:
            safe_g = str(gap_wav).replace("\\", "/")
            lines.append(f"file '{safe_g}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    voice_wav = work_dir / "voiceover_full.wav"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-af",
            "loudnorm=I=-14:TP=-1.2:LRA=8",
            "-ar",
            "44100",
            "-ac",
            "1",
            str(voice_wav),
        ],
        capture_output=True,
        check=True,
        timeout=FFMPEG_TIMEOUT_SEC,
    )

    total_duration = get_audio_duration(voice_wav, ffmpeg_bin)

    # Strict < 60s enforcement (keeps every Short strictly inside YouTube Shorts feed limits)
    if total_duration > MAX_HARD_DURATION_SEC:
        target_dur = min(TARGET_MAX_DURATION_SEC + 2.0, MAX_HARD_DURATION_SEC - 0.8)
        tempo = min(1.18, total_duration / target_dur)
        logger.warning(
            "Voiceover %.2fs exceeds %.1fs limit; applying subtle FFmpeg atempo=%.3f.",
            total_duration,
            MAX_HARD_DURATION_SEC,
            tempo,
        )
        sped_wav = work_dir / "voiceover_sped.wav"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(voice_wav),
                "-af",
                f"atempo={tempo:.4f}",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(sped_wav),
            ],
            capture_output=True,
            check=True,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
        voice_wav = sped_wav
        new_duration = get_audio_duration(voice_wav, ffmpeg_bin)
        scale = new_duration / total_duration
        for b in timed_beats:
            b.start *= scale
            b.end *= scale
            for w in b.words:
                w.start *= scale
                w.end *= scale
        total_duration = new_duration

    all_words = [w for b in timed_beats for w in b.words]
    return voice_wav, timed_beats, all_words, total_duration


def _mix_master_audio(
    *,
    voice_wav: Path,
    bgm_path: Path,
    whoosh_path: Path,
    pop_path: Path,
    timed_beats: list[TimedBeat],
    photo_shots: list[PhotoShot],
    total_duration: float,
    output_audio: Path,
    ffmpeg_bin: str,
) -> Path:
    """Mix -14 LUFS narration, subtle -25 dB ambient BGM (seamless loop cut), and transition SFX."""
    fade_out_start = max(0.0, total_duration - 0.08)
    inputs = ["-i", str(voice_wav), "-stream_loop", "-1", "-i", str(bgm_path)]
    filter_parts = [
        # V9 Seamless Loop: trim trailing dead silence on voiceover so final word flows right back into hook
        "[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        "areverse,silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,areverse,volume=1.0[vo]",
        (
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=0:{total_duration:.3f},"
            f"afade=t=in:st=0:d=0.15,"
            f"afade=t=out:st={fade_out_start:.3f}:d=0.08,"
            f"volume=-25dB[bgm]"
        ),
    ]
    mix_labels = ["[vo]", "[bgm]"]
    input_idx = 2

    # V12: Crisp 0.05s opening thumb-stopper sound hit to lock viewer attention on frame 1
    inputs.extend(["-i", str(pop_path)])
    filter_parts.append(
        f"[{input_idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
        f"volume=-14dB,adelay=50|50[sfx_hook]"
    )
    mix_labels.append("[sfx_hook]")
    input_idx += 1

    # Crisp pop SFX on every beat with a mid-video callout badge; soft whoosh on other transitions
    for beat in timed_beats[1:]:
        has_badge = bool(beat.callout_badge or beat.stat_value or beat.card_type in {"big_stat", "driver_vs_driver"})
        sfx_file = pop_path if has_badge else whoosh_path
        vol = "-13dB" if has_badge else "-16dB"
        inputs.extend(["-i", str(sfx_file)])
        delay_ms = max(0, int((beat.start - 0.08) * 1000))
        label = f"sfx{input_idx}"
        filter_parts.append(
            f"[{input_idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={vol},adelay={delay_ms}|{delay_ms}[{label}]"
        )
        mix_labels.append(f"[{label}]")
        input_idx += 1

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[out]"
    )

    cmd = [
        ffmpeg_bin,
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[out]",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(output_audio),
    ]
    subprocess.run(cmd, capture_output=True, check=True, timeout=FFMPEG_TIMEOUT_SEC)
    return output_audio


def _load_font(font_path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if font_path and font_path.exists():
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for w in words[1:]:
        trial = f"{current} {w}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = w
            if len(lines) >= max_lines - 1:
                break
    lines.append(current)
    used = sum(len(line.split()) for line in lines)
    if used < len(words) and len(lines) == max_lines:
        lines[-1] = lines[-1].rstrip(".,!?") + "..."
    return lines


def _build_cinema_scrim() -> Image.Image:
    """Create a subtle top + lower-third dark cinema gradient so full-bleed F1 photos stay vibrant while text pops."""
    scrim = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(scrim, "RGBA")

    # Gentle top gradient for header + pop-up badge readability (y=0..460)
    for y in range(0, 460, 4):
        alpha = int(170 * (1.0 - y / 460.0) ** 1.4)
        draw.rectangle([0, y, VIDEO_WIDTH, y + 4], fill=(6, 8, 14, alpha))

    # Smooth lower gradient for crystal-clear captions & comment pill (y=1020..1920)
    for y in range(1020, VIDEO_HEIGHT, 4):
        t = (y - 1020) / (VIDEO_HEIGHT - 1020)
        alpha = int(205 * (t ** 1.15))
        draw.rectangle([0, y, VIDEO_WIDTH, y + 4], fill=(6, 8, 14, alpha))

    return scrim


def _render_beat_hud_overlay(
    beat: TimedBeat,
    category_label: str,
    comment_prompt: str,
    is_final_beat: bool,
    fonts: dict[str, Path],
) -> Image.Image:
    """Render sleek upper-zone mid-video pop-up detail badges & HUD while leaving center F1 photography wide open."""
    canvas = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    f_badge = _load_font(fonts["bold"], 26)
    f_callout_big = _load_font(fonts["display"], 86)
    f_callout_sub = _load_font(fonts["bold"], 30)
    f_quote = _load_font(fonts["bold"], 34)
    f_vs_name = _load_font(fonts["bold"], 32)
    f_prompt = _load_font(fonts["bold"], 31)

    ar, ag, ab = beat.accent_rgb
    sr, sg, sb = beat.secondary_rgb

    # Top compact category tag inside safe zone (y=194..246)
    cat_txt = f"F1  |  {category_label.upper()}"
    if len(cat_txt) > 34:
        cat_txt = cat_txt[:31].rstrip() + "..."
    tb = draw.textbbox((0, 0), cat_txt, font=f_badge)
    cat_w = min(SAFE_WIDTH, (tb[2] - tb[0]) + 46)
    draw.rounded_rectangle(
        [SAFE_LEFT, SAFE_TOP + 8, SAFE_LEFT + cat_w, SAFE_TOP + 58],
        radius=14,
        fill=(12, 14, 20, 205),
        outline=(ar, ag, ab, 235),
        width=3,
    )
    draw.rectangle([SAFE_LEFT + 12, SAFE_TOP + 20, SAFE_LEFT + 19, SAFE_TOP + 46], fill=(ar, ag, ab, 255))
    draw.text((SAFE_LEFT + 30, SAFE_TOP + 18), cat_txt, font=f_badge, fill=(246, 248, 252, 255))

    # Mid-video attention pop-up detail badge in upper safe zone (y=268..435)
    # Deliberately compact so the middle of the 1080x1920 real F1 photo stays 100% visible!
    badge_headline = (beat.callout_badge or beat.stat_value or "").strip().upper()
    badge_sub = (beat.stat_label or beat.header or "").strip().upper()

    if beat.card_type == "driver_vs_driver" and beat.left_label and beat.right_label:
        box_y0, box_y1 = 270, 398
        mid_x = SAFE_LEFT + SAFE_WIDTH // 2
        draw.rounded_rectangle(
            [SAFE_LEFT, box_y0, mid_x - 28, box_y1],
            radius=20,
            fill=(14, 17, 25, 222),
            outline=(ar, ag, ab, 245),
            width=4,
        )
        draw.rounded_rectangle(
            [mid_x + 28, box_y0, SAFE_RIGHT, box_y1],
            radius=20,
            fill=(14, 17, 25, 222),
            outline=(sr, sg, sb, 245),
            width=4,
        )
        l_lines = _wrap_text(draw, beat.left_label.upper(), f_vs_name, (mid_x - 28 - SAFE_LEFT) - 24, max_lines=2)
        ly = box_y0 + (box_y1 - box_y0 - len(l_lines) * 40) // 2
        for ln in l_lines:
            lb = draw.textbbox((0, 0), ln, font=f_vs_name)
            lx = SAFE_LEFT + ((mid_x - 28 - SAFE_LEFT) - (lb[2] - lb[0])) // 2
            draw.text((lx, ly), ln, font=f_vs_name, fill=(255, 255, 255, 255))
            ly += 40

        r_lines = _wrap_text(draw, beat.right_label.upper(), f_vs_name, (SAFE_RIGHT - (mid_x + 28)) - 24, max_lines=2)
        ry = box_y0 + (box_y1 - box_y0 - len(r_lines) * 40) // 2
        for ln in r_lines:
            rb = draw.textbbox((0, 0), ln, font=f_vs_name)
            rx = (mid_x + 28) + ((SAFE_RIGHT - (mid_x + 28)) - (rb[2] - rb[0])) // 2
            draw.text((rx, ry), ln, font=f_vs_name, fill=(255, 255, 255, 255))
            ry += 40

        # VS circle
        vs_cy = (box_y0 + box_y1) // 2
        draw.ellipse([mid_x - 36, vs_cy - 36, mid_x + 36, vs_cy + 36], fill=(ar, ag, ab, 255), outline=(255, 255, 255, 255), width=3)
        f_vs_s = _load_font(fonts["display"], 46)
        vb = draw.textbbox((0, 0), "VS", font=f_vs_s)
        draw.text((mid_x - (vb[2] - vb[0]) // 2, vs_cy - (vb[3] - vb[1]) // 2 - 4), "VS", font=f_vs_s, fill=(255, 255, 255, 255))

    elif beat.card_type == "quote_callout" and beat.header:
        box_y0, box_y1 = 270, 442
        draw.rounded_rectangle(
            [SAFE_LEFT, box_y0, SAFE_RIGHT, box_y1],
            radius=22,
            fill=(12, 15, 23, 222),
            outline=(ar, ag, ab, 240),
            width=4,
        )
        speaker = (beat.quote_speaker or "TEAM RADIO").upper()[:20]
        radio_lbl = f"RADIO  •  {speaker}"
        rb = draw.textbbox((0, 0), radio_lbl, font=f_badge)
        r_pw = min(SAFE_WIDTH - 190, (rb[2] - rb[0]) + 34)
        draw.rounded_rectangle([SAFE_LEFT + 22, box_y0 + 18, SAFE_LEFT + 22 + r_pw, box_y0 + 60], radius=10, fill=(ar, ag, ab, 240))
        draw.text((SAFE_LEFT + 38, box_y0 + 25), radio_lbl, font=f_badge, fill=(255, 255, 255, 255))
        for bi, bh in enumerate([10, 20, 30, 16, 26, 14, 24]):
            bx = SAFE_RIGHT - 32 - bi * 14
            draw.rectangle([bx - 3, box_y0 + 39 - bh // 2, bx + 3, box_y0 + 39 + bh // 2], fill=(ar, ag, ab, 220))

        q_txt = beat.header if beat.header.startswith('"') else f'"{beat.header}"'
        q_lines = _wrap_text(draw, q_txt, f_quote, SAFE_WIDTH - 48, max_lines=2)
        qy = box_y0 + 74
        for ln in q_lines:
            draw.text((SAFE_LEFT + 24, qy), ln, font=f_quote, fill=(255, 255, 255, 255))
            qy += 42

    elif badge_headline:
        # Bold high-energy mid-video stat / detail pop-up badge (e.g. "350+ KM/H", "5G BRAKING", "1.8s PIT STOP")
        # Fit headline cleanly
        h_size = 86
        while h_size > 48:
            f_callout_big = _load_font(fonts["display"], h_size)
            hb = draw.textbbox((0, 0), badge_headline, font=f_callout_big)
            if (hb[2] - hb[0]) <= SAFE_WIDTH - 90:
                break
            h_size -= 6

        hb = draw.textbbox((0, 0), badge_headline, font=f_callout_big)
        hw = hb[2] - hb[0]
        hh = hb[3] - hb[1]

        sub_clean = badge_sub if (badge_sub and badge_sub != badge_headline) else ""
        if len(sub_clean) > 36:
            sub_clean = sub_clean[:33].rstrip() + "..."
        sw = 0
        if sub_clean:
            sb_box = draw.textbbox((0, 0), sub_clean, font=f_callout_sub)
            sw = sb_box[2] - sb_box[0]

        pill_w = min(SAFE_WIDTH, max(hw, sw) + 84)
        pill_h = hh + (58 if sub_clean else 36)
        px0 = SAFE_LEFT
        py0 = 272

        # Glow + dark glass badge with bold neon accent bar
        draw.rounded_rectangle(
            [px0 + 6, py0 + 8, px0 + pill_w + 6, py0 + pill_h + 8],
            radius=22,
            fill=(0, 0, 0, 145),
        )
        draw.rounded_rectangle(
            [px0, py0, px0 + pill_w, py0 + pill_h],
            radius=22,
            fill=(14, 17, 26, 232),
            outline=(ar, ag, ab, 250),
            width=4,
        )
        draw.rounded_rectangle(
            [px0 + 14, py0 + 16, px0 + 26, py0 + pill_h - 16],
            radius=6,
            fill=(ar, ag, ab, 255),
        )
        draw.text(
            (px0 + 44, py0 + 14),
            badge_headline,
            font=f_callout_big,
            fill=(255, 218, 45, 255),
            stroke_width=3,
            stroke_fill=(0, 0, 0, 255),
        )
        if sub_clean:
            draw.text(
                (px0 + 44, py0 + hh + 24),
                sub_clean,
                font=f_callout_sub,
                fill=(242, 246, 252, 255),
            )

    # Final beat comment-bait prompt pill safely above YouTube bottom 20% UI zone (y=1375..1485)
    if is_final_beat and comment_prompt:
        pill_y0 = 1375
        pill_y1 = SAFE_BOTTOM - 22  # 1488 < 1536
        draw.rounded_rectangle(
            [SAFE_LEFT, pill_y0, SAFE_RIGHT, pill_y1],
            radius=20,
            fill=(ar, ag, ab, 238),
            outline=(255, 255, 255, 225),
            width=3,
        )
        p_lines = _wrap_text(draw, comment_prompt, f_prompt, SAFE_WIDTH - 48, max_lines=2)
        py = pill_y0 + (pill_y1 - pill_y0 - len(p_lines) * 38) // 2
        for line in p_lines:
            pb = draw.textbbox((0, 0), line, font=f_prompt)
            px = SAFE_LEFT + (SAFE_WIDTH - (pb[2] - pb[0])) // 2
            draw.text((px, py), line, font=f_prompt, fill=(255, 255, 255, 255))
            py += 38

    return canvas


def _build_subtitle_chunks(words: list[TimedWord], chunk_size: int = 3) -> list[list[TimedWord]]:
    """Group timed words into crisp 3-word mobile subtitle windows."""
    chunks: list[list[TimedWord]] = []
    cur: list[TimedWord] = []
    for w in words:
        cur.append(w)
        ends_clause = w.word.endswith((".", "!", "?", ",", ";", ":"))
        if len(cur) >= chunk_size or (ends_clause and len(cur) >= 2):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _draw_active_subtitle(
    frame_img: Image.Image,
    chunk: list[TimedWord],
    active_word_idx: int,
    accent_rgb: tuple[int, int, int],
    subtitle_font: ImageFont.ImageFont,
) -> None:
    """Draw crisp, high-contrast captions strictly inside 90px horizontal safe margins (max 900px width)."""
    # Ensure we always composite onto an exact 1080x1920 canvas
    if frame_img.size != (VIDEO_WIDTH, VIDEO_HEIGHT):
        frame_img = frame_img.resize((VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(frame_img, "RGBA")
    words_upper = [w.word.upper() for w in chunk]

    # V11 Safe-Margin Lock: >= 90px margin on BOTH sides -> max caption box width = 900px (x=90..990)
    caption_margin_x = 90
    caption_max_w = VIDEO_WIDTH - (2 * caption_margin_x)  # 900px
    inner_max_w = caption_max_w - 48  # 852px inside translucent pill
    stroke_w = 5
    space_w = 18

    # Auto-shrink font size if any single word or wrapped chunk overflows inner_max_w
    active_font = subtitle_font
    base_size = getattr(subtitle_font, "size", 64)
    font_path = getattr(subtitle_font, "path", None)

    def _layout_words(fnt: ImageFont.ImageFont) -> tuple[list[list[tuple[int, str, int, int]]], int]:
        out_lines: list[list[tuple[int, str, int, int]]] = [[]]
        cur_w = 0
        max_w_seen = 0
        for idx, word_str in enumerate(words_upper):
            wb = draw.textbbox((0, 0), word_str, font=fnt, stroke_width=stroke_w)
            ww = wb[2] - wb[0]
            wh = wb[3] - wb[1]
            if out_lines[-1] and (cur_w + space_w + ww) > inner_max_w:
                out_lines.append([])
                cur_w = 0
            out_lines[-1].append((idx, word_str, ww, wh))
            cur_w += (space_w if len(out_lines[-1]) > 1 else 0) + ww
            max_w_seen = max(max_w_seen, cur_w, ww)
        return out_lines, max_w_seen

    lines, widest = _layout_words(active_font)
    if font_path and (widest > inner_max_w or len(lines) > 2):
        for try_size in range(max(36, base_size - 4), 34, -4):
            try:
                cand_font = ImageFont.truetype(str(font_path), size=try_size)
            except Exception:
                break
            cand_lines, cand_widest = _layout_words(cand_font)
            active_font = cand_font
            lines, widest = cand_lines, cand_widest
            if widest <= inner_max_w and len(lines) <= 2:
                break

    # Positioned cleanly in lower-center safe zone (y~1225), clear of Shorts/Reels bottom UI
    line_h = max(58, int(getattr(active_font, "size", 64) * 1.24))
    total_h = len(lines) * line_h
    start_y = 1225 - total_h // 2

    # Compact translucent backing pill strictly inside x=90..990 (900px max width)
    draw.rounded_rectangle(
        [caption_margin_x, start_y - 20, VIDEO_WIDTH - caption_margin_x, start_y + total_h + 20],
        radius=24,
        fill=(8, 10, 16, 178),
    )

    ar, ag, ab = accent_rgb
    for li, line_items in enumerate(lines):
        total_line_w = sum(item[2] for item in line_items) + space_w * max(0, len(line_items) - 1)
        x = max(caption_margin_x + 24, (VIDEO_WIDTH - total_line_w) // 2)
        y = start_y + li * line_h
        for idx, word_str, ww, wh in line_items:
            is_active = idx == active_word_idx
            if is_active:
                wb_exact = draw.textbbox((x, y), word_str, font=active_font, stroke_width=stroke_w)
                pill_x0 = max(caption_margin_x + 8, wb_exact[0] - 12)
                pill_x1 = min(VIDEO_WIDTH - caption_margin_x - 8, wb_exact[2] + 12)
                draw.rounded_rectangle(
                    [pill_x0, wb_exact[1] - 8, pill_x1, wb_exact[3] + 8],
                    radius=16,
                    fill=(ar, ag, ab, 248),
                )
                text_fill = (255, 255, 255, 255)
            else:
                text_fill = (246, 248, 252, 255)

            draw.text(
                (x, y),
                word_str,
                font=active_font,
                fill=text_fill,
                stroke_width=stroke_w,
                stroke_fill=(0, 0, 0, 255),
            )
            x += ww + space_w


def render_smooth_photo_clip_ffmpeg(
    photo_path: Path,
    output_mp4: Path,
    target_duration: float,
    ffmpeg_bin: str,
    framing_variant: int = 0,
) -> Path | None:
    """Render a jitter-free 1080x1920 30fps gentle centered zoom-in photo clip via Lanczos 3840w + zoompan.

    Eliminates integer-pixel shaking/jitter by upscaling with Lanczos first, then applying a very
    gentle centered zoom-in ONLY (zero side-to-side panning, zero direction flips, zero shake).
    """
    dur = max(0.5, float(target_duration))
    total_frames = max(15, int(math.ceil(dur * VIDEO_FPS)) + 2)
    src_png = output_mp4.with_suffix(".src.png")
    try:
        composed = compose_full_bleed_vertical_photo(
            photo_path, VIDEO_WIDTH, VIDEO_HEIGHT, framing_variant=framing_variant
        )
        composed.save(src_png, format="PNG")
        vf = (
            "scale=3840:-2:flags=lanczos,"
            f"zoompan=z='min(zoom+0.0005,1.08)':"
            "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS},"
            "setsar=1"
        )
        cfr_flags = detect_ffmpeg_cfr_flags(ffmpeg_bin)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(src_png),
                "-vf",
                vf,
                *cfr_flags,
                "-r",
                str(VIDEO_FPS),
                "-t",
                f"{dur:.3f}",
                "-an",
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
            ],
            capture_output=True,
            check=True,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
        if output_mp4.exists() and output_mp4.stat().st_size > 8_192:
            return output_mp4
    except Exception as exc:
        logger.warning("FFmpeg smooth zoompan failed for %s (%s); using clean static frame.", photo_path.name, exc)
        output_mp4.unlink(missing_ok=True)
    finally:
        src_png.unlink(missing_ok=True)
    return None


def _build_scene_shots(
    timed_beats: list[TimedBeat],
    prepared_videos: dict[int, dict[str, Any]],
    scene_photo_paths: list[Path | None],
    scene_match_meta: list[dict[str, Any]],
    hero_photo_path: Path,
    total_duration: float,
    work_dir: Path,
    ffmpeg_bin: str,
) -> list[SceneShot]:
    """Build bulletproof zero-blank, zero-shake 4-tier shots with hard pre-render media verification."""
    from moviepy import VideoFileClip

    total_n = len(timed_beats)

    # Gather every verified real decoded photo in this video (for hard Tier 4 rescue if any segment is broken/blank)
    verified_pool: list[tuple[Path, str]] = []
    seen_pool_paths: set[str] = set()
    for j, sp in enumerate(scene_photo_paths):
        if is_valid_real_photo_file(sp):
            assert sp is not None
            key = str(sp.resolve())
            if key not in seen_pool_paths:
                seen_pool_paths.add(key)
                url = str(scene_match_meta[j].get("photo_url") or sp) if j < len(scene_match_meta) else str(sp)
                verified_pool.append((sp, url))
    if is_valid_real_photo_file(hero_photo_path):
        key = str(hero_photo_path.resolve())
        if key not in seen_pool_paths:
            seen_pool_paths.add(key)
            verified_pool.append((hero_photo_path, str(hero_photo_path)))

    # Step A: Validate Tier 1 video clips upfront; any missing/0-byte/unreadable clip immediately falls back to photo!
    valid_video_clips: dict[int, tuple[Any, str, str]] = {}
    for i in range(total_n):
        vid_info = prepared_videos.get(i)
        if vid_info is None:
            continue
        vpath = Path(vid_info["path"])
        try:
            if not vpath.exists() or os.path.getsize(vpath) <= 0:
                raise RuntimeError("video file missing or 0 bytes")
            vclip = VideoFileClip(str(vpath), audio=False)
            _ = vclip.get_frame(0.0)
            src_label = f"Tier 1: Exact Video ({vid_info.get('source', 'video')})"
            src_ref = str(vid_info.get("url") or vpath)
            valid_video_clips[i] = (vclip, src_label, src_ref)
        except Exception as exc:
            logger.warning(
                "Pre-render guard caught invalid Tier 1 video on Segment %d/%d (%s); rescuing with photo fallback.",
                i + 1,
                total_n,
                exc,
            )

    # Step B: Hard pre-render guard on every photo segment — NEVER allow None, missing, 0-byte, corrupt, or bg_*.png!
    resolved_photos: dict[int, tuple[Path, int, str, str]] = {}  # idx -> (path, framing_variant, tier_label, src_ref)
    guard_reuse_idx = 0
    for i in range(total_n):
        if i in valid_video_clips:
            continue
        meta = scene_match_meta[i] if i < len(scene_match_meta) else {}
        cand_path = scene_photo_paths[i] if i < len(scene_photo_paths) else None
        variant = int(meta.get("framing_variant", 0))
        tier_label = str(meta.get("tier") or "Tier 2: Exact Photo")
        src_ref = str(meta.get("photo_url") or cand_path or "")

        if is_valid_real_photo_file(cand_path):
            assert cand_path is not None
            resolved_photos[i] = (cand_path, variant, tier_label, src_ref)
        elif verified_pool:
            guard_reuse_idx += 1
            rescue_path, rescue_url = verified_pool[(i + guard_reuse_idx - 1) % len(verified_pool)]
            rescue_variant = 1 + ((guard_reuse_idx - 1) % 3)
            rescue_tier = f"Tier 4: In-Video Reuse (crop v{rescue_variant})"
            logger.warning(
                "Pre-render guard rescued Segment %d/%d from empty/blank media -> %s (%s)",
                i + 1,
                total_n,
                rescue_tier,
                rescue_path.name,
            )
            resolved_photos[i] = (rescue_path, rescue_variant, rescue_tier, rescue_url)
            if i < len(scene_match_meta):
                scene_match_meta[i]["tier"] = rescue_tier
                scene_match_meta[i]["matched_via"] = f"tier4_guard_reuse:v{rescue_variant}"
                scene_match_meta[i]["photo_path"] = str(rescue_path)
                scene_match_meta[i]["photo_url"] = rescue_url
                scene_match_meta[i]["image_title"] = rescue_path.name
        else:
            # Offline emergency only (zero real photos anywhere)
            resolved_photos[i] = (hero_photo_path, 0, "Fallback BG (offline)", str(hero_photo_path))

    # Step C: Pre-render all verified photo segments in parallel via Lanczos 3840w + centered zoompan (zero jitter!)
    photo_mp4_by_idx: dict[int, Path | None] = {}
    photo_tasks: list[tuple[int, Path, Path, float, int]] = []
    for i, beat in enumerate(timed_beats):
        if i in valid_video_clips:
            continue
        seg_start = beat.start if i > 0 else THUMBNAIL_FLASH_SEC
        seg_end = timed_beats[i + 1].start if i + 1 < total_n else total_duration
        p_path, variant, _, _ = resolved_photos[i]
        photo_tasks.append(
            (i, p_path, work_dir / f"scene_{i:02d}_photo_zoom.mp4", max(0.5, seg_end - seg_start), variant)
        )

    if photo_tasks:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {
                pool.submit(render_smooth_photo_clip_ffmpeg, p_path, out_mp4, dur, ffmpeg_bin, variant): i
                for i, p_path, out_mp4, dur, variant in photo_tasks
            }
            for fut, idx in futs.items():
                try:
                    photo_mp4_by_idx[idx] = fut.result()
                except Exception:
                    photo_mp4_by_idx[idx] = None

    # Step D: Assemble verified SceneShots and emit exact '[Segment X/N] OK -> <tier> -> <source>' audit log!
    shots: list[SceneShot] = []
    for i, beat in enumerate(timed_beats):
        seg_start = beat.start if i > 0 else THUMBNAIL_FLASH_SEC
        seg_end = timed_beats[i + 1].start if i + 1 < total_n else total_duration

        if i in valid_video_clips:
            vclip, tier_lbl, src_ref = valid_video_clips[i]
            shots.append(SceneShot(start=seg_start, end=seg_end, kind="video", video_clip=vclip))
            logger.info("[Segment %d/%d] OK -> %s -> %s", i + 1, total_n, tier_lbl, src_ref)
            continue

        p_path, variant, tier_lbl, src_ref = resolved_photos[i]
        zoom_mp4 = photo_mp4_by_idx.get(i)
        if zoom_mp4 is not None and zoom_mp4.exists() and os.path.getsize(zoom_mp4) > 0:
            try:
                pclip = VideoFileClip(str(zoom_mp4), audio=False)
                _ = pclip.get_frame(0.0)
                shots.append(SceneShot(start=seg_start, end=seg_end, kind="photo", video_clip=pclip))
                logger.info("[Segment %d/%d] OK -> %s -> %s", i + 1, total_n, tier_lbl, src_ref)
                continue
            except Exception as exc:
                logger.warning("Segment %d zoompan clip decode failed (%s); using clean static frame.", i + 1, exc)

        # Clean static 1080x1920 fallback (guaranteed real photo, zero stutter/jitter, zero blank screen!)
        composed = compose_full_bleed_vertical_photo(p_path, VIDEO_WIDTH, VIDEO_HEIGHT, framing_variant=variant)
        shots.append(SceneShot(start=seg_start, end=seg_end, kind="photo", image=composed))
        logger.info("[Segment %d/%d] OK -> %s [static] -> %s", i + 1, total_n, tier_lbl, src_ref)

    return shots


def _render_scene_frame(shot: SceneShot, t: float) -> Image.Image:
    """Render a zero-shake 1080x1920 RGB frame from a Tier 1 video clip, Tier 2 zoompan clip, or static photo."""
    if shot.video_clip is not None:
        clip_dur = float(shot.video_clip.duration or 0.1)
        local_t = min(max(0.0, t - shot.start), max(0.0, clip_dur - 1.0 / VIDEO_FPS))
        arr = shot.video_clip.get_frame(local_t)
        img = Image.fromarray(arr)
        if img.mode != "RGB":
            img = img.convert("RGB")
        if img.size != (VIDEO_WIDTH, VIDEO_HEIGHT):
            img = img.resize((VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.LANCZOS)
        return img
    assert shot.image is not None
    return shot.image.copy()


def build_short_video(
    script_data: dict[str, Any],
    output_mp4: Path,
    *,
    voice: str = TTS_VOICE,
    rate: str = TTS_RATE,
    pitch: str = TTS_PITCH,
    thumbnail_path: Path | None = None,
    persist_used_images: bool = True,
    min_video_ratio: float = 0.50,
) -> dict[str, Any]:
    """Render a complete 9:16 1080x1920 30fps H.264 YouTube Short (< 60s) + custom high-click thumbnail."""
    from moviepy import AudioFileClip, VideoClip

    ffmpeg_bin = _find_ffmpeg()
    assets = ensure_all_assets()
    fonts = assets["fonts"]
    audio_assets = assets["audio"]

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    if thumbnail_path is None:
        thumbnail_path = output_mp4.with_name(f"{output_mp4.stem}_thumbnail.jpg")

    primary_color_name = str(script_data.get("primary_team_color", "f1_red"))
    accent_rgb = _resolve_team_rgb(primary_color_name)
    category_label = str(script_data.get("category_label", "Formula 1"))

    # Ensure long scenes are split cleanly into 3-5s visual segments aligned to sentence/clause boundaries
    raw_scenes = script_data.get("scenes") or script_data.get("beats") or []
    split_scenes = split_long_scenes_for_visuals(raw_scenes)
    if len(split_scenes) != len(raw_scenes):
        script_data = {**script_data, "scenes": split_scenes, "beats": split_scenes}

    with tempfile.TemporaryDirectory(prefix="f1_short_build_") as tmp:
        work_dir = Path(tmp)

        # 1. Synthesize per-scene voiceover first (with TTS-only F1 pronunciations) to lock exact scene durations
        logger.info(
            "Synthesizing Shorts v4 per-scene voiceover (%s, rate=%s, pitch=%s, pause=%.2fs, -14 LUFS)...",
            voice,
            rate,
            pitch,
            INTER_BEAT_GAP_SEC,
        )
        voice_wav, timed_beats, all_words, total_duration = asyncio.run(
            _build_timed_voiceover(script_data, work_dir, ffmpeg_bin, voice=voice, rate=rate, pitch=pitch)
        )

        if total_duration >= 60.0:
            raise RuntimeError(f"Duration check failed: {total_duration:.2f}s >= 60.0s")

        scene_durations: list[float] = []
        for i, beat in enumerate(timed_beats):
            seg_start = beat.start if i > 0 else THUMBNAIL_FLASH_SEC
            seg_end = timed_beats[i + 1].start if i + 1 < len(timed_beats) else total_duration
            scene_durations.append(max(0.5, seg_end - seg_start))

        # 2. Tier 1: Fetch, mute, center-crop to 9:16, and trim/loop real copyright-safe moving video clips
        prepared_videos = fetch_and_prepare_scene_videos(
            script_data=script_data,
            scene_durations=scene_durations,
            work_dir=work_dir,
            ffmpeg_bin=ffmpeg_bin,
            persist_used=persist_used_images,
            min_video_ratio=min_video_ratio,
        )

        # 3. Tier 2: Fetch hero thumbnail photo + real topic-matched F1 photos ONLY for scenes without a Tier 1 clip
        fallback_indices = {i for i in range(len(timed_beats)) if i not in prepared_videos}
        hero_photo_path, scene_photo_paths, scene_match_meta = fetch_f1_photos_for_script(
            script_data,
            persist_used=persist_used_images,
            needed_scene_indices=fallback_indices,
        )

        # 4. Generate vibrant high-contrast 1080x1920 custom thumbnail image from hero photo
        thumb_hook = str(script_data.get("thumbnail_hook") or script_data.get("title") or "INSANE F1 STORY")
        generate_high_click_thumbnail(
            hero_photo_path=hero_photo_path,
            hook_text=thumb_hook,
            category_label=category_label,
            accent_rgb=accent_rgb,
            fonts=fonts,
            output_path=thumbnail_path,
        )
        thumb_frame_np = np.array(Image.open(thumbnail_path).convert("RGB"))

        # 5. Lock each scene's Tier 1 video clip or Tier 2/3/4 smooth Lanczos zoompan photo 1:1 to narration
        scene_shots = _build_scene_shots(
            timed_beats=timed_beats,
            prepared_videos=prepared_videos,
            scene_photo_paths=scene_photo_paths,
            scene_match_meta=scene_match_meta,
            hero_photo_path=hero_photo_path,
            total_duration=total_duration,
            work_dir=work_dir,
            ffmpeg_bin=ffmpeg_bin,
        )
        video_shot_count = sum(1 for sh in scene_shots if sh.kind == "video")
        photo_shot_count = sum(1 for sh in scene_shots if sh.kind == "photo")

        for idx, sm in enumerate(scene_match_meta):
            if idx < len(scene_shots):
                sm["duration_sec"] = round(scene_shots[idx].end - scene_shots[idx].start, 2)
                if scene_shots[idx].kind == "video" and idx in prepared_videos:
                    sm["matched_via"] = f"tier1_video:{prepared_videos[idx]['source']}"
                    sm["image_title"] = str(prepared_videos[idx]["title"])
                    sm["video_url"] = str(prepared_videos[idx]["url"])
        logger.info(
            "Locked %d scene visuals 1:1 to narration (%d moving video clip(s), %d Ken Burns photo(s)).",
            len(scene_shots),
            video_shot_count,
            photo_shot_count,
        )

        logger.info("Mixing -14 LUFS voiceover + -25 dB ambient BGM (0.5s in / 1.0s out) + SFX (duration=%.2fs)...", total_duration)
        master_audio_path = work_dir / "master_audio.m4a"
        _mix_master_audio(
            voice_wav=voice_wav,
            bgm_path=audio_assets["bgm"],
            whoosh_path=audio_assets["whoosh"],
            pop_path=audio_assets["pop"],
            timed_beats=timed_beats,
            photo_shots=scene_shots,
            total_duration=total_duration,
            output_audio=master_audio_path,
            ffmpeg_bin=ffmpeg_bin,
        )

        # Pre-split scrim & per-beat HUDs into fast RGB + L alpha masks (eliminates RGBA conversions per frame!)
        cinema_scrim = _build_cinema_scrim()
        scrim_rgb, scrim_alpha = cinema_scrim.convert("RGB"), cinema_scrim.getchannel("A")
        comment_prompt = str(script_data.get("comment_question", "")).strip()
        beat_overlays: list[Image.Image] = [
            _render_beat_hud_overlay(
                beat=b,
                category_label=category_label,
                comment_prompt=comment_prompt,
                is_final_beat=(i == len(timed_beats) - 1),
                fonts=fonts,
            )
            for i, b in enumerate(timed_beats)
        ]
        beat_overlay_pairs: list[tuple[Image.Image, Image.Image]] = [
            (ov.convert("RGB"), ov.getchannel("A")) for ov in beat_overlays
        ]
        beat_static_pairs: list[tuple[Image.Image, Image.Image]] = []
        for ov in beat_overlays:
            merged = Image.alpha_composite(cinema_scrim, ov)
            beat_static_pairs.append((merged.convert("RGB"), merged.getchannel("A")))

        # V12 Pre-rendered 0-2.2s Thumb-Stopper Hook Banner (strictly inside 90px safe margins / 900px max width)
        hook_overlay_rgba = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
        hdraw = ImageDraw.Draw(hook_overlay_rgba, "RGBA")
        hook_clean = re.sub(r"#\w+", "", thumb_hook).strip().upper()[:38]
        hook_font_size = 66
        hook_font = _load_font(fonts["display"], hook_font_size)
        while hook_font_size > 38:
            hb = hdraw.textbbox((0, 0), hook_clean, font=hook_font, stroke_width=5)
            if (hb[2] - hb[0]) <= 840:
                break
            hook_font_size -= 4
            hook_font = _load_font(fonts["display"], hook_font_size)
        hb = hdraw.textbbox((0, 0), hook_clean, font=hook_font, stroke_width=5)
        hw, hh = hb[2] - hb[0], hb[3] - hb[1]
        hx = max(90, (VIDEO_WIDTH - hw) // 2)
        hy = 490
        ar_h, ag_h, ab_h = accent_rgb
        hdraw.rounded_rectangle(
            [max(90, hx - 26), hy - 18, min(VIDEO_WIDTH - 90, hx + hw + 26), hy + hh + 20],
            radius=20,
            fill=(ar_h, ag_h, ab_h, 238),
            outline=(255, 255, 255, 240),
            width=4,
        )
        hdraw.text((hx, hy), hook_clean, font=hook_font, fill=(255, 255, 255, 255), stroke_width=5, stroke_fill=(0, 0, 0, 255))
        hook_pair = (hook_overlay_rgba.convert("RGB"), hook_overlay_rgba.getchannel("A"))

        # V12 Pre-rendered Mid-Video "+ FOLLOW FOR DAILY F1" Micro-CTA Pill (shown for 1.8s at ~68% mark)
        cta_overlay_rgba = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
        cdraw = ImageDraw.Draw(cta_overlay_rgba, "RGBA")
        cta_txt = "+ FOLLOW FOR DAILY F1"
        cta_font = _load_font(fonts["bold"], 30)
        cb = cdraw.textbbox((0, 0), cta_txt, font=cta_font)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        cx = (VIDEO_WIDTH - cw) // 2
        cy = 1430
        cdraw.rounded_rectangle(
            [cx - 28, cy - 14, cx + cw + 28, cy + ch + 16],
            radius=22,
            fill=(10, 12, 18, 222),
            outline=(ar_h, ag_h, ab_h, 245),
            width=3,
        )
        cdraw.text((cx, cy), cta_txt, font=cta_font, fill=(255, 255, 255, 255))
        cta_pair = (cta_overlay_rgba.convert("RGB"), cta_overlay_rgba.getchannel("A"))
        cta_start = total_duration * 0.68
        cta_end = min(total_duration - 0.5, cta_start + 1.8)

        subtitle_chunks = _build_subtitle_chunks(all_words, chunk_size=3)
        subtitle_font = _load_font(fonts["bold"], 64)

        # Cache rendered subtitle patches by (chunk_idx, active_word_idx, accent_rgb) so text renders ONCE per word!
        sub_y0, sub_y1 = 1040, 1410
        subtitle_cache: dict[tuple[int, int, tuple[int, int, int]], tuple[Image.Image, Image.Image]] = {}

        def _get_subtitle_patch(
            ch_idx: int,
            chunk: list[TimedWord],
            active_word_idx: int,
            color: tuple[int, int, int],
        ) -> tuple[Image.Image, Image.Image]:
            key = (ch_idx, active_word_idx, color)
            cached = subtitle_cache.get(key)
            if cached is not None:
                return cached
            tmp_rgba = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0, 0))
            _draw_active_subtitle(tmp_rgba, chunk, active_word_idx, color, subtitle_font)
            band = tmp_rgba.crop((0, sub_y0, VIDEO_WIDTH, sub_y1))
            pair = (band.convert("RGB"), band.getchannel("A"))
            subtitle_cache[key] = pair
            return pair

        def make_frame(t: float) -> np.ndarray:
            # First 0.15s: embed the high-click custom thumbnail directly as the opening frame!
            if t < THUMBNAIL_FLASH_SEC:
                return thumb_frame_np

            # Select active scene visual (Tier 1 moving video OR Tier 2 Ken Burns photo, pure RGB!)
            active_shot = scene_shots[-1]
            for sh in scene_shots:
                if t < sh.end:
                    active_shot = sh
                    break

            frame = _render_scene_frame(active_shot, t)

            # V12: 0.15s..2.20s Thumb-Stopper Hook Banner
            if THUMBNAIL_FLASH_SEC <= t <= 2.20:
                frame.paste(hook_pair[0], (0, 0), hook_pair[1])

            # V12: 1.8s Mid-Video "+ FOLLOW FOR DAILY F1" Micro-CTA Pill at ~68% mark
            if cta_start <= t <= cta_end:
                frame.paste(cta_pair[0], (0, 0), cta_pair[1])

            # Align active scene HUD cut identically with shot boundary (exact start of next scene!)
            active_beat_idx = len(timed_beats) - 1
            for i in range(len(timed_beats)):
                seg_end = timed_beats[i + 1].start if i + 1 < len(timed_beats) else total_duration
                if t < seg_end:
                    active_beat_idx = i
                    break

            beat_obj = timed_beats[active_beat_idx]
            beat_age = max(0.0, t - beat_obj.start)

            if beat_age < 0.16:
                frame.paste(scrim_rgb, (0, 0), scrim_alpha)
                ease = 1.0 - (1.0 - beat_age / 0.16) ** 3
                slide_y = int((1.0 - ease) * 32)
                ov_rgb, ov_a = beat_overlay_pairs[active_beat_idx]
                frame.paste(ov_rgb, (0, slide_y), ov_a)
            else:
                hud_rgb, hud_a = beat_static_pairs[active_beat_idx]
                frame.paste(hud_rgb, (0, 0), hud_a)

            # Paste cached highlighted subtitle band (tiny 1080x370 ROI!)
            for ch_idx, ch in enumerate(subtitle_chunks):
                if ch[0].start - 0.06 <= t <= ch[-1].end + 0.16:
                    active_word_idx = 0
                    for wi, w in enumerate(ch):
                        if t >= w.start - 0.03:
                            active_word_idx = wi
                    sub_rgb, sub_a = _get_subtitle_patch(ch_idx, ch, active_word_idx, beat_obj.accent_rgb)
                    frame.paste(sub_rgb, (0, sub_y0), sub_a)
                    break

            # Shorts v3: top progress/status bar removed so viewers stay hooked through the loop
            return np.asarray(frame)

        render_t0 = time.monotonic()
        render_threads = 4
        logger.info("Rendering 1080x1920 30fps H.264 MP4 (%d threads, veryfast) -> %s", render_threads, output_mp4.name)
        video_clip = VideoClip(make_frame, duration=total_duration)
        audio_clip = AudioFileClip(str(master_audio_path))
        try:
            final_clip = video_clip.with_audio(audio_clip)
            final_clip.write_videofile(
                str(output_mp4),
                fps=VIDEO_FPS,
                codec="libx264",
                audio_codec="aac",
                audio_bitrate="192k",
                preset="veryfast",
                threads=render_threads,
                ffmpeg_params=["-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                logger=None,
            )
        finally:
            audio_clip.close()
            video_clip.close()
            for sh in scene_shots:
                if sh.video_clip is not None:
                    try:
                        sh.video_clip.close()
                    except Exception:
                        pass
        logger.info("Video encode completed in %.1fs.", time.monotonic() - render_t0)

    exported_duration = get_audio_duration(output_mp4, ffmpeg_bin)
    if exported_duration >= 60.0:
        output_mp4.unlink(missing_ok=True)
        raise RuntimeError(
            f"Exported MP4 duration ({exported_duration:.2f}s) is >= 60.0s; rejected to protect Shorts feed indexing."
        )

    logger.info(
        "Rendered Short verified: %s (1080x1920, %dfps, %.2fs, %d moving clips + %d Ken Burns photos, thumbnail=%s)",
        output_mp4.name,
        VIDEO_FPS,
        exported_duration,
        video_shot_count,
        photo_shot_count,
        thumbnail_path.name,
    )
    return {
        "video_path": str(output_mp4),
        "thumbnail_path": str(thumbnail_path),
        "duration_sec": round(exported_duration, 2),
        "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT,
        "fps": VIDEO_FPS,
        "beat_count": len(timed_beats),
        "video_shot_count": video_shot_count,
        "photo_shot_count": photo_shot_count,
        "word_count": len(all_words),
        "scene_matches": scene_match_meta,
    }
