"""
Turn audiobooks / audio files and YouTube videos into text, to compile as lore.

Desktop-only. Audio files transcribe fully offline (faster-whisper on CPU).
YouTube needs internet to FETCH the video the user asks for — it prefers the
video's existing captions (fast, no transcription); if there are none it downloads
the audio and transcribes it locally. Nothing is uploaded anywhere.
"""
from __future__ import annotations

import os
import re
import tempfile

_MODEL = None


def _model():
    """Lazy-load faster-whisper. Downloads the base.en model once (~150 MB)."""
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel
        _MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _MODEL


def transcribe_audio(path: str, progress=None) -> str:
    segments, info = _model().transcribe(path, beam_size=1, vad_filter=True)
    total = getattr(info, "duration", 0) or 0
    parts = []
    for seg in segments:
        parts.append(seg.text.strip())
        if progress and total:
            progress(min(0.99, seg.end / total))
    return " ".join(p for p in parts if p).strip()


def _vtt_to_text(path: str) -> str:
    lines = []
    for raw in open(path, encoding="utf-8", errors="ignore"):
        line = raw.strip()
        if (not line or "-->" in line or line.startswith(("WEBVTT", "Kind:", "Language:"))
                or line.isdigit()):
            continue
        line = re.sub(r"<[^>]+>", "", line)          # strip inline timing tags
        line = re.sub(r"\s+", " ", line).strip()
        if line and (not lines or lines[-1] != line):  # drop consecutive dupes (rolling captions)
            lines.append(line)
    return " ".join(lines).strip()


def youtube_to_text(url: str, progress=None) -> tuple[str, str]:
    """Returns (title, text). Captions first; falls back to audio + transcription."""
    import yt_dlp
    tmp = tempfile.mkdtemp(prefix="lk_yt_")
    title = "YouTube video"

    # 0) Grab the real title (lightweight, no download).
    try:
        with yt_dlp.YoutubeDL({"quiet": True, "skip_download": True, "no_warnings": True}) as ydl:
            title = ydl.extract_info(url, download=False).get("title") or title
    except Exception:
        pass

    # 1) Try existing / auto captions.
    cap_opts = {
        "skip_download": True, "writesubtitles": True, "writeautomaticsub": True,
        "subtitleslangs": ["en", "en-US", "en-GB", "en.*"], "subtitlesformat": "vtt",
        "outtmpl": os.path.join(tmp, "%(id)s.%(ext)s"), "quiet": True, "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(cap_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = info.get("title", title)
    except Exception:
        info = None
    vtts = [f for f in os.listdir(tmp) if f.endswith(".vtt")]
    if vtts:
        text = _vtt_to_text(os.path.join(tmp, vtts[0]))
        if len(text) > 40:
            return title, text

    # 2) No usable captions → download audio + transcribe locally.
    if progress:
        progress(0.02)
    aud_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(tmp, "audio.%(ext)s"),
        "quiet": True, "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(aud_opts) as ydl:
        i = ydl.extract_info(url, download=True)
        title = i.get("title", title)
    audio = [f for f in os.listdir(tmp) if f.startswith("audio.")]
    if not audio:
        raise RuntimeError("Couldn't get the video's audio or captions.")
    return title, transcribe_audio(os.path.join(tmp, audio[0]), progress)
