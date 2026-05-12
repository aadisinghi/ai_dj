from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import BoundaryDetectorConfig


@dataclass(frozen=True)
class LyricSegment:
    start: float
    end: float
    text: str


ENERGY_WORDS = {
    "dance", "party", "club", "jump", "move", "fire", "tonight", "beat", "bass",
    "nach", "nacha", "bhangra", "jhoom", "dhol", "disco", "drop",
}
ROMANCE_WORDS = {
    "love", "heart", "baby", "kiss", "miss", "girl", "boy", "yaar", "dil",
    "ishq", "pyaar", "sajan", "mahiyan", "channa",
}
SAD_WORDS = {
    "cry", "tears", "alone", "broken", "pain", "sad", "goodbye", "door",
    "tanha", "judai", "dard", "yaad",
}
AGGRESSIVE_WORDS = {
    "fight", "kill", "gun", "blood", "danger", "bad", "criminal", "war",
    "gang", "hard", "rage",
}


def find_transcript_path(mix_id: str, source_file: str | Path, cfg: BoundaryDetectorConfig) -> Path | None:
    source = Path(source_file)
    candidates = [mix_id, source.stem]
    for stem in candidates:
        for ext in cfg.lyrics.accepted_formats:
            path = cfg.lyrics.transcript_dir / f"{stem}.{ext.lstrip('.')}"
            if path.exists():
                return path
    return None


def _parse_timecode(text: str) -> float:
    text = text.strip().replace(",", ".")
    parts = text.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    return float(text)


def _parse_json(path: Path) -> list[LyricSegment]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_segments = payload.get("segments", payload if isinstance(payload, list) else [])
    segments = []
    for item in raw_segments:
        if not isinstance(item, dict):
            continue
        start = float(item.get("start", item.get("start_seconds", 0.0)))
        end = float(item.get("end", item.get("end_seconds", start + 2.0)))
        text = str(item.get("text", item.get("lyric", ""))).strip()
        if text:
            segments.append(LyricSegment(start, max(end, start + 0.25), text))
    return segments


def _parse_lrc(path: Path) -> list[LyricSegment]:
    timed: list[tuple[float, str]] = []
    pattern = re.compile(r"\[(\d+:\d+(?:\.\d+)?)\](.*)")
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.match(line.strip())
        if match and match.group(2).strip():
            timed.append((_parse_timecode(match.group(1)), match.group(2).strip()))
    segments = []
    for idx, (start, text) in enumerate(timed):
        end = timed[idx + 1][0] if idx + 1 < len(timed) else start + 4.0
        segments.append(LyricSegment(start, max(end, start + 0.25), text))
    return segments


def _parse_srt(path: Path) -> list[LyricSegment]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", text.strip())
    segments = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        timing = next((line for line in lines if "-->" in line), "")
        if not timing:
            continue
        start_text, end_text = [part.strip() for part in timing.split("-->", 1)]
        lyric_lines = [line for line in lines if line != timing and not line.isdigit()]
        lyric_text = " ".join(lyric_lines).strip()
        if lyric_text:
            segments.append(LyricSegment(_parse_timecode(start_text), _parse_timecode(end_text), lyric_text))
    return segments


def load_lyric_segments(path: Path) -> list[LyricSegment]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return _parse_json(path)
    if suffix == ".lrc":
        return _parse_lrc(path)
    if suffix == ".srt":
        return _parse_srt(path)
    return []


def detect_language_bucket(text: str) -> str:
    counts = {
        "latin": 0,
        "devanagari": 0,
        "arabic": 0,
        "cjk": 0,
        "other": 0,
    }
    for char in text:
        code = ord(char)
        if char.isascii() and char.isalpha():
            counts["latin"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0600 <= code <= 0x06FF:
            counts["arabic"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            counts["cjk"] += 1
        elif char.isalpha():
            counts["other"] += 1
    if sum(counts.values()) == 0:
        return "unknown"
    return max(counts, key=counts.get)


def vibe_vector(text: str) -> np.ndarray:
    words = re.findall(r"[A-Za-z\u0900-\u097F']+", text.lower())
    if not words:
        return np.zeros(4, dtype=np.float32)
    buckets = [
        sum(word in ENERGY_WORDS for word in words),
        sum(word in ROMANCE_WORDS for word in words),
        sum(word in SAD_WORDS for word in words),
        sum(word in AGGRESSIVE_WORDS for word in words),
    ]
    vec = np.asarray(buckets, dtype=np.float32)
    return vec / max(float(np.sum(vec)), 1.0)


def lyrics_features_for_times(
    mix_id: str,
    source_file: str | Path,
    times: np.ndarray,
    cfg: BoundaryDetectorConfig,
) -> tuple[dict[str, np.ndarray], dict]:
    frames = len(times)
    zero = np.zeros(frames, dtype=np.float32)
    transcript_path = find_transcript_path(mix_id, source_file, cfg)
    if transcript_path is None:
        return {
            "lyrics_density": zero.copy(),
            "lyrics_language_switch": zero.copy(),
            "lyrics_vibe_change": zero.copy(),
            "lyrics_semantic_transition_score": zero.copy(),
        }, {"has_lyrics": False, "transcript_path": None}

    segments = load_lyric_segments(transcript_path)
    language_ids = np.full(frames, -1, dtype=np.int32)
    vibe = np.zeros((frames, 4), dtype=np.float32)
    density = np.zeros(frames, dtype=np.float32)
    language_map: dict[str, int] = {}

    for segment in segments:
        mask = (times >= segment.start) & (times < segment.end)
        if not np.any(mask):
            continue
        language = detect_language_bucket(segment.text)
        language_map.setdefault(language, len(language_map))
        language_ids[mask] = language_map[language]
        vibe[mask] = vibe_vector(segment.text)
        density[mask] = min(len(segment.text.split()) / max(segment.end - segment.start, 0.25) / 6.0, 1.0)

    language_switch = np.zeros(frames, dtype=np.float32)
    valid = language_ids >= 0
    for idx in range(1, frames):
        if valid[idx] and valid[idx - 1] and language_ids[idx] != language_ids[idx - 1]:
            language_switch[idx] = 1.0

    vibe_change = np.zeros(frames, dtype=np.float32)
    if frames > 1:
        vibe_change[1:] = np.linalg.norm(np.diff(vibe, axis=0), axis=1)
        scale = float(np.percentile(vibe_change, 95))
        if scale > 1e-8:
            vibe_change = np.clip(vibe_change / scale, 0.0, 1.0)

    semantic = (
        language_switch * cfg.lyrics.language_switch_weight
        + vibe_change * cfg.lyrics.vibe_change_weight
    ) * np.clip(0.25 + density * 0.75, 0.0, 1.0)

    return {
        "lyrics_density": density.astype(np.float32),
        "lyrics_language_switch": language_switch.astype(np.float32),
        "lyrics_vibe_change": vibe_change.astype(np.float32),
        "lyrics_semantic_transition_score": semantic.astype(np.float32),
    }, {
        "has_lyrics": True,
        "transcript_path": str(transcript_path),
        "segment_count": len(segments),
        "languages": sorted(language_map.keys()),
    }

