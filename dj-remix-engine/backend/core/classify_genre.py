"""
Music genre/style classification using LAION CLAP
(Contrastive Language-Audio Pre-training — arxiv.org/abs/2211.06687).

LAION is the research organisation behind LAION-400M, LAION-5B, and OpenCLIP.
The model `laion/larger_clap_music_and_speech` (194M params) is trained on
630k+ music + speech audio clips paired with natural-language descriptions.

We use it two ways:
  1. Zero-shot genre label   — classify against descriptive text prompts
  2. Audio embedding          — 512-d vector for pairwise style similarity

Style similarity is added to the pair-scoring function so the DJ set builder
avoids pairing songs from incompatible stylistic worlds (e.g. classic Bollywood
with house music).
"""

import os
import json as _json
import numpy as np
import soundfile as sf
import librosa
import torch
from pathlib import Path

os.environ.setdefault("SSL_CERT_FILE", __import__("certifi").where())

from transformers import ClapModel, ClapProcessor

# ---------------------------------------------------------------------------
# Genre taxonomy
# ---------------------------------------------------------------------------

# Each key is a short label; value is the natural-language prompt sent to CLAP.
# Prompts are intentionally descriptive so the model can make nuanced decisions.
_CONFIG_PATH = Path(__file__).parent.parent / "genre_config.json"


def _load_config() -> tuple[dict, list]:
    """Load genre labels and compatible groups from genre_config.json."""
    with open(_CONFIG_PATH) as f:
        cfg = _json.load(f)
    labels = cfg["genre_labels"]
    groups = [set(g) for g in cfg["compatible_groups"]]
    return labels, groups


# Loaded once at import time; edit genre_config.json and restart to update.
GENRE_LABELS, COMPATIBLE_GROUPS = _load_config()

_CLAP_RATE = 48_000   # CLAP expects 48 kHz
_CLIP_SECS = 30       # seconds of audio used for classification (first 30s)

# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------

_model_cache: dict = {}


def load_clap() -> tuple:
    """
    Load LAION CLAP model and processor, caching in-process.
    Model: laion/larger_clap_music_and_speech (194M params, ~740 MB on disk).
    """
    if "model" not in _model_cache:
        print("[clap] Loading laion/larger_clap_music_and_speech ...")
        processor = ClapProcessor.from_pretrained("laion/larger_clap_music_and_speech")
        model     = ClapModel.from_pretrained("laion/larger_clap_music_and_speech")
        model.eval()
        _model_cache["model"]     = model
        _model_cache["processor"] = processor
        print("[clap] Model ready.")
    return _model_cache["model"], _model_cache["processor"]


# ---------------------------------------------------------------------------
# Audio embedding
# ---------------------------------------------------------------------------

def _load_clip(filepath, clip_secs: int = _CLIP_SECS) -> np.ndarray:
    """Load audio, convert to mono 48 kHz, clip to clip_secs seconds."""
    audio, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
    audio_mono = np.mean(audio, axis=1)
    if sr != _CLAP_RATE:
        audio_mono = librosa.resample(audio_mono, orig_sr=sr, target_sr=_CLAP_RATE)
    return audio_mono[:_CLAP_RATE * clip_secs]


def get_audio_embedding(filepath, model: ClapModel, processor: ClapProcessor) -> np.ndarray:
    """
    Return a normalised 512-dimensional CLAP audio embedding for the given file.
    Used for pairwise style-similarity scoring between songs.
    Uses a minimal dummy text label to trigger the full CLAP forward pass
    and extracts only the audio_embeds projection (not the text side).
    """
    audio = _load_clip(filepath)
    # Single dummy label — only the audio_embeds are used; text is discarded
    inputs = processor(
        text=["music"],
        audio=audio,
        return_tensors="pt",
        padding=True,
        sampling_rate=_CLAP_RATE,
    )
    with torch.no_grad():
        out = model(**inputs)
    v = out.audio_embeds[0].cpu().numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)   # L2-normalised → cosine sim = dot product


def style_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Cosine similarity between two normalised CLAP embeddings (0–1)."""
    return float(np.clip(np.dot(emb_a, emb_b), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Zero-shot genre classification
# ---------------------------------------------------------------------------

def classify_genre(
    filepath,
    model: ClapModel,
    processor: ClapProcessor,
    top_k: int = 2,
) -> list[tuple[str, float]]:
    """
    Classify the audio file against GENRE_LABELS using zero-shot CLAP.
    Returns a list of (short_label, confidence) tuples sorted descending.
    """
    audio  = _load_clip(filepath)
    labels = list(GENRE_LABELS.values())
    keys   = list(GENRE_LABELS.keys())

    inputs = processor(
        text=labels,
        audio=audio,
        return_tensors="pt",
        padding=True,
        sampling_rate=_CLAP_RATE,
    )
    with torch.no_grad():
        out = model(**inputs)

    probs = out.logits_per_audio.softmax(dim=-1)[0].cpu().numpy()
    ranked = sorted(zip(keys, probs.tolist()), key=lambda x: -x[1])
    return ranked[:top_k]


def primary_genre(filepath, model, processor) -> str:
    """Return just the top genre key for a file."""
    return classify_genre(filepath, model, processor, top_k=1)[0][0]


# ---------------------------------------------------------------------------
# Compatibility check
# ---------------------------------------------------------------------------

def genres_compatible(genre_a: str, genre_b: str) -> bool:
    """
    True if the two genre keys belong to any shared compatible group.
    Used as a hard filter before pair scoring.
    """
    for group in COMPATIBLE_GROUPS:
        if genre_a in group and genre_b in group:
            return True
    return False
