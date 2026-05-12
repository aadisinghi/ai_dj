import librosa
import numpy as np

_KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def estimate_key_chroma(y: np.ndarray, sr: int) -> tuple:
    """Return (key_string, chroma_matrix) for the audio signal."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).astype(np.float32)
    return _KEY_NAMES[int(np.argmax(np.mean(chroma, axis=1)))], chroma


def chroma_similarity(chroma_a: np.ndarray, chroma_b: np.ndarray) -> float:
    """Cosine similarity between mean chroma vectors (0–1). Higher = more harmonically compatible."""
    a = np.mean(chroma_a, axis=1).astype(np.float64)
    b = np.mean(chroma_b, axis=1).astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0)) if denom > 1e-10 else 0.0
