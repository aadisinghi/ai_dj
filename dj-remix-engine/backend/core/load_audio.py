import librosa
import numpy as np
import soundfile as sf
from pathlib import Path


def load_and_normalize_audio(filepath, target_sr: int = 44100, normalize: bool = True) -> tuple:
    """
    Load an audio file and return (y_stereo, y_mono, sr).
    y_stereo : (2, N) float32  — used for rendering
    y_mono   : (N,)   float32  — used for analysis
    """
    y, sr = librosa.load(str(filepath), sr=target_sr, mono=False)
    y_stereo = np.stack([y, y]) if y.ndim == 1 else y
    y_stereo = y_stereo.astype(np.float32)
    y_mono   = librosa.to_mono(y_stereo).astype(np.float32)

    if normalize:
        peak = float(np.max(np.abs(y_stereo)))
        if peak > 1e-8:
            y_stereo = y_stereo / peak
            y_mono   = y_mono   / (float(np.max(np.abs(y_mono))) + 1e-8)

    return y_stereo, y_mono, sr


def save_audio(y: np.ndarray, sr: int, out_path) -> None:
    """Write a (2, N) or (N,) float32 array to a WAV file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = y.T if y.ndim == 2 else y
    sf.write(str(out_path), data.astype(np.float32), sr, subtype="FLOAT")
