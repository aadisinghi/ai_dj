import os
import certifi
import numpy as np
import soundfile as sf
import torch
from pathlib import Path

# Fix macOS Python SSL before any network-touching demucs import
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

from demucs.pretrained import get_model
from demucs.apply import apply_model

_MODEL_NAME = "htdemucs"
_model_cache: dict = {}


def _get_model():
    if _MODEL_NAME not in _model_cache:
        print(f"[demucs] Loading model {_MODEL_NAME} ...")
        m = get_model(_MODEL_NAME)
        m.eval()
        _model_cache[_MODEL_NAME] = m
    return _model_cache[_MODEL_NAME]


def run_demucs(input_path: Path, output_base_dir: Path, model_name: str = _MODEL_NAME) -> Path:
    """
    Separate input_path into drums / bass / other / vocals using the Demucs Python API.
    Skips separation if stems already exist. Returns the directory containing the four WAVs.

    Output layout: output_base_dir / model_name / input_path.stem / {drums,bass,other,vocals}.wav
    """
    input_path     = Path(input_path)
    output_base_dir = Path(output_base_dir)
    stem_dir = output_base_dir / model_name / input_path.stem

    if all((stem_dir / f"{s}.wav").exists() for s in ("drums", "bass", "vocals", "other")):
        print(f"[demucs] Stems already exist, skipping: {stem_dir}")
        return stem_dir

    stem_dir.mkdir(parents=True, exist_ok=True)
    print(f"[demucs] Separating: {input_path.name}")

    model     = _get_model()
    target_sr = model.samplerate

    # Load with soundfile — avoids the torchaudio torchcodec issue on Python 3.14
    wav_np, file_sr = sf.read(str(input_path), dtype="float32", always_2d=True)
    wav_np = wav_np.T  # (channels, samples)

    if wav_np.shape[0] == 1:
        wav_np = np.concatenate([wav_np, wav_np], axis=0)

    if file_sr != target_sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(target_sr, file_sr)
        wav_np = np.stack([
            resample_poly(wav_np[ch], target_sr // g, file_sr // g).astype(np.float32)
            for ch in range(wav_np.shape[0])
        ])

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[demucs] Device: {device}")

    with torch.no_grad():
        sources = apply_model(
            model,
            torch.from_numpy(wav_np).unsqueeze(0),
            device=device, shifts=1, split=True, overlap=0.25, progress=True,
        )

    sources = sources[0]  # (num_sources, channels, samples)
    for i, name in enumerate(model.sources):
        sf.write(str(stem_dir / f"{name}.wav"), sources[i].cpu().numpy().T, target_sr, subtype="FLOAT")

    print(f"[demucs] Saved stems to: {stem_dir}")
    return stem_dir
