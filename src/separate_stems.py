from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .config import ensure_directories, load_config
from .ingest_mixes import build_manifest
from .io_utils import read_csv


STEM_NAMES = ("drums", "bass", "vocals", "other")


def _load_audio_stereo(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.T
    if wav.shape[0] == 1:
        wav = np.concatenate([wav, wav], axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]

    if file_sr != target_sr:
        from math import gcd
        from scipy.signal import resample_poly

        factor = gcd(target_sr, file_sr)
        wav = np.stack([
            resample_poly(wav[ch], target_sr // factor, file_sr // factor).astype(np.float32)
            for ch in range(wav.shape[0])
        ])
    return wav.astype(np.float32), target_sr


def separate_mix(input_path: Path, stem_dir: Path, model_name: str = "htdemucs") -> Path:
    if all((stem_dir / f"{stem}.wav").exists() for stem in STEM_NAMES):
        return stem_dir

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    stem_dir.mkdir(parents=True, exist_ok=True)
    model = get_model(model_name)
    model.eval()
    wav, sr = _load_audio_stereo(input_path, model.samplerate)

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        sources = apply_model(
            model,
            torch.from_numpy(wav).unsqueeze(0),
            device=device,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=True,
        )[0]

    by_name = {name: sources[idx].cpu().numpy().astype(np.float32) for idx, name in enumerate(model.sources)}
    for stem in STEM_NAMES:
        if stem not in by_name:
            raise RuntimeError(f"Demucs model did not produce required stem '{stem}'. Sources: {model.sources}")
        sf.write(str(stem_dir / f"{stem}.wav"), by_name[stem].T, sr, subtype="FLOAT")
    return stem_dir


def separate_from_manifest(
    config_path: str | Path = "configs/boundary_detector.yaml",
    manifest_path: str | Path | None = None,
    limit: int | None = None,
) -> None:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    manifest = Path(manifest_path) if manifest_path else cfg.manifests_dir / "mixes.csv"
    if not manifest.exists():
        manifest = build_manifest(config_path)

    rows = read_csv(manifest)
    if limit is not None:
        rows = rows[:limit]
    for row in rows:
        input_path = Path(row["file_path"])
        stem_dir = Path(row["stem_dir"])
        print(f"[demucs] {row['mix_id']} -> {stem_dir}")
        separate_mix(input_path, stem_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate long DJ mixes into Demucs stems.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    separate_from_manifest(args.config, args.manifest, args.limit)


if __name__ == "__main__":
    main()

