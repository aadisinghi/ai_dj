from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from .config import ensure_directories, load_config
from .io_utils import AUDIO_EXTENSIONS, file_sha256, stable_mix_id, write_csv


def scan_audio_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def _audio_metadata(path: Path) -> tuple[float, int, int]:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate), int(info.samplerate), int(info.channels)


def build_manifest(config_path: str | Path = "configs/boundary_detector.yaml") -> Path:
    cfg = load_config(config_path)
    ensure_directories(cfg)

    audio_files = scan_audio_files(cfg.data.input_dir)
    rows: list[dict] = []
    total = len(audio_files)
    train_cut = int(round(total * 0.70))
    val_cut = int(round(total * 0.85))

    for index, path in enumerate(audio_files):
        duration, sr_original, channels = _audio_metadata(path)
        mix_id = stable_mix_id(path)
        if index < train_cut:
            split = "train"
        elif index < val_cut:
            split = "validation"
        else:
            split = "test"

        rows.append({
            "mix_id": mix_id,
            "file_path": str(path),
            "duration_seconds": f"{duration:.6f}",
            "sample_rate_original": sr_original,
            "sample_rate_processed": cfg.audio.sample_rate,
            "channels": channels,
            "file_hash": file_sha256(path),
            "split": split,
            "label_path": str(cfg.labels_dir / f"{mix_id}_boundaries.json"),
            "feature_path": str(cfg.features_dir / f"{mix_id}_features.npz"),
            "stem_dir": str(cfg.stems_dir / "htdemucs" / mix_id),
        })

    manifest_path = cfg.manifests_dir / "mixes.csv"
    write_csv(manifest_path, rows, [
        "mix_id",
        "file_path",
        "duration_seconds",
        "sample_rate_original",
        "sample_rate_processed",
        "channels",
        "file_hash",
        "split",
        "label_path",
        "feature_path",
        "stem_dir",
    ])
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan mixes_by_dj and create a split-by-mix manifest.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    args = parser.parse_args()
    manifest_path = build_manifest(args.config)
    print(f"Manifest written: {manifest_path}")


if __name__ == "__main__":
    main()

