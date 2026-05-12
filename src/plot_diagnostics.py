from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import ensure_directories, load_config
from .io_utils import read_json, write_json


def export_preview_audio(
    source_file: str | Path,
    out_path: Path,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int,
    pad_seconds: float = 30.0,
) -> Path:
    y, sr = librosa.load(
        str(source_file),
        sr=sample_rate,
        mono=False,
        offset=max(0.0, start_seconds - pad_seconds),
        duration=max(1.0, end_seconds - start_seconds + 2 * pad_seconds),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = y.T if y.ndim == 2 else y
    sf.write(str(out_path), data.astype(np.float32), sr)
    return out_path


def _find_feature(engineered: np.ndarray, names: np.ndarray, name: str) -> np.ndarray:
    matches = np.where(names == name)[0]
    if len(matches) == 0:
        return np.zeros(engineered.shape[0], dtype=np.float32)
    return engineered[:, int(matches[0])]


def plot_mix_diagnostics(feature_path: str | Path, prediction_path: str | Path, reports_dir: str | Path) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        fallback = Path(reports_dir) / f"{Path(prediction_path).stem}_diagnostics_unavailable.json"
        write_json(fallback, {
            "prediction_path": str(prediction_path),
            "reason": "matplotlib is not installed; install matplotlib to generate PNG diagnostics.",
        })
        return [fallback]

    feature_path = Path(feature_path)
    prediction_path = Path(prediction_path)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    bundle = np.load(feature_path, allow_pickle=True)
    payload = read_json(prediction_path)
    times = bundle["times"]
    log_mel = bundle["log_mel_mix"]
    engineered = bundle["engineered"]
    names = bundle["engineered_names"]
    rms = _find_feature(engineered, names, "rms")
    onset = _find_feature(engineered, names, "onset_strength")
    chroma_novelty = _find_feature(engineered, names, "chroma_novelty")
    bass_ratio = _find_feature(engineered, names, "bass_ratio")
    drums_ratio = _find_feature(engineered, names, "drums_ratio")
    vocal_ratio = _find_feature(engineered, names, "vocals_ratio")

    out_paths = []
    fig, axes = plt.subplots(5, 1, figsize=(18, 11), sharex=True)
    extent = [float(times[0]) if len(times) else 0.0, float(times[-1]) if len(times) else 0.0, 0, log_mel.shape[0]]
    axes[0].imshow(log_mel, aspect="auto", origin="lower", extent=extent, cmap="magma")
    axes[0].set_ylabel("log-mel")
    axes[1].plot(times, rms, label="RMS")
    axes[1].plot(times, onset, label="onset", alpha=0.8)
    axes[1].legend(loc="upper right")
    axes[2].plot(times, bass_ratio, label="bass")
    axes[2].plot(times, drums_ratio, label="drums")
    axes[2].plot(times, vocal_ratio, label="vocals")
    axes[2].legend(loc="upper right")
    axes[3].plot(times, chroma_novelty, label="chroma novelty")
    axes[3].legend(loc="upper right")

    axes[4].set_ylim(0, 1)
    axes[4].set_ylabel("boundaries")
    for transition in payload.get("transitions", []):
        start = float(transition["start_seconds"])
        body_start = float(transition["body_start_seconds"])
        body_end = float(transition["body_end_seconds"])
        end = float(transition["end_seconds"])
        axes[4].axvspan(start, body_start, color="tab:orange", alpha=0.35)
        axes[4].axvspan(body_start, body_end, color="tab:red", alpha=0.28)
        axes[4].axvspan(body_end, end, color="tab:green", alpha=0.30)
        for boundary in (start, body_start, body_end, end):
            axes[4].axvline(boundary, color="black", linewidth=0.8, alpha=0.7)
    axes[4].set_xlabel("seconds")
    fig.suptitle(payload.get("mix_id", feature_path.stem))
    fig.tight_layout()
    out = reports_dir / f"{payload.get('mix_id', feature_path.stem)}_timeline.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    out_paths.append(out)
    return out_paths


def export_previews_for_prediction(
    prediction_path: str | Path,
    sample_rate: int,
    reports_dir: str | Path,
) -> list[Path]:
    payload = read_json(Path(prediction_path))
    preview_dir = Path(reports_dir) / "previews"
    out_paths = []
    for transition in payload.get("transitions", []):
        out_paths.append(export_preview_audio(
            payload["source_file"],
            preview_dir / f"{transition['transition_id']}_preview.wav",
            float(transition["start_seconds"]),
            float(transition["end_seconds"]),
            sample_rate,
        ))
    return out_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate transition diagnostic plots and preview clips.")
    parser.add_argument("feature_path")
    parser.add_argument("prediction_path")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_directories(cfg)
    paths = plot_mix_diagnostics(args.feature_path, args.prediction_path, cfg.data.reports_dir)
    paths.extend(export_previews_for_prediction(args.prediction_path, cfg.audio.sample_rate, cfg.data.reports_dir))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()

