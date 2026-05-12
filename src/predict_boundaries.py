from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import ensure_directories, load_config
from .dataset import load_feature_bundle
from .ingest_mixes import build_manifest
from .io_utils import read_csv, read_json
from .model_boundary_detector import build_model
from .plot_diagnostics import export_previews_for_prediction, plot_mix_diagnostics
from .postprocess_boundaries import probabilities_to_transitions, write_prediction_outputs
from .weak_label_transitions import generate_weak_labels_for_row


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(checkpoint_path: str | Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_model(**checkpoint["model_args"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def predict_feature_file(
    feature_path: str | Path,
    model,
    cfg,
    device: torch.device,
) -> np.ndarray:
    bundle = load_feature_bundle(feature_path)
    mel = np.concatenate([
        bundle["log_mel_mix"][None, :, :],
        bundle["log_mel_stems"],
    ], axis=0).astype(np.float32)
    engineered = bundle["engineered"].astype(np.float32)
    frames = mel.shape[-1]
    window_frames = int(round(cfg.audio.window_seconds * cfg.audio.feature_fps))
    hop_frames = int(round(cfg.audio.hop_seconds * cfg.audio.feature_fps))
    probs_sum = np.zeros((frames, len(cfg.labels.classes)), dtype=np.float32)
    counts = np.zeros(frames, dtype=np.float32)

    starts = list(range(0, max(1, frames - window_frames + 1), max(1, hop_frames)))
    if not starts or starts[-1] + window_frames < frames:
        starts.append(max(0, frames - window_frames))

    with torch.no_grad():
        for start in starts:
            end = min(frames, start + window_frames)
            actual = end - start
            mel_win = mel[:, :, start:end]
            eng_win = engineered[start:end]
            if actual < window_frames:
                pad = window_frames - actual
                mel_win = np.pad(mel_win, ((0, 0), (0, 0), (0, pad)))
                eng_win = np.pad(eng_win, ((0, pad), (0, 0)))
            out = model(
                torch.from_numpy(mel_win[None]).to(device),
                torch.from_numpy(eng_win[None]).to(device),
            )
            probs = torch.softmax(out["frame_logits"], dim=-1)[0, :actual].cpu().numpy()
            probs_sum[start:end] += probs
            counts[start:end] += 1.0
    return probs_sum / np.maximum(counts[:, None], 1e-8)


def predict_from_manifest(
    config_path: str | Path = "configs/boundary_detector.yaml",
    manifest_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    weak_fallback: bool = False,
    diagnostics: bool = True,
) -> None:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    manifest = Path(manifest_path) if manifest_path else cfg.manifests_dir / "mixes.csv"
    if not manifest.exists():
        manifest = build_manifest(config_path)

    model = None
    checkpoint = None
    device = _device()
    if checkpoint_path:
        model, checkpoint = load_checkpoint(checkpoint_path)
        model.to(device)
    elif not weak_fallback:
        raise ValueError("Provide --checkpoint or use --weak-fallback for rule-based bootstrapping predictions.")

    for row in read_csv(manifest):
        feature_path = Path(row["feature_path"])
        if not feature_path.exists():
            print(f"[predict] skipping missing features: {feature_path}")
            continue

        bundle = load_feature_bundle(feature_path)
        times = bundle["times"].astype(np.float32)
        if model is None:
            label_path = generate_weak_labels_for_row(row, config_path)
            payload = read_json(label_path)
            print(f"[predict] weak labels refreshed: {label_path}")
        else:
            probabilities = predict_feature_file(feature_path, model, cfg, device)
            model_version = Path(checkpoint_path).stem if checkpoint_path else "boundary_detector_v001"
            payload = probabilities_to_transitions(
                row["mix_id"],
                str(bundle["source_file"]),
                float(bundle["duration_seconds"]),
                times,
                probabilities,
                cfg,
                model_version=model_version,
            )
        out_path = cfg.data.predictions_dir / f"{row['mix_id']}_transitions.json"
        write_prediction_outputs(out_path, payload)
        print(f"[predict] wrote {out_path}")

        if diagnostics:
            for path in plot_mix_diagnostics(feature_path, out_path, cfg.data.reports_dir):
                print(f"[diagnostics] {path}")
            for path in export_previews_for_prediction(out_path, cfg.audio.sample_rate, cfg.data.reports_dir):
                print(f"[preview] {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict DJ transition boundaries for every mix in the manifest.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--weak-fallback", action="store_true")
    parser.add_argument("--no-diagnostics", action="store_true")
    args = parser.parse_args()
    predict_from_manifest(
        args.config,
        args.manifest,
        args.checkpoint,
        weak_fallback=args.weak_fallback,
        diagnostics=not args.no_diagnostics,
    )


if __name__ == "__main__":
    main()
