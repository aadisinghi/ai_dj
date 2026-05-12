from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .config import ensure_directories, load_config
from .ingest_mixes import build_manifest
from .io_utils import read_csv, write_json
from .postprocess_boundaries import labels_from_transitions, write_prediction_outputs


def _feature_index(names: np.ndarray, name: str) -> int | None:
    matches = np.where(names == name)[0]
    return int(matches[0]) if len(matches) else None


def _get_feature(engineered: np.ndarray, names: np.ndarray, name: str) -> np.ndarray:
    idx = _feature_index(names, name)
    if idx is None:
        return np.zeros(engineered.shape[0], dtype=np.float32)
    return engineered[:, idx].astype(np.float32)


def _scale01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    lo, hi = float(np.percentile(values, 5)), float(np.percentile(values, 95))
    return np.clip((values - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


def weak_transition_probabilities(feature_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    bundle = np.load(feature_path, allow_pickle=True)
    times = bundle["times"].astype(np.float32)
    engineered = bundle["engineered"].astype(np.float32)
    names = bundle["engineered_names"]

    chroma_novelty = _scale01(_get_feature(engineered, names, "chroma_novelty"))
    spectral_flux = _scale01(_get_feature(engineered, names, "spectral_flux"))
    onset = _scale01(_get_feature(engineered, names, "onset_strength"))
    rms = _scale01(_get_feature(engineered, names, "rms"))
    bass_ratio = _get_feature(engineered, names, "bass_ratio")
    drums_ratio = _get_feature(engineered, names, "drums_ratio")
    vocals_ratio = _get_feature(engineered, names, "vocals_ratio")
    bass_delta = np.abs(_get_feature(engineered, names, "bass_ratio_delta1"))
    drums_delta = np.abs(_get_feature(engineered, names, "drums_ratio_delta1"))
    vocals_delta = np.abs(_get_feature(engineered, names, "vocals_ratio_delta1"))
    stem_shift = _scale01(bass_delta * 0.45 + drums_delta * 0.35 + vocals_delta * 0.20)
    lyric_semantic = _scale01(_get_feature(engineered, names, "lyrics_semantic_transition_score"))
    language_switch = _get_feature(engineered, names, "lyrics_language_switch")
    vibe_change = _scale01(_get_feature(engineered, names, "lyrics_vibe_change"))

    bass_stability = 1.0 - _scale01(_get_feature(engineered, names, "bass_ratio_std_16s"))
    drum_stability = 1.0 - _scale01(_get_feature(engineered, names, "drums_ratio_std_16s"))
    chroma_stability = 1.0 - _scale01(_get_feature(engineered, names, "chroma_novelty_std_16s"))
    instability = np.clip(1.0 - (bass_stability + drum_stability + chroma_stability) / 3.0, 0.0, 1.0)

    energy_smoothness = 1.0 - _scale01(np.abs(_get_feature(engineered, names, "rms_delta1")))
    score = (
        chroma_novelty * 0.24
        + spectral_flux * 0.18
        + stem_shift * 0.24
        + instability * 0.13
        + onset * 0.08
        + lyric_semantic * 0.13
    ) * np.clip(0.35 + energy_smoothness * 0.65, 0.0, 1.0)

    score = _scale01(score)
    probs = np.zeros((len(times), 4), dtype=np.float32)
    probs[:, 0] = 1.0 - score
    probs[:, 1] = score * 0.20
    probs[:, 2] = score * 0.60
    probs[:, 3] = score * 0.20

    diagnostics = {
        "mean_score": float(np.mean(score)),
        "p85_score": float(np.percentile(score, 85)),
        "p95_score": float(np.percentile(score, 95)),
        "has_real_stem_ratios": bool(np.max(np.abs(bass_ratio) + np.abs(drums_ratio) + np.abs(vocals_ratio)) > 1e-6),
        "has_lyrics_features": bool(np.max(lyric_semantic) > 1e-6),
        "lyrics_language_switch_frames": int(np.sum(language_switch > 0.0)),
        "lyrics_vibe_change_p95": float(np.percentile(vibe_change, 95)),
        "notes": [
            "Weak labels combine sustained chroma novelty, spectral flux, stem ratio shifts, lyrics language/vibe changes, multi-scale instability, and smooth energy.",
            "Use these labels as annotation candidates, not final ground truth.",
        ],
    }
    return times, probs, diagnostics


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    width = max(1, int(width))
    if width <= 1:
        return values.astype(np.float32)
    kernel = np.ones(width, dtype=np.float32) / float(width)
    return np.convolve(values, kernel, mode="same").astype(np.float32)


def _peak_anchored_transitions(
    mix_id: str,
    source_file: str,
    duration: float,
    times: np.ndarray,
    probs: np.ndarray,
    cfg,
) -> list[dict]:
    fps = 1.0 / float(np.median(np.diff(times))) if len(times) > 1 else cfg.audio.feature_fps
    score = np.sum(probs[:, 1:4], axis=1)
    smooth_width = max(1, int(round(cfg.labels.weak_min_elevated_seconds * fps)))
    smooth_score = _smooth(score, smooth_width)
    threshold = float(np.percentile(smooth_score, cfg.labels.weak_peak_percentile))
    distance = max(1, int(round(cfg.labels.weak_peak_distance_seconds * fps)))
    peaks, props = find_peaks(
        smooth_score,
        height=threshold,
        distance=distance,
        prominence=0.005,
    )

    half_window = cfg.labels.weak_candidate_window_seconds / 2.0
    body_half = max(2.0, min(6.0, cfg.labels.weak_candidate_window_seconds / 6.0))
    transitions = []
    for peak in peaks:
        center = float(times[int(peak)])
        if center < 20.0 or center > duration - 20.0:
            continue
        start = max(0.0, center - half_window)
        end = min(duration, center + half_window)
        if end - start < cfg.labels.weak_min_transition_seconds:
            continue

        confidence = float(np.clip(smooth_score[int(peak)], 0.0, 1.0))
        idx = len(transitions) + 1
        transitions.append({
            "transition_id": f"{mix_id}_t{idx:03d}",
            "start_seconds": round(start, 3),
            "start_timestamp": _format_timestamp(start),
            "body_start_seconds": round(max(start, center - body_half), 3),
            "body_start_timestamp": _format_timestamp(max(start, center - body_half)),
            "body_end_seconds": round(min(end, center + body_half), 3),
            "body_end_timestamp": _format_timestamp(min(end, center + body_half)),
            "end_seconds": round(end, 3),
            "end_timestamp": _format_timestamp(end),
            "confidence": round(confidence, 4),
            "duration_seconds": round(end - start, 3),
        })
    return transitions


def _format_timestamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(seconds, 60.0)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours:02d}:{minutes:02d}:{sec:06.3f}"


def generate_weak_labels_for_row(row: dict, config_path: str | Path = "configs/boundary_detector.yaml") -> Path:
    cfg = load_config(config_path)
    feature_path = Path(row["feature_path"])
    if not feature_path.exists():
        raise FileNotFoundError(f"Missing feature file: {feature_path}")

    times, probs, diagnostics = weak_transition_probabilities(feature_path)
    bundle = np.load(feature_path, allow_pickle=True)
    duration = float(bundle["duration_seconds"])
    source_file = str(bundle["source_file"])

    transitions = _peak_anchored_transitions(row["mix_id"], source_file, duration, times, probs, cfg)
    payload = {
        "mix_id": row["mix_id"],
        "source_file": source_file,
        "duration_seconds": duration,
        "model_version": "weak_rule_based_v001",
        "transitions": transitions,
    }
    labels = labels_from_transitions(times, payload["transitions"])
    payload["frame_labels"] = {
        "fps": cfg.audio.feature_fps,
        "classes": list(cfg.labels.classes),
        "counts": {cfg.labels.classes[idx]: int(np.sum(labels == idx)) for idx in range(len(cfg.labels.classes))},
    }
    payload["weak_label_diagnostics"] = diagnostics
    payload["weak_label_diagnostics"]["candidate_mode"] = "peak_anchored_review_candidates"
    payload["weak_label_diagnostics"]["candidate_count"] = len(transitions)

    label_path = Path(row["label_path"])
    write_json(label_path, payload)
    write_prediction_outputs(cfg.data.predictions_dir / f"{row['mix_id']}_weak_transitions.json", payload)
    return label_path


def generate_from_manifest(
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
        out = generate_weak_labels_for_row(row, config_path)
        print(f"[weak-labels] wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate weak transition boundary labels from temporal features.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    generate_from_manifest(args.config, args.manifest, args.limit)


if __name__ == "__main__":
    main()
