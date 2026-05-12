from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import BoundaryDetectorConfig, load_config
from .io_utils import format_timestamp, read_json, write_csv, write_json


def smooth_probabilities(probabilities: np.ndarray, fps: float, smoothing_seconds: float) -> np.ndarray:
    probs = np.asarray(probabilities, dtype=np.float32)
    width = max(1, int(round(fps * smoothing_seconds)))
    if width <= 1:
        return probs
    kernel = np.ones(width, dtype=np.float32) / float(width)
    out = np.zeros_like(probs)
    for idx in range(probs.shape[1]):
        out[:, idx] = np.convolve(probs[:, idx], kernel, mode="same")
    denom = np.maximum(np.sum(out, axis=1, keepdims=True), 1e-8)
    return out / denom


def merge_boolean_regions(mask: np.ndarray, fps: float, merge_gap_seconds: float) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    regions: list[tuple[int, int]] = []
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            regions.append((start, idx))
            start = None
    if start is not None:
        regions.append((start, len(mask)))

    if not regions:
        return []

    max_gap = int(round(merge_gap_seconds * fps))
    merged = [regions[0]]
    for start, end in regions[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= max_gap:
            merged[-1] = (last_start, end)
        else:
            merged.append((start, end))
    return merged


def _region_boundary_from_probs(region_probs: np.ndarray, start_idx: int) -> tuple[int, int]:
    body = region_probs[:, 2]
    if np.max(body) <= 0:
        n = len(region_probs)
        return start_idx + n // 4, start_idx + (3 * n) // 4
    threshold = max(float(np.percentile(body, 55)), float(np.max(body)) * 0.45)
    body_idx = np.where(body >= threshold)[0]
    if len(body_idx) == 0:
        n = len(region_probs)
        return start_idx + n // 4, start_idx + (3 * n) // 4
    if (
        len(body_idx) / max(len(region_probs), 1) > 0.90
        or (int(body_idx[0]) == 0 and int(body_idx[-1]) >= len(region_probs) - 2)
    ):
        n = len(region_probs)
        return start_idx + n // 4, start_idx + (3 * n) // 4
    return start_idx + int(body_idx[0]), start_idx + int(body_idx[-1] + 1)


def probabilities_to_transitions(
    mix_id: str,
    source_file: str,
    duration_seconds: float,
    times: np.ndarray,
    probabilities: np.ndarray,
    cfg: BoundaryDetectorConfig,
    model_version: str = "boundary_detector_v001",
    energy: np.ndarray | None = None,
) -> dict:
    fps = 1.0 / float(np.median(np.diff(times))) if len(times) > 1 else cfg.audio.feature_fps
    probs = smooth_probabilities(probabilities, fps, cfg.postprocessing.smoothing_seconds)
    hard = np.argmax(probs, axis=1)
    transition_prob = np.sum(probs[:, 1:4], axis=1)
    mask = (transition_prob >= cfg.postprocessing.min_confidence) & (hard != 0)
    regions = merge_boolean_regions(mask, fps, cfg.postprocessing.merge_gap_seconds)

    transitions: list[dict] = []
    min_frames = int(round(cfg.postprocessing.min_transition_seconds * fps))
    max_frames = int(round(cfg.postprocessing.max_transition_seconds * fps))
    for start, end in regions:
        if end - start < min_frames:
            continue
        confidence = float(np.mean(transition_prob[start:end]))
        if end - start > max_frames and confidence < cfg.postprocessing.high_confidence_long_transition:
            continue

        if energy is not None and len(energy) >= end:
            local = energy[start:end]
            global_floor = float(np.percentile(energy, 10))
            if float(np.median(local)) < max(global_floor, 1e-8) * 0.75:
                continue

        body_start, body_end = _region_boundary_from_probs(probs[start:end], start)
        start_s = float(times[start])
        body_start_s = float(times[min(body_start, len(times) - 1)])
        body_end_s = float(times[min(max(body_end - 1, body_start), len(times) - 1)])
        end_s = float(times[min(end - 1, len(times) - 1)])

        if not (start_s <= body_start_s <= body_end_s <= end_s):
            body_start_s = start_s + (end_s - start_s) * 0.25
            body_end_s = start_s + (end_s - start_s) * 0.75

        index = len(transitions) + 1
        transitions.append({
            "transition_id": f"{mix_id}_t{index:03d}",
            "start_seconds": round(start_s, 3),
            "start_timestamp": format_timestamp(start_s),
            "body_start_seconds": round(body_start_s, 3),
            "body_start_timestamp": format_timestamp(body_start_s),
            "body_end_seconds": round(body_end_s, 3),
            "body_end_timestamp": format_timestamp(body_end_s),
            "end_seconds": round(end_s, 3),
            "end_timestamp": format_timestamp(end_s),
            "confidence": round(confidence, 4),
            "duration_seconds": round(end_s - start_s, 3),
        })

    return {
        "mix_id": mix_id,
        "source_file": source_file,
        "duration_seconds": float(duration_seconds),
        "model_version": model_version,
        "transitions": transitions,
    }


def labels_from_transitions(times: np.ndarray, transitions: list[dict]) -> np.ndarray:
    labels = np.zeros(len(times), dtype=np.int64)
    for transition in transitions:
        start = float(transition.get("start_seconds", transition.get("start", 0)))
        body_start = float(transition.get("body_start_seconds", transition.get("body_start", start)))
        body_end = float(transition.get("body_end_seconds", transition.get("body_end", body_start)))
        end = float(transition.get("end_seconds", transition.get("end", body_end)))
        labels[(times >= start) & (times < body_start)] = 1
        labels[(times >= body_start) & (times <= body_end)] = 2
        labels[(times > body_end) & (times <= end)] = 3
    return labels


def transitions_to_csv_rows(payload: dict) -> list[dict]:
    rows = []
    for item in payload.get("transitions", []):
        rows.append({
            "mix_id": payload.get("mix_id", ""),
            "transition_id": item.get("transition_id", ""),
            "start_seconds": item.get("start_seconds", ""),
            "body_start_seconds": item.get("body_start_seconds", ""),
            "body_end_seconds": item.get("body_end_seconds", ""),
            "end_seconds": item.get("end_seconds", ""),
            "confidence": item.get("confidence", ""),
            "duration_seconds": item.get("duration_seconds", ""),
        })
    return rows


def write_prediction_outputs(json_path: Path, payload: dict) -> None:
    write_json(json_path, payload)
    write_csv(json_path.with_suffix(".csv"), transitions_to_csv_rows(payload), [
        "mix_id",
        "transition_id",
        "start_seconds",
        "body_start_seconds",
        "body_end_seconds",
        "end_seconds",
        "confidence",
        "duration_seconds",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-process saved probability arrays into transition JSON.")
    parser.add_argument("probabilities_npz", help="NPZ with times, probabilities, mix_id, source_file, duration_seconds.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data = np.load(args.probabilities_npz, allow_pickle=True)
    payload = probabilities_to_transitions(
        str(data["mix_id"]),
        str(data["source_file"]),
        float(data["duration_seconds"]),
        data["times"],
        data["probabilities"],
        cfg,
    )
    out = Path(args.out) if args.out else cfg.data.predictions_dir / f"{payload['mix_id']}_transitions.json"
    write_prediction_outputs(out, payload)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
