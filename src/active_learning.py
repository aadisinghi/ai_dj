from __future__ import annotations

import argparse
from pathlib import Path

from .config import ensure_directories, load_config
from .ingest_mixes import build_manifest
from .io_utils import read_csv, read_json, write_csv
from .evaluate_boundaries import interval_iou


def _best_iou(prediction: dict, candidates: list[dict]) -> float:
    if not candidates:
        return 0.0
    return max(interval_iou(prediction, candidate) for candidate in candidates)


def build_active_learning_queue(
    config_path: str | Path = "configs/boundary_detector.yaml",
    manifest_path: str | Path | None = None,
) -> Path:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    manifest = Path(manifest_path) if manifest_path else cfg.manifests_dir / "mixes.csv"
    if not manifest.exists():
        manifest = build_manifest(config_path)

    rows = []
    for row in read_csv(manifest):
        pred_path = cfg.data.predictions_dir / f"{row['mix_id']}_transitions.json"
        weak_path = Path(row["label_path"])
        if not pred_path.exists():
            continue
        pred_payload = read_json(pred_path)
        weak_payload = read_json(weak_path) if weak_path.exists() else {"transitions": []}
        weak_transitions = weak_payload.get("transitions", [])

        for transition in pred_payload.get("transitions", []):
            confidence = float(transition.get("confidence", 0.0))
            disagreement = 1.0 - _best_iou(transition, weak_transitions)
            ambiguity = 1.0 - abs(confidence - 0.5) * 2.0
            priority = confidence * 0.35 + disagreement * 0.40 + max(0.0, ambiguity) * 0.25
            if confidence >= 0.85:
                reason = "high_confidence_new_detection"
            elif disagreement >= 0.65:
                reason = "model_weak_disagreement"
            elif ambiguity >= 0.60:
                reason = "low_confidence_ambiguous_region"
            else:
                reason = "routine_review"

            rows.append({
                "priority": f"{priority:.4f}",
                "reason": reason,
                "mix_id": row["mix_id"],
                "source_file": row["file_path"],
                "transition_id": transition.get("transition_id", ""),
                "start_seconds": transition.get("start_seconds", ""),
                "body_start_seconds": transition.get("body_start_seconds", ""),
                "body_end_seconds": transition.get("body_end_seconds", ""),
                "end_seconds": transition.get("end_seconds", ""),
                "confidence": transition.get("confidence", ""),
                "human_status": "unreviewed",
                "notes": "",
            })

    rows.sort(key=lambda item: float(item["priority"]), reverse=True)
    out = cfg.manifests_dir / "active_learning_queue.csv"
    write_csv(out, rows, [
        "priority",
        "reason",
        "mix_id",
        "source_file",
        "transition_id",
        "start_seconds",
        "body_start_seconds",
        "body_end_seconds",
        "end_seconds",
        "confidence",
        "human_status",
        "notes",
    ])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prioritize predicted transitions for human review.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()
    out = build_active_learning_queue(args.config, args.manifest)
    print(f"Active-learning queue written: {out}")


if __name__ == "__main__":
    main()

