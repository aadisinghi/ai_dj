from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .config import load_config
from .io_utils import read_csv, read_json, write_json
from .postprocess_boundaries import labels_from_transitions


def interval_iou(a: dict, b: dict) -> float:
    a0, a1 = float(a["start_seconds"]), float(a["end_seconds"])
    b0, b1 = float(b["start_seconds"]), float(b["end_seconds"])
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def _boundary_error(pred: dict, truth: dict) -> float:
    keys = ("start_seconds", "body_start_seconds", "body_end_seconds", "end_seconds")
    errors = [abs(float(pred[key]) - float(truth[key])) for key in keys if key in pred and key in truth]
    return float(np.mean(errors)) if errors else float("inf")


def match_events(predicted: list[dict], truth: list[dict], tolerance: float, iou_threshold: float) -> tuple[int, int, int, list[float]]:
    used_truth: set[int] = set()
    tp = 0
    errors: list[float] = []
    for pred in sorted(predicted, key=lambda item: item.get("confidence", 0), reverse=True):
        best_idx = None
        best_score = -1.0
        for idx, gt in enumerate(truth):
            if idx in used_truth:
                continue
            iou = interval_iou(pred, gt)
            err = _boundary_error(pred, gt)
            if iou >= iou_threshold and err <= tolerance and iou > best_score:
                best_idx = idx
                best_score = iou
        if best_idx is not None:
            used_truth.add(best_idx)
            tp += 1
            errors.append(_boundary_error(pred, truth[best_idx]))
    fp = len(predicted) - tp
    fn = len(truth) - tp
    return tp, fp, fn, errors


def event_metrics(
    predicted: list[dict],
    truth: list[dict],
    duration_seconds: float,
    tolerances: tuple[float, ...],
    iou_thresholds: tuple[float, ...],
) -> dict:
    report = {}
    hours = max(duration_seconds / 3600.0, 1e-8)
    for tolerance in tolerances:
        for iou_threshold in iou_thresholds:
            tp, fp, fn, errors = match_events(predicted, truth, tolerance, iou_threshold)
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)
            key = f"tol_{int(tolerance)}s_iou_{iou_threshold:.2f}"
            report[key] = {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "event_precision": precision,
                "event_recall": recall,
                "event_f1": f1,
                "mean_absolute_boundary_error_seconds": float(np.mean(errors)) if errors else None,
                "false_positives_per_hour": fp / hours,
                "missed_transitions_per_hour": fn / hours,
                "missed_transition_rate": fn / max(len(truth), 1),
            }
    return report


def frame_metrics(pred_labels: np.ndarray, true_labels: np.ndarray) -> dict:
    n = min(len(pred_labels), len(true_labels))
    if n == 0:
        return {}
    pred = pred_labels[:n]
    truth = true_labels[:n]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth,
        pred,
        labels=[0, 1, 2, 3],
        zero_division=0,
    )
    return {
        "frame_macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "transition_class_f1": float(f1_score(truth > 0, pred > 0, zero_division=0)),
        "per_class": {
            str(idx): {
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
            for idx in range(4)
        },
    }


def evaluate_prediction_payload(pred_payload: dict, truth_payload: dict, cfg) -> dict:
    duration = float(truth_payload.get("duration_seconds", pred_payload.get("duration_seconds", 0.0)))
    events = event_metrics(
        pred_payload.get("transitions", []),
        truth_payload.get("transitions", []),
        duration,
        cfg.evaluation.boundary_tolerances_seconds,
        cfg.evaluation.event_iou_thresholds,
    )
    return {
        "mix_id": truth_payload.get("mix_id", pred_payload.get("mix_id", "")),
        "duration_seconds": duration,
        "event_metrics": events,
    }


def evaluate_manifest(
    config_path: str | Path = "configs/boundary_detector.yaml",
    manifest_path: str | Path | None = None,
    predictions_dir: str | Path | None = None,
) -> dict:
    cfg = load_config(config_path)
    manifest = Path(manifest_path) if manifest_path else cfg.manifests_dir / "mixes.csv"
    pred_dir = Path(predictions_dir) if predictions_dir else cfg.data.predictions_dir
    reports = []
    for row in read_csv(manifest):
        pred_path = pred_dir / f"{row['mix_id']}_transitions.json"
        truth_path = Path(row["label_path"])
        if not pred_path.exists() or not truth_path.exists():
            continue
        reports.append(evaluate_prediction_payload(read_json(pred_path), read_json(truth_path), cfg))

    aggregate = {
        "mix_count": len(reports),
        "mixes": reports,
    }
    all_event_f1 = []
    all_fp_hour = []
    for report in reports:
        standard = report["event_metrics"].get("tol_5s_iou_0.30")
        if standard:
            all_event_f1.append(standard["event_f1"])
            all_fp_hour.append(standard["false_positives_per_hour"])
    aggregate["summary"] = {
        "mean_event_f1_tol_5s_iou_0.30": float(np.mean(all_event_f1)) if all_event_f1 else None,
        "mean_false_positives_per_hour_tol_5s_iou_0.30": float(np.mean(all_fp_hour)) if all_fp_hour else None,
    }
    out = cfg.data.reports_dir / "boundary_detector_eval.json"
    write_json(out, aggregate)
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predicted transition events against labels.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--predictions-dir", default=None)
    args = parser.parse_args()
    report = evaluate_manifest(args.config, args.manifest, args.predictions_dir)
    print(report["summary"])


if __name__ == "__main__":
    main()

