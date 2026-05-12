from __future__ import annotations

import argparse
from pathlib import Path

from .config import ensure_directories, load_config
from .ingest_mixes import build_manifest
from .io_utils import read_csv, read_json, write_csv


def export_review_file(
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
        label_path = Path(row["label_path"])
        if not label_path.exists():
            continue
        payload = read_json(label_path)
        for transition in payload.get("transitions", []):
            rows.append({
                "mix_id": row["mix_id"],
                "source_file": row["file_path"],
                "transition_id": transition.get("transition_id", ""),
                "start_seconds": transition.get("start_seconds", ""),
                "body_start_seconds": transition.get("body_start_seconds", ""),
                "body_end_seconds": transition.get("body_end_seconds", ""),
                "end_seconds": transition.get("end_seconds", ""),
                "confidence": transition.get("confidence", ""),
                "human_status": "unreviewed",
                "corrected_start_seconds": "",
                "corrected_body_start_seconds": "",
                "corrected_body_end_seconds": "",
                "corrected_end_seconds": "",
                "notes": "",
            })

    out_path = cfg.manifests_dir / "transition_review_queue.csv"
    write_csv(out_path, rows, [
        "mix_id",
        "source_file",
        "transition_id",
        "start_seconds",
        "body_start_seconds",
        "body_end_seconds",
        "end_seconds",
        "confidence",
        "human_status",
        "corrected_start_seconds",
        "corrected_body_start_seconds",
        "corrected_body_end_seconds",
        "corrected_end_seconds",
        "notes",
    ])
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export weak labels as a human correction queue.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()
    out = export_review_file(args.config, args.manifest)
    print(f"Review queue written: {out}")


if __name__ == "__main__":
    main()

