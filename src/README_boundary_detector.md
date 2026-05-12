# Transition Boundary Detector

This is a new, standalone architecture for long-form DJ mix boundary detection.
It does not modify the existing `dj-remix-engine/backend` transition renderer.

## Pipeline

Run commands from the repository root:

```bash
.venv/bin/python -m src.ingest_mixes --config configs/boundary_detector.yaml
.venv/bin/python -m src.extract_features --config configs/boundary_detector.yaml
.venv/bin/python -m src.weak_label_transitions --config configs/boundary_detector.yaml
.venv/bin/python -m src.review_export --config configs/boundary_detector.yaml
.venv/bin/python -m src.predict_boundaries --config configs/boundary_detector.yaml --weak-fallback
.venv/bin/python -m src.evaluate_boundaries --config configs/boundary_detector.yaml
```

Run Demucs before feature extraction, or inline during feature extraction:

```bash
.venv/bin/python -m src.separate_stems --config configs/boundary_detector.yaml --limit 1
.venv/bin/python -m src.extract_features --config configs/boundary_detector.yaml --with-demucs
```

Train after human-reviewed labels are available:

```bash
.venv/bin/python -m src.train_boundary_detector --config configs/boundary_detector.yaml
.venv/bin/python -m src.predict_boundaries --config configs/boundary_detector.yaml --checkpoint data/models/boundary_detector_v001.pt
```

## Lyrics Sidecar Features

The feature extractor can use timestamped lyric/transcript files when they exist in:

```text
data/processed/lyrics/
```

Supported sidecar names are either the `mix_id` from `mixes.csv` or the source audio stem, with `.json`, `.lrc`, or `.srt`.

JSON format:

```json
{
  "segments": [
    {"start": 12.4, "end": 18.2, "text": "example lyric line"},
    {"start": 18.2, "end": 24.0, "text": "दिल example language switch"}
  ]
}
```

When present, lyrics add frame-level features for lyric density, language switches, vibe changes, and a combined semantic transition score. These features help the weak labeler and the temporal model treat language/vibe changes as supporting evidence for a transition, while still requiring audio evidence from chroma, rhythm, energy, and stems.

## Outputs

- `data/processed/manifests/mixes.csv`
- `data/processed/features/*_features.npz`
- `data/processed/labels/*_boundaries.json`
- `data/processed/manifests/transition_review_queue.csv`
- `data/processed/manifests/active_learning_queue.csv`
- `data/predictions/*_transitions.json`
- `data/predictions/*_transitions.csv`
- `reports/previews/*_preview.wav`
- `reports/boundary_detector_eval.json`

Feature bundles are `.npz` so the runnable core does not require pandas/pyarrow.
Install the optional packages in `requirements-boundary-detector.txt` for richer plots and table export.
