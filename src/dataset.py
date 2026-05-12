from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import BoundaryDetectorConfig, load_config
from .io_utils import read_csv, read_json
from .postprocess_boundaries import labels_from_transitions


def load_feature_bundle(path: str | Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def _as_text(value: Any) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(value)


def load_labels(label_path: str | Path, times: np.ndarray) -> np.ndarray:
    path = Path(label_path)
    if not path.exists():
        return np.zeros(len(times), dtype=np.int64)
    payload = read_json(path)
    return labels_from_transitions(times, payload.get("transitions", []))


def boundary_distance_targets(times: np.ndarray, transitions: list[dict]) -> np.ndarray:
    starts = []
    ends = []
    for transition in transitions:
        starts.append(float(transition.get("start_seconds", transition.get("start", 0))))
        ends.append(float(transition.get("end_seconds", transition.get("end", 0))))
    if not starts:
        return np.zeros((len(times), 2), dtype=np.float32)
    starts_arr = np.asarray(starts, dtype=np.float32)
    ends_arr = np.asarray(ends, dtype=np.float32)
    start_dist = np.min(np.abs(times[:, None] - starts_arr[None, :]), axis=1)
    end_dist = np.min(np.abs(times[:, None] - ends_arr[None, :]), axis=1)
    return np.stack([start_dist, end_dist], axis=1).astype(np.float32)


class BoundaryWindowDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        cfg: BoundaryDetectorConfig | None = None,
        split: str = "train",
        include_unlabeled: bool = False,
    ) -> None:
        self.cfg = cfg or load_config()
        self.rows = [
            row for row in read_csv(Path(manifest_path))
            if row.get("split", "train") == split
        ]
        self.include_unlabeled = include_unlabeled
        self.window_frames = int(round(self.cfg.audio.window_seconds * self.cfg.audio.feature_fps))
        self.hop_frames = int(round(self.cfg.audio.hop_seconds * self.cfg.audio.feature_fps))
        self.items: list[tuple[int, int, int]] = []
        self._cache: dict[int, dict[str, Any]] = {}

        for row_idx, row in enumerate(self.rows):
            feature_path = Path(row["feature_path"])
            label_path = Path(row["label_path"])
            if not feature_path.exists():
                continue
            if not include_unlabeled and not label_path.exists():
                continue
            with np.load(feature_path, allow_pickle=True) as bundle:
                frames = int(bundle["times"].shape[0])
            if frames <= 0:
                continue
            starts = list(range(0, max(1, frames - self.window_frames + 1), max(1, self.hop_frames)))
            if not starts or starts[-1] + self.window_frames < frames:
                starts.append(max(0, frames - self.window_frames))
            for start in starts:
                self.items.append((row_idx, start, min(frames, start + self.window_frames)))

        if not self.items:
            raise RuntimeError(
                f"No dataset windows found for split '{split}'. "
                "Run ingest, feature extraction, and weak/human labeling first."
            )

    def __len__(self) -> int:
        return len(self.items)

    def _load_row(self, row_idx: int) -> dict[str, Any]:
        if row_idx in self._cache:
            return self._cache[row_idx]

        row = self.rows[row_idx]
        bundle = load_feature_bundle(row["feature_path"])
        times = bundle["times"].astype(np.float32)
        label_path = Path(row["label_path"])
        labels = load_labels(label_path, times)
        transitions = read_json(label_path).get("transitions", []) if label_path.exists() else []
        distances = boundary_distance_targets(times, transitions)

        cached = {
            "row": row,
            "times": times,
            "mix_id": row["mix_id"],
            "source_file": row["file_path"],
            "mel": np.concatenate([
                bundle["log_mel_mix"][None, :, :],
                bundle["log_mel_stems"],
            ], axis=0).astype(np.float32),
            "engineered": bundle["engineered"].astype(np.float32),
            "labels": labels.astype(np.int64),
            "distances": distances,
        }
        self._cache[row_idx] = cached
        return cached

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row_idx, start, end = self.items[index]
        data = self._load_row(row_idx)
        window_frames = self.window_frames

        mel = data["mel"][:, :, start:end]
        engineered = data["engineered"][start:end]
        labels = data["labels"][start:end]
        distances = data["distances"][start:end]
        times = data["times"][start:end]

        actual = end - start
        if actual < window_frames:
            pad = window_frames - actual
            mel = np.pad(mel, ((0, 0), (0, 0), (0, pad)))
            engineered = np.pad(engineered, ((0, pad), (0, 0)))
            labels = np.pad(labels, (0, pad), constant_values=0)
            distances = np.pad(distances, ((0, pad), (0, 0)))
            times = np.pad(times, (0, pad), constant_values=times[-1] if len(times) else 0.0)

        contains_transition = float(np.any(labels > 0))
        transition_indices = np.where(labels > 0)[0]
        if len(transition_indices):
            center_target = float(np.mean(transition_indices) / max(1, window_frames - 1))
        else:
            center_target = 0.0

        return {
            "mel": torch.from_numpy(mel),
            "engineered": torch.from_numpy(engineered),
            "labels": torch.from_numpy(labels),
            "boundary_distances": torch.from_numpy(distances.astype(np.float32)),
            "presence": torch.tensor(contains_transition, dtype=torch.float32),
            "center": torch.tensor(center_target, dtype=torch.float32),
            "valid_frames": torch.tensor(actual, dtype=torch.long),
            "mix_id": data["mix_id"],
            "source_file": data["source_file"],
        }


def infer_feature_dims(manifest_path: str | Path, split: str = "train") -> tuple[int, int, int]:
    rows = [row for row in read_csv(Path(manifest_path)) if row.get("split", "train") == split]
    if not rows:
        rows = read_csv(Path(manifest_path))
    for row in rows:
        feature_path = Path(row["feature_path"])
        if not feature_path.exists():
            continue
        with np.load(feature_path, allow_pickle=True) as bundle:
            channels = 1 + int(bundle["log_mel_stems"].shape[0])
            n_mels = int(bundle["log_mel_mix"].shape[0])
            engineered_dim = int(bundle["engineered"].shape[1])
            return channels, n_mels, engineered_dim
    raise RuntimeError("Could not infer feature dimensions from manifest.")

