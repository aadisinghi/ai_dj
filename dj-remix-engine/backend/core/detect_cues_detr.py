"""
CUE-DETR cue point detector for individual audio files (WAV or MP3).

Usage:
    python detect_cues_detr.py <audio_file> [--sensitivity 0.85] [--radius 16]

Outputs a JSON file next to the audio file:
    <stem>_cue_points.json  →  {"file": ..., "cue_points_s": [...]}
"""

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from matplotlib import cm
from PIL import Image
from scipy.signal import find_peaks
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch

OVERLAP  = 0.75
W_BBOX   = 21
W_WIN    = 355
PADDING  = 266
CHECKPOINT = "disco-eth/cue-detr"


def _cluster_cue_points(times: list, gap_s: float = 3.0) -> list:
    """
    Merge raw detections that fall within gap_s of each other into a single
    representative timestamp (median of the cluster).
    """
    if not times:
        return []
    sorted_t = sorted(times)
    clusters, current = [], [sorted_t[0]]
    for t in sorted_t[1:]:
        if t - current[-1] <= gap_s:
            current.append(t)
        else:
            clusters.append(float(np.median(current)))
            current = [t]
    clusters.append(float(np.median(current)))
    return clusters


def detect_cue_points(
    audio_path: Path,
    sensitivity: float = 0.4,
    radius: int = 8,
    cluster_gap_s: float = 3.0,
    checkpoint: str = CHECKPOINT,
) -> list:
    """
    Run CUE-DETR on a single audio file and return clustered cue point timestamps.

    sensitivity:   detection score threshold (0–1); lower = more raw detections
    radius:        minimum frame distance between raw peaks
    cluster_gap_s: merge raw detections within this many seconds into one cue point
    """
    audio_path = Path(audio_path)
    print(f"[cue-detr] Loading {audio_path.name} ...")
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)

    # Build mel-spectrogram → RGB image (same pipeline as original cue_points.py)
    M    = librosa.feature.melspectrogram(y=y, sr=22050, n_fft=2048)
    M_db = librosa.power_to_db(M, ref=np.max)

    arr = M_db[::-1]
    sm  = cm.ScalarMappable(cmap="viridis")
    sm.set_clim(arr.min(), arr.max())
    rgba = sm.to_rgba(arr, bytes=True)
    im   = Image.frombuffer("RGBA", (rgba.shape[1], rgba.shape[0]),
                            np.require(rgba, requirements="C"), "raw", "RGBA", 0, 1)
    image = np.array(im)[:, :, :3]

    # Load model
    print(f"[cue-detr] Loading model from {checkpoint} ...")
    device     = "cuda" if torch.cuda.is_available() else "cpu"
    processor  = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model      = DetrForObjectDetection.from_pretrained(checkpoint).to(device)
    model.eval()

    # Sliding-window inference
    image_w  = image.shape[1] + PADDING
    n_windows = int(np.floor(image_w / (W_WIN * (1 - OVERLAP))))
    images, borders = [], []

    for i in range(n_windows):
        l = int(np.floor(i * W_WIN * (1 - OVERLAP))) - PADDING
        r = l + W_WIN
        borders.append(l)
        if l < 0:
            seg = image[:, :r]
            seg = np.pad(seg, ((0, 0), (-l, 0), (0, 0)), mode="linear_ramp")
        elif r > image.shape[1]:
            seg = image[:, l:]
            seg = np.pad(seg, ((0, 0), (0, r - l - seg.shape[1]), (0, 0)), mode="linear_ramp")
        else:
            seg = image[:, l:r]
        images.append(seg)

    print(f"[cue-detr] Running inference on {n_windows} windows ...")
    encoding     = processor.preprocess(images, do_resize=False, return_tensors="pt")
    pixel_values = encoding["pixel_values"].to(device)

    with torch.no_grad():
        outputs = model(pixel_values)

    to_pixel    = [(128, 355)] * pixel_values.shape[0]
    predictions = processor.post_process_object_detection(outputs, 0, to_pixel)

    scores, positions = [], []
    for p, l in zip(predictions, borders):
        scores.extend(p["scores"].tolist())
        pos = (p["boxes"][:, 0] + p["boxes"][:, 2]) // 2 + l
        positions.extend(pos.long().tolist())

    if not positions:
        print("[cue-detr] No detections — try lowering --sensitivity")
        return []

    # Sort by position, normalise scores, find peaks
    positions, scores = zip(*sorted(zip(positions, scores)))
    scores = np.array(scores, dtype=np.float32)
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    peak_idx, _ = find_peaks(scores, height=sensitivity, distance=radius)
    cue_frames  = [positions[i] for i in peak_idx]
    raw_times   = librosa.frames_to_time(cue_frames, sr=22050).tolist()

    cue_times = _cluster_cue_points(raw_times, gap_s=cluster_gap_s)

    print(f"[cue-detr] {len(raw_times)} raw detections → {len(cue_times)} cue points: "
          + ", ".join(f"{t:.1f}s" for t in cue_times))
    return cue_times


def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio",        type=str,   help="Path to audio file (WAV or MP3)")
    p.add_argument("--sensitivity", type=float, default=0.4)
    p.add_argument("--radius",      type=int,   default=8)
    p.add_argument("--cluster-gap", type=float, default=3.0,
                   help="Merge raw detections within this many seconds (default 3.0)")
    p.add_argument("--checkpoint",  type=str,   default=CHECKPOINT)
    args = p.parse_args()

    audio_path = Path(args.audio)
    cues = detect_cue_points(
        audio_path,
        sensitivity=args.sensitivity,
        radius=args.radius,
        cluster_gap_s=args.cluster_gap,
        checkpoint=args.checkpoint,
    )

    out = {"file": str(audio_path), "cue_points_s": cues}
    out_path = audio_path.parent / f"{audio_path.stem}_cue_points.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[cue-detr] Saved → {out_path}")


if __name__ == "__main__":
    main()
