from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import BoundaryDetectorConfig, ensure_directories, load_config
from .ingest_mixes import build_manifest
from .io_utils import read_csv, write_json
from .lyrics_analyzer import lyrics_features_for_times
from .separate_stems import STEM_NAMES, separate_mix


EPS = 1e-8


def _align(values: np.ndarray, frames: int, fill: float = 0.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
    if len(arr) == frames:
        return arr
    out = np.full(frames, fill, dtype=np.float32)
    n = min(frames, len(arr))
    if n > 0:
        out[:n] = arr[:n]
        if n < frames:
            out[n:] = out[n - 1]
    return out


def _align_matrix(matrix: np.ndarray, frames: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.shape[-1] == frames:
        return arr
    out = np.zeros((*arr.shape[:-1], frames), dtype=np.float32)
    n = min(frames, arr.shape[-1])
    if n > 0:
        out[..., :n] = arr[..., :n]
        if n < frames:
            out[..., n:] = out[..., n - 1:n]
    return out


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return (values - float(np.mean(values))) / (float(np.std(values)) + EPS)


def _delta(values: np.ndarray, width: int = 5) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(values) < 3:
        return np.zeros_like(values, dtype=np.float32)
    return librosa.feature.delta(values.astype(np.float32), width=min(width, len(values) if len(values) % 2 else len(values) - 1))


def _rolling(values: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    if frames <= 1:
        mean = values.copy()
        std = np.zeros_like(values)
        return mean, std, std

    kernel = np.ones(frames, dtype=np.float32) / float(frames)
    mean = np.convolve(values, kernel, mode="same").astype(np.float32)
    mean_sq = np.convolve(values * values, kernel, mode="same").astype(np.float32)
    var = np.maximum(0.0, mean_sq - mean * mean).astype(np.float32)
    return mean, np.sqrt(var).astype(np.float32), var


def _spectral_flux(log_mel: np.ndarray) -> np.ndarray:
    diff = np.maximum(0.0, np.diff(log_mel, axis=1))
    flux = np.concatenate([[0.0], np.linalg.norm(diff, axis=0)]).astype(np.float32)
    return flux / (float(np.percentile(flux, 95)) + EPS)


def _novelty_from_matrix(matrix: np.ndarray) -> np.ndarray:
    diff = np.diff(matrix, axis=1)
    novelty = np.concatenate([[0.0], np.linalg.norm(diff, axis=0)]).astype(np.float32)
    return novelty / (float(np.percentile(novelty, 95)) + EPS)


def _load_audio_mono(path: Path, sr: int) -> tuple[np.ndarray, int, float]:
    y, loaded_sr = librosa.load(str(path), sr=sr, mono=True, dtype=np.float32)
    return y.astype(np.float32), loaded_sr, float(len(y)) / float(loaded_sr)


def _load_stem_mono(path: Path, sr: int, target_len: int) -> np.ndarray:
    if not path.exists():
        return np.zeros(target_len, dtype=np.float32)
    y, loaded_sr = librosa.load(str(path), sr=sr, mono=True, dtype=np.float32)
    y = y.astype(np.float32)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def _activity_probability(rms: np.ndarray) -> np.ndarray:
    threshold = max(float(np.percentile(rms, 60)), EPS)
    return np.clip(rms / (threshold * 2.0), 0.0, 1.0).astype(np.float32)


def _compute_core_features(y: np.ndarray, sr: int, cfg: BoundaryDetectorConfig) -> dict:
    hop = cfg.features.hop_length or cfg.audio.feature_hop_length
    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=cfg.features.n_fft,
        hop_length=hop,
        n_mels=cfg.features.n_mels,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max).astype(np.float32)
    frames = log_mel.shape[1]
    times = librosa.frames_to_time(np.arange(frames), sr=sr, hop_length=hop).astype(np.float32)

    rms = _align(librosa.feature.rms(y=y, frame_length=cfg.features.n_fft, hop_length=hop)[0], frames)
    onset = _align(librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop), frames)
    centroid = _align(librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=cfg.features.n_fft, hop_length=hop)[0], frames)
    bandwidth = _align(librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=cfg.features.n_fft, hop_length=hop)[0], frames)
    rolloff = _align(librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=cfg.features.n_fft, hop_length=hop)[0], frames)
    flux = _spectral_flux(log_mel)

    if cfg.features.use_chroma:
        chroma = _align_matrix(librosa.feature.chroma_stft(
            y=y,
            sr=sr,
            n_fft=cfg.features.n_fft,
            hop_length=hop,
        ), frames)
        chroma_novelty = _novelty_from_matrix(chroma)
    else:
        chroma = np.zeros((12, frames), dtype=np.float32)
        chroma_novelty = np.zeros(frames, dtype=np.float32)

    try:
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop, units="frames")
        tempo = float(np.atleast_1d(tempo)[0])
    except Exception:
        tempo = 0.0
        beat_frames = np.array([], dtype=np.int64)

    beat_confidence = np.zeros(frames, dtype=np.float32)
    for frame in np.asarray(beat_frames, dtype=np.int64):
        if 0 <= frame < frames:
            lo, hi = max(0, frame - 1), min(frames, frame + 2)
            beat_confidence[lo:hi] = 1.0

    if cfg.features.use_tempogram:
        try:
            tempogram = librosa.feature.tempogram(onset_envelope=onset, sr=sr, hop_length=hop)
            tempo_bins = librosa.tempo_frequencies(tempogram.shape[0], sr=sr, hop_length=hop)
            local_tempo = tempo_bins[np.argmax(tempogram, axis=0)].astype(np.float32)
            local_tempo = np.nan_to_num(local_tempo, nan=tempo, posinf=tempo, neginf=tempo)
            local_tempo = _align(local_tempo, frames, fill=tempo)
        except Exception:
            tempogram = np.zeros((384, frames), dtype=np.float32)
            local_tempo = np.full(frames, tempo, dtype=np.float32)
    else:
        tempogram = np.zeros((1, frames), dtype=np.float32)
        local_tempo = np.full(frames, tempo, dtype=np.float32)

    return {
        "times": times,
        "log_mel": log_mel,
        "rms": rms.astype(np.float32),
        "onset": onset.astype(np.float32),
        "spectral_centroid": centroid.astype(np.float32),
        "spectral_bandwidth": bandwidth.astype(np.float32),
        "spectral_rolloff": rolloff.astype(np.float32),
        "spectral_flux": flux.astype(np.float32),
        "chroma": chroma.astype(np.float32),
        "chroma_novelty": chroma_novelty.astype(np.float32),
        "tempogram": tempogram.astype(np.float32),
        "beat_confidence": beat_confidence,
        "local_tempo": local_tempo.astype(np.float32),
        "tempo": tempo,
        "hop_length": hop,
    }


def _compute_stem_features(
    y_mix: np.ndarray,
    stem_dir: Path,
    sr: int,
    cfg: BoundaryDetectorConfig,
    frames: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    stem_log_mels = []
    engineered: dict[str, np.ndarray] = {}
    total_rms = np.maximum(
        _align(librosa.feature.rms(y=y_mix, frame_length=cfg.features.n_fft, hop_length=cfg.features.hop_length or cfg.audio.feature_hop_length)[0], frames),
        EPS,
    )

    for stem in STEM_NAMES:
        stem_path = stem_dir / f"{stem}.wav"
        if not stem_path.exists():
            stem_log_mels.append(np.zeros((cfg.features.n_mels, frames), dtype=np.float32))
            engineered[f"{stem}_rms"] = np.zeros(frames, dtype=np.float32)
            engineered[f"{stem}_onset"] = np.zeros(frames, dtype=np.float32)
            engineered[f"{stem}_spectral_centroid"] = np.zeros(frames, dtype=np.float32)
            engineered[f"{stem}_spectral_flux"] = np.zeros(frames, dtype=np.float32)
            engineered[f"{stem}_activity_probability"] = np.zeros(frames, dtype=np.float32)
            engineered[f"{stem}_ratio"] = np.zeros(frames, dtype=np.float32)
            continue

        y = _load_stem_mono(stem_path, sr, len(y_mix))
        core = _compute_core_features(y, sr, cfg)
        log_mel = _align_matrix(core["log_mel"], frames)
        stem_log_mels.append(log_mel)

        rms = _align(core["rms"], frames)
        engineered[f"{stem}_rms"] = rms
        engineered[f"{stem}_onset"] = _align(core["onset"], frames)
        engineered[f"{stem}_spectral_centroid"] = _align(core["spectral_centroid"], frames)
        engineered[f"{stem}_spectral_flux"] = _align(core["spectral_flux"], frames)
        engineered[f"{stem}_activity_probability"] = _activity_probability(rms)
        engineered[f"{stem}_ratio"] = (rms / total_rms).astype(np.float32)

    return np.stack(stem_log_mels, axis=0).astype(np.float32), engineered, list(engineered.keys())


def _build_engineered_matrix(
    core: dict,
    stem_features: dict[str, np.ndarray],
    lyric_features: dict[str, np.ndarray],
    cfg: BoundaryDetectorConfig,
) -> tuple[np.ndarray, np.ndarray]:
    base: dict[str, np.ndarray] = {
        "rms": core["rms"],
        "onset_strength": core["onset"],
        "spectral_centroid": core["spectral_centroid"],
        "spectral_bandwidth": core["spectral_bandwidth"],
        "spectral_rolloff": core["spectral_rolloff"],
        "spectral_flux": core["spectral_flux"],
        "chroma_novelty": core["chroma_novelty"],
        "beat_confidence": core["beat_confidence"],
        "local_tempo": core["local_tempo"],
    }
    base.update(stem_features)
    base.update(lyric_features)

    frames = len(core["times"])
    names: list[str] = []
    arrays: list[np.ndarray] = []
    for name, values in base.items():
        values = _align(values, frames)
        names.append(name)
        arrays.append(_zscore(values))
        names.append(f"{name}_delta1")
        arrays.append(_delta(values).astype(np.float32))
        names.append(f"{name}_delta2")
        arrays.append(_delta(_delta(values)).astype(np.float32))

        for seconds in cfg.features.rolling_windows_seconds:
            width = max(1, int(round(seconds * cfg.audio.feature_fps)))
            mean, std, var = _rolling(values, width)
            names.extend([f"{name}_mean_{int(seconds)}s", f"{name}_std_{int(seconds)}s", f"{name}_var_{int(seconds)}s"])
            arrays.extend([_zscore(mean), _zscore(std), _zscore(var)])

    engineered = np.stack(arrays, axis=1).astype(np.float32)
    return engineered, np.asarray(names, dtype="U96")


def extract_one_mix(
    row: dict,
    cfg: BoundaryDetectorConfig,
    run_demucs: bool = False,
) -> Path:
    mix_id = row["mix_id"]
    file_path = Path(row["file_path"])
    feature_path = Path(row["feature_path"])
    stem_dir = Path(row["stem_dir"])

    if run_demucs and cfg.features.use_demucs_stems:
        separate_mix(file_path, stem_dir)

    print(f"[features] {mix_id}: loading {file_path}")
    y, sr, duration = _load_audio_mono(file_path, cfg.audio.sample_rate)
    core = _compute_core_features(y, sr, cfg)
    frames = len(core["times"])

    if cfg.features.use_demucs_stems:
        stem_log_mels, stem_features, _ = _compute_stem_features(y, stem_dir, sr, cfg, frames)
    else:
        stem_log_mels = np.zeros((len(STEM_NAMES), cfg.features.n_mels, frames), dtype=np.float32)
        stem_features = {}

    if cfg.features.use_lyrics:
        lyric_features, lyric_metadata = lyrics_features_for_times(mix_id, file_path, core["times"], cfg)
    else:
        lyric_features, lyric_metadata = {}, {"has_lyrics": False, "transcript_path": None}

    engineered, feature_names = _build_engineered_matrix(core, stem_features, lyric_features, cfg)

    feature_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feature_path,
        mix_id=np.asarray(mix_id),
        source_file=np.asarray(str(file_path)),
        sample_rate=np.asarray(sr, dtype=np.int32),
        duration_seconds=np.asarray(duration, dtype=np.float32),
        feature_fps=np.asarray(cfg.audio.feature_fps, dtype=np.float32),
        times=core["times"],
        log_mel_mix=core["log_mel"],
        log_mel_stems=stem_log_mels,
        engineered=engineered,
        engineered_names=feature_names,
        chroma=core["chroma"],
        tempogram=core["tempogram"],
        stem_names=np.asarray(STEM_NAMES, dtype="U16"),
    )

    write_json(feature_path.with_suffix(".json"), {
        "mix_id": mix_id,
        "source_file": str(file_path),
        "duration_seconds": duration,
        "sample_rate": sr,
        "feature_fps": cfg.audio.feature_fps,
        "frames": frames,
        "feature_path": str(feature_path),
        "has_stems": all((stem_dir / f"{stem}.wav").exists() for stem in STEM_NAMES),
        "lyrics": lyric_metadata,
        "engineered_feature_count": int(engineered.shape[1]),
        "engineered_features": feature_names.tolist(),
    })
    return feature_path


def extract_from_manifest(
    config_path: str | Path = "configs/boundary_detector.yaml",
    manifest_path: str | Path | None = None,
    run_demucs: bool = False,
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
        path = extract_one_mix(row, cfg, run_demucs=run_demucs)
        print(f"[features] wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract temporal full-mix and stem-aware features.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--with-demucs", action="store_true", help="Run Demucs before feature extraction.")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    extract_from_manifest(args.config, args.manifest, run_demucs=args.with_demucs, limit=args.limit)


if __name__ == "__main__":
    main()
