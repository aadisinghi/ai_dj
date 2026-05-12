from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    input_dir: Path = Path("mixes_by_dj")
    processed_dir: Path = Path("data/processed")
    predictions_dir: Path = Path("data/predictions")
    reports_dir: Path = Path("reports")


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 44100
    mono_for_features: bool = True
    preserve_stereo: bool = True
    window_seconds: float = 120.0
    hop_seconds: float = 15.0
    feature_fps: float = 4.0

    @property
    def feature_hop_length(self) -> int:
        return max(1, int(round(self.sample_rate / self.feature_fps)))


@dataclass(frozen=True)
class FeatureConfig:
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int | None = None
    use_demucs_stems: bool = True
    use_chroma: bool = True
    use_tempogram: bool = True
    use_lyrics: bool = True
    rolling_windows_seconds: tuple[float, ...] = (2, 4, 8, 16, 32)


@dataclass(frozen=True)
class LyricsConfig:
    transcript_dir: Path = Path("data/processed/lyrics")
    accepted_formats: tuple[str, ...] = ("json", "lrc", "srt")
    enable_language_features: bool = True
    enable_vibe_features: bool = True
    language_switch_weight: float = 0.65
    vibe_change_weight: float = 0.35


@dataclass(frozen=True)
class LabelConfig:
    classes: tuple[str, ...] = (
        "normal",
        "transition_start",
        "transition_body",
        "transition_end",
    )
    weak_min_transition_seconds: float = 12.0
    weak_max_transition_seconds: float = 90.0
    weak_min_elevated_seconds: float = 8.0
    weak_peak_percentile: float = 75.0
    weak_peak_distance_seconds: float = 40.0
    weak_candidate_window_seconds: float = 24.0


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "cnn_transformer_temporal_segmentation"
    hidden_dim: int = 256
    num_transformer_layers: int = 4
    num_attention_heads: int = 4
    dropout: float = 0.15
    baseline_architecture: str = "cnn_bigru_temporal_segmentation"


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 8
    learning_rate: float = 3e-4
    epochs: int = 80
    early_stopping_patience: int = 12
    class_weighting: bool = True
    num_workers: int = 0
    checkpoint_dir: Path = Path("data/models")


@dataclass(frozen=True)
class PostprocessConfig:
    min_transition_seconds: float = 8.0
    max_transition_seconds: float = 120.0
    merge_gap_seconds: float = 5.0
    smoothing_seconds: float = 2.0
    min_confidence: float = 0.35
    high_confidence_long_transition: float = 0.82


@dataclass(frozen=True)
class EvaluationConfig:
    boundary_tolerances_seconds: tuple[float, ...] = (2, 5, 10)
    event_iou_thresholds: tuple[float, ...] = (0.3, 0.5)


@dataclass(frozen=True)
class BoundaryDetectorConfig:
    data: DataConfig = field(default_factory=DataConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    lyrics: LyricsConfig = field(default_factory=LyricsConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    postprocessing: PostprocessConfig = field(default_factory=PostprocessConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @property
    def stems_dir(self) -> Path:
        return self.data.processed_dir / "stems"

    @property
    def features_dir(self) -> Path:
        return self.data.processed_dir / "features"

    @property
    def labels_dir(self) -> Path:
        return self.data.processed_dir / "labels"

    @property
    def windows_dir(self) -> Path:
        return self.data.processed_dir / "windows"

    @property
    def manifests_dir(self) -> Path:
        return self.data.processed_dir / "manifests"


def _coerce_path(value: Any) -> Path:
    return value if isinstance(value, Path) else Path(str(value))


def _tuple(value: Any) -> tuple:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    return (value,)


def load_config(path: str | Path = "configs/boundary_detector.yaml") -> BoundaryDetectorConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    data_raw = raw.get("data", {})
    audio_raw = raw.get("audio", {})
    features_raw = raw.get("features", {})
    lyrics_raw = raw.get("lyrics", {})
    labels_raw = raw.get("labels", {})
    model_raw = raw.get("model", {})
    training_raw = raw.get("training", {})
    post_raw = raw.get("postprocessing", {})
    eval_raw = raw.get("evaluation", {})

    data = DataConfig(
        input_dir=_coerce_path(data_raw.get("input_dir", DataConfig.input_dir)),
        processed_dir=_coerce_path(data_raw.get("processed_dir", DataConfig.processed_dir)),
        predictions_dir=_coerce_path(data_raw.get("predictions_dir", DataConfig.predictions_dir)),
        reports_dir=_coerce_path(data_raw.get("reports_dir", DataConfig.reports_dir)),
    )
    audio = AudioConfig(**{k: v for k, v in audio_raw.items() if hasattr(AudioConfig, k)})
    features = FeatureConfig(
        n_mels=int(features_raw.get("n_mels", FeatureConfig.n_mels)),
        n_fft=int(features_raw.get("n_fft", FeatureConfig.n_fft)),
        hop_length=features_raw.get("hop_length", FeatureConfig.hop_length),
        use_demucs_stems=bool(features_raw.get("use_demucs_stems", True)),
        use_chroma=bool(features_raw.get("use_chroma", True)),
        use_tempogram=bool(features_raw.get("use_tempogram", True)),
        use_lyrics=bool(features_raw.get("use_lyrics", True)),
        rolling_windows_seconds=tuple(float(v) for v in _tuple(
            features_raw.get("rolling_windows_seconds", FeatureConfig.rolling_windows_seconds)
        )),
    )
    lyrics = LyricsConfig(
        transcript_dir=_coerce_path(lyrics_raw.get("transcript_dir", LyricsConfig.transcript_dir)),
        accepted_formats=tuple(str(v).lstrip(".") for v in _tuple(
            lyrics_raw.get("accepted_formats", LyricsConfig.accepted_formats)
        )),
        enable_language_features=bool(lyrics_raw.get("enable_language_features", True)),
        enable_vibe_features=bool(lyrics_raw.get("enable_vibe_features", True)),
        language_switch_weight=float(lyrics_raw.get("language_switch_weight", LyricsConfig.language_switch_weight)),
        vibe_change_weight=float(lyrics_raw.get("vibe_change_weight", LyricsConfig.vibe_change_weight)),
    )
    labels = LabelConfig(
        classes=tuple(labels_raw.get("classes", LabelConfig.classes)),
        weak_min_transition_seconds=float(labels_raw.get("weak_min_transition_seconds", 12)),
        weak_max_transition_seconds=float(labels_raw.get("weak_max_transition_seconds", 90)),
        weak_min_elevated_seconds=float(labels_raw.get("weak_min_elevated_seconds", 8)),
        weak_peak_percentile=float(labels_raw.get("weak_peak_percentile", 75)),
        weak_peak_distance_seconds=float(labels_raw.get("weak_peak_distance_seconds", 40)),
        weak_candidate_window_seconds=float(labels_raw.get("weak_candidate_window_seconds", 24)),
    )
    model = ModelConfig(**{k: v for k, v in model_raw.items() if hasattr(ModelConfig, k)})
    training = TrainingConfig(
        batch_size=int(training_raw.get("batch_size", TrainingConfig.batch_size)),
        learning_rate=float(training_raw.get("learning_rate", TrainingConfig.learning_rate)),
        epochs=int(training_raw.get("epochs", TrainingConfig.epochs)),
        early_stopping_patience=int(training_raw.get("early_stopping_patience", TrainingConfig.early_stopping_patience)),
        class_weighting=bool(training_raw.get("class_weighting", True)),
        num_workers=int(training_raw.get("num_workers", TrainingConfig.num_workers)),
        checkpoint_dir=_coerce_path(training_raw.get("checkpoint_dir", TrainingConfig.checkpoint_dir)),
    )
    post = PostprocessConfig(**{k: v for k, v in post_raw.items() if hasattr(PostprocessConfig, k)})
    evaluation = EvaluationConfig(
        boundary_tolerances_seconds=tuple(float(v) for v in _tuple(
            eval_raw.get("boundary_tolerances_seconds", EvaluationConfig.boundary_tolerances_seconds)
        )),
        event_iou_thresholds=tuple(float(v) for v in _tuple(
            eval_raw.get("event_iou_thresholds", EvaluationConfig.event_iou_thresholds)
        )),
    )

    return BoundaryDetectorConfig(
        data=data,
        audio=audio,
        features=features,
        lyrics=lyrics,
        labels=labels,
        model=model,
        training=training,
        postprocessing=post,
        evaluation=evaluation,
    )


def ensure_directories(cfg: BoundaryDetectorConfig) -> None:
    for path in (
        cfg.data.processed_dir,
        cfg.stems_dir,
        cfg.features_dir,
        cfg.labels_dir,
        cfg.windows_dir,
        cfg.manifests_dir,
        cfg.lyrics.transcript_dir,
        cfg.training.checkpoint_dir,
        cfg.data.predictions_dir,
        cfg.data.reports_dir,
        cfg.data.reports_dir / "previews",
    ):
        path.mkdir(parents=True, exist_ok=True)
