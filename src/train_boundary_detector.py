from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import ensure_directories, load_config
from .dataset import BoundaryWindowDataset, infer_feature_dims
from .model_boundary_detector import build_model


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _class_weights(dataset: BoundaryWindowDataset, num_classes: int = 4) -> torch.Tensor:
    counts = np.ones(num_classes, dtype=np.float64)
    for idx in range(len(dataset)):
        labels = dataset[idx]["labels"].numpy()
        valid = int(dataset[idx]["valid_frames"].item())
        labels = labels[:valid]
        for cls in range(num_classes):
            counts[cls] += np.sum(labels == cls)
    weights = np.sum(counts) / (counts * num_classes)
    return torch.tensor(weights, dtype=torch.float32)


def _masked_frame_loss(logits: torch.Tensor, labels: torch.Tensor, valid_frames: torch.Tensor, criterion) -> torch.Tensor:
    t = logits.shape[1]
    mask = torch.arange(t, device=logits.device)[None, :] < valid_frames[:, None]
    return criterion(logits[mask], labels[mask])


def _smoothness_regularization(logits: torch.Tensor, valid_frames: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    diffs = torch.abs(probs[:, 1:, :] - probs[:, :-1, :]).sum(dim=-1)
    t = diffs.shape[1]
    mask = torch.arange(t, device=logits.device)[None, :] < torch.clamp(valid_frames - 1, min=0)[:, None]
    if torch.sum(mask) == 0:
        return torch.tensor(0.0, device=logits.device)
    return torch.mean(diffs[mask])


def run_epoch(model, loader, optimizer, device, class_criterion, training: bool) -> dict:
    model.train(training)
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss()
    mse = nn.MSELoss()
    total_loss = 0.0
    batches = 0
    correct = 0
    frames = 0

    for batch in loader:
        mel = batch["mel"].to(device)
        engineered = batch["engineered"].to(device)
        labels = batch["labels"].to(device)
        valid_frames = batch["valid_frames"].to(device)
        presence = batch["presence"].to(device)
        center = batch["center"].to(device)
        distances = torch.clamp(batch["boundary_distances"].to(device), 0.0, 120.0) / 120.0

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            out = model(mel, engineered)
            frame_loss = _masked_frame_loss(out["frame_logits"], labels, valid_frames, class_criterion)
            t = out["frame_logits"].shape[1]
            mask = torch.arange(t, device=device)[None, :] < valid_frames[:, None]
            distance_loss = huber(out["boundary_distances"][mask] / 120.0, distances[mask])
            presence_loss = bce(out["presence_logits"], presence)
            center_loss = mse(out["center"], center)
            smooth_loss = _smoothness_regularization(out["frame_logits"], valid_frames)
            loss = frame_loss + 0.25 * distance_loss + 0.20 * presence_loss + 0.10 * center_loss + 0.03 * smooth_loss
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += float(loss.detach().cpu())
        batches += 1
        with torch.no_grad():
            pred = torch.argmax(out["frame_logits"], dim=-1)
            mask = torch.arange(pred.shape[1], device=device)[None, :] < valid_frames[:, None]
            correct += int(torch.sum((pred == labels) & mask).detach().cpu())
            frames += int(torch.sum(mask).detach().cpu())

    return {
        "loss": total_loss / max(batches, 1),
        "frame_accuracy": correct / max(frames, 1),
    }


def train(config_path: str | Path = "configs/boundary_detector.yaml", manifest_path: str | Path | None = None) -> Path:
    cfg = load_config(config_path)
    ensure_directories(cfg)
    manifest = Path(manifest_path) if manifest_path else cfg.manifests_dir / "mixes.csv"
    mel_channels, _n_mels, engineered_dim = infer_feature_dims(manifest)

    train_ds = BoundaryWindowDataset(manifest, cfg, split="train")
    try:
        val_ds = BoundaryWindowDataset(manifest, cfg, split="validation", include_unlabeled=False)
    except RuntimeError:
        print("[train] No validation split windows found; reusing train windows for local smoke training.")
        val_ds = BoundaryWindowDataset(manifest, cfg, split="train", include_unlabeled=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
    )

    device = _device()
    model = build_model(
        mel_channels=mel_channels,
        engineered_dim=engineered_dim,
        hidden_dim=cfg.model.hidden_dim,
        num_transformer_layers=cfg.model.num_transformer_layers,
        num_attention_heads=cfg.model.num_attention_heads,
        dropout=cfg.model.dropout,
        architecture=cfg.model.architecture,
        num_classes=len(cfg.labels.classes),
    ).to(device)

    weights = _class_weights(train_ds, len(cfg.labels.classes)).to(device) if cfg.training.class_weighting else None
    class_criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.learning_rate, weight_decay=1e-4)

    best_loss = float("inf")
    bad_epochs = 0
    best_path = cfg.training.checkpoint_dir / "boundary_detector_v001.pt"
    history = []
    for epoch in range(1, cfg.training.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, class_criterion, training=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, class_criterion, training=False)
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(f"epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f}")

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_args": {
                    "mel_channels": mel_channels,
                    "engineered_dim": engineered_dim,
                    "hidden_dim": cfg.model.hidden_dim,
                    "num_transformer_layers": cfg.model.num_transformer_layers,
                    "num_attention_heads": cfg.model.num_attention_heads,
                    "dropout": cfg.model.dropout,
                    "architecture": cfg.model.architecture,
                    "num_classes": len(cfg.labels.classes),
                },
                "classes": list(cfg.labels.classes),
                "feature_fps": cfg.audio.feature_fps,
                "history": history,
            }, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.training.early_stopping_patience:
                break
    return best_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the temporal transition boundary detector.")
    parser.add_argument("--config", default="configs/boundary_detector.yaml")
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()
    checkpoint = train(args.config, args.manifest)
    print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
