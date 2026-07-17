from __future__ import annotations

import argparse
import copy
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from app.core.config import get_config, resolve_path
from app.core.logging_config import setup_logging
from app.models.checkpoint import (
    find_resumable_checkpoint, load_checkpoint, rotate_checkpoints, save_checkpoint,
)
from app.models.recognition_model import build_model
from training.dataset import build_dataloaders

logger = setup_logging("train")

_shutdown_requested = False

def _handle_shutdown_signal(signum, frame):
    global _shutdown_requested
    logger.warning(f"Received signal {signum}. Will checkpoint and exit after this step.")
    _shutdown_requested = True

def parse_args():
    parser = argparse.ArgumentParser(description="Train the player recognition model.")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints, start from scratch.")
    parser.add_argument("--epochs", type=int, default=None, help="Override config.yaml epochs.")
    parser.add_argument("--config", type=str, default=None, help="Path to an alternate config.yaml.")
    return parser.parse_args()

def run_training():
    args = parse_args()
    config = get_config() if args.config is None else __import__("app.core.config", fromlist=["load_config"]).load_config(args.config)
    if args.epochs:
        config["training"]["epochs"] = args.epochs

    torch.manual_seed(config["project"]["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_loader, val_loader, class_names = build_dataloaders(config)
    logger.info(f"Found {len(class_names)} player classes: {class_names}")

    model = build_model(config, num_classes=len(class_names)).to(device)

    t_cfg = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t_cfg["learning_rate"], weight_decay=t_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_cfg["epochs"])
    amp_enabled = t_cfg["mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    criterion = nn.CrossEntropyLoss(label_smoothing=t_cfg["label_smoothing"])

    checkpoint_dir = resolve_path(t_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    best_metric = 0.0

    resumable = None if args.fresh else find_resumable_checkpoint(checkpoint_dir)
    if resumable:
        logger.info(f"Found existing checkpoint at {resumable}. Resuming training (use --fresh to disable).")
        payload = load_checkpoint(resumable, model, optimizer, scheduler, scaler, map_location=str(device))
        start_epoch = payload["epoch"]
        global_step = payload["global_step"]
        best_metric = payload["best_metric"]
        saved_classes = payload.get("class_names", [])
        if saved_classes and saved_classes != class_names:
            logger.warning(
                "Class list in checkpoint differs from current dataset folders! "
                "This usually means players were added/removed since the last run. "
                "Consider --fresh if this is intentional."
            )
        logger.info(f"Resumed at epoch {start_epoch}, global_step {global_step}, best_metric {best_metric:.2f}")
    else:
        logger.info("No checkpoint found (or --fresh set). Starting training from scratch.")

    signal.signal(signal.SIGINT, _handle_shutdown_signal)
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)

    config_snapshot = copy.deepcopy(config)

    def _checkpoint(epoch: int, tag: str = "latest"):
        save_checkpoint(
            checkpoint_dir / f"{tag}.pt", model, optimizer, scheduler, scaler,
            epoch=epoch, global_step=global_step, best_metric=best_metric,
            class_names=class_names, config_snapshot=config_snapshot,
        )

    epochs_without_improvement = 0

    for epoch in range(start_epoch, t_cfg["epochs"]):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0

        for step, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                logits, _ = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            if t_cfg["grad_clip_norm"]:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            global_step += 1

            if global_step % t_cfg["save_every_steps"] == 0:
                _checkpoint(epoch, tag="latest")
                logger.info(f"[epoch {epoch} step {step}] mid-epoch safety checkpoint saved (global_step={global_step})")

            if _shutdown_requested:
                logger.warning("Shutdown requested — saving checkpoint now and exiting cleanly.")
                _checkpoint(epoch, tag="latest")
                sys.exit(0)

        scheduler.step()
        avg_loss = running_loss / max(len(train_loader), 1)

        val_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch + 1}/{t_cfg['epochs']} | train_loss={avg_loss:.4f} | "
            f"val_acc={val_acc:.2f}% | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )

        epoch_ckpt_epoch_value = epoch + 1
        _checkpoint(epoch_ckpt_epoch_value, tag="latest")
        save_checkpoint(
            checkpoint_dir / f"epoch_{epoch + 1:03d}.pt", model, optimizer, scheduler, scaler,
            epoch=epoch_ckpt_epoch_value, global_step=global_step, best_metric=best_metric,
            class_names=class_names, config_snapshot=config_snapshot,
        )
        rotate_checkpoints(checkpoint_dir, t_cfg["keep_last_n"])

        if val_acc > best_metric:
            best_metric = val_acc
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_dir / "best.pt", model, optimizer, scheduler, scaler,
                epoch=epoch_ckpt_epoch_value, global_step=global_step, best_metric=best_metric,
                class_names=class_names, config_snapshot=config_snapshot,
            )
            logger.info(f"New best model saved (val_acc={val_acc:.2f}%).")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= t_cfg["early_stopping_patience"]:
                logger.info("Early stopping patience reached. Stopping training.")
                break

    logger.info(f"Training complete. Best val_acc={best_metric:.2f}%. Best model at {checkpoint_dir / 'best.pt'}")

@torch.no_grad()
def evaluate(model, val_loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        logits, _ = model(images)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / max(total, 1)

if __name__ == "__main__":
    run_training()
