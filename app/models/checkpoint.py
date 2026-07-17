from __future__ import annotations

import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

def _rng_state_dict() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state

def _restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])

def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    global_step: int,
    best_metric: float,
    class_names: list,
    config_snapshot: Dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "class_names": class_names,
        "rng_state": _rng_state_dict(),
        "config_snapshot": config_snapshot,
    }

    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    scaler=None,
    map_location: str = "cpu",
) -> Dict[str, Any]:

    payload = torch.load(path, map_location=map_location, weights_only=False)

    model.load_state_dict(payload["model_state"])
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None and payload.get("scheduler_state") is not None:
        scheduler.load_state_dict(payload["scheduler_state"])
    if scaler is not None and payload.get("scaler_state") is not None:
        scaler.load_state_dict(payload["scaler_state"])
    if payload.get("rng_state") is not None:
        try:
            _restore_rng_state(payload["rng_state"])
        except Exception:

            pass

    return payload

def rotate_checkpoints(checkpoint_dir: Path, keep_last_n: int) -> None:
    checkpoint_dir = Path(checkpoint_dir)
    epoch_ckpts = sorted(
        checkpoint_dir.glob("epoch_*.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    excess = len(epoch_ckpts) - keep_last_n
    for old_ckpt in epoch_ckpts[:max(excess, 0)]:
        old_ckpt.unlink(missing_ok=True)

def find_resumable_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    latest = Path(checkpoint_dir) / "latest.pt"
    return latest if latest.exists() else None
