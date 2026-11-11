import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state):
    if state is None:
        return

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def atomic_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    epoch=0,
    best_metric=0.0,
    config=None,
    is_best=False,
):
    local_rng = capture_rng_state()

    if dist.is_initialized():
        rng_states = [None] * dist.get_world_size()
        dist.all_gather_object(rng_states, local_rng)
    else:
        rng_states = [local_rng]

    if not dist.is_initialized() or dist.get_rank() == 0:
        state = {
            "epoch": epoch,
            "best_metric": best_metric,
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict() if scaler else None,
            "rng_states": rng_states,
            "config": config,
        }

        atomic_save(state, path)

        if is_best:
            best_path = Path(path).with_name("best.pth")
            shutil.copy2(path, best_path)

    if dist.is_initialized():
        dist.barrier()


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    strict=True,
):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    unwrap_model(model).load_state_dict(
        checkpoint["model"],
        strict=strict,
    )

    if optimizer is not None and checkpoint["optimizer"] is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and checkpoint["scheduler"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if scaler is not None and checkpoint["scaler"] is not None:
        scaler.load_state_dict(checkpoint["scaler"])

    rank = dist.get_rank() if dist.is_initialized() else 0
    rng_states = checkpoint.get("rng_states", [])

    if rank < len(rng_states):
        restore_rng_state(rng_states[rank])

    return {
        "start_epoch": checkpoint["epoch"] + 1,
        "best_metric": checkpoint.get("best_metric", 0.0),
        "config": checkpoint.get("config"),
    }
