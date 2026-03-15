from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def choose_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_parent_dir(path: str | Path) -> None:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def to_directed_edges(edge_index: torch.Tensor, edge_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    reverse = torch.stack([edge_index[1], edge_index[0]], dim=0)
    directed_edges = torch.cat([edge_index, reverse], dim=1)
    directed_weights = torch.cat([edge_weight, edge_weight], dim=0)
    return directed_edges, directed_weights


def configure_dataloader(
    device: torch.device,
    requested_workers: int | None = None,
    prefetch_factor: int = 2,
) -> tuple[int, dict[str, object]]:
    if requested_workers is None:
        resolved_workers = min(4, os.cpu_count() or 1) if device.type == "cuda" else 0
    else:
        resolved_workers = max(0, requested_workers)
    kwargs: dict[str, object] = {"num_workers": resolved_workers}
    if device.type == "cuda":
        kwargs["pin_memory"] = True
    if resolved_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = max(1, prefetch_factor)
    return resolved_workers, kwargs


def move_sample_to_device(sample, device: torch.device, *, non_blocking: bool = False):
    if torch.is_tensor(sample):
        return sample.to(device, non_blocking=non_blocking)
    if isinstance(sample, dict):
        return {
            key: move_sample_to_device(value, device, non_blocking=non_blocking)
            for key, value in sample.items()
        }
    if isinstance(sample, list):
        return [move_sample_to_device(value, device, non_blocking=non_blocking) for value in sample]
    if isinstance(sample, tuple):
        return tuple(move_sample_to_device(value, device, non_blocking=non_blocking) for value in sample)
    return sample
