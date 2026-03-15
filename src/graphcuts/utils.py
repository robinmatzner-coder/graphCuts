from __future__ import annotations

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


def move_sample_to_device(sample: dict, device: torch.device) -> dict:
    moved: dict = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved
