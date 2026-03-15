from __future__ import annotations

from dataclasses import dataclass

import torch

from graphcuts.objectives import hard_limiting_cut_batch
from graphcuts.utils import choose_device


@dataclass(slots=True)
class ExactSolverConfig:
    alpha: float = 1.0e-6
    batch_size: int = 65536
    device: str = "auto"
    min_partition_size: int = 1
    max_partition_size: int | None = None
    require_cut_edge: bool = True


def brute_force_exact_limiting_cut(
    structural_edges: torch.Tensor,
    traffic_edges: torch.Tensor,
    traffic_weights: torch.Tensor,
    num_nodes: int,
    config: ExactSolverConfig | None = None,
) -> dict[str, torch.Tensor | float | int]:
    config = config or ExactSolverConfig()
    device = choose_device(config.device)
    structural_edges = structural_edges.to(device)
    traffic_edges = traffic_edges.to(device)
    traffic_weights = traffic_weights.to(device)

    if num_nodes < 2:
        raise ValueError("Exact limiting cut requires at least two nodes.")
    if num_nodes > 63:
        raise ValueError("The current brute-force implementation supports at most 63 nodes.")

    free_nodes = num_nodes - 1
    total_assignments = 1 << free_nodes
    bit_positions = torch.arange(free_nodes, device=device, dtype=torch.int64)

    best_ratio = float("inf")
    best_assignment: torch.Tensor | None = None
    best_numerator = None
    best_denominator = None
    best_index = -1

    max_partition_size = config.max_partition_size if config.max_partition_size is not None else num_nodes - 1

    for start in range(0, total_assignments, config.batch_size):
        stop = min(start + config.batch_size, total_assignments)
        chunk_ids = torch.arange(start, stop, device=device, dtype=torch.int64)
        chunk_assignments = ((chunk_ids.unsqueeze(1) >> bit_positions) & 1).to(torch.bool)
        fixed_zero = torch.zeros((chunk_assignments.shape[0], 1), device=device, dtype=torch.bool)
        assignments = torch.cat([fixed_zero, chunk_assignments], dim=1)

        ones = assignments.sum(dim=1)
        valid = (ones >= config.min_partition_size) & ((num_nodes - ones) >= config.min_partition_size)
        valid = valid & (ones <= max_partition_size) & ((num_nodes - ones) <= max_partition_size)

        numerator, denominator, ratio = hard_limiting_cut_batch(
            assignments,
            structural_edges,
            traffic_edges,
            traffic_weights,
            alpha=config.alpha,
        )
        if config.require_cut_edge:
            valid = valid & (denominator > 0)

        ratio = torch.where(valid, ratio, torch.full_like(ratio, float("inf")))
        chunk_best_position = int(torch.argmin(ratio).item())
        chunk_best_ratio = float(ratio[chunk_best_position].item())
        if chunk_best_ratio < best_ratio:
            best_ratio = chunk_best_ratio
            best_assignment = assignments[chunk_best_position].to(torch.int64).detach().cpu()
            best_numerator = float(numerator[chunk_best_position].item())
            best_denominator = float(denominator[chunk_best_position].item())
            best_index = start + chunk_best_position

    if best_assignment is None:
        raise RuntimeError("No valid partition satisfied the exact solver constraints.")

    return {
        "assignment": best_assignment,
        "ratio": best_ratio,
        "numerator": best_numerator,
        "denominator": best_denominator,
        "device": str(device),
        "enumerated_assignments": total_assignments,
        "best_assignment_index": best_index,
    }
