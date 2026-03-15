from __future__ import annotations

import torch


def _edge_cut_values(assignments: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index
    return torch.logical_xor(assignments[:, src], assignments[:, dst]).to(torch.float32)


def hard_limiting_cut_batch(
    assignments: torch.Tensor,
    structural_edges: torch.Tensor,
    traffic_edges: torch.Tensor,
    traffic_weights: torch.Tensor,
    alpha: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assignments = assignments.to(torch.bool)
    structural_cuts = _edge_cut_values(assignments, structural_edges)
    traffic_cuts = _edge_cut_values(assignments, traffic_edges)

    denominator = structural_cuts.sum(dim=1)
    numerator = (traffic_cuts * traffic_weights.unsqueeze(0)).sum(dim=1)
    ratio = numerator / (denominator + alpha)
    return numerator, denominator, ratio


def hard_limiting_cut(
    assignment: torch.Tensor,
    structural_edges: torch.Tensor,
    traffic_edges: torch.Tensor,
    traffic_weights: torch.Tensor,
    alpha: float = 1.0e-6,
) -> dict[str, torch.Tensor]:
    numerator, denominator, ratio = hard_limiting_cut_batch(
        assignment.unsqueeze(0),
        structural_edges,
        traffic_edges,
        traffic_weights,
        alpha=alpha,
    )
    return {
        "numerator": numerator[0],
        "denominator": denominator[0],
        "ratio": ratio[0],
    }


def refine_partition_local_search(
    assignment: torch.Tensor,
    structural_edges: torch.Tensor,
    traffic_edges: torch.Tensor,
    traffic_weights: torch.Tensor,
    alpha: float = 1.0e-6,
    max_passes: int = 32,
) -> dict[str, torch.Tensor | int]:
    assignment = assignment.to(torch.bool).clone()
    best_metrics = hard_limiting_cut(
        assignment,
        structural_edges,
        traffic_edges,
        traffic_weights,
        alpha=alpha,
    )
    num_nodes = int(assignment.shape[0])
    improvement_steps = 0

    for _ in range(max_passes):
        ones = int(assignment.sum().item())
        current_ratio = float(best_metrics["ratio"].item())
        best_flip_index = -1
        best_flip_metrics: dict[str, torch.Tensor] | None = None

        for node_index in range(num_nodes):
            next_ones = ones - 1 if bool(assignment[node_index].item()) else ones + 1
            if next_ones <= 0 or next_ones >= num_nodes:
                continue
            candidate = assignment.clone()
            candidate[node_index] = ~candidate[node_index]
            candidate_metrics = hard_limiting_cut(
                candidate,
                structural_edges,
                traffic_edges,
                traffic_weights,
                alpha=alpha,
            )
            if float(candidate_metrics["denominator"].item()) <= 0.0:
                continue
            candidate_ratio = float(candidate_metrics["ratio"].item())
            if candidate_ratio + 1.0e-12 < current_ratio:
                current_ratio = candidate_ratio
                best_flip_index = node_index
                best_flip_metrics = candidate_metrics

        if best_flip_metrics is None:
            break

        assignment[best_flip_index] = ~assignment[best_flip_index]
        best_metrics = best_flip_metrics
        improvement_steps += 1

    return {
        "assignment": assignment.to(torch.int64),
        "numerator": best_metrics["numerator"],
        "denominator": best_metrics["denominator"],
        "ratio": best_metrics["ratio"],
        "improvement_steps": improvement_steps,
    }


def soft_limiting_cut(
    probabilities: torch.Tensor,
    structural_edges: torch.Tensor,
    traffic_edges: torch.Tensor,
    traffic_weights: torch.Tensor,
    alpha: float = 1.0e-6,
) -> dict[str, torch.Tensor]:
    structural_src, structural_dst = structural_edges
    traffic_src, traffic_dst = traffic_edges

    structural_q = (
        probabilities[structural_src]
        + probabilities[structural_dst]
        - 2.0 * probabilities[structural_src] * probabilities[structural_dst]
    )
    traffic_q = (
        probabilities[traffic_src]
        + probabilities[traffic_dst]
        - 2.0 * probabilities[traffic_src] * probabilities[traffic_dst]
    )

    denominator = structural_q.sum()
    numerator = (traffic_q * traffic_weights).sum()
    ratio = numerator / (denominator + alpha)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "ratio": ratio,
    }


def balance_penalty(probabilities: torch.Tensor, target_balance: float = 0.5) -> torch.Tensor:
    return (probabilities.mean() - target_balance) ** 2


def sharpness_penalty(probabilities: torch.Tensor) -> torch.Tensor:
    return (probabilities * (1.0 - probabilities)).mean()


def cut_activity_penalty(expected_cut_size: torch.Tensor, min_cut_size: float) -> torch.Tensor:
    return torch.relu(torch.as_tensor(min_cut_size, device=expected_cut_size.device) - expected_cut_size) ** 2


def decode_threshold(probabilities: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (probabilities > threshold).to(torch.int64)


def decode_sweep_cut(
    probabilities: torch.Tensor,
    structural_edges: torch.Tensor,
    traffic_edges: torch.Tensor,
    traffic_weights: torch.Tensor,
    alpha: float = 1.0e-6,
    refine: bool = True,
    local_search_max_passes: int = 32,
) -> dict[str, torch.Tensor]:
    order = torch.argsort(probabilities)
    n = probabilities.shape[0]
    candidates = []
    for cut_index in range(1, n):
        assignment = torch.zeros(n, dtype=torch.bool, device=probabilities.device)
        assignment[order[:cut_index]] = True
        candidates.append(assignment)

    all_assignments = torch.stack(candidates, dim=0)
    numerator, denominator, ratio = hard_limiting_cut_batch(
        all_assignments,
        structural_edges,
        traffic_edges,
        traffic_weights,
        alpha=alpha,
    )
    valid = denominator > 0
    masked_ratio = torch.where(valid, ratio, torch.full_like(ratio, float("inf")))
    best_index = int(torch.argmin(masked_ratio).item())
    decoded = {
        "assignment": all_assignments[best_index].to(torch.int64),
        "numerator": numerator[best_index],
        "denominator": denominator[best_index],
        "ratio": masked_ratio[best_index],
        "improvement_steps": 0,
    }
    if refine:
        refined = refine_partition_local_search(
            decoded["assignment"],
            structural_edges,
            traffic_edges,
            traffic_weights,
            alpha=alpha,
            max_passes=local_search_max_passes,
        )
        decoded = {
            "assignment": refined["assignment"],
            "numerator": refined["numerator"],
            "denominator": refined["denominator"],
            "ratio": refined["ratio"],
            "improvement_steps": int(refined["improvement_steps"]),
        }
    return decoded
