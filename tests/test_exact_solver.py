from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphcuts.exact import ExactSolverConfig, brute_force_exact_limiting_cut


def _edge_tensor(edges: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(edges, dtype=torch.int64).t().contiguous()


class ExactSolverTests(unittest.TestCase):
    def test_two_node_graph_has_single_valid_cut(self) -> None:
        structural_edges = _edge_tensor([(0, 1)])
        traffic_edges = _edge_tensor([(0, 1)])
        traffic_weights = torch.tensor([3.0], dtype=torch.float32)

        result = brute_force_exact_limiting_cut(
            structural_edges,
            traffic_edges,
            traffic_weights,
            num_nodes=2,
            config=ExactSolverConfig(device="cpu", alpha=0.0),
        )

        self.assertEqual(result["assignment"].tolist(), [0, 1])
        self.assertAlmostEqual(float(result["numerator"]), 3.0)
        self.assertAlmostEqual(float(result["denominator"]), 1.0)
        self.assertAlmostEqual(float(result["ratio"]), 3.0)

    def test_path_graph_prefers_cutting_the_middle_node(self) -> None:
        structural_edges = _edge_tensor([(0, 1), (1, 2)])
        traffic_edges = _edge_tensor([(0, 1), (0, 2), (1, 2)])
        traffic_weights = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)

        result = brute_force_exact_limiting_cut(
            structural_edges,
            traffic_edges,
            traffic_weights,
            num_nodes=3,
            config=ExactSolverConfig(device="cpu", alpha=0.0),
        )

        self.assertEqual(result["assignment"].tolist(), [0, 1, 0])
        self.assertAlmostEqual(float(result["numerator"]), 2.0)
        self.assertAlmostEqual(float(result["denominator"]), 2.0)
        self.assertAlmostEqual(float(result["ratio"]), 1.0)

    def test_invalid_constraints_raise_runtime_error(self) -> None:
        structural_edges = _edge_tensor([(0, 1)])
        traffic_edges = _edge_tensor([(0, 1)])
        traffic_weights = torch.tensor([1.0], dtype=torch.float32)

        with self.assertRaises(RuntimeError):
            brute_force_exact_limiting_cut(
                structural_edges,
                traffic_edges,
                traffic_weights,
                num_nodes=2,
                config=ExactSolverConfig(device="cpu", min_partition_size=2),
            )


if __name__ == "__main__":
    unittest.main()
