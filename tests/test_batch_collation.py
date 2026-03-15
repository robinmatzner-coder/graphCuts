from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphcuts.data import collate_graph_batch, generate_sample
from graphcuts.models import DualChannelMPNN


class BatchCollationTests(unittest.TestCase):
    def test_batched_forward_matches_individual_graph_forwards(self) -> None:
        sample_a = generate_sample(
            num_nodes=8,
            graph_family="erdos_renyi",
            traffic_regime="sparse_random",
            seed=3,
            alpha=1.0e-6,
            max_exact_nodes=8,
            exact_batch_size=1024,
        )
        sample_b = generate_sample(
            num_nodes=10,
            graph_family="barabasi_albert",
            traffic_regime="community_aligned",
            seed=11,
            alpha=1.0e-6,
            max_exact_nodes=10,
            exact_batch_size=1024,
        )
        batch = collate_graph_batch([sample_a, sample_b])

        model = DualChannelMPNN(
            input_dim=sample_a["node_features"].shape[1],
            hidden_dim=16,
            num_layers=2,
            dropout=0.0,
        )
        model.eval()

        with torch.no_grad():
            logits_a = model(
                sample_a["node_features"],
                sample_a["structural_edges"],
                sample_a["traffic_edges"],
                sample_a["traffic_weights"],
            )
            logits_b = model(
                sample_b["node_features"],
                sample_b["structural_edges"],
                sample_b["traffic_edges"],
                sample_b["traffic_weights"],
            )
            batch_logits = model(
                batch["node_features"],
                batch["structural_edges"],
                batch["traffic_edges"],
                batch["traffic_weights"],
            )

        first_start, first_end = batch["graph_node_slices"][0]
        second_start, second_end = batch["graph_node_slices"][1]
        self.assertTrue(torch.allclose(logits_a, batch_logits[first_start:first_end]))
        self.assertTrue(torch.allclose(logits_b, batch_logits[second_start:second_end]))
        self.assertTrue(bool(batch["graph_has_label"][0].item()))
        self.assertTrue(bool(batch["graph_has_label"][1].item()))


if __name__ == "__main__":
    unittest.main()
