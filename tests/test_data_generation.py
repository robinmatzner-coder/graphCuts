from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphcuts.data import generate_dataset_bundle, load_dataset_bundle, save_dataset_bundle


class DatasetGenerationTests(unittest.TestCase):
    def test_compressed_round_trip_works(self) -> None:
        bundle = generate_dataset_bundle(
            num_samples=4,
            min_nodes=8,
            max_nodes=8,
            max_exact_nodes=0,
            seed=3,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "dataset.pt.xz"
            save_dataset_bundle(bundle, path, compression="xz")
            loaded = load_dataset_bundle(path)
        self.assertEqual(bundle["metadata"]["seed"], loaded["metadata"]["seed"])
        self.assertEqual(len(bundle["train"]), len(loaded["train"]))
        self.assertTrue(torch.equal(bundle["train"][0]["node_features"], loaded["train"][0]["node_features"]))

    @unittest.skipUnless(importlib.util.find_spec("ray") is not None, "ray is not installed")
    def test_multiworker_generation_matches_single_worker(self) -> None:
        common_kwargs = {
            "num_samples": 12,
            "min_nodes": 8,
            "max_nodes": 10,
            "max_exact_nodes": 0,
            "seed": 11,
            "graph_families": ["erdos_renyi", "barabasi_albert", "watts_strogatz"],
            "sparse_extra_edge_range": (0.05, 0.2),
        }
        single_worker = generate_dataset_bundle(num_workers=1, **common_kwargs)
        multi_worker = generate_dataset_bundle(num_workers=2, **common_kwargs)

        self.assertEqual(single_worker["metadata"]["split"], multi_worker["metadata"]["split"])
        self.assertEqual(single_worker["metadata"]["graph_families"], multi_worker["metadata"]["graph_families"])
        self.assertEqual(multi_worker["metadata"]["num_workers"], 2)
        self.assertEqual(multi_worker["metadata"]["parallel_backend"], "ray")

        for split in ("train", "val", "test"):
            self.assertEqual(len(single_worker[split]), len(multi_worker[split]))
            for left, right in zip(single_worker[split], multi_worker[split], strict=True):
                self.assertEqual(left["num_nodes"], right["num_nodes"])
                self.assertEqual(left["metadata"]["graph_family"], right["metadata"]["graph_family"])
                self.assertEqual(left["metadata"]["traffic_regime"], right["metadata"]["traffic_regime"])
                self.assertTrue(torch.equal(left["structural_edges"], right["structural_edges"]))
                self.assertTrue(torch.equal(left["traffic_edges"], right["traffic_edges"]))
                self.assertTrue(torch.equal(left["traffic_weights"], right["traffic_weights"]))
                self.assertTrue(torch.equal(left["node_features"], right["node_features"]))

    def test_worker_count_is_clamped_to_sample_count(self) -> None:
        bundle = generate_dataset_bundle(
            num_samples=3,
            min_nodes=8,
            max_nodes=8,
            max_exact_nodes=0,
            seed=5,
            num_workers=8,
        )
        self.assertEqual(bundle["metadata"]["num_workers"], 3)


if __name__ == "__main__":
    unittest.main()
