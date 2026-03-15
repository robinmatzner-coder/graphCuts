from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import gzip
import lzma
import math
import random
from pathlib import Path
from typing import Callable

import networkx as nx
import numpy as np
import torch
from torch.utils.data import Dataset

from graphcuts.exact import ExactSolverConfig, brute_force_exact_limiting_cut
from graphcuts.utils import ensure_parent_dir, to_directed_edges


GRAPH_FAMILIES = [
    "erdos_renyi",
    "barabasi_albert",
    "watts_strogatz",
    "stochastic_block_model",
    "random_geometric",
    "grid_shortcuts",
]

TRAFFIC_REGIMES = [
    "sparse_random",
    "community_aligned",
    "community_opposing",
    "hub_dominated",
    "distance_based",
    "low_rank_latent",
]


class GraphSampleDataset(Dataset):
    def __init__(self, samples: list[dict]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return ensure_sample_precomputed(self.samples[index])


def ensure_sample_precomputed(sample: dict) -> dict:
    if "structural_edges_directed" not in sample or "structural_weights_directed" not in sample:
        structural_weights = torch.ones(sample["structural_edges"].shape[1], dtype=torch.float32)
        structural_edges_directed, structural_weights_directed = to_directed_edges(sample["structural_edges"], structural_weights)
        sample["structural_edges_directed"] = structural_edges_directed
        sample["structural_weights_directed"] = structural_weights_directed
    if "traffic_edges_directed" not in sample or "traffic_weights_directed" not in sample:
        traffic_edges_directed, traffic_weights_directed = to_directed_edges(sample["traffic_edges"], sample["traffic_weights"])
        sample["traffic_edges_directed"] = traffic_edges_directed
        sample["traffic_weights_directed"] = traffic_weights_directed
    return sample


def collate_graph_batch(batch: list[dict]) -> dict:
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    node_features: list[torch.Tensor] = []
    structural_edges: list[torch.Tensor] = []
    structural_edges_directed: list[torch.Tensor] = []
    structural_weights_directed: list[torch.Tensor] = []
    traffic_edges: list[torch.Tensor] = []
    traffic_edges_directed: list[torch.Tensor] = []
    traffic_weights: list[torch.Tensor] = []
    traffic_weights_directed: list[torch.Tensor] = []
    label_partitions: list[torch.Tensor] = []
    graph_node_slices: list[tuple[int, int]] = []
    graph_structural_edge_slices: list[tuple[int, int]] = []
    graph_traffic_edge_slices: list[tuple[int, int]] = []
    graph_has_label: list[bool] = []

    node_offset = 0
    structural_edge_offset = 0
    traffic_edge_offset = 0
    for sample in batch:
        sample = ensure_sample_precomputed(sample)
        num_nodes = int(sample["num_nodes"])
        sample_structural_edges = sample["structural_edges"]
        sample_structural_edges_directed = sample["structural_edges_directed"]
        sample_structural_weights_directed = sample["structural_weights_directed"]
        sample_traffic_edges = sample["traffic_edges"]
        sample_traffic_edges_directed = sample["traffic_edges_directed"]
        sample_traffic_weights = sample["traffic_weights"]
        sample_traffic_weights_directed = sample["traffic_weights_directed"]

        node_features.append(sample["node_features"])
        structural_edges.append(sample_structural_edges + node_offset)
        structural_edges_directed.append(sample_structural_edges_directed + node_offset)
        structural_weights_directed.append(sample_structural_weights_directed)
        traffic_edges.append(sample_traffic_edges + node_offset)
        traffic_edges_directed.append(sample_traffic_edges_directed + node_offset)
        traffic_weights.append(sample_traffic_weights)
        traffic_weights_directed.append(sample_traffic_weights_directed)
        graph_node_slices.append((node_offset, node_offset + num_nodes))
        graph_structural_edge_slices.append(
            (
                structural_edge_offset,
                structural_edge_offset + sample_structural_edges.shape[1],
            )
        )
        graph_traffic_edge_slices.append(
            (
                traffic_edge_offset,
                traffic_edge_offset + sample_traffic_edges.shape[1],
            )
        )
        if "label_partition" in sample:
            label_partitions.append(sample["label_partition"])
            graph_has_label.append(True)
        else:
            label_partitions.append(torch.zeros(num_nodes, dtype=torch.int64))
            graph_has_label.append(False)

        node_offset += num_nodes
        structural_edge_offset += sample_structural_edges.shape[1]
        traffic_edge_offset += sample_traffic_edges.shape[1]

    return {
        "num_graphs": len(batch),
        "node_features": torch.cat(node_features, dim=0),
        "structural_edges": torch.cat(structural_edges, dim=1),
        "structural_edges_directed": torch.cat(structural_edges_directed, dim=1),
        "structural_weights_directed": torch.cat(structural_weights_directed, dim=0),
        "traffic_edges": torch.cat(traffic_edges, dim=1),
        "traffic_edges_directed": torch.cat(traffic_edges_directed, dim=1),
        "traffic_weights": torch.cat(traffic_weights, dim=0),
        "traffic_weights_directed": torch.cat(traffic_weights_directed, dim=0),
        "label_partition": torch.cat(label_partitions, dim=0),
        "graph_has_label": torch.tensor(graph_has_label, dtype=torch.bool),
        "graph_node_slices": graph_node_slices,
        "graph_structural_edge_slices": graph_structural_edge_slices,
        "graph_traffic_edge_slices": graph_traffic_edge_slices,
    }


def _dataset_compression_for_path(path: Path) -> str:
    suffixes = path.suffixes
    if suffixes[-2:] == [".pt", ".xz"] or (suffixes and suffixes[-1] == ".xz"):
        return "xz"
    if suffixes[-2:] == [".pt", ".gz"] or (suffixes and suffixes[-1] == ".gz"):
        return "gzip"
    return "none"


def load_dataset_bundle(path: str | Path) -> dict:
    dataset_path = Path(path)
    compression = _dataset_compression_for_path(dataset_path)
    if compression == "xz":
        with lzma.open(dataset_path, "rb") as handle:
            return torch.load(handle, map_location="cpu")
    if compression == "gzip":
        with gzip.open(dataset_path, "rb") as handle:
            return torch.load(handle, map_location="cpu")
    return torch.load(dataset_path, map_location="cpu")


def _rng(seed: int | None = None) -> random.Random:
    return random.Random(seed)


def _connected_graph(graph: nx.Graph, seed: int) -> nx.Graph:
    if nx.is_connected(graph):
        return graph
    components = [graph.subgraph(component).copy() for component in nx.connected_components(graph)]
    components.sort(key=lambda component: component.number_of_nodes(), reverse=True)
    base = components[0]
    next_node = base.number_of_nodes()
    relabeled = nx.convert_node_labels_to_integers(base)
    return relabeled


def _target_sparse_edge_count(
    num_nodes: int,
    sparse_extra_edge_range: tuple[float, float],
    rng: random.Random,
) -> int:
    low, high = sparse_extra_edge_range
    if low > high:
        raise ValueError("Sparse extra edge range must satisfy low <= high.")
    extra_fraction = rng.uniform(low, high)
    target_edges = int(round(num_nodes * (1.0 + extra_fraction)))
    max_edges = num_nodes * (num_nodes - 1) // 2
    return max(num_nodes, min(target_edges, max_edges))


def _rebalance_graph_edges(
    graph: nx.Graph,
    target_edges: int,
    rng: random.Random,
) -> nx.Graph:
    graph = graph.copy()
    max_edges = graph.number_of_nodes() * (graph.number_of_nodes() - 1) // 2
    target_edges = max(graph.number_of_nodes() - 1, min(target_edges, max_edges))

    while graph.number_of_edges() > target_edges:
        removable_edges = [edge for edge in graph.edges() if edge not in set(nx.bridges(graph))]
        if not removable_edges:
            break
        edge = removable_edges[rng.randrange(len(removable_edges))]
        graph.remove_edge(*edge)

    if graph.number_of_edges() < target_edges:
        non_edges = list(nx.non_edges(graph))
        rng.shuffle(non_edges)
        while graph.number_of_edges() < target_edges and non_edges:
            u, v = non_edges.pop()
            graph.add_edge(u, v)

    return nx.convert_node_labels_to_integers(graph)


def _generate_structural_graph(
    num_nodes: int,
    family: str,
    seed: int,
    sparse_extra_edge_range: tuple[float, float] | None = None,
) -> tuple[nx.Graph, dict]:
    rng = _rng(seed)
    if family == "erdos_renyi":
        probability = rng.uniform(0.12, 0.35)
        graph = nx.erdos_renyi_graph(num_nodes, probability, seed=seed)
        params = {"p": probability}
    elif family == "barabasi_albert":
        attachment = 1 if sparse_extra_edge_range is not None else rng.randint(2, max(2, min(6, num_nodes - 1)))
        graph = nx.barabasi_albert_graph(num_nodes, attachment, seed=seed)
        params = {"m": attachment}
    elif family == "watts_strogatz":
        if sparse_extra_edge_range is not None:
            neighbors = 2
        else:
            neighbors = max(2, 2 * rng.randint(1, max(1, min(4, (num_nodes - 1) // 2))))
        rewire = rng.uniform(0.05, 0.35)
        graph = nx.watts_strogatz_graph(num_nodes, neighbors, rewire, seed=seed)
        params = {"k": neighbors, "beta": rewire}
    elif family == "stochastic_block_model":
        blocks = rng.randint(2, min(4, num_nodes))
        raw = np.random.default_rng(seed).dirichlet(np.ones(blocks))
        sizes = np.maximum(1, np.floor(raw * num_nodes).astype(int))
        while sizes.sum() < num_nodes:
            sizes[np.argmin(sizes)] += 1
        while sizes.sum() > num_nodes:
            sizes[np.argmax(sizes)] -= 1
        intra = rng.uniform(0.25, 0.55)
        inter = rng.uniform(0.01, 0.12)
        probs = [[intra if i == j else inter for j in range(blocks)] for i in range(blocks)]
        graph = nx.stochastic_block_model(list(map(int, sizes)), probs, seed=seed)
        params = {"sizes": list(map(int, sizes)), "intra": intra, "inter": inter}
    elif family == "random_geometric":
        radius = rng.uniform(0.24, 0.42)
        graph = nx.random_geometric_graph(num_nodes, radius, seed=seed)
        params = {"radius": radius}
    elif family == "grid_shortcuts":
        rows = max(2, int(math.sqrt(num_nodes)))
        cols = max(2, math.ceil(num_nodes / rows))
        grid = nx.grid_2d_graph(rows, cols)
        graph = nx.convert_node_labels_to_integers(grid)
        if graph.number_of_nodes() > num_nodes:
            to_remove = list(range(num_nodes, graph.number_of_nodes()))
            graph.remove_nodes_from(to_remove)
            graph = nx.convert_node_labels_to_integers(graph)
        shortcut_count = max(1, num_nodes // 6)
        for _ in range(shortcut_count):
            u = rng.randrange(graph.number_of_nodes())
            v = rng.randrange(graph.number_of_nodes())
            if u != v:
                graph.add_edge(u, v)
        params = {"rows": rows, "cols": cols, "shortcuts": shortcut_count}
    else:
        raise ValueError(f"Unknown graph family: {family}")

    graph = nx.convert_node_labels_to_integers(_connected_graph(graph, seed))
    if graph.number_of_nodes() != num_nodes:
        available_nodes = graph.number_of_nodes()
        if available_nodes < num_nodes:
            for node in range(available_nodes, num_nodes):
                graph.add_node(node)
                anchor = rng.randrange(max(1, node))
                graph.add_edge(node, anchor)
        graph = nx.convert_node_labels_to_integers(graph)
    if sparse_extra_edge_range is not None:
        target_edges = _target_sparse_edge_count(num_nodes, sparse_extra_edge_range, rng)
        graph = _rebalance_graph_edges(graph, target_edges=target_edges, rng=rng)
        params["target_edges"] = target_edges
        params["sparse_extra_edge_range"] = list(sparse_extra_edge_range)
    return graph, params


def _latent_groups(num_nodes: int, seed: int) -> np.ndarray:
    groups = min(4, max(2, num_nodes // 4))
    rng = np.random.default_rng(seed)
    return rng.integers(0, groups, size=num_nodes)


def _all_pairs_shortest_path_lengths(graph: nx.Graph) -> dict[int, dict[int, int]]:
    return dict(nx.all_pairs_shortest_path_length(graph))


def _generate_traffic(
    graph: nx.Graph,
    regime: str,
    seed: int,
    latent_groups: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    rng = np.random.default_rng(seed)
    num_nodes = graph.number_of_nodes()
    weights: dict[tuple[int, int], float] = {}
    degrees = dict(graph.degree())

    def add_weight(u: int, v: int, weight: float) -> None:
        if u == v or weight <= 0:
            return
        a, b = sorted((int(u), int(v)))
        weights[(a, b)] = weights.get((a, b), 0.0) + float(weight)

    if regime == "sparse_random":
        edge_count = max(num_nodes, 2 * graph.number_of_edges())
        for _ in range(edge_count):
            u, v = rng.choice(num_nodes, size=2, replace=False)
            add_weight(u, v, float(rng.gamma(2.0, 1.0)))
        params = {"random_edge_count": edge_count}
    elif regime == "community_aligned":
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                if latent_groups[u] == latent_groups[v] and rng.random() < 0.55:
                    add_weight(u, v, float(1.0 + rng.gamma(2.0, 1.5)))
        params = {"mode": "within_group"}
    elif regime == "community_opposing":
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                if latent_groups[u] != latent_groups[v] and rng.random() < 0.45:
                    add_weight(u, v, float(1.0 + rng.gamma(2.0, 1.5)))
        params = {"mode": "across_group"}
    elif regime == "hub_dominated":
        hubs = sorted(degrees, key=degrees.get, reverse=True)[: max(2, num_nodes // 6)]
        for hub in hubs:
            for node in range(num_nodes):
                if node != hub and rng.random() < 0.65:
                    add_weight(hub, node, float(1.0 + rng.gamma(2.5, 1.0)))
        params = {"hubs": hubs}
    elif regime == "distance_based":
        distances = _all_pairs_shortest_path_lengths(graph)
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                distance = distances[u][v]
                weight = 1.0 / max(distance, 1)
                if rng.random() < min(0.85, 0.25 + weight):
                    add_weight(u, v, float(weight + rng.uniform(0.0, 0.5)))
        params = {"mode": "inverse_shortest_path"}
    elif regime == "low_rank_latent":
        latent = rng.normal(size=(num_nodes, 3))
        score = latent @ latent.T
        score = score - score.min() + 0.1
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                if rng.random() < 0.35:
                    add_weight(u, v, float(score[u, v]))
        params = {"latent_dim": 3}
    else:
        raise ValueError(f"Unknown traffic regime: {regime}")

    if not weights:
        u, v = 0, min(1, num_nodes - 1)
        add_weight(u, v, 1.0)

    traffic_edges = torch.tensor(list(weights.keys()), dtype=torch.int64).t().contiguous()
    traffic_weights = torch.tensor(list(weights.values()), dtype=torch.float32)
    return traffic_edges, traffic_weights, params


def _structural_edges(graph: nx.Graph) -> torch.Tensor:
    edges = [(min(u, v), max(u, v)) for u, v in graph.edges() if u != v]
    edges = sorted(set(edges))
    return torch.tensor(edges, dtype=torch.int64).t().contiguous()


def _node_features(graph: nx.Graph, traffic_edges: torch.Tensor, traffic_weights: torch.Tensor) -> torch.Tensor:
    num_nodes = graph.number_of_nodes()
    degrees = torch.tensor([graph.degree(node) for node in range(num_nodes)], dtype=torch.float32)
    clustering = torch.tensor(
        [nx.clustering(graph, node) for node in range(num_nodes)],
        dtype=torch.float32,
    )
    traffic_degree = torch.zeros(num_nodes, dtype=torch.float32)
    src, dst = traffic_edges
    traffic_degree.index_add_(0, src, traffic_weights)
    traffic_degree.index_add_(0, dst, traffic_weights)
    max_degree = torch.clamp(degrees.max(), min=1.0)
    max_traffic = torch.clamp(traffic_degree.max(), min=1.0)
    features = torch.stack(
        [
            degrees,
            degrees / max_degree,
            traffic_degree,
            traffic_degree / max_traffic,
            clustering,
        ],
        dim=-1,
    )
    return features


def generate_sample(
    num_nodes: int,
    graph_family: str,
    traffic_regime: str,
    seed: int,
    alpha: float,
    max_exact_nodes: int,
    exact_batch_size: int,
    sparse_extra_edge_range: tuple[float, float] | None = None,
) -> dict:
    graph, graph_params = _generate_structural_graph(
        num_nodes,
        graph_family,
        seed,
        sparse_extra_edge_range=sparse_extra_edge_range,
    )
    structural_edges = _structural_edges(graph)
    latent_groups = _latent_groups(num_nodes, seed)
    traffic_edges, traffic_weights, traffic_params = _generate_traffic(graph, traffic_regime, seed + 997, latent_groups)
    node_features = _node_features(graph, traffic_edges, traffic_weights)
    sample = {
        "num_nodes": num_nodes,
        "node_features": node_features,
        "structural_edges": structural_edges,
        "traffic_edges": traffic_edges,
        "traffic_weights": traffic_weights,
        "metadata": {
            "graph_family": graph_family,
            "graph_params": graph_params,
            "traffic_regime": traffic_regime,
            "traffic_params": traffic_params,
            "seed": seed,
        },
    }

    if num_nodes <= max_exact_nodes:
        solution = brute_force_exact_limiting_cut(
            structural_edges,
            traffic_edges,
            traffic_weights,
            num_nodes=num_nodes,
            config=ExactSolverConfig(alpha=alpha, batch_size=exact_batch_size),
        )
        sample["label_partition"] = solution["assignment"].to(torch.int64)
        sample["label_ratio"] = torch.tensor(float(solution["ratio"]), dtype=torch.float32)
        sample["label_numerator"] = torch.tensor(float(solution["numerator"]), dtype=torch.float32)
        sample["label_denominator"] = torch.tensor(float(solution["denominator"]), dtype=torch.float32)
    return sample


def _generate_sample_from_spec(sample_spec: dict) -> dict:
    return generate_sample(
        num_nodes=int(sample_spec["num_nodes"]),
        graph_family=str(sample_spec["graph_family"]),
        traffic_regime=str(sample_spec["traffic_regime"]),
        seed=int(sample_spec["seed"]),
        alpha=float(sample_spec["alpha"]),
        max_exact_nodes=int(sample_spec["max_exact_nodes"]),
        exact_batch_size=int(sample_spec["exact_batch_size"]),
        sparse_extra_edge_range=sample_spec["sparse_extra_edge_range"],
    )


def _sample_progress_summary(sample: dict) -> dict[str, object]:
    return {
        "graph_family": str(sample["metadata"]["graph_family"]),
        "num_nodes": int(sample["num_nodes"]),
        "has_exact_label": "label_ratio" in sample,
    }


def _split_specs_into_chunks(sample_specs: list[dict], num_workers: int) -> list[list[dict]]:
    if not sample_specs:
        return []
    chunk_count = min(num_workers, len(sample_specs))
    chunk_size = math.ceil(len(sample_specs) / chunk_count)
    return [
        sample_specs[start : start + chunk_size]
        for start in range(0, len(sample_specs), chunk_size)
    ]


def _generate_sample_chunk(chunk_index: int, sample_specs: list[dict]) -> tuple[int, list[tuple[int, dict]]]:
    return (
        chunk_index,
        [
            (int(sample_spec["index"]), _generate_sample_from_spec(sample_spec))
            for sample_spec in sample_specs
        ],
    )


def _load_ray():
    try:
        import ray
    except ImportError:  # pragma: no cover - depends on environment.
        return None
    return ray


@lru_cache(maxsize=1)
def _ray_backend():
    ray = _load_ray()
    if ray is None:
        return None

    @ray.remote(num_cpus=0)
    class ProgressActor:
        def __init__(self, total_samples: int) -> None:
            self.total_samples = total_samples
            self.completed = 0
            self.latest_sample_summary: dict[str, object] | None = None

        def update(self, sample_summary: dict[str, object]) -> None:
            self.completed += 1
            self.latest_sample_summary = sample_summary

        def snapshot(self) -> dict[str, object]:
            return {
                "completed": self.completed,
                "total": self.total_samples,
                "latest_sample_summary": self.latest_sample_summary,
            }

    @ray.remote
    def generate_chunk_remote(chunk_index: int, sample_specs: list[dict], progress_actor) -> tuple[int, list[tuple[int, dict]]]:
        results: list[tuple[int, dict]] = []
        for sample_spec in sample_specs:
            sample = _generate_sample_from_spec(sample_spec)
            progress_actor.update.remote(_sample_progress_summary(sample))
            results.append((int(sample_spec["index"]), sample))
        return chunk_index, results

    return ray, ProgressActor, generate_chunk_remote


def _generate_with_thread_pool(
    sample_chunks: list[list[dict]],
    samples: list[dict | None],
    num_samples: int,
    num_workers: int,
    progress_callback: Callable[[dict], None] | None,
) -> str:
    completed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_chunk = {
            executor.submit(_generate_sample_chunk, chunk_index, sample_chunk): chunk_index
            for chunk_index, sample_chunk in enumerate(sample_chunks, start=1)
        }
        for future in as_completed(future_to_chunk):
            _, chunk_results = future.result()
            for sample_index, sample in chunk_results:
                samples[sample_index] = sample
                completed += 1
                if progress_callback is not None:
                    progress_callback(
                        {
                            "kind": "sample",
                            "completed": completed,
                            "total": num_samples,
                            "sample_summary": _sample_progress_summary(sample),
                        }
                    )
    return "thread"


def _generate_with_ray(
    sample_chunks: list[list[dict]],
    samples: list[dict | None],
    num_samples: int,
    num_workers: int,
    progress_callback: Callable[[dict], None] | None,
) -> str:
    backend = _ray_backend()
    if backend is None:
        return _generate_with_thread_pool(
            sample_chunks=sample_chunks,
            samples=samples,
            num_samples=num_samples,
            num_workers=num_workers,
            progress_callback=progress_callback,
        )
    ray, ProgressActor, generate_chunk_remote = backend
    started_ray = False
    if not ray.is_initialized():
        ray.init(
            num_cpus=num_workers,
            ignore_reinit_error=True,
            include_dashboard=False,
            logging_level="ERROR",
        )
        started_ray = True
    progress_actor = ProgressActor.remote(num_samples)
    chunk_refs = [
        generate_chunk_remote.options(num_cpus=1).remote(chunk_index, sample_chunk, progress_actor)
        for chunk_index, sample_chunk in enumerate(sample_chunks, start=1)
    ]
    pending_refs = list(chunk_refs)
    completed_reported = 0
    try:
        while pending_refs:
            ready_refs, pending_refs = ray.wait(pending_refs, num_returns=1, timeout=0.2)
            snapshot = ray.get(progress_actor.snapshot.remote())
            snapshot_completed = int(snapshot["completed"])
            if progress_callback is not None and snapshot_completed > completed_reported:
                completed_reported = snapshot_completed
                progress_callback(
                    {
                        "kind": "sample",
                        "completed": snapshot_completed,
                        "total": num_samples,
                        "sample_summary": snapshot["latest_sample_summary"],
                    }
                )
            for ready_ref in ready_refs:
                _, chunk_results = ray.get(ready_ref)
                for sample_index, sample in chunk_results:
                    samples[sample_index] = sample
    finally:
        if started_ray:
            ray.shutdown()
    return "ray"


def _default_family_holdouts(seed: int) -> tuple[str, str]:
    ordered_families = sorted(GRAPH_FAMILIES)
    val_index = seed % len(ordered_families)
    test_index = (val_index + 1) % len(ordered_families)
    return ordered_families[val_index], ordered_families[test_index]


def _default_size_holdouts(min_nodes: int, max_nodes: int) -> tuple[int, int]:
    if max_nodes - min_nodes < 2:
        raise ValueError("Graph-size holdout requires at least three distinct graph sizes.")
    span = max_nodes - min_nodes
    train_max_nodes = min_nodes + max(1, span // 2)
    val_max_nodes = min(max_nodes - 1, train_max_nodes + max(1, span // 4))
    if train_max_nodes >= val_max_nodes:
        val_max_nodes = min(max_nodes - 1, train_max_nodes + 1)
    if train_max_nodes >= val_max_nodes:
        raise ValueError("Could not derive non-empty graph-size holdout ranges from the requested node range.")
    return train_max_nodes, val_max_nodes


def _annotate_split(samples: list[dict], split_name: str) -> list[dict]:
    annotated = []
    for sample in samples:
        sample_copy = dict(sample)
        metadata = dict(sample["metadata"])
        metadata["split"] = split_name
        sample_copy["metadata"] = metadata
        annotated.append(sample_copy)
    return annotated


def _split_random(
    samples: list[dict],
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    num_samples = len(samples)
    train_end = int(num_samples * train_ratio)
    val_end = int(num_samples * (train_ratio + val_ratio))
    return (
        _annotate_split(samples[:train_end], "train"),
        _annotate_split(samples[train_end:val_end], "val"),
        _annotate_split(samples[val_end:], "test"),
        {
            "strategy": "random",
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": max(0.0, 1.0 - train_ratio - val_ratio),
        },
    )


def _split_family_holdout(
    samples: list[dict],
    val_family: str | None,
    test_family: str | None,
    seed: int,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    default_val_family, default_test_family = _default_family_holdouts(seed)
    val_family = val_family or default_val_family
    test_family = test_family or default_test_family
    if val_family not in GRAPH_FAMILIES:
        raise ValueError(f"Unknown validation family: {val_family}")
    if test_family not in GRAPH_FAMILIES:
        raise ValueError(f"Unknown test family: {test_family}")
    if val_family == test_family:
        raise ValueError("Family-holdout requires distinct validation and test families.")

    train_samples = []
    val_samples = []
    test_samples = []
    for sample in samples:
        family = str(sample["metadata"]["graph_family"])
        if family == val_family:
            val_samples.append(sample)
        elif family == test_family:
            test_samples.append(sample)
        else:
            train_samples.append(sample)
    if not train_samples or not val_samples or not test_samples:
        raise ValueError("Family-holdout produced an empty split. Increase sample count or choose different families.")
    return (
        _annotate_split(train_samples, "train"),
        _annotate_split(val_samples, "val"),
        _annotate_split(test_samples, "test"),
        {
            "strategy": "family_holdout",
            "val_family": val_family,
            "test_family": test_family,
        },
    )


def _split_graph_size_holdout(
    samples: list[dict],
    min_nodes: int,
    max_nodes: int,
    train_max_nodes: int | None,
    val_max_nodes: int | None,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    if train_max_nodes is None or val_max_nodes is None:
        default_train_max_nodes, default_val_max_nodes = _default_size_holdouts(min_nodes, max_nodes)
        train_max_nodes = default_train_max_nodes if train_max_nodes is None else train_max_nodes
        val_max_nodes = default_val_max_nodes if val_max_nodes is None else val_max_nodes
    if not (min_nodes <= train_max_nodes < val_max_nodes < max_nodes):
        raise ValueError("Graph-size holdout requires min_nodes <= train_max_nodes < val_max_nodes < max_nodes.")

    train_samples = []
    val_samples = []
    test_samples = []
    for sample in samples:
        num_nodes = int(sample["num_nodes"])
        if num_nodes <= train_max_nodes:
            train_samples.append(sample)
        elif num_nodes <= val_max_nodes:
            val_samples.append(sample)
        else:
            test_samples.append(sample)
    if not train_samples or not val_samples or not test_samples:
        raise ValueError("Graph-size holdout produced an empty split. Increase sample count or widen the node range.")
    return (
        _annotate_split(train_samples, "train"),
        _annotate_split(val_samples, "val"),
        _annotate_split(test_samples, "test"),
        {
            "strategy": "graph_size_holdout",
            "train_max_nodes": train_max_nodes,
            "val_max_nodes": val_max_nodes,
            "test_min_nodes": val_max_nodes + 1,
        },
    )


def generate_dataset_bundle(
    num_samples: int,
    min_nodes: int = 8,
    max_nodes: int = 24,
    alpha: float = 1.0e-6,
    max_exact_nodes: int = 18,
    exact_batch_size: int = 65536,
    seed: int = 7,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    split_strategy: str = "random",
    val_family: str | None = None,
    test_family: str | None = None,
    train_max_nodes: int | None = None,
    val_max_nodes: int | None = None,
    graph_families: list[str] | None = None,
    sparse_extra_edge_range: tuple[float, float] | None = None,
    progress_callback: Callable[[dict], None] | None = None,
    num_workers: int = 1,
) -> dict:
    rng = _rng(seed)
    chosen_graph_families = graph_families if graph_families is not None else GRAPH_FAMILIES
    for family in chosen_graph_families:
        if family not in GRAPH_FAMILIES:
            raise ValueError(f"Unknown graph family: {family}")
    if num_workers < 1:
        raise ValueError("num_workers must be at least 1.")

    sample_specs = []
    for sample_index in range(num_samples):
        num_nodes = rng.randint(min_nodes, max_nodes)
        graph_family = rng.choice(chosen_graph_families)
        traffic_regime = rng.choice(TRAFFIC_REGIMES)
        sample_seed = seed * 10000 + sample_index
        sample_specs.append(
            {
                "index": sample_index,
                "num_nodes": num_nodes,
                "graph_family": graph_family,
                "traffic_regime": traffic_regime,
                "seed": sample_seed,
                "alpha": alpha,
                "max_exact_nodes": max_exact_nodes,
                "exact_batch_size": exact_batch_size,
                "sparse_extra_edge_range": sparse_extra_edge_range,
            }
        )

    samples: list[dict | None] = [None] * num_samples
    backend_used = "serial"
    if num_workers == 1:
        for sample_spec in sample_specs:
            sample = _generate_sample_from_spec(sample_spec)
            samples[int(sample_spec["index"])] = sample
            if progress_callback is not None:
                progress_callback(
                    {
                        "kind": "sample",
                        "completed": int(sample_spec["index"]) + 1,
                        "total": num_samples,
                        "sample_summary": _sample_progress_summary(sample),
                    }
                )
    else:
        sample_chunks = _split_specs_into_chunks(sample_specs, num_workers)
        effective_num_workers = len(sample_chunks)
        backend_used = _generate_with_ray(
            sample_chunks=sample_chunks,
            samples=samples,
            num_samples=num_samples,
            num_workers=effective_num_workers,
            progress_callback=progress_callback,
        )
    if num_workers == 1:
        effective_num_workers = 1

    ordered_samples = [sample for sample in samples if sample is not None]
    if len(ordered_samples) != num_samples:
        raise RuntimeError("Dataset generation did not produce the expected number of samples.")

    rng.shuffle(ordered_samples)
    if split_strategy == "random":
        train_samples, val_samples, test_samples, split_metadata = _split_random(
            ordered_samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
    elif split_strategy == "family_holdout":
        train_samples, val_samples, test_samples, split_metadata = _split_family_holdout(
            ordered_samples,
            val_family=val_family,
            test_family=test_family,
            seed=seed,
        )
    elif split_strategy == "graph_size_holdout":
        train_samples, val_samples, test_samples, split_metadata = _split_graph_size_holdout(
            ordered_samples,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            train_max_nodes=train_max_nodes,
            val_max_nodes=val_max_nodes,
        )
    else:
        raise ValueError(f"Unknown split strategy: {split_strategy}")

    return {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
        "metadata": {
            "alpha": alpha,
            "seed": seed,
            "graph_families": chosen_graph_families,
            "traffic_regimes": TRAFFIC_REGIMES,
            "max_exact_nodes": max_exact_nodes,
            "split": split_metadata,
            "sparse_extra_edge_range": list(sparse_extra_edge_range) if sparse_extra_edge_range is not None else None,
            "num_workers": effective_num_workers,
            "parallel_backend": backend_used,
        },
    }


def save_dataset_bundle(bundle: dict, path: str | Path, compression: str = "auto") -> None:
    ensure_parent_dir(path)
    dataset_path = Path(path)
    compression_mode = _dataset_compression_for_path(dataset_path) if compression == "auto" else compression
    if compression_mode not in {"none", "gzip", "xz"}:
        raise ValueError(f"Unsupported dataset compression mode: {compression_mode}")
    if compression_mode == "xz":
        with lzma.open(dataset_path, "wb", preset=9 | lzma.PRESET_EXTREME) as handle:
            torch.save(bundle, handle)
        return
    if compression_mode == "gzip":
        with gzip.open(dataset_path, "wb", compresslevel=9) as handle:
            torch.save(bundle, handle)
        return
    torch.save(bundle, dataset_path)
