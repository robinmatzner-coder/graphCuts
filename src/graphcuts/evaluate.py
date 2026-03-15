from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time

import torch

from graphcuts.data import ensure_sample_precomputed
from graphcuts.models import DualChannelMPNN
from graphcuts.objectives import decode_sweep_cut
from graphcuts.utils import move_sample_to_device


def collect_model_records(
    model: DualChannelMPNN,
    samples: list[dict],
    alpha: float,
    device: torch.device,
    inference_temperature: float = 1.0,
    measure_runtime: bool = False,
    max_samples: int | None = None,
    decode_refine: bool = True,
) -> list[dict[str, float | int | str | None]]:
    model.eval()
    records: list[dict[str, float | int | str | None]] = []
    eval_samples = samples if max_samples is None else samples[:max_samples]
    autocast_enabled = device.type == "cuda"
    with torch.no_grad():
        for sample_index, sample in enumerate(eval_samples):
            sample = ensure_sample_precomputed(sample)
            sample_on_device = move_sample_to_device(sample, device)
            started = time.perf_counter() if measure_runtime else None
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast_enabled):
                logits = model(
                    sample_on_device["node_features"],
                    sample_on_device["structural_edges_directed"],
                    sample_on_device["traffic_edges_directed"],
                    sample_on_device["traffic_weights_directed"],
                    sample_on_device["structural_weights_directed"],
                    edges_are_directed=True,
                )
            logits = logits.to(torch.float32)
            probabilities = torch.sigmoid(logits / inference_temperature)
            decoded = decode_sweep_cut(
                probabilities,
                sample_on_device["structural_edges"],
                sample_on_device["traffic_edges"],
                sample_on_device["traffic_weights"],
                alpha=alpha,
                refine=decode_refine,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0 if started is not None else None
            record = {
                "sample_index": sample_index,
                "num_nodes": int(sample["num_nodes"]),
                "graph_family": str(sample["metadata"]["graph_family"]),
                "traffic_regime": str(sample["metadata"]["traffic_regime"]),
                "split": str(sample["metadata"].get("split", "unknown")),
                "decoded_ratio": float(decoded["ratio"].item()),
                "decoded_numerator": float(decoded["numerator"].item()),
                "decoded_denominator": float(decoded["denominator"].item()),
                "improvement_steps": int(decoded["improvement_steps"]),
                "label_ratio": float(sample["label_ratio"].item()) if "label_ratio" in sample else None,
                "inference_temperature": inference_temperature,
                "runtime_ms": elapsed_ms,
            }
            if record["label_ratio"] is not None:
                record["regret"] = float(record["decoded_ratio"] - record["label_ratio"])
            else:
                record["regret"] = None
            records.append(record)
    return records


def summarize_records(records: list[dict[str, float | int | str | None]]) -> dict[str, float | int]:
    if not records:
        return {
            "num_samples": 0,
            "decoded_ratio": float("nan"),
            "label_ratio": float("nan"),
            "regret": float("nan"),
            "improvement_steps": float("nan"),
            "runtime_ms": float("nan"),
        }

    decoded_ratio = sum(float(record["decoded_ratio"]) for record in records) / len(records)
    improvement_steps = sum(int(record["improvement_steps"]) for record in records) / len(records)
    runtimes = [float(record["runtime_ms"]) for record in records if record["runtime_ms"] is not None]
    labelled = [record for record in records if record["label_ratio"] is not None]
    if labelled:
        label_ratio = sum(float(record["label_ratio"]) for record in labelled) / len(labelled)
        regret = sum(float(record["regret"]) for record in labelled if record["regret"] is not None) / len(labelled)
    else:
        label_ratio = float("nan")
        regret = float("nan")
    return {
        "num_samples": len(records),
        "decoded_ratio": decoded_ratio,
        "label_ratio": label_ratio,
        "regret": regret,
        "improvement_steps": improvement_steps,
        "runtime_ms": sum(runtimes) / len(runtimes) if runtimes else float("nan"),
    }


def summarize_records_by_key(
    records: list[dict[str, float | int | str | None]],
    key: str,
) -> dict[str, dict[str, float | int]]:
    grouped: defaultdict[str, list[dict[str, float | int | str | None]]] = defaultdict(list)
    for record in records:
        grouped[str(record[key])].append(record)
    return {group_key: summarize_records(group_records) for group_key, group_records in sorted(grouped.items())}


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[DualChannelMPNN, dict]:
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    model_config = checkpoint["model_config"]
    model = DualChannelMPNN(
        input_dim=int(model_config["input_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
