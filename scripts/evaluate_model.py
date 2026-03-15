from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphcuts.data import load_dataset_bundle
from graphcuts.evaluate import collect_model_records, load_checkpoint_model, summarize_records, summarize_records_by_key
from graphcuts.utils import choose_device, ensure_parent_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model checkpoint on a dataset split.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = choose_device(args.device)
    bundle = load_dataset_bundle(args.dataset)
    alpha = float(bundle["metadata"]["alpha"])
    model, checkpoint = load_checkpoint_model(args.checkpoint, device=device)
    inference_temperature = float(checkpoint.get("training_config", {}).get("inference_temperature", 1.0))

    if args.split == "all":
        samples = bundle["train"] + bundle["val"] + bundle["test"]
    else:
        samples = bundle[args.split]
    records = collect_model_records(
        model,
        samples,
        alpha=alpha,
        device=device,
        inference_temperature=inference_temperature,
        measure_runtime=True,
    )
    report = {
        "task": checkpoint.get("task"),
        "dataset": str(args.dataset),
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "inference_temperature": inference_temperature,
        "summary": summarize_records(records),
        "by_family": summarize_records_by_key(records, "graph_family"),
        "by_num_nodes": summarize_records_by_key(records, "num_nodes"),
    }

    if args.output is not None:
        ensure_parent_dir(args.output)
        args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
