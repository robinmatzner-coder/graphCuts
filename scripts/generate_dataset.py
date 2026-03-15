from graphcuts.cli import create_console, create_progress, print_key_value_table
from graphcuts.data import generate_dataset_bundle, save_dataset_bundle

import argparse
from pathlib import Path


def _resolved_output_path(output: str, compression: str) -> Path:
    path = Path(output)
    if compression == "xz" and not str(path).endswith(".xz"):
        return Path(f"{path}.xz")
    if compression == "gzip" and not str(path).endswith(".gz"):
        return Path(f"{path}.gz")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a dataset bundle for limiting-cut learning.")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=400)
    parser.add_argument("--min-nodes", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=24)
    parser.add_argument("--alpha", type=float, default=1.0e-6)
    parser.add_argument("--max-exact-nodes", type=int, default=18)
    parser.add_argument("--exact-batch-size", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--split-strategy",
        type=str,
        default="random",
        choices=["random", "family_holdout", "graph_size_holdout"],
    )
    parser.add_argument("--val-family", type=str, default=None)
    parser.add_argument("--test-family", type=str, default=None)
    parser.add_argument("--train-max-nodes", type=int, default=None)
    parser.add_argument("--val-max-nodes", type=int, default=None)
    parser.add_argument("--graph-families", nargs="*", default=None)
    parser.add_argument("--sparse-extra-edge-low", type=float, default=None)
    parser.add_argument("--sparse-extra-edge-high", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--compression", choices=["none", "gzip", "xz"], default="xz")
    parser.add_argument("--no-rich", action="store_true")
    args = parser.parse_args()
    use_rich = not args.no_rich
    console = create_console(use_rich=use_rich)
    output_path = _resolved_output_path(args.output, args.compression)

    sparse_extra_edge_range = None
    if args.sparse_extra_edge_low is not None or args.sparse_extra_edge_high is not None:
        if args.sparse_extra_edge_low is None or args.sparse_extra_edge_high is None:
            raise ValueError("Provide both --sparse-extra-edge-low and --sparse-extra-edge-high.")
        sparse_extra_edge_range = (args.sparse_extra_edge_low, args.sparse_extra_edge_high)

    print_key_value_table(
        console,
        "Dataset generation",
        [
            ("output", output_path),
            ("samples", args.num_samples),
            ("node range", f"{args.min_nodes}-{args.max_nodes}"),
            ("split", args.split_strategy),
            ("families", ", ".join(args.graph_families) if args.graph_families else "all"),
            ("sparse extra edge range", sparse_extra_edge_range if sparse_extra_edge_range is not None else "disabled"),
            ("num workers", args.num_workers),
            ("compression", args.compression),
            ("max exact nodes", args.max_exact_nodes),
            ("seed", args.seed),
        ],
        use_rich=use_rich,
    )

    with create_progress(console, use_rich=use_rich) as progress:
        task_id = None
        if progress is not None:
            task_id = progress.add_task("Generating graphs", total=args.num_samples)

        def progress_callback(event: dict) -> None:
            if progress is None:
                return
            if event["kind"] == "sample" and task_id is not None:
                sample_summary = event["sample_summary"] or {}
                family = sample_summary.get("graph_family", "unknown")
                num_nodes = sample_summary.get("num_nodes", "?")
                has_exact_label = sample_summary.get("has_exact_label", False)
                description = (
                    f"Generating graphs  family={family} "
                    f"nodes={num_nodes} exact={has_exact_label} workers={args.num_workers}"
                )
                progress.update(
                    task_id,
                    completed=event["completed"],
                    description=description,
                )

        bundle = generate_dataset_bundle(
            num_samples=args.num_samples,
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            alpha=args.alpha,
            max_exact_nodes=args.max_exact_nodes,
            exact_batch_size=args.exact_batch_size,
            seed=args.seed,
            split_strategy=args.split_strategy,
            val_family=args.val_family,
            test_family=args.test_family,
            train_max_nodes=args.train_max_nodes,
            val_max_nodes=args.val_max_nodes,
            graph_families=args.graph_families,
            sparse_extra_edge_range=sparse_extra_edge_range,
            progress_callback=progress_callback,
            num_workers=args.num_workers,
        )
    save_dataset_bundle(bundle, output_path, compression=args.compression)
    print_key_value_table(
        console,
        "Dataset summary",
        [
            ("train samples", len(bundle["train"])),
            ("val samples", len(bundle["val"])),
            ("test samples", len(bundle["test"])),
            ("train exact labels", sum("label_ratio" in sample for sample in bundle["train"])),
            ("val exact labels", sum("label_ratio" in sample for sample in bundle["val"])),
            ("test exact labels", sum("label_ratio" in sample for sample in bundle["test"])),
        ],
        use_rich=use_rich,
    )
    console.print(f"Saved dataset to {output_path}")


if __name__ == "__main__":
    main()
