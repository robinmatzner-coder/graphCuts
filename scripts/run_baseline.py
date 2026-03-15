from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from graphcuts.data import generate_dataset_bundle, generate_sample, save_dataset_bundle
from graphcuts.evaluate import collect_model_records, load_checkpoint_model, summarize_records
from graphcuts.exact import ExactSolverConfig, brute_force_exact_limiting_cut
from graphcuts.train_soft import train_soft_model
from graphcuts.train_supervised import train_supervised_model
from graphcuts.utils import choose_device, ensure_parent_dir


def _json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def _write_json(path: Path, payload: object) -> None:
    ensure_parent_dir(path)
    path.write_text(json.dumps(payload, indent=2, default=_json_default))


def _svg_line_plot(
    series_by_name: dict[str, list[tuple[float, float]]],
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    width, height = 900, 520
    margin_left, margin_right, margin_top, margin_bottom = 80, 30, 50, 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    all_points = [point for series in series_by_name.values() for point in series]
    if not all_points:
        return
    x_values = [point[0] for point in all_points]
    y_values = [point[1] for point in all_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if math.isclose(x_min, x_max):
        x_max = x_min + 1.0
    if math.isclose(y_min, y_max):
        y_max = y_min + 1.0
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]

    def project_x(value: float) -> float:
        return margin_left + (value - x_min) / (x_max - x_min) * plot_width

    def project_y(value: float) -> float:
        return margin_top + plot_height - (value - y_min) / (y_max - y_min) * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-size="20" font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<text x="{width / 2}" y="{height - 18}" text-anchor="middle" font-size="16" font-family="Arial">{x_label}</text>',
        f'<text x="24" y="{height / 2}" text-anchor="middle" font-size="16" font-family="Arial" transform="rotate(-90 24 {height / 2})">{y_label}</text>',
    ]

    for tick_index in range(5):
        x_value = x_min + (x_max - x_min) * tick_index / 4
        x_coord = project_x(x_value)
        parts.append(f'<line x1="{x_coord}" y1="{margin_top + plot_height}" x2="{x_coord}" y2="{margin_top + plot_height + 6}" stroke="#111827"/>')
        parts.append(f'<text x="{x_coord}" y="{margin_top + plot_height + 24}" text-anchor="middle" font-size="12" font-family="Arial">{x_value:.1f}</text>')
        y_value = y_min + (y_max - y_min) * tick_index / 4
        y_coord = project_y(y_value)
        parts.append(f'<line x1="{margin_left - 6}" y1="{y_coord}" x2="{margin_left}" y2="{y_coord}" stroke="#111827"/>')
        parts.append(f'<text x="{margin_left - 10}" y="{y_coord + 4}" text-anchor="end" font-size="12" font-family="Arial">{y_value:.3f}</text>')

    legend_x = margin_left + 10
    legend_y = margin_top + 10
    for series_index, (series_name, series) in enumerate(series_by_name.items()):
        color = colors[series_index % len(colors)]
        ordered_series = sorted(series)
        polyline_points = " ".join(f"{project_x(x):.1f},{project_y(y):.1f}" for x, y in ordered_series)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{polyline_points}"/>')
        for x_value, y_value in ordered_series:
            parts.append(f'<circle cx="{project_x(x_value):.1f}" cy="{project_y(y_value):.1f}" r="3.5" fill="{color}"/>')
        legend_offset = series_index * 20
        parts.append(f'<line x1="{legend_x}" y1="{legend_y + legend_offset}" x2="{legend_x + 24}" y2="{legend_y + legend_offset}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 32}" y="{legend_y + legend_offset + 4}" font-size="13" font-family="Arial">{series_name}</text>')

    parts.append("</svg>")
    ensure_parent_dir(path)
    path.write_text("\n".join(parts))


def _svg_bar_plot(
    values: list[tuple[str, float]],
    path: Path,
    title: str,
    y_label: str,
) -> None:
    if not values:
        return
    width, height = 980, 560
    margin_left, margin_right, margin_top, margin_bottom = 90, 30, 60, 120
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    max_value = max(value for _, value in values)
    min_value = min(value for _, value in values)
    if math.isclose(max_value, min_value):
        max_value = min_value + 1.0
    baseline = min(0.0, min_value)

    def project_y(value: float) -> float:
        return margin_top + plot_height - (value - baseline) / (max_value - baseline) * plot_height

    bar_width = plot_width / max(len(values), 1) * 0.7
    gap = plot_width / max(len(values), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-size="20" font-family="Arial">{title}</text>',
        f'<line x1="{margin_left}" y1="{project_y(0.0):.1f}" x2="{margin_left + plot_width}" y2="{project_y(0.0):.1f}" stroke="#111827"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#111827"/>',
        f'<text x="30" y="{height / 2}" text-anchor="middle" font-size="16" font-family="Arial" transform="rotate(-90 30 {height / 2})">{y_label}</text>',
    ]

    for index, (label, value) in enumerate(values):
        x = margin_left + index * gap + (gap - bar_width) / 2
        y = project_y(max(value, 0.0))
        zero_y = project_y(0.0)
        bar_height = abs(zero_y - project_y(value))
        parts.append(f'<rect x="{x:.1f}" y="{min(y, zero_y):.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#2563eb"/>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{zero_y + 18:.1f}" text-anchor="middle" font-size="11" font-family="Arial" transform="rotate(35 {x + bar_width / 2:.1f} {zero_y + 18:.1f})">{label}</text>')
        parts.append(f'<text x="{x + bar_width / 2:.1f}" y="{min(y, zero_y) - 6:.1f}" text-anchor="middle" font-size="11" font-family="Arial">{value:.3f}</text>')

    parts.append("</svg>")
    ensure_parent_dir(path)
    path.write_text("\n".join(parts))


def _benchmark_exact_solver(
    output_dir: Path,
    *,
    seed: int,
    alpha: float,
    exact_batch_size: int,
    device: str,
    min_nodes: int,
    max_nodes: int,
    repeats: int,
) -> list[dict]:
    rows: list[dict] = []
    for num_nodes in range(min_nodes, max_nodes + 1):
        for repeat in range(repeats):
            sample = generate_sample(
                num_nodes=num_nodes,
                graph_family="erdos_renyi",
                traffic_regime="community_opposing",
                seed=seed * 1000 + num_nodes * 10 + repeat,
                alpha=alpha,
                max_exact_nodes=0,
                exact_batch_size=exact_batch_size,
            )
            started = time.perf_counter()
            result = brute_force_exact_limiting_cut(
                sample["structural_edges"],
                sample["traffic_edges"],
                sample["traffic_weights"],
                num_nodes=num_nodes,
                config=ExactSolverConfig(alpha=alpha, batch_size=exact_batch_size, device=device),
            )
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "num_nodes": num_nodes,
                    "repeat": repeat,
                    "elapsed_seconds": elapsed,
                    "ratio": float(result["ratio"]),
                    "numerator": float(result["numerator"]),
                    "denominator": float(result["denominator"]),
                    "enumerated_assignments": int(result["enumerated_assignments"]),
                }
            )
    _write_json(output_dir / "exact_benchmark.json", rows)
    averaged: dict[int, list[float]] = {}
    for row in rows:
        averaged.setdefault(int(row["num_nodes"]), []).append(float(row["elapsed_seconds"]))
    _svg_line_plot(
        {"exact solver": [(float(node_count), sum(times) / len(times)) for node_count, times in sorted(averaged.items())]},
        output_dir / "exact_benchmark.svg",
        title="Exact solver runtime",
        x_label="Number of nodes",
        y_label="Seconds",
    )
    return rows


def _evaluate_checkpoint(dataset_path: Path, checkpoint_path: Path, split: str, device: str) -> dict:
    from graphcuts.data import load_dataset_bundle
    from graphcuts.utils import choose_device

    bundle = load_dataset_bundle(dataset_path)
    alpha = float(bundle["metadata"]["alpha"])
    torch_device = choose_device(device)
    model, checkpoint = load_checkpoint_model(checkpoint_path, device=torch_device)
    samples = bundle[split]
    records = collect_model_records(model, samples, alpha=alpha, device=torch_device)
    return {
        "task": checkpoint["task"],
        "summary": summarize_records(records),
        "records": records,
    }


def _run_experiment(
    output_dir: Path,
    *,
    experiment_name: str,
    split_strategy: str,
    seed: int,
    device: str,
    num_samples: int,
    min_nodes: int,
    max_nodes: int,
    alpha: float,
    max_exact_nodes: int,
    exact_batch_size: int,
    epochs: int,
    train_max_nodes: int | None = None,
    val_max_nodes: int | None = None,
) -> dict:
    experiment_dir = output_dir / experiment_name
    dataset_path = experiment_dir / "dataset.pt"
    bundle = generate_dataset_bundle(
        num_samples=num_samples,
        min_nodes=min_nodes,
        max_nodes=max_nodes,
        alpha=alpha,
        max_exact_nodes=max_exact_nodes,
        exact_batch_size=exact_batch_size,
        seed=seed,
        split_strategy=split_strategy,
        train_max_nodes=train_max_nodes,
        val_max_nodes=val_max_nodes,
    )
    save_dataset_bundle(bundle, dataset_path)

    supervised_checkpoint = experiment_dir / "checkpoints" / "supervised.pt"
    soft_checkpoint = experiment_dir / "checkpoints" / "soft.pt"
    supervised_history_path = experiment_dir / "supervised_history.json"
    soft_history_path = experiment_dir / "soft_history.json"

    supervised_result = train_supervised_model(
        bundle,
        epochs=epochs,
        batch_size=8,
        hidden_dim=64,
        layers=4,
        dropout=0.0,
        lr=3.0e-4,
        weight_decay=1.0e-4,
        device=device,
        seed=seed,
        checkpoint=supervised_checkpoint,
        history_output=supervised_history_path,
    )
    soft_result = train_soft_model(
        bundle,
        epochs=epochs,
        batch_size=8,
        hidden_dim=64,
        layers=4,
        dropout=0.0,
        lr=3.0e-4,
        weight_decay=1.0e-4,
        device=device,
        seed=seed,
        checkpoint=soft_checkpoint,
        history_output=soft_history_path,
        target_balance=0.5,
        lambda_balance=0.1,
        lambda_sharpness=0.02,
        lambda_cut=0.05,
        min_cut_size=1.0,
        temperature=1.0,
    )

    evaluation = {
        "supervised": {
            split_name: _evaluate_checkpoint(dataset_path, supervised_checkpoint, split_name, device)
            for split_name in ["val", "test"]
        },
        "soft": {
            split_name: _evaluate_checkpoint(dataset_path, soft_checkpoint, split_name, device)
            for split_name in ["val", "test"]
        },
    }
    report = {
        "dataset": str(dataset_path),
        "split_strategy": split_strategy,
        "split_metadata": bundle["metadata"]["split"],
        "supervised_training": supervised_result,
        "soft_training": soft_result,
        "evaluation": {
            model_name: {split_name: payload["summary"] for split_name, payload in split_results.items()}
            for model_name, split_results in evaluation.items()
        },
    }
    _write_json(experiment_dir / "report.json", report)

    supervised_history = supervised_result["history"]
    soft_history = soft_result["history"]
    _svg_line_plot(
        {
            "supervised val regret": [(float(row["epoch"]), float(row["regret"])) for row in supervised_history],
            "soft val regret": [(float(row["epoch"]), float(row["regret"])) for row in soft_history if not math.isnan(float(row["regret"]))],
        },
        experiment_dir / "val_regret.svg",
        title=f"{experiment_name} validation regret",
        x_label="Epoch",
        y_label="Regret",
    )
    _svg_bar_plot(
        [
            ("supervised val", float(evaluation["supervised"]["val"]["summary"]["regret"])),
            ("supervised test", float(evaluation["supervised"]["test"]["summary"]["regret"])),
            ("soft val", float(evaluation["soft"]["val"]["summary"]["regret"])),
            ("soft test", float(evaluation["soft"]["test"]["summary"]["regret"])),
        ],
        experiment_dir / "regret_summary.svg",
        title=f"{experiment_name} regret summary",
        y_label="Decoded regret",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an end-to-end baseline experiment suite.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--alpha", type=float, default=1.0e-6)
    parser.add_argument("--num-samples", type=int, default=144)
    parser.add_argument("--min-nodes", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=12)
    parser.add_argument("--max-exact-nodes", type=int, default=12)
    parser.add_argument("--exact-batch-size", type=int, default=65536)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    chosen_device = str(choose_device(args.device))

    exact_rows = _benchmark_exact_solver(
        output_dir,
        seed=args.seed,
        alpha=args.alpha,
        exact_batch_size=args.exact_batch_size,
        device=chosen_device,
        min_nodes=args.min_nodes,
        max_nodes=min(args.max_exact_nodes, args.min_nodes + 4),
        repeats=2,
    )

    reports = {
        "random": _run_experiment(
            output_dir,
            experiment_name="random_split",
            split_strategy="random",
            seed=args.seed,
            device=chosen_device,
            num_samples=args.num_samples,
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            alpha=args.alpha,
            max_exact_nodes=args.max_exact_nodes,
            exact_batch_size=args.exact_batch_size,
            epochs=args.epochs,
        ),
        "family_holdout": _run_experiment(
            output_dir,
            experiment_name="family_holdout",
            split_strategy="family_holdout",
            seed=args.seed + 1,
            device=chosen_device,
            num_samples=args.num_samples,
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            alpha=args.alpha,
            max_exact_nodes=args.max_exact_nodes,
            exact_batch_size=args.exact_batch_size,
            epochs=args.epochs,
        ),
        "graph_size_holdout": _run_experiment(
            output_dir,
            experiment_name="graph_size_holdout",
            split_strategy="graph_size_holdout",
            seed=args.seed + 2,
            device=chosen_device,
            num_samples=args.num_samples,
            min_nodes=args.min_nodes,
            max_nodes=args.max_nodes,
            alpha=args.alpha,
            max_exact_nodes=args.max_exact_nodes,
            exact_batch_size=args.exact_batch_size,
            epochs=args.epochs,
            train_max_nodes=min(args.max_nodes - 2, args.min_nodes + (args.max_nodes - args.min_nodes) // 2),
            val_max_nodes=min(args.max_nodes - 1, args.min_nodes + (3 * (args.max_nodes - args.min_nodes)) // 4),
        ),
    }
    summary_rows = []
    for split_name, report in reports.items():
        for model_name, split_payload in report["evaluation"].items():
            summary_rows.append((f"{split_name}:{model_name}", float(split_payload["test"]["regret"])))
    _svg_bar_plot(
        summary_rows,
        output_dir / "test_regret_overview.svg",
        title="Test regret overview",
        y_label="Regret",
    )
    final_report = {
        "device": chosen_device,
        "exact_benchmark_rows": len(exact_rows),
        "experiments": reports,
    }
    _write_json(output_dir / "baseline_summary.json", final_report)
    print(json.dumps({"device": chosen_device, "artifacts": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
