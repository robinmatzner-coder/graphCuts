from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from graphcuts.cli import create_console, create_progress, print_key_value_table
from graphcuts.data import GraphSampleDataset, collate_graph_batch, load_dataset_bundle
from graphcuts.evaluate import collect_model_records, summarize_records
from graphcuts.models import DualChannelMPNN
from graphcuts.utils import choose_device, configure_dataloader, ensure_parent_dir, move_sample_to_device, set_seed
from graphcuts.wandb_utils import finish_wandb_run, init_wandb_run, log_wandb_metrics

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is currently a project dependency.
    tqdm = None


def _supervised_loss(logits: torch.Tensor, label_partition: torch.Tensor) -> torch.Tensor:
    target = label_partition.to(device=logits.device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss()
    return torch.minimum(
        criterion(logits, target),
        criterion(logits, 1.0 - target),
    )


def evaluate_supervised_model(
    model: DualChannelMPNN,
    samples: list[dict],
    alpha: float,
    device: torch.device,
    max_samples: int | None = None,
    decode_refine: bool = True,
) -> dict[str, float | int]:
    labelled_samples = [sample for sample in samples if "label_ratio" in sample]
    records = collect_model_records(
        model,
        labelled_samples,
        alpha=alpha,
        device=device,
        max_samples=max_samples,
        decode_refine=decode_refine,
    )
    return summarize_records(records)


def train_supervised_model(
    bundle: dict,
    *,
    epochs: int = 40,
    batch_size: int = 8,
    hidden_dim: int = 64,
    layers: int = 4,
    dropout: float = 0.0,
    lr: float = 3.0e-4,
    weight_decay: float = 1.0e-4,
    device: str = "auto",
    seed: int = 7,
    checkpoint: str | Path | None = None,
    history_output: str | Path | None = None,
    use_rich: bool = True,
    wandb_enabled: bool = False,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_run_name: str | None = None,
    wandb_group: str | None = None,
    wandb_tags: list[str] | None = None,
    eval_max_samples: int | None = None,
    loader_workers: int | None = None,
    prefetch_factor: int = 2,
    eval_every: int = 1,
    eval_refine: bool = False,
    amp: bool | None = None,
    compile_model: bool = False,
) -> dict:
    set_seed(seed)
    torch_device = choose_device(device)
    alpha = float(bundle["metadata"]["alpha"])
    console = create_console(use_rich=use_rich)

    train_samples = [sample for sample in bundle["train"] if "label_partition" in sample]
    val_samples = [sample for sample in bundle["val"] if "label_partition" in sample]
    if not train_samples:
        raise RuntimeError("The dataset contains no exact labels for supervised training.")

    model = DualChannelMPNN(
        input_dim=train_samples[0]["node_features"].shape[1],
        hidden_dim=hidden_dim,
        num_layers=layers,
        dropout=dropout,
    ).to(torch_device)
    amp_enabled = torch_device.type == "cuda" if amp is None else (amp and torch_device.type == "cuda")
    if compile_model:
        if torch_device.type != "cuda":
            raise RuntimeError("torch.compile is currently only enabled for CUDA devices in this project.")
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch build.")
        try:
            model = torch.compile(model, dynamic=True)
        except TypeError:
            model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    resolved_loader_workers, loader_kwargs = configure_dataloader(
        torch_device,
        requested_workers=loader_workers,
        prefetch_factor=prefetch_factor,
    )
    pin_memory_enabled = bool(loader_kwargs.get("pin_memory", False))
    loader = DataLoader(
        GraphSampleDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_graph_batch,
        **loader_kwargs,
    )

    history: list[dict[str, float | int]] = []
    best_regret = float("inf")
    best_metrics: dict[str, float | int] | None = None
    checkpoint_path = Path(checkpoint) if checkpoint is not None else None
    global_step = 0
    wandb_run = init_wandb_run(
        enabled=wandb_enabled,
        project=wandb_project,
        entity=wandb_entity,
        run_name=wandb_run_name,
        group=wandb_group,
        tags=wandb_tags,
        config={
            "task": "supervised",
            "epochs": epochs,
            "batch_size": batch_size,
            "hidden_dim": hidden_dim,
            "layers": layers,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "device": device,
            "loader_workers": resolved_loader_workers,
            "prefetch_factor": prefetch_factor if resolved_loader_workers > 0 else None,
            "pin_memory": pin_memory_enabled,
            "eval_every": eval_every,
            "eval_refine": eval_refine,
            "amp": amp_enabled,
            "compile_model": compile_model,
            "dataset": {
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "alpha": alpha,
                "split": bundle["metadata"]["split"],
                "eval_max_samples": eval_max_samples,
            },
        },
    )

    print_key_value_table(
        console,
        "Supervised training",
        [
            ("device", torch_device),
            ("epochs", epochs),
            ("batch size", batch_size),
            ("train labelled samples", len(train_samples)),
            ("val labelled samples", len(val_samples)),
            ("eval max samples", eval_max_samples if eval_max_samples is not None else "all"),
            ("eval every", eval_every),
            ("eval refine", eval_refine),
            ("loader workers", resolved_loader_workers),
            ("pin memory", pin_memory_enabled),
            ("amp", amp_enabled),
            ("compile", compile_model),
            ("checkpoint", checkpoint_path if checkpoint_path is not None else "disabled"),
        ],
        use_rich=use_rich,
    )

    try:
        with create_progress(console, use_rich=use_rich) as progress:
            epoch_task = batch_task = None
            if progress is not None:
                epoch_task = progress.add_task("Epochs", total=epochs)
                batch_task = progress.add_task("Batches", total=len(loader), visible=False)

            for epoch in range(1, epochs + 1):
                model.train()
                running_loss = 0.0
                batch_count = 0
                if progress is not None and epoch_task is not None and batch_task is not None:
                    progress.update(epoch_task, description=f"Epochs ({epoch}/{epochs})")
                    progress.reset(batch_task, total=len(loader), completed=0, visible=True, description=f"Epoch {epoch} batches")
                    batch_iterator = loader
                elif tqdm is not None:
                    batch_iterator = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False)
                else:
                    batch_iterator = loader

                for batch in batch_iterator:
                    batch = move_sample_to_device(batch, torch_device, non_blocking=pin_memory_enabled)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                        logits = model(
                            batch["node_features"],
                            batch["structural_edges_directed"],
                            batch["traffic_edges_directed"],
                            batch["traffic_weights_directed"],
                            batch["structural_weights_directed"],
                            edges_are_directed=True,
                        )
                        batch_loss = torch.zeros((), device=torch_device)
                        for graph_index, (node_start, node_end) in enumerate(batch["graph_node_slices"]):
                            graph_logits = logits[node_start:node_end]
                            graph_labels = batch["label_partition"][node_start:node_end]
                            if not bool(batch["graph_has_label"][graph_index].item()):
                                continue
                            batch_loss = batch_loss + _supervised_loss(graph_logits, graph_labels)
                        batch_loss = batch_loss / max(int(batch["num_graphs"]), 1)
                    scaler.scale(batch_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    global_step += 1
                    running_loss += float(batch_loss.item())
                    batch_count += 1
                    log_wandb_metrics(
                        wandb_run,
                        {
                            "batch/loss": float(batch_loss.item()),
                            "batch/epoch": epoch,
                            "batch/lr": optimizer.param_groups[0]["lr"],
                        },
                        step=global_step,
                    )
                    if progress is not None and batch_task is not None:
                        progress.advance(batch_task)

                avg_loss = running_loss / max(batch_count, 1)
                should_evaluate = epoch == epochs or (epoch % max(eval_every, 1) == 0)
                epoch_summary = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train_loss": avg_loss,
                    "evaluated": should_evaluate,
                }
                if should_evaluate:
                    metrics = evaluate_supervised_model(
                        model,
                        val_samples,
                        alpha=alpha,
                        device=torch_device,
                        max_samples=eval_max_samples,
                        decode_refine=eval_refine,
                    )
                    epoch_summary.update(metrics)
                    log_wandb_metrics(
                        wandb_run,
                        {
                            "epoch/epoch": epoch,
                            "epoch/global_step": global_step,
                            "epoch/train_loss": avg_loss,
                            "epoch/val_decoded_ratio": metrics["decoded_ratio"],
                            "epoch/val_label_ratio": metrics["label_ratio"],
                            "epoch/val_regret": metrics["regret"],
                            "epoch/val_local_search_steps": metrics["improvement_steps"],
                        },
                        step=global_step,
                    )
                    console.print(
                        f"[epoch {epoch:>3}/{epochs}] train_loss={avg_loss:.6f} "
                        f"val_decoded_ratio={metrics['decoded_ratio']:.6f} "
                        f"val_label_ratio={metrics['label_ratio']:.6f} "
                        f"val_regret={metrics['regret']:.6f} "
                        f"val_local_search_steps={metrics['improvement_steps']:.3f}"
                    )
                    if float(metrics["regret"]) < best_regret:
                        best_regret = float(metrics["regret"])
                        best_metrics = metrics
                        if checkpoint_path is not None:
                            ensure_parent_dir(checkpoint_path)
                            torch.save(
                                {
                                    "task": "supervised",
                                    "model_state": model.state_dict(),
                                    "model_config": {
                                        "input_dim": train_samples[0]["node_features"].shape[1],
                                        "hidden_dim": hidden_dim,
                                        "num_layers": layers,
                                        "dropout": dropout,
                                    },
                                    "training_config": {
                                        "epochs": epochs,
                                        "batch_size": batch_size,
                                        "lr": lr,
                                        "weight_decay": weight_decay,
                                        "seed": seed,
                                        "device": device,
                                        "loader_workers": resolved_loader_workers,
                                        "prefetch_factor": prefetch_factor,
                                        "eval_every": eval_every,
                                        "eval_refine": eval_refine,
                                        "amp": amp_enabled,
                                        "compile_model": compile_model,
                                    },
                                    "best_metrics": best_metrics,
                                    "history": history + [epoch_summary],
                                },
                                checkpoint_path,
                            )
                else:
                    log_wandb_metrics(
                        wandb_run,
                        {
                            "epoch/epoch": epoch,
                            "epoch/global_step": global_step,
                            "epoch/train_loss": avg_loss,
                        },
                        step=global_step,
                    )
                    console.print(f"[epoch {epoch:>3}/{epochs}] train_loss={avg_loss:.6f} eval=skipped")
                history.append(epoch_summary)
                if progress is not None and epoch_task is not None:
                    progress.advance(epoch_task)
                if progress is not None and batch_task is not None:
                    progress.update(batch_task, visible=False)
    finally:
        finish_wandb_run(
            wandb_run,
            summary={
                "best_metrics": best_metrics,
                "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
            },
        )

    result = {
        "history": history,
        "best_metrics": best_metrics,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
    }
    if history_output is not None:
        history_path = Path(history_output)
        ensure_parent_dir(history_path)
        history_path.write_text(json.dumps(result, indent=2))
    if best_metrics is not None:
        print_key_value_table(
            console,
            "Best validation metrics",
            [
                ("decoded ratio", best_metrics["decoded_ratio"]),
                ("label ratio", best_metrics["label_ratio"]),
                ("regret", best_metrics["regret"]),
                ("local-search steps", best_metrics["improvement_steps"]),
            ],
            use_rich=use_rich,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the supervised exact-label MPNN learner.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/supervised.pt"))
    parser.add_argument("--history-output", type=Path, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-tags", nargs="*", default=None)
    parser.add_argument("--eval-max-samples", type=int, default=None)
    parser.add_argument("--loader-workers", type=int, default=None)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-refine", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile-model", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--no-rich", action="store_true")
    args = parser.parse_args()

    bundle = load_dataset_bundle(args.dataset)
    train_supervised_model(
        bundle,
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        seed=args.seed,
        checkpoint=args.checkpoint,
        history_output=args.history_output,
        use_rich=not args.no_rich,
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        wandb_group=args.wandb_group,
        wandb_tags=args.wandb_tags,
        eval_max_samples=args.eval_max_samples,
        loader_workers=args.loader_workers,
        prefetch_factor=args.prefetch_factor,
        eval_every=args.eval_every,
        eval_refine=args.eval_refine,
        amp=args.amp,
        compile_model=args.compile_model,
    )


if __name__ == "__main__":
    main()
