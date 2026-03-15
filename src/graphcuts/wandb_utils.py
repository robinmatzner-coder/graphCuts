from __future__ import annotations

from pathlib import Path
from typing import Any


def _sanitize_wandb_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _sanitize_wandb_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_wandb_value(item) for item in value]
    return value


def init_wandb_run(
    *,
    enabled: bool,
    project: str | None,
    entity: str | None,
    run_name: str | None,
    group: str | None,
    tags: list[str] | None,
    config: dict[str, Any],
):
    if not enabled:
        return None
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - depends on environment.
        raise RuntimeError("wandb logging was requested, but wandb is not installed. Install it with `pip install wandb`.") from exc

    return wandb.init(
        project=project or "graphcuts",
        entity=entity,
        name=run_name,
        group=group,
        tags=tags,
        config=_sanitize_wandb_value(config),
    )


def log_wandb_metrics(run, metrics: dict[str, Any], *, step: int | None = None) -> None:
    if run is None:
        return
    run.log(_sanitize_wandb_value(metrics), step=step)


def finish_wandb_run(run, summary: dict[str, Any] | None = None) -> None:
    if run is None:
        return
    if summary is not None:
        for key, value in _sanitize_wandb_value(summary).items():
            run.summary[key] = value
    run.finish()
