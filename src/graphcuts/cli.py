from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any

try:
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    from rich.table import Table

    RICH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised implicitly in environments without rich.
    Console = None  # type: ignore[assignment]
    Progress = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    RICH_AVAILABLE = False


class PlainConsole:
    def print(self, *args: object, **_: object) -> None:
        print(*args)

    def rule(self, title: str = "") -> None:
        if title:
            print(f"== {title} " + "=" * max(0, 60 - len(title) - 4))
        else:
            print("=" * 60)

    def log(self, *args: object, **_: object) -> None:
        print(*args)


def create_console(*, use_rich: bool = True) -> Console | PlainConsole:
    if use_rich and RICH_AVAILABLE:
        return Console()
    return PlainConsole()


def create_progress(console: Console | PlainConsole, *, use_rich: bool = True) -> Any:
    if use_rich and RICH_AVAILABLE and isinstance(console, Console):
        return Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
        )
    return nullcontext(None)


def _stringify(value: object) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6f}"
    return str(value)


def print_key_value_table(
    console: Console | PlainConsole,
    title: str,
    rows: list[tuple[str, object]],
    *,
    use_rich: bool = True,
) -> None:
    if use_rich and RICH_AVAILABLE and isinstance(console, Console):
        table = Table(title=title, show_header=True, header_style="bold magenta")
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="white")
        for key, value in rows:
            table.add_row(key, _stringify(value))
        console.print(table)
        return

    console.rule(title)
    for key, value in rows:
        console.print(f"{key}: {_stringify(value)}")

