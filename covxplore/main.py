"""CovXplore CLI entry point."""

from __future__ import annotations

import asyncio
import argparse
import logging
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except AttributeError:
        pass

from rich.console import Console
from rich.logging import RichHandler

# UTF-8 safe console — used everywhere in this process
console = Console(highlight=False)


def setup_logging(debug: bool = False) -> None:
    """Configure root logging.

    Normal run  : INFO level — shows our progress messages only.
    --debug run : DEBUG level — also shows raw httpx / openai traces.
    """
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, console=console)],
    )
    # Always silence noisy low-level libraries regardless of our log level
    for noisy in ("httpx", "httpcore", "opentelemetry", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _setup_langsmith(config) -> None:
    """Enable LangSmith tracing when LANGCHAIN_API_KEY is set in config.

    LangSmith is activated purely via environment variables — the LangChain
    SDK picks them up automatically on the next LLM/chain call, so no code
    changes are needed in the agent layer.

    If the key is absent tracing is left disabled (no-op).
    """
    if not config.langsmith_api_key:
        return

    import os as _os

    _os.environ["LANGCHAIN_TRACING_V2"] = "true"
    _os.environ["LANGCHAIN_API_KEY"] = config.langsmith_api_key
    _os.environ["LANGCHAIN_PROJECT"] = config.langsmith_project
    _os.environ["LANGCHAIN_ENDPOINT"] = config.langsmith_endpoint

    log = logging.getLogger(__name__)
    log.info(
        "LangSmith tracing enabled — project: %s  endpoint: %s",
        config.langsmith_project,
        config.langsmith_endpoint,
    )


async def _run(args: argparse.Namespace) -> None:
    from covxplore.config import load_config
    from covxplore.evolution.controller import EvolutionController

    config = load_config(args.env)
    _setup_langsmith(config)
    log_dir = Path(args.log_dir) if args.log_dir else None
    controller = EvolutionController(
        config,
        args.function_path,
        verbose_agents=args.verbose,
        log_dir=log_dir,
    )
    archive = await controller.run(export=args.export)

    covered, total = archive.aggregate_mcdc_coverage()
    pct = 100 * covered / total if total > 0 else 0
    if total > 0 and covered >= total:
        console.print("[bold green]Target achieved: 100% MCDC coverage![/bold green]")
    else:
        console.print(
            f"[bold yellow]Best achieved: {covered}/{total} ({pct:.1f}%) "
            f"MCDC coverage.[/bold yellow]"
        )


def cli() -> None:
    parser = argparse.ArgumentParser(
        prog="covxplore",
        description="CovXplore — Multi-agent evolutionary MCDC coverage maximizer",
    )
    parser.add_argument(
        "function_path",
        help=(
            "Absolute path of the target function as returned by AkaUT /api/search. "
            "Example: 'E:\\\\project\\\\src\\\\foo.cpp\\\\NS::bar(int)'"
        ),
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=None,
        help="Path to .env file (default: covxplore/.env)",
    )
    parser.add_argument(
        "--log-dir",
        metavar="DIR",
        default=None,
        help=(
            "Directory to write run audit logs (run_<timestamp>.json). "
            "If omitted, no file is written — token/cost summary still "
            "prints to console."
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "Show agent reasoning steps (Thought/Action/Observation). "
            "Does NOT enable debug HTTP logging."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logging (very noisy — includes raw httpx/openai traces).",
    )
    export_group = parser.add_mutually_exclusive_group()
    export_group.add_argument(
        "--export",
        action="store_true",
        default=True,
        help=(
            "After the run, save all top tests to AkaUT via POST /api/testcase "
            "so they appear in the GUI. Enabled by default."
        ),
    )
    export_group.add_argument(
        "--no-export",
        dest="export",
        action="store_false",
        help="Skip saving top tests to AkaUT after the run.",
    )

    args = parser.parse_args()
    setup_logging(debug=args.debug)

    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Fatal error: {e}[/bold red]")
        logging.getLogger(__name__).debug("Full traceback:", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
