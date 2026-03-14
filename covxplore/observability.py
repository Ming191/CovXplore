"""LLM / agent observability for CovXplore.

Captures per-generation timing and MCDC metrics, then writes a structured
JSON audit file after each run.

Note: The previous CrewAI step/task callbacks (on_step, on_task) are removed.
LangGraph exposes callbacks via LangChain's CallbackManager; fine-grained step
tracing can be re-added by attaching a LangChain callback handler to the
ChatOpenAI instance in definitions.py if needed.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from covxplore.evolution.archive import TestSuite

logger = logging.getLogger(__name__)
console = Console(highlight=False)

_PRICE_INPUT_PER_M = 0.28
_PRICE_CACHED_PER_M = 0.028
_PRICE_OUTPUT_PER_M = 0.42


def _cost_usd(
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    input_tokens = prompt_tokens - cached_tokens
    return (
        input_tokens * _PRICE_INPUT_PER_M
        + cached_tokens * _PRICE_CACHED_PER_M
        + completion_tokens * _PRICE_OUTPUT_PER_M
    ) / 1_000_000


# ---------------------------------------------------------------------------
# Data classes for the audit record
# ---------------------------------------------------------------------------


@dataclass
class GenerationRecord:
    """Aggregated data for one generation."""

    generation: int
    started_at: str
    finished_at: str
    duration_seconds: float
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    # Snapshot of MCDC coverage at end of generation
    mcdc_covered: int = 0
    mcdc_total: int = 0
    mcdc_percentage: float = 0.0


@dataclass
class RunRecord:
    """Top-level audit record for one full CovXplore run."""

    run_id: str
    started_at: str
    finished_at: str = ""
    function_path: str = ""
    total_generations: int = 0
    total_prompt_tokens: int = 0
    total_cached_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    final_mcdc_covered: int = 0
    final_mcdc_total: int = 0
    final_mcdc_percentage: float = 0.0
    suite_size: int = 0
    generations: list[GenerationRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# RunAudit — the main observability object
# ---------------------------------------------------------------------------


class RunAudit:
    """Collects and persists observability data for one CovXplore run."""

    def __init__(self, log_dir: Path | None, function_path: str) -> None:
        self._lock = threading.Lock()
        self._log_dir = log_dir
        self._run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._record = RunRecord(
            run_id=self._run_id,
            started_at=datetime.now(timezone.utc).isoformat(),
            function_path=function_path,
        )
        self._current_gen: int = -1
        self._gen_start: float = 0.0
        self._pending_gen: GenerationRecord | None = None

        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Audit log directory: %s", log_dir.resolve())

    # ------------------------------------------------------------------
    # Generation lifecycle
    # ------------------------------------------------------------------

    def start_generation(self, gen: int) -> None:
        """Call before graph.ainvoke() for each generation."""
        with self._lock:
            self._current_gen = gen
            self._gen_start = time.monotonic()
            self._pending_gen = GenerationRecord(
                generation=gen,
                started_at=datetime.now(timezone.utc).isoformat(),
                finished_at="",
                duration_seconds=0.0,
            )

    def record_generation(
        self,
        gen: int,
        final_state: dict[str, Any] | None,
        mcdc_covered: int = 0,
        mcdc_total: int = 0,
        usage_handler: Any | None = None,
    ) -> None:
        """Call after graph.ainvoke() completes for a generation.

        Args:
            gen: Generation index.
            final_state: The final LangGraph state dict returned by ainvoke(),
                         or None if the generation raised an exception.
            mcdc_covered: Conditions covered at end of generation.
            mcdc_total: Total conditions observed.
            usage_handler: A ``UsageMetadataCallbackHandler`` instance whose
                           ``usage_metadata`` dict holds per-model token counts
                           accumulated during the generation.
        """
        with self._lock:
            rec = self._pending_gen
            if rec is None:
                return

            elapsed = time.monotonic() - self._gen_start
            rec.finished_at = datetime.now(timezone.utc).isoformat()
            rec.duration_seconds = round(elapsed, 2)

            # Aggregate token counts across all models used this generation
            if usage_handler is not None:
                for model_usage in usage_handler.usage_metadata.values():
                    rec.prompt_tokens += model_usage.get("input_tokens", 0)
                    rec.cached_prompt_tokens += model_usage.get(
                        "input_token_details", {}
                    ).get("cache_read", 0)
                    rec.completion_tokens += model_usage.get("output_tokens", 0)
                rec.total_tokens = rec.prompt_tokens + rec.completion_tokens
                rec.cost_usd = _cost_usd(
                    rec.prompt_tokens, rec.cached_prompt_tokens, rec.completion_tokens
                )

            rec.mcdc_covered = mcdc_covered
            rec.mcdc_total = mcdc_total
            rec.mcdc_percentage = (
                100.0 * mcdc_covered / mcdc_total if mcdc_total > 0 else 0.0
            )

            self._record.generations.append(rec)
            self._pending_gen = None

    def finalize(self, archive: TestSuite) -> Path | None:
        """Call after the evolutionary loop ends.  Writes JSON and prints summary."""
        with self._lock:
            covered, total = archive.aggregate_mcdc_coverage()

            self._record.finished_at = datetime.now(timezone.utc).isoformat()
            self._record.total_generations = len(self._record.generations)
            self._record.final_mcdc_covered = covered
            self._record.final_mcdc_total = total
            self._record.final_mcdc_percentage = (
                100.0 * covered / total if total > 0 else 0.0
            )
            self._record.suite_size = archive.size

            self._record.total_prompt_tokens = sum(
                g.prompt_tokens for g in self._record.generations
            )
            self._record.total_cached_prompt_tokens = sum(
                g.cached_prompt_tokens for g in self._record.generations
            )
            self._record.total_completion_tokens = sum(
                g.completion_tokens for g in self._record.generations
            )
            self._record.total_tokens = sum(
                g.total_tokens for g in self._record.generations
            )
            self._record.total_cost_usd = sum(
                g.cost_usd for g in self._record.generations
            )

        self._print_summary()
        self._print_langsmith_link()

        if self._log_dir:
            return self._write_json()
        return None

    def _print_langsmith_link(self) -> None:
        """Print a direct link to the LangSmith project if tracing is enabled."""
        import os

        if not os.environ.get("LANGCHAIN_TRACING_V2"):
            return

        project = os.environ.get("LANGCHAIN_PROJECT", "covxplore")
        endpoint = os.environ.get(
            "LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"
        )

        # Derive the web UI base from the API endpoint
        if "api.smith.langchain.com" in endpoint:
            ui_base = "https://smith.langchain.com"
        else:
            # Self-hosted: assume UI is at the same host without /api prefix
            ui_base = endpoint.rstrip("/")

        console.print(
            f"\n[dim]LangSmith traces: [cyan][link={ui_base}/o/projects/{project}]"
            f"{ui_base}/o/projects/{project}[/link][/cyan][/dim]"
        )

    def _print_summary(self) -> None:
        r = self._record

        table = Table(title="Run Audit", show_header=True)
        table.add_column("Generation", style="cyan", justify="right")
        table.add_column("Duration (s)", justify="right")
        table.add_column("Tokens (in/out)", justify="right")
        table.add_column("Cost (USD)", justify="right")
        table.add_column("MCDC %", style="green", justify="right")

        for g in r.generations:
            table.add_row(
                str(g.generation),
                f"{g.duration_seconds:.1f}s",
                f"{g.prompt_tokens}/{g.completion_tokens}",
                f"${g.cost_usd:.4f}",
                f"{g.mcdc_percentage:.1f}%",
            )

        table.add_section()
        table.add_row(
            "[bold]TOTAL[/bold]",
            "",
            f"{r.total_prompt_tokens}/{r.total_completion_tokens}",
            f"[bold]${r.total_cost_usd:.4f}[/bold]",
            f"[bold green]{r.final_mcdc_percentage:.1f}%[/bold green]",
        )

        console.print("\n")
        console.print(table)

    def _write_json(self) -> Path:
        """Serialize the full audit record to a JSON file."""
        path = self._log_dir / f"run_{self._run_id}.json"  # type: ignore[operator]
        data = asdict(self._record)

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)

        console.print(f"[dim]Audit log written: [cyan]{path}[/cyan][/dim]")
        logger.info("Audit log written: %s", path)
        return path
