"""LLM / agent observability for CovXplore.

Captures per-generation token usage, agent step traces, and task outputs,
then writes a structured JSON audit file after each run via CrewAI callbacks.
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
    from crewai.crews.crew_output import CrewOutput
    from crewai.tasks.task_output import TaskOutput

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
class StepRecord:
    """One agent step (tool call or final answer)."""

    generation: int
    timestamp: str
    kind: str  # "action" | "finish"
    thought: str
    # For "action" steps
    tool: str = ""
    tool_input: str = ""
    tool_result: str = ""
    # For "finish" steps
    output: str = ""


@dataclass
class TaskRecord:
    """One completed CrewAI task."""

    generation: int
    timestamp: str
    agent: str
    summary: str
    raw_output: str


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
    successful_requests: int = 0
    cost_usd: float = 0.0
    # Snapshot of MCDC coverage at end of generation
    mcdc_covered: int = 0
    mcdc_total: int = 0
    mcdc_percentage: float = 0.0
    steps: list[StepRecord] = field(default_factory=list)
    tasks: list[TaskRecord] = field(default_factory=list)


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
    """Collects and persists observability data for one CovXplore run.

    Thread-safe: the step/task callbacks may be called from CrewAI's internal
    threads, so all mutations go through a lock.
    """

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
        """Call before crew.kickoff() for each generation."""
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
        crew_result: CrewOutput | None,
        mcdc_covered: int = 0,
        mcdc_total: int = 0,
    ) -> None:
        """Call after crew.kickoff() completes for a generation."""
        with self._lock:
            rec = self._pending_gen
            if rec is None:
                return

            elapsed = time.monotonic() - self._gen_start
            rec.finished_at = datetime.now(timezone.utc).isoformat()
            rec.duration_seconds = round(elapsed, 2)

            if crew_result is not None:
                u = crew_result.token_usage
                rec.prompt_tokens = u.prompt_tokens
                rec.cached_prompt_tokens = u.cached_prompt_tokens
                rec.completion_tokens = u.completion_tokens
                rec.total_tokens = u.total_tokens
                rec.successful_requests = u.successful_requests
                rec.cost_usd = _cost_usd(
                    u.prompt_tokens, u.cached_prompt_tokens, u.completion_tokens
                )
                if rec.total_tokens == 0 and len(rec.steps) > 0:
                    logger.warning(
                        "Generation %d: token_usage reports 0 tokens but %d "
                        "agent steps were recorded. CrewAI hierarchical process "
                        "may not aggregate manager LLM tokens into "
                        "CrewOutput.token_usage. Verify CrewAI version compatibility.",
                        gen,
                        len(rec.steps),
                    )
            else:
                # crew_result is None — generation may have failed
                if len(rec.steps) > 0:
                    logger.warning(
                        "Generation %d: crew_result is None but %d agent "
                        "steps were recorded. Token usage cannot be tracked.",
                        gen,
                        len(rec.steps),
                    )

            rec.mcdc_covered = mcdc_covered
            rec.mcdc_total = mcdc_total
            rec.mcdc_percentage = (
                100.0 * mcdc_covered / mcdc_total if mcdc_total > 0 else 0.0
            )

            self._record.generations.append(rec)
            self._pending_gen = None

    # ------------------------------------------------------------------
    # CrewAI callbacks (called from executor threads)
    # ------------------------------------------------------------------

    def on_step(self, step: Any) -> None:
        """step_callback — receives AgentAction or AgentFinish after each agent step."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            gen = self._current_gen
            rec = self._pending_gen
            if rec is None:
                return

            # Import here to avoid circular issues at module-load time
            try:
                from crewai.agents.parser import AgentAction, AgentFinish
            except ImportError:
                try:
                    from crewai.agents.crew_agent_executor import (
                        AgentAction,
                        AgentFinish,
                    )  # type: ignore[no-redef,attr-defined]
                except ImportError:
                    return

            if isinstance(step, AgentAction):
                sr = StepRecord(
                    generation=gen,
                    timestamp=ts,
                    kind="action",
                    thought=step.thought or "",
                    tool=step.tool or "",
                    tool_input=str(step.tool_input or ""),
                    tool_result=str(step.result or ""),
                )
            elif isinstance(step, AgentFinish):
                sr = StepRecord(
                    generation=gen,
                    timestamp=ts,
                    kind="finish",
                    thought=step.thought or "",
                    output=str(step.output or ""),
                )
            else:
                # Unknown step type — record as raw text
                sr = StepRecord(
                    generation=gen,
                    timestamp=ts,
                    kind="unknown",
                    thought=str(step),
                )

            rec.steps.append(sr)

    def on_task(self, output: TaskOutput) -> None:
        """task_callback — receives TaskOutput after each Task completes."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            gen = self._current_gen
            rec = self._pending_gen
            if rec is None:
                return
            tr = TaskRecord(
                generation=gen,
                timestamp=ts,
                agent=output.agent or "",
                summary=output.summary or "",
                raw_output=output.raw or "",
            )
            rec.tasks.append(tr)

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

        if self._log_dir:
            return self._write_json()
        return None

    def _print_summary(self) -> None:
        r = self._record

        table = Table(title="LLM Usage Audit", show_header=True)
        table.add_column("Generation", style="cyan", justify="right")
        table.add_column("Prompt tok", justify="right")
        table.add_column("Cached tok", justify="right")
        table.add_column("Completion tok", justify="right")
        table.add_column("Total tok", justify="right")
        table.add_column("Requests", justify="right")
        table.add_column("Cost (USD)", style="yellow", justify="right")
        table.add_column("MCDC %", style="green", justify="right")
        table.add_column("Steps", justify="right")

        for g in r.generations:
            table.add_row(
                str(g.generation),
                f"{g.prompt_tokens:,}",
                f"{g.cached_prompt_tokens:,}",
                f"{g.completion_tokens:,}",
                f"{g.total_tokens:,}",
                str(g.successful_requests),
                f"${g.cost_usd:.4f}",
                f"{g.mcdc_percentage:.1f}%",
                str(len(g.steps)),
            )

        # Totals row
        table.add_section()
        table.add_row(
            "[bold]TOTAL[/bold]",
            f"[bold]{r.total_prompt_tokens:,}[/bold]",
            f"[bold]{r.total_cached_prompt_tokens:,}[/bold]",
            f"[bold]{r.total_completion_tokens:,}[/bold]",
            f"[bold]{r.total_tokens:,}[/bold]",
            "",
            f"[bold yellow]${r.total_cost_usd:.4f}[/bold yellow]",
            f"[bold green]{r.final_mcdc_percentage:.1f}%[/bold green]",
            "",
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
