import logging
from pathlib import Path

import httpx
from crewai.crews.crew_output import CrewOutput
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from covxplore.agents.crew import CovXploreCrew
from covxplore.agents.tools import make_tools
from covxplore.akaut_client import AkaUTClient
from covxplore.config import Config
from covxplore.evolution.archive import TestSuite
from covxplore.memory import MemoryStore
from covxplore.models.schemas import GenerationSummary
from covxplore.observability import RunAudit

logger = logging.getLogger(__name__)
console = Console()


# ---------------------------------------------------------------------------
# Evolution controller
# ---------------------------------------------------------------------------


class EvolutionController:
    """Runs the evolutionary loop to maximize MCDC coverage."""

    def __init__(
        self,
        config: Config,
        absolute_path: str,
        verbose_agents: bool = False,
        log_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.absolute_path = absolute_path
        self.verbose_agents = verbose_agents
        self.archive = TestSuite()
        self.client = AkaUTClient(config)
        self.generation_history: list[GenerationSummary] = []
        self.audit = RunAudit(log_dir=log_dir, function_path=absolute_path)
        self.memory = MemoryStore.load(log_dir=log_dir, function_path=absolute_path)

    async def run(self, export: bool = False) -> TestSuite:
        """Execute the full evolutionary loop.  Returns the final test suite.

        Args:
            export: If True, save all top tests to AkaUT via POST /api/testcase
                    after the run completes, so they appear in the GUI.
        """
        console.print(
            Panel(
                f"[bold]CovXplore[/bold] — Evolutionary MCDC Maximizer (CrewAI)\n"
                f"Target: [cyan]{self.absolute_path}[/cyan]\n"
                f"Max generations: {self.config.max_generations} | "
                f"Stagnation limit: {self.config.stagnation_limit}",
                title="Starting",
            )
        )

        stagnant_count = 0

        for gen in range(self.config.max_generations):
            console.print(f"\n[bold yellow]===== Generation {gen} =====[/bold yellow]")

            prev_covered, prev_total = self.archive.aggregate_mcdc_coverage()

            # Run one generation
            await self._run_generation(gen)

            # Check progress
            new_covered, new_total = self.archive.aggregate_mcdc_coverage()
            new_conditions = new_covered - prev_covered

            summary = GenerationSummary(
                generation=gen,
                new_conditions_covered=new_conditions,
                aggregate_mcdc_percentage=(
                    100 * new_covered / new_total if new_total > 0 else 0
                ),
            )
            self.generation_history.append(summary)

            # Print status
            self._print_generation_result(summary, new_covered, new_total)

            # Check termination
            if 0 < new_total <= new_covered:
                console.print("\n[bold green]100% MCDC coverage achieved![/bold green]")
                break

            if new_conditions == 0:
                stagnant_count += 1
                if stagnant_count >= self.config.stagnation_limit:
                    console.print(
                        f"\n[bold red]Stagnation limit reached "
                        f"({self.config.stagnation_limit} generations "
                        f"with no improvement).[/bold red]"
                    )
                    break
            else:
                stagnant_count = 0

        # Final report
        self._print_final_report()

        # Observability: print token/cost summary and write JSON audit
        self.audit.finalize(self.archive)

        # Export elites to AkaUT GUI if requested
        if export:
            await self.export_elites()

        return self.archive

    async def export_elites(self) -> None:
        """Save all top tests to AkaUT via POST /api/testcase.

        AkaUT has no DELETE or PUT endpoint, so names from previous runs stay
        registered on disk.  When a name collision (HTTP 400) is detected, this
        method retries with a numeric suffix (_2, _3, …) until a free slot is
        found, ensuring every run's tests are always persisted.
        """
        elites = self.archive.best_entries(self.archive.size or 0)
        if not elites:
            console.print("[yellow]No top tests to export.[/yellow]")
            return

        console.print(
            f"\n[bold cyan]Exporting {len(elites)} top test(s) to AkaUT...[/bold cyan]"
        )

        table = Table(title="Export Results")
        table.add_column("Test Name", style="cyan")
        table.add_column("MCDC %", style="green")
        table.add_column("Status", style="white")

        saved = failed = 0

        def _add_row(name: str, status_cell: str) -> None:
            table.add_row(name, f"{entry.mcdc_percentage:.1f}%", status_cell)

        for entry in elites:
            c = entry.candidate
            base_name = c.name
            saved_name: str | None = None

            for attempt in range(1, 100):
                candidate_name = base_name if attempt == 1 else f"{base_name}_{attempt}"
                try:
                    resp = await self.client.save_testcase(
                        self.absolute_path, candidate_name, c.test_body
                    )
                    saved_name = resp.test_name or candidate_name
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 400:
                        # Name collision — try next suffix
                        logger.debug(
                            "Export '%s' → 400 (name taken), retrying as '%s_%d'",
                            candidate_name,
                            base_name,
                            attempt + 1,
                        )
                        continue
                    # Non-collision HTTP error — give up immediately
                    _add_row(
                        candidate_name, f"[red]Error {exc.response.status_code}[/red]"
                    )
                    failed += 1
                    logger.warning(
                        "Failed to export '%s': HTTP %d — %s",
                        candidate_name,
                        exc.response.status_code,
                        exc.response.text[:200],
                    )
                    break
                except Exception as exc:
                    _add_row(candidate_name, f"[red]Error: {exc}[/red]")
                    failed += 1
                    logger.warning("Failed to export '%s': %s", candidate_name, exc)
                    break
            else:
                # Exhausted all 99 suffixes
                _add_row(base_name, "[red]Error: all name variants taken[/red]")
                failed += 1
                logger.error(
                    "Could not export '%s': all name variants (_2…_99) taken.",
                    base_name,
                )
                continue

            if saved_name is not None:
                suffix_note = f" (as {saved_name})" if saved_name != base_name else ""
                _add_row(saved_name, f"[green]Saved{suffix_note}[/green]")
                saved += 1
                logger.info("Exported top test '%s' to AkaUT.", saved_name)

        console.print(table)
        console.print(
            f"[bold]Export complete:[/bold] "
            f"[green]{saved} saved[/green], "
            f"[red]{failed} failed[/red]"
        )

    async def _run_generation(self, gen: int) -> None:
        """Run one generation of the evolutionary loop using CrewAI agents.

        Args:
            gen: Generation number (0-indexed)
        """
        # Create tools bound to the current client / archive / path
        tools = make_tools(
            self.client,
            self.archive,
            self.absolute_path,
            memory=self.memory,
        )
        archive_summary = self.archive.summary_for_prompt()

        async def _prefetch():
            source = await self.client.get_source(self.absolute_path)
            context = await self.client.get_context(self.absolute_path)
            return (
                source or "(source unavailable)",
                context or "(context unavailable)",
            )

        function_source, function_context = await _prefetch()

        # Check if already at full coverage before starting (e.g., gen > 0 and already done)
        covered_before, total_before = self.archive.aggregate_mcdc_coverage()
        skip_mutator = 0 < total_before <= covered_before

        if skip_mutator:
            logger.info(
                "Generation %d: skipping Mutator (allConditionsCovered=True before generation)",
                gen,
            )

        # Create CovXplore crew
        covxplore_crew = CovXploreCrew(
            config=self.config,
            tools_dict=tools,
            run_audit=self.audit,
            verbose=self.verbose_agents,
            skip_mutator=skip_mutator,
        )

        # Run crew
        self.audit.start_generation(gen)
        crew_result = None
        try:
            crew_result = covxplore_crew.crew().kickoff(
                inputs={
                    "gen": str(gen),  # Convert to string for YAML interpolation
                    "absolute_path": self.absolute_path,
                    "initial_archive_summary": archive_summary,
                    "function_source": function_source,
                    "function_context": function_context,
                }
            )
            logger.info(
                "Generation %d completed. Output: %s",
                gen,
                str(crew_result)[:200] if crew_result else "(none)",
            )
        except Exception as e:
            logger.error("Generation %d failed: %s", gen, e, exc_info=True)
            console.print(f"[bold red]Generation {gen} error: {e}[/bold red]")

        # Record generation results
        covered, total = self.archive.aggregate_mcdc_coverage()
        audit_result = crew_result if isinstance(crew_result, CrewOutput) else None
        self.audit.record_generation(gen, audit_result, covered, total)

        # Persist memory after each generation so knowledge survives crashes
        self.memory.save()

    def _print_generation_result(
        self, summary: GenerationSummary, covered: int, total: int
    ) -> None:
        pct = summary.aggregate_mcdc_percentage
        table = Table(title=f"Generation {summary.generation} Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("MCDC Coverage", f"{covered}/{total} ({pct:.1f}%)")
        table.add_row("New conditions this gen", str(summary.new_conditions_covered))
        table.add_row("Archive size", str(self.archive.size))

        still_unvisited = self.archive.aggregate_unvisited()
        if still_unvisited:
            table.add_row(
                "Still unvisited",
                "\n".join(sorted(still_unvisited)),
            )
        console.print(table)

    def _print_final_report(self) -> None:
        covered, total = self.archive.aggregate_mcdc_coverage()
        pct = 100 * covered / total if total > 0 else 0

        console.print("\n")
        console.print(
            Panel(
                f"[bold]Final Results[/bold]\n\n"
                f"MCDC Coverage: [green]{covered}/{total} ({pct:.1f}%)[/green]\n"
                f"Archive size: {self.archive.size} top test(s)\n"
                f"Generations run: {len(self.generation_history)}\n",
                title="CovXplore Complete",
            )
        )

        # Print elite test bodies
        for entry in self.archive.best_entries(10):
            c = entry.candidate
            console.print(
                Panel(
                    c.test_body,
                    title=f"Top: {c.name} (mcdc={entry.mcdc_percentage:.1f}%)",
                    border_style="green",
                )
            )
