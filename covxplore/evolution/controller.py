import asyncio
import logging
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from covxplore.agents.graph import build_graph
from covxplore.agents.state import CovXploreState
from covxplore.akaut_client import AkaUTClient
from covxplore.config import Config
from covxplore.evolution.archive import TestSuite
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

    async def run(self, export: bool = False) -> TestSuite:
        """Execute the full evolutionary loop.  Returns the final test suite.

        Args:
            export: If True, save all top tests to AkaUT via POST /api/testcase
                    after the run completes, so they appear in the GUI.
        """
        console.print(
            Panel(
                f"[bold]CovXplore[/bold] — Evolutionary MCDC Maximizer (LangGraph)\n"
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
        import httpx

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
                        logger.debug(
                            "Export '%s' → 400 (name taken), retrying as '%s_%d'",
                            candidate_name,
                            base_name,
                            attempt + 1,
                        )
                        continue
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
        """Run one generation via the LangGraph generation graph.

        The graph is compiled fresh each generation so tool closures always
        hold the current archive reference (the archive is mutated in place
        across generations, so the reference remains stable anyway, but
        rebuilding is cheap and keeps things explicit).

        Args:
            gen: Generation number (0-indexed)
        """
        graph, usage_handler = build_graph(
            config=self.config,
            client=self.client,
            archive=self.archive,
            absolute_path=self.absolute_path,
            audit=self.audit,
            verbose_agents=self.verbose_agents,
        )

        initial_state: CovXploreState = {
            "absolute_path": self.absolute_path,
            "generation": gen,
            # function_source / function_context populated by fetch_context node
            "archive": self.archive,
        }

        self.audit.start_generation(gen)
        final_state = None
        try:
            # LangGraph graphs with async nodes must be invoked with ainvoke
            final_state = await graph.ainvoke(initial_state)
            logger.info(
                "Generation %d completed. plan_len=%d propose_report_len=%d",
                gen,
                len(final_state.get("plan", "")),
                len(final_state.get("propose_report", "")),
            )
        except Exception as e:
            logger.error("Generation %d failed: %s", gen, e, exc_info=True)
            console.print(f"[bold red]Generation {gen} error: {e}[/bold red]")

        # Record generation results (including token counts from usage_handler)
        covered, total = self.archive.aggregate_mcdc_coverage()
        self.audit.record_generation(gen, final_state, covered, total, usage_handler)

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
