"""Coverage-niche archive for maintaining a diverse set of high-coverage tests.

Each test is stored under the key of which MCDC conditions it leaves unvisited.
Two tests that leave *different* gaps are both kept because they cover
complementary niches — useful as mutation seeds.
"""

import logging
from typing import Iterator

from covxplore.models.schemas import (
    CandidateStatus,
    SuiteEntry,
    TestCandidate,
)

logger = logging.getLogger(__name__)


class TestSuite:
    """Behavioral diversity archive for the evolving test suite.

    Key   = frozenset of ``"condition:branch"`` strings that are *unvisited*
            after running the test.  (Fewer unvisited = better.)
    Value = :class:`SuiteEntry` holding the candidate + metadata.

    A new candidate replaces an existing entry with the *same* key only if
    it achieves a higher MCDC percentage (strictly better for the same niche).
    """

    def __init__(self) -> None:
        self._archive: dict[frozenset[str], SuiteEntry] = {}
        self._all_known_conditions: set[str] = set()
        self._observed_mcdc_total: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def try_insert(self, candidate: TestCandidate) -> bool:
        """Try to insert a successful candidate.  Returns True if it was added
        or replaced an existing entry."""
        if candidate.status != CandidateStatus.SUCCESS:
            return False

        key = self._make_key(candidate)
        mcdc_pct = self._get_mcdc_pct(candidate)

        self._all_known_conditions.update(key)

        if candidate.mcdc_coverage.total > self._observed_mcdc_total:
            self._observed_mcdc_total = candidate.mcdc_coverage.total

        existing = self._archive.get(key)
        if existing is None or mcdc_pct > existing.mcdc_percentage:
            self._archive[key] = SuiteEntry(
                candidate=candidate,
                condition_key=key,
                mcdc_percentage=mcdc_pct,
            )
            logger.info(
                "Suite: added '%s' (mcdc=%.1f%%, unvisited=%d)",
                candidate.name,
                mcdc_pct,
                len(key),
            )
            return True
        return False

    @property
    def size(self) -> int:
        return len(self._archive)

    def entries(self) -> Iterator[SuiteEntry]:
        yield from self._archive.values()

    def best_entries(self, n: int = 5) -> list[SuiteEntry]:
        """Return top-N entries by MCDC coverage (descending)."""
        return sorted(
            self._archive.values(),
            key=lambda e: e.mcdc_percentage,
            reverse=True,
        )[:n]

    def aggregate_unvisited(self) -> set[str]:
        """Return conditions unvisited by every test (intersection of all keys)."""
        if not self._archive:
            return set()
        keys = list(self._archive.keys())
        result = set(keys[0])
        for k in keys[1:]:
            result &= set(k)
        return result

    def aggregate_mcdc_coverage(self) -> tuple[int, int]:
        """Return ``(covered, total)`` MCDC conditions across the suite.

        ``total`` is the authoritative condition count from the API;
        ``covered = total - len(aggregate_unvisited())``.
        """
        if self._observed_mcdc_total == 0:
            return 0, 0
        unvisited = self.aggregate_unvisited()
        total = self._observed_mcdc_total
        covered = total - len(unvisited)
        return covered, total

    def covered_condition_keys(self) -> set[str]:
        """Return condition keys covered by at least one test."""
        return self._all_known_conditions - self.aggregate_unvisited()

    def summary_for_prompt(self) -> str:
        """Generate a concise summary of the suite for LLM prompts."""
        if not self._archive:
            return "Test suite is empty. No tests have been executed yet."

        lines = [f"Test suite: {self.size} test(s).\n"]
        covered, total = self.aggregate_mcdc_coverage()
        if total > 0:
            lines.append(
                f"Aggregate MCDC: {covered}/{total} conditions covered "
                f"({100 * covered / total:.1f}%).\n"
            )

        still_unvisited = self.aggregate_unvisited()
        if still_unvisited:
            lines.append("Still-unvisited conditions:")
            for cond in sorted(still_unvisited):
                lines.append(f"  - {cond}")
        else:
            lines.append("All known conditions are covered!")

        lines.append("\nTop tests:")
        for entry in self.best_entries(3):
            c = entry.candidate
            lines.append(
                f"  - '{c.name}': mcdc={entry.mcdc_percentage:.1f}%, "
                f"unvisited={len(entry.condition_key)}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _make_key(candidate: TestCandidate) -> frozenset[str]:
        return frozenset(candidate.unvisited_condition_keys)

    @staticmethod
    def _get_mcdc_pct(candidate: TestCandidate) -> float:
        return candidate.mcdc_coverage.percentage
