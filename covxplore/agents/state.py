"""LangGraph shared state for one generation of the CovXplore evolutionary loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from typing_extensions import TypedDict

if TYPE_CHECKING:
    from covxplore.evolution.archive import TestSuite


class CovXploreState(TypedDict, total=False):
    """Shared state threaded through every node in a single generation graph run.

    Fields set by ``fetch_context`` node (first node, always):
      - absolute_path: Target function identifier used by AkaUT.
      - generation: Zero-based generation counter (informational).
      - function_source: Raw C++ source of the target function.
      - function_context: LLM-ready context blob (types, callees, globals).

    Fields that accumulate as the pipeline progresses:
      - plan: Strategic coverage plan produced by the Planner node.
      - propose_report: Summary produced by the Proposer node.
      - mutate_report: Summary produced by the Mutator node (may be absent when
        the conditional edge routes directly to END).

    Live shared state (mutated in-place by tools):
      - archive: The ``TestSuite`` diversity archive; tools call
        ``archive.try_insert()`` to register new candidates.  The object is
        stored by reference so all nodes and their tools always see the most
        up-to-date archive without any reducer merge.

    Routing:
      - all_covered: Set to ``True`` by the Proposer node when
        ``archive.aggregate_mcdc_coverage()`` shows full coverage.  The
        conditional edge after ``propose`` reads this flag to decide whether
        to enter the Mutator node or go straight to END.
    """

    # -- inputs, set before graph.invoke() --
    absolute_path: str
    generation: int

    # -- set by fetch_context node --
    function_source: str
    function_context: str

    # -- set by plan node --
    plan: str

    # -- set by propose node --
    propose_report: str
    all_covered: bool

    # -- set by mutate node (optional) --
    mutate_report: str

    # -- shared mutable object (passed by reference, not serialised) --
    archive: Any  # TestSuite — typed as Any to avoid circular import at runtime
