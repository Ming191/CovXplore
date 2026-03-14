"""LangChain tools for CovXplore agents.

All tools are ``@tool``-decorated functions or ``BaseTool`` subclasses
compatible with LangChain's ``create_react_agent`` / ``AgentExecutor``.

The async-in-sync bridge (``_run_coro``) is preserved: LangChain's
``AgentExecutor`` runs tool ``_run`` methods synchronously even inside an
async context, so we dispatch coroutines to a fresh thread.
"""

import asyncio
import concurrent.futures
import json
import logging
from typing import Any, Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from covxplore.akaut_client import AkaUTClient
from covxplore.evolution.archive import TestSuite
from covxplore.models.schemas import CandidateStatus, TestCandidate

logger = logging.getLogger(__name__)


def _run_coro(coro: Any) -> Any:
    """Dispatch an async coroutine to a fresh thread so ``asyncio.run`` works.

    LangChain's ``AgentExecutor`` may call tool ``_run`` from inside an
    already-running event loop.  Spawning a dedicated thread avoids the
    ``RuntimeError: This event loop is already running`` exception.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Shared base for single-call read tools
# ---------------------------------------------------------------------------


class _AkaUTReadTool(BaseTool):
    """Base for tools that issue a single async read call against AkaUTClient."""

    client: Any = Field(exclude=True)
    absolute_path: str = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Tool: Execute Test
# ---------------------------------------------------------------------------


class ExecuteTestInput(BaseModel):
    """Input schema for execute_test tool."""

    test_name: str = Field(
        ..., description="A unique name for this test case (e.g. test_boundary_max)"
    )
    test_body: str = Field(
        ...,
        description=(
            "The C++ test body using AKA_assert macros. This becomes the body of "
            "void AKA_TEST_<name>(void) { <test_body> }. "
            "Example:\n"
            "  std::vector<char> res;\n"
            "  Hjson::_toUtf8(res, 0x41);\n"
            '  AKA_assert("res.size()", (int)res.size(), "expected", 1);\n'
            '  AKA_assert("res[0]", res[0], "expected", \'A\');'
        ),
    )


class ExecuteTestTool(BaseTool):
    name: str = "execute_test"
    description: str = (
        "Execute a C++ test case against the target function and return "
        "coverage results. The test_body should be plain C++ code (NOT gtest). "
        "Use AKA_assert(actualName, actualVal, expectedName, expectedVal) for "
        "assertions. Returns JSON with coverage metrics and unvisited conditions."
    )
    args_schema: Type[BaseModel] = ExecuteTestInput
    cache_function: Any = Field(default=lambda *_args, **_kwargs: False, exclude=True)

    client: Any = Field(exclude=True)
    archive: Any = Field(exclude=True)
    absolute_path: str = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, test_name: str, test_body: str) -> str:
        logger.info(
            "[TOOL] execute_test called: name=%r body_len=%d", test_name, len(test_body)
        )

        candidate = TestCandidate(name=test_name, test_body=test_body)
        candidate = _run_coro(
            self.client.execute_candidate(self.absolute_path, candidate)
        )

        if candidate.status != CandidateStatus.SUCCESS:
            return json.dumps(
                {
                    "status": candidate.status.value,
                    "error": candidate.error_message,
                }
            )

        # Try to insert into the archive
        was_new = self.archive.try_insert(candidate)

        arch_covered, arch_total = self.archive.aggregate_mcdc_coverage()
        arch_pct = (
            round(100.0 * arch_covered / arch_total, 1) if arch_total > 0 else 0.0
        )
        all_covered = arch_total > 0 and arch_covered >= arch_total
        was_redundant = not was_new

        cov_summary = {
            "statement": {
                "visited": candidate.statement_coverage.visited,
                "total": candidate.statement_coverage.total,
                "percentage": candidate.statement_coverage.percentage,
            },
            "branch": {
                "visited": candidate.branch_coverage.visited,
                "total": candidate.branch_coverage.total,
                "percentage": candidate.branch_coverage.percentage,
            },
            "mcdc": {
                "visited": candidate.mcdc_coverage.visited,
                "total": candidate.mcdc_coverage.total,
                "percentage": candidate.mcdc_coverage.percentage,
            },
        }

        unvisited = [
            {
                "condition": u.condition,
                "missingBranches": u.missing_branches,
            }
            for u in candidate.unvisited_conditions
        ]

        result = json.dumps(
            {
                "status": "success",
                "addedToArchive": was_new,
                "wasRedundant": was_redundant,
                "coverage": cov_summary,
                "unvisitedMcdcConditions": unvisited,
                "archiveMcdc": {
                    "covered": arch_covered,
                    "total": arch_total,
                    "percentage": arch_pct,
                },
                "archiveSize": self.archive.size,
                "conditionsObserved": arch_total,
                "allConditionsCovered": all_covered,
            }
        )

        logger.info(
            "[TOOL] execute_test done: name=%r addedToArchive=%s archiveMcdc=%s/%s allConditionsCovered=%s",
            test_name,
            was_new,
            arch_covered,
            arch_total,
            all_covered,
        )
        return result


# ---------------------------------------------------------------------------
# Tool: Get Archive Summary
# ---------------------------------------------------------------------------


class GetArchiveSummaryTool(BaseTool):
    name: str = "get_archive_summary"
    description: str = (
        "Get a summary of the current elite archive including overall MCDC "
        "coverage, number of elite tests, and which conditions still need "
        "coverage. Returns JSON with numeric archiveMcdc fields and "
        "allConditionsCovered boolean so you can programmatically decide "
        "whether to stop."
    )
    cache_function: Any = Field(default=lambda *_args, **_kwargs: False, exclude=True)

    archive: Any = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(self) -> str:
        arch_covered, arch_total = self.archive.aggregate_mcdc_coverage()
        arch_pct = (
            round(100.0 * arch_covered / arch_total, 1) if arch_total > 0 else 0.0
        )
        all_covered = arch_total > 0 and arch_covered >= arch_total
        still_unvisited = sorted(self.archive.aggregate_unvisited())
        human_summary = self.archive.summary_for_prompt()

        logger.info(
            "[TOOL] get_archive_summary: archive_size=%d archiveMcdc=%s/%s allConditionsCovered=%s",
            self.archive.size,
            arch_covered,
            arch_total,
            all_covered,
        )

        return json.dumps(
            {
                "archiveMcdc": {
                    "covered": arch_covered,
                    "total": arch_total,
                    "percentage": arch_pct,
                },
                "archiveSize": self.archive.size,
                "allConditionsCovered": all_covered,
                "stillUnvisitedConditions": still_unvisited,
                "humanSummary": human_summary,
            }
        )


# ---------------------------------------------------------------------------
# Tool: Get Top Tests
# ---------------------------------------------------------------------------


class GetTopTestsTool(BaseTool):
    name: str = "get_top_tests"
    description: str = (
        "Get the C++ test bodies of the top tests in the suite for reference or "
        "mutation. Returns JSON with test names, coverage, and code."
    )
    cache_function: Any = Field(default=lambda *_args, **_kwargs: False, exclude=True)

    archive: Any = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(self) -> str:
        logger.info("[TOOL] get_top_tests called: archive_size=%d", self.archive.size)
        top = self.archive.best_entries(5)
        if not top:
            return "No top tests yet."
        result = []
        for entry in top:
            c = entry.candidate
            result.append(
                {
                    "name": c.name,
                    "mcdc_percentage": entry.mcdc_percentage,
                    "test_body": c.test_body,
                    "unvisited_count": len(entry.condition_key),
                }
            )
        return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# Tool: Search Nodes
# ---------------------------------------------------------------------------


class SearchNodesInput(BaseModel):
    """Input schema for search_nodes tool."""

    query: str = Field(
        ...,
        description=(
            "Substring to search for in node names (case-insensitive). "
            "Use the simple name of the type/function you want, e.g. 'Encoder', "
            "'EncodeParent', 'vState', '_writeValueBegin'."
        ),
    )
    types: Optional[list[str]] = Field(
        default=None,
        description=(
            "Optional list of node type filters. Valid values: "
            "FUNCTION, STRUCT, CLASS, TYPEDEF, ENUM, VARIABLE, NAMESPACE, FILE. "
            "Omit to search all types."
        ),
    )
    max_results: int = Field(
        default=10,
        description="Maximum number of results to return (default 10, max 50).",
    )


class SearchNodesTool(BaseTool):
    name: str = "search_nodes"
    description: str = (
        "Search the codebase for nodes (structs, classes, functions, typedefs, enums) "
        "by name substring. Returns a list of matches with their absolutePath. "
        "Use this when you need to look up a type definition, struct layout, "
        "constructor signature, or any dependency whose source you don't know. "
        "After finding the absolutePath, call get_node_source() to read its source."
    )
    args_schema: Type[BaseModel] = SearchNodesInput

    client: Any = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(
        self,
        query: str,
        types: Optional[list[str]] = None,
        max_results: int = 10,
    ) -> str:
        logger.info(
            "[TOOL] search_nodes called: query=%r types=%s max_results=%d",
            query,
            types,
            max_results,
        )
        cap = min(max_results, 50)
        results = _run_coro(self.client.search(query, types=types))
        results = results[:cap]
        for node in results:
            if "absolutePath" in node:
                node["absolutePath"] = node["absolutePath"].replace("\\", "/")
        return json.dumps(results, indent=2)


# ---------------------------------------------------------------------------
# Tool: Get Node Source
# ---------------------------------------------------------------------------


class GetNodeSourceInput(BaseModel):
    """Input schema for get_node_source tool."""

    absolute_path: str = Field(
        ...,
        description=(
            "The absolutePath of the node as returned by search_nodes(). "
            "Example: 'C:/project/src/hjson_encode.cpp::Hjson::Encoder'"
        ),
    )


class GetNodeSourceTool(BaseTool):
    name: str = "get_node_source"
    description: str = (
        "Fetch the C++ source code of any node (struct, class, function, typedef, enum) "
        "using its absolutePath from search_nodes(). "
        "Use this to inspect struct member layouts, constructor signatures, "
        "enum values, or callee implementations before writing test code. "
        "Prevents compile errors from incorrect type usage."
    )
    args_schema: Type[BaseModel] = GetNodeSourceInput

    client: Any = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, absolute_path: str) -> str:
        logger.info("[TOOL] get_node_source called: absolute_path=%r", absolute_path)
        source = _run_coro(self.client.get_node_source(absolute_path))
        if source is None:
            return f"ERROR: No source found for node at path: {absolute_path!r}"
        return source


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_tools(
    client: AkaUTClient,
    archive: TestSuite,
    absolute_path: str,
) -> dict[str, BaseTool]:
    """Create tool instances bound to the given client/archive/path.

    Returns a dict ``{name: tool_instance}`` ready for agent construction.
    All tools that interact with the archive share the exact same instance
    so archive mutations from ``execute_test`` are immediately visible to
    ``get_archive_summary`` and ``get_top_tests``.
    """
    execute_test = ExecuteTestTool(
        client=client,
        archive=archive,
        absolute_path=absolute_path,
    )
    get_archive = GetArchiveSummaryTool(archive=archive)
    get_top = GetTopTestsTool(archive=archive)
    search_nodes = SearchNodesTool(client=client)
    get_node_src = GetNodeSourceTool(client=client)

    # Verify all archive-facing tools share the exact same instance
    if not (get_archive.archive is execute_test.archive is get_top.archive):
        raise RuntimeError("BUG: tools have different archive instances!")
    logger.debug("make_tools: all tools share archive id=%d", id(archive))

    return {
        "execute_test": execute_test,
        "get_archive_summary": get_archive,
        "get_top_tests": get_top,
        "search_nodes": search_nodes,
        "get_node_source": get_node_src,
    }
