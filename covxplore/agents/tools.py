import asyncio
import concurrent.futures
import json
import logging
from abc import ABC
from typing import Any, Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from covxplore.akaut_client import AkaUTClient
from covxplore.evolution.archive import TestSuite
from covxplore.memory import MemoryStore
from covxplore.models.schemas import CandidateStatus, TestCandidate

logger = logging.getLogger(__name__)


def _run_coro(coro: Any) -> Any:
    """Run an async coroutine safely regardless of whether an event loop is running.

    CrewAI's ``BaseTool.run()`` calls ``asyncio.run()`` on coroutines returned
    by ``_run()``, which raises ``RuntimeError`` when CrewAI's own event loop
    is already active.  We therefore keep ``_run()`` synchronous and use this
    helper instead: it always dispatches the coroutine to a *new* thread that
    has no running loop, so ``asyncio.run()`` inside the thread works fine.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Shared base: read-only tools that call one client method
# ---------------------------------------------------------------------------


class _AkaUTReadTool(BaseTool, ABC):
    """Base for tools that issue a single async read call against AkaUTClient."""

    client: Any = Field(exclude=True)
    absolute_path: str = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}


# ---------------------------------------------------------------------------
# Tool: Get Function Source
# ---------------------------------------------------------------------------


class GetFunctionSourceTool(_AkaUTReadTool):
    name: str = "get_function_source"
    description: str = (
        "Retrieve the C++ source code of the target function under test. "
        "Returns the complete function body as a string."
    )

    def _run(self) -> str:
        logger.info("[TOOL] %s called", self.name)
        result = _run_coro(self.client.get_source(self.absolute_path))
        return (
            result
            if result is not None
            else "ERROR: Could not retrieve source for the function."
        )


# ---------------------------------------------------------------------------
# Tool: Get Function Context
# ---------------------------------------------------------------------------


class GetFunctionContextTool(_AkaUTReadTool):
    name: str = "get_function_context"
    description: str = (
        "Retrieve surrounding context (types, callees, globals) of the "
        "target function. Useful for understanding dependencies."
    )

    def _run(self) -> str:
        logger.info("[TOOL] %s called", self.name)
        result = _run_coro(self.client.get_context(self.absolute_path))
        return (
            result
            if result is not None
            else "ERROR: Could not retrieve context for the function."
        )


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
    memory: Any = Field(default=None, exclude=True)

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
            # Record error pattern in memory for future runs
            if self.memory is not None and candidate.error_message:
                self.memory.record_error(
                    candidate.error_message,
                    candidate.status.value,
                    self.absolute_path,
                )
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
        was_redundant = not was_new  # niche already dominated by an existing elite

        # Build result summary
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

        try:
            _r = json.loads(result)
            logger.info(
                "[TOOL] execute_test done: name=%r status=%s addedToArchive=%s "
                "archiveMcdc=%s/%s allConditionsCovered=%s",
                test_name,
                _r.get("status"),
                _r.get("addedToArchive"),
                _r.get("archiveMcdc", {}).get("covered"),
                _r.get("archiveMcdc", {}).get("total"),
                _r.get("allConditionsCovered"),
            )
        except Exception:
            pass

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
    # Never cache — the archive changes every time execute_test succeeds.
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
    # Never cache — suite contents change as new tests are inserted.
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
        "Use this FIRST when you need to look up a type definition, struct layout, "
        "constructor signature, or any dependency whose source you don't know. "
        "After finding the absolutePath, call get_node_source() to read its source."
    )
    args_schema: Type[BaseModel] = SearchNodesInput

    client: Any = Field(exclude=True)
    memory: Any = Field(default=None, exclude=True)
    absolute_path: str = Field(default="", exclude=True)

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

        # 1) Runtime cache hit
        if self.memory is not None and self.absolute_path:
            cached = self.memory.get_cached_node_search(
                query=query,
                types=types,
                target_path=self.absolute_path,
                max_results=cap,
            )
            if cached is not None:
                logger.info("[TOOL] search_nodes: cache HIT for query=%r", query)
                return json.dumps(cached, indent=2)

            # 2) Infer from type-definition memory (avoid external search)
            inferred = self.memory.infer_node_search_from_memory(
                query=query,
                types=types,
                target_path=self.absolute_path,
                max_results=cap,
            )
            if inferred:
                logger.info(
                    "[TOOL] search_nodes: satisfied from memory for query=%r (%d hits)",
                    query,
                    len(inferred),
                )
                self.memory.put_cached_node_search(
                    query=query,
                    types=types,
                    target_path=self.absolute_path,
                    results=inferred,
                )
                return json.dumps(inferred, indent=2)

        # 3) Fallback: external search
        results = _run_coro(self.client.search(query, types=types))
        results = results[:cap]

        if self.memory is not None and self.absolute_path:
            self.memory.put_cached_node_search(
                query=query,
                types=types,
                target_path=self.absolute_path,
                results=results,
            )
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
    memory: Any = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, absolute_path: str) -> str:
        logger.info("[TOOL] get_node_source called: absolute_path=%r", absolute_path)

        # Check memory cache first — avoids HTTP round-trip on repeated lookups
        if self.memory is not None:
            cached = self.memory.get_type_definition(absolute_path)
            if cached is not None:
                logger.info("[TOOL] get_node_source: cache HIT for %r", absolute_path)
                return cached

        source = _run_coro(self.client.get_node_source(absolute_path))
        if source is None:
            return f"ERROR: No source found for node at path: {absolute_path!r}"
        # Store in memory for future runs / generations
        if self.memory is not None:
            self.memory.put_type_definition(absolute_path, source)
        return source


# ---------------------------------------------------------------------------
# Tool: Recall Memory
# ---------------------------------------------------------------------------


class RecallMemoryInput(BaseModel):
    """Input schema for recall_memory tool."""

    query: str = Field(
        ...,
        description=(
            "Keyword or type name to search for in memory. "
            "Examples: 'Encoder', 'compile error', 'EncodeState', 'No function node'."
        ),
    )
    max_results: int = Field(
        default=5,
        description="Maximum number of memory entries to return (default 5).",
    )


class RecallMemoryTool(BaseTool):
    name: str = "recall_memory"
    description: str = (
        "Recall previously learned knowledge relevant to the current function: "
        "cached type/struct definitions and recorded compile/runtime error patterns. "
        "Call this BEFORE search_nodes() or get_node_source() — if the type is already "
        "in memory you save a tool round-trip. Also useful to check what error patterns "
        "have been seen before writing test code that might repeat a known failure."
    )
    args_schema: Type[BaseModel] = RecallMemoryInput

    memory: Any = Field(exclude=True)
    absolute_path: str = Field(exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    def _run(self, query: str, max_results: int = 5) -> str:
        logger.info(
            "[TOOL] recall_memory called: query=%r max_results=%d", query, max_results
        )
        if self.memory is None:
            return json.dumps(
                {"hits": [], "note": "Memory not configured for this run."}
            )

        cap = min(max_results, 20)
        hits = self.memory.recall(query, self.absolute_path, max_results=cap)
        logger.info("[TOOL] recall_memory: %d hits for query=%r", len(hits), query)
        return json.dumps(
            {
                "hits": hits,
                "total_type_defs": self.memory.type_def_count,
                "total_error_patterns": self.memory.error_pattern_count,
                "advice": (
                    "If a hit has kind=type_definition and key matches your target type, "
                    "reuse it and skip search_nodes/get_node_source for that type."
                ),
            },
            indent=2,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_tools(
    client: AkaUTClient,
    archive: TestSuite,
    absolute_path: str,
    memory: Optional[MemoryStore] = None,
) -> dict[str, BaseTool]:
    """Create tool instances bound to the given client/archive/path.

    Returns a dict ``{name: tool_instance}`` ready for ``Agent(tools=[])``.
    """
    get_source = GetFunctionSourceTool(client=client, absolute_path=absolute_path)
    get_context = GetFunctionContextTool(client=client, absolute_path=absolute_path)
    execute_test = ExecuteTestTool(
        client=client,
        archive=archive,
        absolute_path=absolute_path,
        memory=memory,
    )
    get_archive = GetArchiveSummaryTool(archive=archive)
    get_top = GetTopTestsTool(archive=archive)
    search_nodes = SearchNodesTool(
        client=client,
        memory=memory,
        absolute_path=absolute_path,
    )
    get_node_src = GetNodeSourceTool(client=client, memory=memory)
    recall_mem = RecallMemoryTool(memory=memory, absolute_path=absolute_path)

    # Verify all tools share the exact same archive instance
    if not (get_archive.archive is execute_test.archive is get_top.archive):
        raise RuntimeError("BUG: tools have different archive instances!")
    logger.debug("make_tools: all tools share archive id=%d", id(archive))

    return {
        "get_function_source": get_source,
        "get_function_context": get_context,
        "execute_test": execute_test,
        "get_archive_summary": get_archive,
        "get_top_tests": get_top,
        "search_nodes": search_nodes,
        "get_node_source": get_node_src,
        "recall_memory": recall_mem,
    }
