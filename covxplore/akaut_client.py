"""Async HTTP client for the AkaUT REST API."""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from covxplore.config import Config
from covxplore.models.schemas import (
    CandidateStatus,
    ExecuteResponse,
    SaveTestcaseResponse,
    TestCandidate,
)

logger = logging.getLogger(__name__)

_COMPILE_KEYWORDS = ("compil", "linker", "undefined reference")

_ASSERTION_RX = re.compile(
    r"(assertion\s+failed|aka_assert.*fail|"
    r"expected\s+.+\s+(but\s+)?(got|was)\s+)",
    re.IGNORECASE,
)


def _is_compile_error(msg: str) -> bool:
    """Return True if *msg* looks like a compiler or link-time error."""
    return any(kw in msg.lower() for kw in _COMPILE_KEYWORDS)


def _classify_failure(msg: str) -> CandidateStatus:
    """Return the appropriate failure status based on the error message."""
    return (
        CandidateStatus.COMPILE_FAIL
        if _is_compile_error(msg)
        else CandidateStatus.RUNTIME_FAIL
    )


class AkaUTClient:
    """Thin async wrapper around AkaUT's REST endpoints."""

    def __init__(self, config: Config) -> None:
        self._base = config.akaut_base_url.rstrip("/")
        self._timeout = config.akaut_timeout

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base,
            timeout=httpx.Timeout(self._timeout),
        )

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    async def search(
        self, query: str, types: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """POST /api/search — find nodes by name substring with optional type filter."""
        payload: dict[str, Any] = {"query": query}
        if types:
            payload["types"] = types
        async with self._new_client() as client:
            resp = await client.post("/api/search", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def get_source(self, absolute_path: str) -> str | None:
        """GET /api/node/source — return a raw C++ source of the target function."""
        return await self.get_node_source(absolute_path)

    async def get_node_source(self, absolute_path: str) -> str | None:
        """GET /api/node/source — return raw C++ source for any node; None if not found.

        Accepts both forward-slash and backslash paths — normalises to backslash
        before sending so AkaUT always receives the native Windows format.
        """
        normalized = absolute_path.replace("/", "\\")
        async with self._new_client() as client:
            resp = await client.get(
                "/api/node/source", params={"absolutePath": normalized}
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            return data.get("source")

    async def get_context(self, absolute_path: str) -> str | None:
        """POST /api/context — return LLM-ready context for a function.

        Normalises path separators to backslash before sending.
        """
        normalized = absolute_path.replace("/", "\\")
        async with self._new_client() as client:
            resp = await client.post("/api/context", json={"absolutePath": normalized})
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            return data.get("context")

    async def execute_test(
        self,
        absolute_path: str,
        test_body: str,
        test_name: str | None = None,
    ) -> ExecuteResponse:
        """POST /api/testcase/execute — run a test and return coverage metrics.

        Normalises path separators to backslash before sending.
        """
        payload: dict[str, Any] = {
            "absolutePath": absolute_path.replace("/", "\\"),
            "testBody": test_body,
        }
        if test_name:
            payload["testName"] = test_name

        async with self._new_client() as client:
            resp = await client.post("/api/testcase/execute", json=payload)
            resp.raise_for_status()
            return ExecuteResponse.model_validate(resp.json())

    async def save_testcase(
        self,
        absolute_path: str,
        test_name: str,
        test_script: str,
    ) -> SaveTestcaseResponse:
        """POST /api/testcase — persist a top test to AkaUT without executing it.

        Normalises path separators to backslash before sending.
        """
        payload: dict[str, Any] = {
            "absolutePath": absolute_path.replace("/", "\\"),
            "testName": test_name,
            "testScript": test_script,
        }
        async with self._new_client() as client:
            resp = await client.post("/api/testcase", json=payload)
            resp.raise_for_status()
            return SaveTestcaseResponse.model_validate(resp.json())

    async def execute_candidate(
        self, absolute_path: str, candidate: TestCandidate
    ) -> TestCandidate:
        """Execute a TestCandidate and populate its result fields in-place."""
        try:
            result = await self.execute_test(
                absolute_path, candidate.test_body, candidate.name
            )
        except httpx.TimeoutException:
            candidate.status = CandidateStatus.TIMEOUT
            candidate.error_message = "AkaUT execution timed out"
            return candidate
        except httpx.HTTPStatusError as exc:
            error_text = exc.response.text[:500]
            try:
                error_text = exc.response.json().get("error", error_text)
            except Exception:
                pass
            candidate.status = _classify_failure(error_text)
            candidate.error_message = error_text
            return candidate

        if not result.is_success:
            err = result.execute_log or ""
            candidate.status = _classify_failure(err)
            candidate.error_message = err
            return candidate

        if _ASSERTION_RX.search(result.execute_log or ""):
            candidate.status = CandidateStatus.RUNTIME_FAIL
            candidate.error_message = (
                f"AKA_assert failure detected in execute_log: "
                f"{(result.execute_log or '')[:500]}"
            )
            logger.warning(
                "Test '%s' returned status=SUCCESS but execute_log "
                "contains assertion failure: %s",
                candidate.name,
                (result.execute_log or "")[:200],
            )
            return candidate

        candidate.status = CandidateStatus.SUCCESS
        candidate.statement_coverage = result.statement_coverage
        candidate.branch_coverage = result.branch_coverage
        candidate.mcdc_coverage = result.mcdc_coverage
        candidate.unvisited_conditions = result.unvisited_mcdc_conditions

        unvisited_keys: set[str] = set()
        for u in result.unvisited_mcdc_conditions:
            for branch in u.missing_branches:
                unvisited_keys.add(f"{u.condition}:{branch}")
        candidate.unvisited_condition_keys = unvisited_keys

        return candidate
