"""Pydantic models shared across the covxplore system."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# AkaUT API request / response mirrors
# ---------------------------------------------------------------------------


class CoverageDetail(BaseModel):
    """One coverage metric returned as a nested object in the response.

    Java CoverageDetail has: visited (int), total (int), progress (float 0-1).
    """

    visited: int = 0
    total: int = 0
    progress: float = 0.0

    @property
    def percentage(self) -> float:
        """Coverage as a percentage (0-100) for display convenience."""
        return self.progress * 100.0


class UnvisitedMcdcCondition(BaseModel):
    """An MCDC condition that is not fully covered.

    Java UnvisitedMcdcCondition has:
      - condition (String): the condition expression text
      - trueBranchVisited (boolean): whether the true branch was visited
      - falseBranchVisited (boolean): whether the false branch was visited
    """

    condition: str = ""
    true_branch_visited: bool = Field(False, alias="trueBranchVisited")
    false_branch_visited: bool = Field(False, alias="falseBranchVisited")

    model_config = {"populate_by_name": True}

    @property
    def missing_branches(self) -> list[str]:
        """Return list of branches not yet visited."""
        missing = []
        if not self.true_branch_visited:
            missing.append("true")
        if not self.false_branch_visited:
            missing.append("false")
        return missing


class ExecuteResponse(BaseModel):
    """Mirrors ExecuteTestcaseResponse on the Java side.

    Actual JSON shape (success):
    {
      "testName": "...",
      "status": "SUCCESS",
      "executeLog": "...",
      "statementCoverage": {"visited": N, "total": N, "progress": 0.X},
      "branchCoverage": {"visited": N, "total": N, "progress": 0.X},
      "mcdcCoverage": {"visited": N, "total": N, "progress": 0.X},
      "unvisitedMcdcConditions": [...]
    }

    Error responses (4xx/5xx) return: {"error": "..."}
    """

    test_name: str = Field("", alias="testName")
    status: str = ""
    execute_log: Optional[str] = Field(None, alias="executeLog")
    statement_coverage: CoverageDetail = Field(
        default_factory=CoverageDetail, alias="statementCoverage"
    )
    branch_coverage: CoverageDetail = Field(
        default_factory=CoverageDetail, alias="branchCoverage"
    )
    mcdc_coverage: CoverageDetail = Field(
        default_factory=CoverageDetail, alias="mcdcCoverage"
    )
    unvisited_mcdc_conditions: list[UnvisitedMcdcCondition] = Field(
        default_factory=list, alias="unvisitedMcdcConditions"
    )

    model_config = {"populate_by_name": True}

    @property
    def is_success(self) -> bool:
        """Check if the execution was successful."""
        return self.status.upper() == "SUCCESS"


# ---------------------------------------------------------------------------
# Internal domain models
# ---------------------------------------------------------------------------


class CandidateStatus(str, Enum):
    """Outcome of executing a test candidate."""

    SUCCESS = "success"
    COMPILE_FAIL = "compile_fail"
    RUNTIME_FAIL = "runtime_fail"
    TIMEOUT = "timeout"


class TestCandidate(BaseModel):
    """A proposed test case (before or after execution)."""

    name: str
    test_body: str
    # Filled after execution
    status: CandidateStatus = CandidateStatus.SUCCESS
    error_message: Optional[str] = None
    # Coverage results (flat, matching the API structure)
    statement_coverage: CoverageDetail = Field(default_factory=CoverageDetail)
    branch_coverage: CoverageDetail = Field(default_factory=CoverageDetail)
    mcdc_coverage: CoverageDetail = Field(default_factory=CoverageDetail)
    unvisited_conditions: list[UnvisitedMcdcCondition] = Field(default_factory=list)
    unvisited_condition_keys: set[str] = Field(default_factory=set)

    model_config = {"arbitrary_types_allowed": True}


class SuiteEntry(BaseModel):
    """One test kept in the coverage suite."""

    candidate: TestCandidate
    condition_key: frozenset[str] = Field(default_factory=frozenset)
    mcdc_percentage: float = 0.0

    model_config = {"arbitrary_types_allowed": True}


class GenerationSummary(BaseModel):
    """Summary of one evolutionary generation."""

    generation: int
    new_conditions_covered: int = 0
    aggregate_mcdc_percentage: float = 0.0


class SaveTestcaseResponse(BaseModel):
    """Response from POST /api/testcase (create-only, no execution).
    Java TestcaseResponse has: testName (String), driverPath (String | null).
    """

    test_name: str = Field("", alias="testName")
    driver_path: Optional[str] = Field(None, alias="driverPath")

    model_config = {"populate_by_name": True}
