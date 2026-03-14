"""LangGraph generation graph for CovXplore.

One call to ``build_graph(...).ainvoke(initial_state)`` runs a single
evolutionary generation:

    fetch_context ──► plan ──► propose ──┬──► mutate ──► END
                                          └─────────────► END
                                     (all_covered=True)

Each of plan / propose / mutate is a LangChain agent created with
``langchain.agents.create_agent``, which returns a compiled ``StateGraph``
that handles the tool-calling loop internally.  Agents are invoked with
``{"messages": [HumanMessage(content=task_description)]}`` and the final
answer is extracted from the last message.

``fetch_context`` is a plain async function node that fetches
``function_source`` and ``function_context`` from AkaUT and stores them
in shared graph state — removing the need to inject them as raw YAML
strings outside the graph.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from langchain.agents import create_agent
from langchain_core.callbacks import (
    BaseCallbackHandler,
    StdOutCallbackHandler,
    UsageMetadataCallbackHandler,
)
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph

from covxplore.agents.definitions import create_llm
from covxplore.agents.state import CovXploreState
from covxplore.agents.tools import make_tools
from covxplore.akaut_client import AkaUTClient
from covxplore.config import Config
from covxplore.evolution.archive import TestSuite
from covxplore.observability import RunAudit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# YAML config helpers
# ---------------------------------------------------------------------------

_CONFIG_DIR = Path(__file__).parent / "config"


def _load_agents_config() -> dict:
    with (_CONFIG_DIR / "agents.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_tasks_config() -> dict:
    with (_CONFIG_DIR / "tasks.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Agent runner helper
# ---------------------------------------------------------------------------


def _run_agent(
    config: Config,
    system_prompt: str,
    task_description: str,
    tools: list,
    verbose: bool = False,
    usage_handler: UsageMetadataCallbackHandler | None = None,
) -> str:
    """Build and synchronously invoke a create_agent graph, returning the final answer.

    When *verbose* is True a :class:`StdOutCallbackHandler` is attached so that
    LangChain prints every Thought / Action / Observation step to stdout.

    When *usage_handler* is provided, token usage is accumulated into it across
    all agents in the generation.
    """
    llm = create_llm(config)
    agent = create_agent(llm, tools=tools, system_prompt=system_prompt)
    callbacks: list[BaseCallbackHandler] = []
    if verbose:
        callbacks.append(StdOutCallbackHandler())
    if usage_handler is not None:
        callbacks.append(usage_handler)
    run_cfg = RunnableConfig(callbacks=callbacks)
    result = agent.invoke(
        {"messages": [HumanMessage(content=task_description)]},
        config=run_cfg,
    )
    messages = result.get("messages", [])
    if messages:
        return messages[-1].content
    return ""


# ---------------------------------------------------------------------------
# Graph node functions
# ---------------------------------------------------------------------------


async def _fetch_context_node(
    state: CovXploreState,
    *,
    client: AkaUTClient,
) -> dict:
    """Node 0: fetch function_source and function_context from AkaUT.

    Runs async HTTP calls to populate the two context fields into graph state.
    All subsequent nodes read these from state instead of calling AkaUT again.
    """
    absolute_path = state["absolute_path"]
    logger.info("[fetch_context] fetching source+context for %s", absolute_path)

    source = await client.get_source(absolute_path)
    context = await client.get_context(absolute_path)

    return {
        "function_source": source or "(source unavailable)",
        "function_context": context or "(context unavailable)",
    }


def _make_plan_node(
    config: Config,
    agents_cfg: dict,
    tasks_cfg: dict,
    tools_dict: dict,
    verbose: bool = False,
    usage_handler: UsageMetadataCallbackHandler | None = None,
):
    """Return the plan node function (Planner agent)."""

    planner_tools = [
        tools_dict[n]
        for n in ("get_archive_summary", "search_nodes", "get_node_source")
        if n in tools_dict
    ]

    def plan_node(state: CovXploreState) -> dict:
        raw_desc = tasks_cfg["plan_task"]["description"]
        task_desc = raw_desc.format(
            gen=state.get("generation", 0),
            absolute_path=state["absolute_path"],
            function_source=state["function_source"],
            function_context=state["function_context"],
            initial_archive_summary=state["archive"].summary_for_prompt(),
        )

        system_prompt = agents_cfg["planner"]["backstory"]
        logger.info("[plan_node] running Planner agent")
        plan_text = _run_agent(
            config,
            system_prompt,
            task_desc,
            planner_tools,
            verbose=verbose,
            usage_handler=usage_handler,
        )
        logger.info("[plan_node] Planner done. plan_len=%d", len(plan_text))
        return {"plan": plan_text}

    return plan_node


def _make_propose_node(
    config: Config,
    agents_cfg: dict,
    tasks_cfg: dict,
    tools_dict: dict,
    verbose: bool = False,
    usage_handler: UsageMetadataCallbackHandler | None = None,
):
    """Return the propose node function (Proposer agent)."""

    proposer_tools = [
        tools_dict[n]
        for n in (
            "execute_test",
            "get_archive_summary",
            "search_nodes",
            "get_node_source",
        )
        if n in tools_dict
    ]

    def propose_node(state: CovXploreState) -> dict:
        raw_desc = tasks_cfg["propose_task"]["description"]
        task_desc = raw_desc + f"\n\n## Planner's Strategy\n{state.get('plan', '')}"

        system_prompt = agents_cfg["proposer"]["backstory"]
        logger.info("[propose_node] running Proposer agent")
        report = _run_agent(
            config,
            system_prompt,
            task_desc,
            proposer_tools,
            verbose=verbose,
            usage_handler=usage_handler,
        )
        logger.info("[propose_node] Proposer done. report_len=%d", len(report))

        archive: TestSuite = state["archive"]
        covered, total = archive.aggregate_mcdc_coverage()
        all_covered = total > 0 and covered >= total

        return {"propose_report": report, "all_covered": all_covered}

    return propose_node


def _make_mutate_node(
    config: Config,
    agents_cfg: dict,
    tasks_cfg: dict,
    tools_dict: dict,
    verbose: bool = False,
    usage_handler: UsageMetadataCallbackHandler | None = None,
):
    """Return the mutate node function (Mutator agent)."""

    mutator_tools = [
        tools_dict[n]
        for n in (
            "execute_test",
            "get_top_tests",
            "get_archive_summary",
            "search_nodes",
            "get_node_source",
        )
        if n in tools_dict
    ]

    def mutate_node(state: CovXploreState) -> dict:
        raw_desc = tasks_cfg["mutate_task"]["description"]
        task_desc = (
            raw_desc + f"\n\n## Proposer's Report\n{state.get('propose_report', '')}"
        )

        system_prompt = agents_cfg["mutator"]["backstory"]
        logger.info("[mutate_node] running Mutator agent")
        report = _run_agent(
            config,
            system_prompt,
            task_desc,
            mutator_tools,
            verbose=verbose,
            usage_handler=usage_handler,
        )
        logger.info("[mutate_node] Mutator done. report_len=%d", len(report))
        return {"mutate_report": report}

    return mutate_node


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------


def _route_after_propose(state: CovXploreState) -> str:
    """Skip mutate when all conditions are already covered."""
    if state.get("all_covered", False):
        logger.info("[route] all_covered=True — skipping Mutator")
        return END
    return "mutate"


# ---------------------------------------------------------------------------
# Public graph builder
# ---------------------------------------------------------------------------


def build_graph(
    config: Config,
    client: AkaUTClient,
    archive: TestSuite,
    absolute_path: str,
    audit: RunAudit | None = None,
    verbose_agents: bool = False,
) -> tuple[Any, UsageMetadataCallbackHandler]:
    """Build and compile the LangGraph generation graph.

    Args:
        config: Runtime configuration (API keys, timeouts, etc.).
        client: Async AkaUT HTTP client.
        archive: Shared mutable diversity archive (passed by reference).
        absolute_path: AkaUT absolute path of the target function.
        audit: Optional RunAudit for observability (unused at node level here).
        verbose_agents: When True, attach a StdOutCallbackHandler so that
            LangChain prints every Thought / Action / Observation step.

    Returns:
        A tuple of (compiled LangGraph ``CompiledGraph``, ``UsageMetadataCallbackHandler``).
        The handler accumulates token usage across all agents in the generation and
        can be read after ``ainvoke`` completes.
    """
    agents_cfg = _load_agents_config()
    tasks_cfg = _load_tasks_config()
    tools_dict = make_tools(client=client, archive=archive, absolute_path=absolute_path)

    # Shared usage handler — accumulates tokens from all three agents this generation
    usage_handler = UsageMetadataCallbackHandler()

    # --- Node functions ---
    async def fetch_context(state: CovXploreState) -> dict:
        return await _fetch_context_node(state, client=client)

    plan_node = _make_plan_node(
        config,
        agents_cfg,
        tasks_cfg,
        tools_dict,
        verbose=verbose_agents,
        usage_handler=usage_handler,
    )
    propose_node = _make_propose_node(
        config,
        agents_cfg,
        tasks_cfg,
        tools_dict,
        verbose=verbose_agents,
        usage_handler=usage_handler,
    )
    mutate_node = _make_mutate_node(
        config,
        agents_cfg,
        tasks_cfg,
        tools_dict,
        verbose=verbose_agents,
        usage_handler=usage_handler,
    )

    # --- Build graph ---
    graph = StateGraph(CovXploreState)

    graph.add_node("fetch_context", fetch_context)
    graph.add_node("plan", plan_node)
    graph.add_node("propose", propose_node)
    graph.add_node("mutate", mutate_node)

    graph.set_entry_point("fetch_context")
    graph.add_edge("fetch_context", "plan")
    graph.add_edge("plan", "propose")
    graph.add_conditional_edges(
        "propose",
        _route_after_propose,
        {"mutate": "mutate", END: END},
    )
    graph.add_edge("mutate", END)

    return graph.compile(), usage_handler
