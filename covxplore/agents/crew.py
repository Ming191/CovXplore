from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, llm, task

from covxplore.agents.definitions import create_llm
from covxplore.config import Config
from covxplore.observability import RunAudit


@CrewBase
class CovXploreCrew:
    """CrewAI crew for CovXplore evolutionary MCDC maximization."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(
        self,
        config: Config,
        tools_dict: dict,
        run_audit: RunAudit,
        verbose: bool = False,
        skip_mutator: bool = False,
    ) -> None:
        """Initialize crew with runtime dependencies.

        Args:
            config: CovXplore configuration (env vars, timeouts, etc.)
            tools_dict: Dict of tool name -> BaseTool instance (from make_tools())
            run_audit: RunAudit instance for callbacks
            verbose: Enable verbose agent output and LLM streaming
            skip_mutator: Skip the Mutator phase (e.g., when already at full coverage)
        """
        self._config = config
        self._tools_dict = tools_dict
        self._audit = run_audit
        self._verbose = verbose
        self._skip_mutator = skip_mutator

    @llm
    def deepseek_llm(self) -> LLM:
        """LLM for agents (DeepSeek with streaming if verbose)."""
        return create_llm(self._config, stream=self._verbose)

    @llm
    def manager_llm(self) -> LLM:
        """Separate LLM for hierarchical process manager."""
        return create_llm(self._config, stream=self._verbose)

    def _build_agent(self, config_key: str, tool_names: list[str]) -> Agent:
        tools = [self._tools_dict[n] for n in tool_names if n in self._tools_dict]
        return Agent(
            config=self.agents_config[config_key], tools=tools, verbose=self._verbose
        )

    @agent
    def planner(self) -> Agent:
        return self._build_agent(
            "planner",
            ["recall_memory", "get_archive_summary", "search_nodes", "get_node_source"],
        )

    @agent
    def proposer(self) -> Agent:
        return self._build_agent(
            "proposer",
            [
                "recall_memory",
                "execute_test",
                "get_archive_summary",
                "search_nodes",
                "get_node_source",
            ],
        )

    @agent
    def mutator(self) -> Agent:
        return self._build_agent(
            "mutator",
            [
                "recall_memory",
                "execute_test",
                "get_top_tests",
                "get_archive_summary",
                "search_nodes",
                "get_node_source",
            ],
        )

    @task
    def plan_task(self) -> Task:
        """Task: Analyze coverage and plan strategy."""
        return Task(config=self.tasks_config["plan_task"])

    @task
    def propose_task(self) -> Task:
        """Task: Propose new test cases."""
        return Task(config=self.tasks_config["propose_task"])

    @task
    def mutate_task(self) -> Task:
        """Task: Mutate existing top tests."""
        return Task(config=self.tasks_config["mutate_task"])

    @crew
    def crew(self) -> Crew:
        """Assemble the hierarchical crew with agents, tasks, and callbacks."""
        tasks = [self.plan_task(), self.propose_task()]
        if not self._skip_mutator:
            tasks.append(self.mutate_task())
        return Crew(
            agents=self.agents,
            tasks=tasks,
            process=Process.hierarchical,
            manager_llm=self.manager_llm(),
            verbose=self._verbose,
            step_callback=self._audit.on_step,
            task_callback=self._audit.on_task,
        )
