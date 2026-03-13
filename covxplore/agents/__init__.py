"""CovXplore agent system.

Exports:
- CovXploreCrew: @CrewBase crew class with YAML-configured agents
- create_llm: LLM factory for DeepSeek model
"""

from covxplore.agents.crew import CovXploreCrew
from covxplore.agents.definitions import create_llm

__all__ = ["CovXploreCrew", "create_llm"]
