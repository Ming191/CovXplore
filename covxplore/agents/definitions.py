"""LLM factory for CovXplore agents (LangChain / LangGraph)."""

from langchain_openai import ChatOpenAI

from covxplore.config import Config


def create_llm(config: Config) -> ChatOpenAI:
    """Return a LangChain ChatOpenAI instance pointed at the DeepSeek endpoint.

    The ``openai_api_base`` / ``base_url`` parameter makes the standard
    OpenAI client talk to DeepSeek's OpenAI-compatible REST API.
    ``streaming`` is left at the library default (False) — LangGraph handles
    streaming at the graph / callback level when needed.
    """
    return ChatOpenAI(
        model=config.deepseek_model,
        base_url=config.deepseek_base_url,
        api_key=config.deepseek_api_key,
        temperature=0.7,
        timeout=config.llm_timeout,
    )
