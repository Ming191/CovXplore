from crewai import LLM

from covxplore.config import Config


def create_llm(config: Config, stream: bool = False) -> LLM:
    """Create a CrewAI LLM instance for the DeepSeek model.
    """
    return LLM(
        model=f"openai/{config.deepseek_model}",
        base_url=config.deepseek_base_url,
        api_key=config.deepseek_api_key,
        temperature=0.7,
        timeout=config.llm_timeout,
        stream=stream,
    )
