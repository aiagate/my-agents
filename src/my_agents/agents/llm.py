"""One OpenAI-compatible provider for foreground and worker agents."""

from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from my_agents.config import Settings
from my_agents.timing import TimedAsyncOpenAI

# Kept as a module-level name so tests can substitute a client with a mock transport.
AsyncOpenAI = TimedAsyncOpenAI


def chat_model(settings: Settings) -> OpenAIChatModel | None:
    if not settings.llm_base_url.strip() or not settings.llm_model.strip():
        return None
    client = AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-set",
        timeout=settings.llm_timeout_sec,
        max_retries=2,
    )
    return OpenAIChatModel(settings.llm_model, provider=OpenAIProvider(openai_client=client))


def chat_model_with_name(base: OpenAIChatModel, model_name: str) -> OpenAIChatModel:
    """Clone a chat model under another name while sharing its provider and client."""
    provider = base.provider
    if provider is None:
        raise ValueError("base model has no provider")
    return OpenAIChatModel(model_name, provider=provider)
