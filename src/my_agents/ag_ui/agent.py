"""Pydantic AI AG-UI adapter service integrated with my-agents Vault and BashSandbox."""

import inspect
import json
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from typing import Annotated, Any, Protocol

from ag_ui.core import BaseEvent
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic import Field, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.run import AgentRunResult
from pydantic_ai.ui.ag_ui import AGUIAdapter

from my_agents.ag_ui.store import AgUIThreadStore
from my_agents.config import Settings
from my_agents.harness import ResourceMeter, build_system_prompt, parse_bash_arguments
from my_agents.harness.prompt import resolve_agent_paths
from my_agents.memory import Vault
from my_agents.sandbox import BashResult

_APPROVAL_INSTRUCTIONS = (
    "If the frontend provides the `request_approval` tool, call it before performing destructive, "
    "external, or user-requested approval actions and wait for its result before proceeding."
)


class BashExecutor(Protocol):
    async def execute(self, command: str, timeout_sec: int | None = None) -> BashResult: ...


@dataclass(slots=True)
class AgUIDeps:
    """Dependencies injected into each AG-UI agent run."""

    settings: Settings
    bash_sandbox: BashExecutor
    vault: Vault
    meter: ResourceMeter | None = None


def build_ag_ui_agent() -> Agent[AgUIDeps, str]:
    """Create the Pydantic AI agent wired to Vault memory and ``execute_bash``."""
    agent: Agent[AgUIDeps, str] = Agent(None, deps_type=AgUIDeps)

    @agent.instructions
    def _build_instructions(ctx: RunContext[AgUIDeps]) -> str:
        workspace_path, vault_path = resolve_agent_paths(ctx.deps.bash_sandbox, ctx.deps.settings)
        return build_system_prompt(
            workspace_path,
            vault_path,
            ctx.deps.vault.read_memory_index(),
            foreground=False,
            can_dispatch=False,
            extra_instructions=_APPROVAL_INSTRUCTIONS,
        )

    @agent.tool
    async def execute_bash(
        ctx: RunContext[AgUIDeps],
        command: Annotated[str, Field(description="Shell command to execute.")],
        timeout_sec: Annotated[int, Field(ge=1, description="Positive timeout in seconds; there is no upper limit.")],
    ) -> str:
        """Run a shell command in the workspace."""
        try:
            parsed_command, parsed_timeout = parse_bash_arguments({"command": command, "timeout_sec": timeout_sec})
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        result = await ctx.deps.bash_sandbox.execute(parsed_command, parsed_timeout)
        return json.dumps(asdict(result), ensure_ascii=False)

    return agent


class AgUIService:
    """Coordinate AG-UI HTTP SSE runs with server-owned per-thread SQLite history."""

    def __init__(
        self,
        settings: Settings,
        bash_sandbox: BashExecutor,
        vault: Vault,
        thread_store: AgUIThreadStore,
        *,
        meter: ResourceMeter | None = None,
        model: Model | None = None,
        agent: Agent[AgUIDeps, str] | None = None,
    ) -> None:
        self._settings = settings
        self._bash_sandbox = bash_sandbox
        self._vault = vault
        self.thread_store = thread_store
        self._meter = meter
        self._model = model
        self.agent = build_ag_ui_agent() if agent is None else agent
        self._openai_client: AsyncOpenAI | None = None
        self._cached_model: Model | None = None

    def resolve_model(self) -> Model:
        """Return the injected model or lazily build an OpenAI-compatible Pydantic AI model."""
        if self._model is not None:
            return self._model
        if self._cached_model is not None:
            return self._cached_model
        base_url = self._settings.llm_base_url.strip()
        model_name = self._settings.llm_model.strip()
        if not base_url or not model_name:
            raise RuntimeError("LLM_BASE_URL and LLM_MODEL are required")
        self._openai_client = AsyncOpenAI(
            base_url=base_url,
            api_key=self._settings.llm_api_key or "not-set",
            timeout=self._settings.llm_timeout_sec,
        )
        self._cached_model = OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(openai_client=self._openai_client),
        )
        return self._cached_model

    async def handle_request(self, request: Request) -> Response:
        """Parse an AG-UI ``RunAgentInput`` request and stream SSE events."""
        try:
            adapter = await AGUIAdapter[AgUIDeps, str].from_request(
                request,
                agent=self.agent,
                manage_message_history="server",
            )
        except ValidationError as exc:
            return Response(
                content=exc.json(include_input=False),
                media_type="application/json",
                status_code=422,
            )

        try:
            model = self.resolve_model()
        except RuntimeError as exc:
            return JSONResponse({"code": "llm_not_configured", "message": str(exc)}, status_code=503)

        thread_id = adapter.run_input.thread_id
        deps = AgUIDeps(
            settings=self._settings,
            bash_sandbox=self._bash_sandbox,
            vault=self._vault,
            meter=self._meter,
        )

        def on_complete(result: AgentRunResult[Any]) -> None:
            self.thread_store.save(thread_id, result.all_messages())
            if self._meter is not None:
                usage = result.usage
                self._meter.record_usage(
                    usage.input_tokens or 0,
                    usage.output_tokens or 0,
                    usage.total_tokens or 0,
                )

        async def locked_stream() -> AsyncIterator[BaseEvent]:
            async with self.thread_store.lock_for(thread_id):
                stored = self.thread_store.load(thread_id)
                stream = adapter.run_stream(
                    message_history=stored,
                    model=model,
                    deps=deps,
                    on_complete=on_complete,
                )
                aclose = getattr(stream, "aclose", None)
                try:
                    async for event in stream:
                        yield event
                finally:
                    if callable(aclose):
                        pending = aclose()
                        if inspect.isawaitable(pending):
                            await pending

        return adapter.streaming_response(locked_stream())

    def dump_thread_messages(self, thread_id: str) -> list[dict[str, Any]]:
        """Serialize stored thread messages into AG-UI ``Message`` dictionaries."""
        stored = self.thread_store.load(thread_id)
        if not stored:
            return []
        dumped = AGUIAdapter.dump_messages(stored)
        return [message.model_dump(mode="json", by_alias=True, exclude_none=True) for message in dumped]

    async def close(self) -> None:
        """Release HTTP client and SQLite store resources."""
        if self._openai_client is not None:
            await self._openai_client.close()
            self._openai_client = None
        self._cached_model = None
        self.thread_store.close()
