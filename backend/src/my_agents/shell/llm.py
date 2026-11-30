import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from typing import Annotated
from uuid import uuid4

import httpx2
from flow_res import Err, Ok, Result
from openai import AsyncOpenAI
from pydantic import AwareDatetime, Field
from pydantic_ai import (
    Agent,
    AgentRunResult,
    FunctionToolset,
    RunContext,
    Tool,
)
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool, WrapperToolset
from pydantic_ai_harness.file_system import FileSystem

from my_agents.core.events import fence_untrusted
from my_agents.core.types import (
    DEFAULT_CONVERSATION_ID,
    AppError,
    AppErrorKind,
    CharacterDecision,
    SecretStr,
    redact_secrets,
)
from my_agents.shell.engine import ScheduleReflection, StartTool, outward_only
from my_agents.shell.logger import IAppLogger, LogEntry, LogLevel
from my_agents.shell.mcp import McpServerSpec, StdioMcpServer, build_toolsets
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.references import RecordId, References, record_evidence
from my_agents.shell.settings import Settings
from my_agents.shell.store import Store

_SEARCH_PAGE_SIZE = 8
_DEFAULT_TIMEOUT_SECONDS = 60.0
_DEFAULT_MAX_RETRIES = 2
_DEFAULT_RETRY_BASE_DELAY = 0.5
_TRANSIENT_EXCEPTIONS: tuple[type[Exception], ...] = (
    TimeoutError,
    ConnectionError,
    httpx2.TransportError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
)


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, _TRANSIENT_EXCEPTIONS):
        return True
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in {408, 429} or exc.status_code >= 500
    return False


def _spec_secrets(spec: McpServerSpec) -> tuple[SecretStr, ...]:
    if isinstance(spec, StdioMcpServer):
        return tuple(value for _name, value in spec.env)
    return (spec.url, *(value for _name, value in spec.headers))


def static_secrets(settings: Settings) -> tuple[SecretStr, ...]:
    secrets: list[SecretStr] = []
    for secret in (
        settings.llm_api_key,
        settings.vapid_private_key,
    ):
        if secret is not None:
            secrets.append(secret)
    servers = settings.mcp_servers
    if not isinstance(servers, Err):
        for spec in servers.value:
            secrets.extend(_spec_secrets(spec))
    return tuple(secrets)


@dataclass
class BackgroundToolset(WrapperToolset[None]):
    start: StartTool

    async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        tools = dict(await self.wrapped.get_tools(ctx))
        for name, tool in tools.items():
            schema = tool.tool_def.parameters_json_schema
            properties = dict(schema.get("properties", {}))
            if "my_agents_purpose" in properties:
                continue
            properties["my_agents_purpose"] = {
                "type": "string",
                "description": (
                    "Optional brief note on what this background call will check "
                    "and any finding that prompted it. Include it when it helps "
                    "you resume the conversation while the call runs."
                ),
            }
            tools[name] = replace(
                tool,
                tool_def=replace(
                    tool.tool_def,
                    parameters_json_schema={**schema, "properties": properties},
                ),
            )
        return tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, object],
        ctx: RunContext[None],
        tool: ToolsetTool[None],
    ) -> object:
        original = (await self.wrapped.get_tools(ctx))[tool.tool_def.name]
        arguments = dict(tool_args)
        purpose = None
        if "my_agents_purpose" not in original.tool_def.parameters_json_schema.get(
            "properties", {}
        ):
            purpose = arguments.pop("my_agents_purpose", None)

        summary = (
            purpose
            if isinstance(purpose, str)
            else json.dumps(arguments, ensure_ascii=False)
        )
        return self.start(
            name, self.wrapped.call_tool(name, arguments, ctx, original), summary
        )


class LookupTools:
    def __init__(self, store: Store, references: References[RecordId]) -> None:
        self._store = store
        self._references = references
        self.error: AppError | None = None

    def _failed(self, error: AppError) -> str:
        if error.kind is AppErrorKind.STORAGE:
            self.error = error
        return error.message

    async def search_records(
        self,
        query: Annotated[
            str,
            Field(
                description="Text to look for in original conversation, observations, or tool results.",
                min_length=1,
            ),
        ],
        cursor: Annotated[
            int | None,
            Field(
                gt=0,
                strict=True,
                description="The next_cursor from the previous page for this query. Omit for the newest results.",
            ),
        ] = None,
    ) -> str:
        before_id = None
        if cursor is not None:
            before_id = self._references.resolve(cursor)
            if before_id is None:
                return "Unknown search cursor. Use next_cursor from this run."
        records = await asyncio.to_thread(
            self._store.search_records,
            query,
            limit=_SEARCH_PAGE_SIZE + 1,
            before_id=before_id,
        )
        if isinstance(records, Err):
            return self._failed(records.error)
        if not records.value:
            return "No original records matched."
        page = records.value[:_SEARCH_PAGE_SIZE]
        evidence = fence_untrusted(
            "\n".join(record_evidence(item, self._references) for item in page),
            uuid4().hex,
        )
        if len(records.value) > _SEARCH_PAGE_SIZE:
            next_cursor = self._references.intern(RecordId(page[-1].record_id))
            return f"More matches available. next_cursor: {next_cursor}\n\n{evidence}"
        return evidence

    async def read_record(
        self,
        record_id: Annotated[
            int,
            Field(
                gt=0,
                strict=True,
                description="Positive integer reference for an original record in this run.",
            ),
        ],
    ) -> str:
        original_id = self._references.resolve(record_id)
        if original_id is None:
            return "Unknown record reference. Use a reference from this run."
        record = await asyncio.to_thread(self._store.get_record, original_id)
        if isinstance(record, Err):
            return self._failed(record.error)
        if record.value is None:
            return "The record was not found."
        return fence_untrusted(
            record_evidence(record.value, self._references), uuid4().hex
        )

    def toolset(self) -> FunctionToolset[None]:
        return FunctionToolset(
            tools=[
                Tool(
                    self.search_records,
                    description="Search original conversation, observations, and tool results.",
                ),
                Tool(self.read_record, description="Read a record by its reference."),
            ]
        )


class Llm:
    def __init__(
        self,
        model: Model,
        *,
        store: Store,
        workspace: MemoryWorkspace,
        logger: IAppLogger,
        external_toolsets: Sequence[AbstractToolset[None]] = (),
        redactions: Sequence[SecretStr] = (),
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_base_delay: float = _DEFAULT_RETRY_BASE_DELAY,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._store = store
        self._logger = logger
        self._external_toolsets = tuple(external_toolsets)
        self._redactions: tuple[SecretStr, ...] = tuple(redactions)
        self._model_name: str = model.model_name
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._sleep = sleep
        self._stack: AsyncExitStack | None = None
        self._character: Agent[None, CharacterDecision] = Agent(
            model,
            output_type=CharacterDecision,
            capabilities=[
                LocalWorkspace(workspace.root, read_only=True),
                FileSystem(read_only=True),
            ],
        )
        self._memory: Agent[None, str] = Agent(
            model,
            capabilities=[LocalWorkspace(workspace.root), FileSystem()],
        )
        self._introspection: Agent[None, CharacterDecision] = Agent(
            model,
            output_type=CharacterDecision,
            capabilities=[LocalWorkspace(workspace.root), FileSystem()],
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        store: Store,
        workspace: MemoryWorkspace,
        logger: IAppLogger,
        base_env: Mapping[str, str],
    ) -> Result[Llm, AppError]:
        servers = settings.mcp_servers
        if isinstance(servers, Err):
            return servers
        toolsets = build_toolsets(servers.value, base_env=base_env)
        api_key = settings.llm_api_key
        if api_key is None:
            return Err(AppError(AppErrorKind.VALIDATION, "LLM_API_KEY is required."))
        model_name = settings.llm_model
        if model_name is None:
            return Err(AppError(AppErrorKind.VALIDATION, "LLM_MODEL is required."))
        # Disable SDK-level retries so LLM_MAX_RETRIES is the sole retry control and avoids multiplicative retries.
        client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=api_key.get_secret_value(),
            max_retries=0,
        )
        model = OpenAIChatModel(
            model_name,
            provider=OpenAIProvider(openai_client=client),
        )
        return Ok(
            cls(
                model,
                store=store,
                workspace=workspace,
                logger=logger,
                external_toolsets=toolsets,
                redactions=static_secrets(settings),
                timeout_seconds=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )
        )

    def redact(self, text: str) -> str:
        return redact_secrets(text, self._redactions)

    async def start(self) -> Result[None, AppError]:
        if self._stack is not None or not self._external_toolsets:
            return Ok(None)
        stack = AsyncExitStack()
        await stack.__aenter__()
        try:
            for toolset in self._external_toolsets:
                await stack.enter_async_context(toolset)
        except Exception as exc:
            await stack.aclose()
            return Err(
                AppError(
                    AppErrorKind.LLM,
                    self.redact(f"MCP startup failed: {exc}"),
                )
            )
        self._stack = stack
        return Ok(None)

    async def aclose(self) -> None:
        if self._stack is None:
            return
        stack = self._stack
        self._stack = None
        await stack.aclose()

    async def _run[T](
        self,
        label: str,
        event: str,
        conversation_id: str,
        invoke: Callable[[], Awaitable[AgentRunResult[T]]],
        *,
        can_retry: Callable[[], bool] = lambda: True,
    ) -> Result[T, AppError]:
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    result = await invoke()
            except Exception as exc:
                duration_ms = round((time.monotonic() - started) * 1000.0, 2)
                if (
                    attempt < self._max_retries
                    and _is_transient_error(exc)
                    and can_retry()
                ):
                    delay = self._retry_base_delay * (2**attempt)
                    self._logger.log(
                        LogEntry(
                            LogLevel.INFO,
                            "llm_retry",
                            self.redact(f"{label} transient error, retrying: {exc}"),
                            error_type=type(exc).__name__,
                            detail=f"attempt={attempt + 1}/{self._max_retries + 1}",
                            duration_ms=duration_ms,
                            conversation_id=conversation_id,
                            model=self._model_name,
                        )
                    )
                    attempt += 1
                    await self._sleep(delay)
                    continue
                if isinstance(exc, TimeoutError):
                    detail = str(exc) or f"timed out after {self._timeout_seconds}s"
                else:
                    detail = str(exc)
                message = self.redact(f"{label} failed: {detail}")
                self._logger.log(
                    LogEntry(
                        LogLevel.ERROR,
                        "llm_failed",
                        message,
                        error_type=type(exc).__name__,
                        detail=f"attempts={attempt + 1}",
                        duration_ms=duration_ms,
                        conversation_id=conversation_id,
                        model=self._model_name,
                    )
                )
                return Err(AppError(AppErrorKind.LLM, message))
            duration_ms = round((time.monotonic() - started) * 1000.0, 2)
            usage = result.usage
            self._logger.log(
                LogEntry(
                    LogLevel.INFO,
                    event,
                    "llm call completed",
                    detail=f"cache_read_tokens={usage.cache_read_tokens}",
                    duration_ms=duration_ms,
                    conversation_id=conversation_id,
                    model=self._model_name,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                )
            )
            return Ok(result.output)

    async def decide(
        self,
        prompt: str,
        instructions: str,
        start_tool: StartTool,
        schedule_reflection: ScheduleReflection | None,
        references: References[RecordId],
    ) -> Result[CharacterDecision, AppError]:
        return await self._decide(
            self._character,
            prompt,
            instructions,
            start_tool,
            schedule_reflection,
            references,
        )

    async def introspect(
        self,
        prompt: str,
        instructions: str,
        start_tool: StartTool,
        schedule_reflection: ScheduleReflection | None,
        references: References[RecordId],
    ) -> Result[CharacterDecision, AppError]:
        return await self._decide(
            self._introspection,
            prompt,
            instructions,
            start_tool,
            schedule_reflection,
            references,
        )

    async def _decide(
        self,
        agent: Agent[None, CharacterDecision],
        prompt: str,
        instructions: str,
        start_tool: StartTool,
        schedule_reflection: ScheduleReflection | None,
        references: References[RecordId],
    ) -> Result[CharacterDecision, AppError]:
        # Writable filesystem tools can persist changes before a model failure.
        effects_possible = agent is self._introspection
        lookup_errors: list[AppError] = []

        def start_once(name: str, work: Awaitable[object], purpose: str = "", /) -> str:
            nonlocal effects_possible
            effects_possible = True
            return start_tool(name, work, self.redact(purpose))

        tools: list[AbstractToolset[None]] = [
            BackgroundToolset(toolset, start_once)
            for toolset in self._external_toolsets
            if start_tool is not outward_only
        ]
        if schedule_reflection is not None:
            schedule = schedule_reflection
            reflection_tools: FunctionToolset[None] = FunctionToolset()

            @reflection_tools.tool_plain(
                name="schedule_reflection",
                description="Schedule a private reflection to reconsider a topic later.",
            )
            async def schedule_reflection_tool(
                due_at: Annotated[
                    AwareDatetime,
                    Field(
                        description="Future ISO 8601 date and time with a time zone."
                    ),
                ],
                topic: Annotated[
                    str,
                    Field(min_length=1, description="What to reconsider at that time."),
                ],
            ) -> str:
                nonlocal effects_possible
                effects_possible = True
                return await schedule(due_at, topic)

            tools.append(reflection_tools)

        async def invoke() -> AgentRunResult[CharacterDecision]:
            lookup = LookupTools(self._store, references.copy())
            try:
                return await agent.run(
                    prompt,
                    instructions=instructions,
                    toolsets=[lookup.toolset(), *tools],
                )
            finally:
                if lookup.error is not None:
                    lookup_errors.append(lookup.error)

        result = await self._run(
            "Character decision",
            "character_decision_completed",
            DEFAULT_CONVERSATION_ID,
            invoke,
            can_retry=lambda: not effects_possible,
        )
        if lookup_errors:
            lookup_error = lookup_errors[-1]
            return Err(AppError(lookup_error.kind, self.redact(lookup_error.message)))
        return result

    async def remember(
        self, prompt: str, instructions: str, references: References[RecordId]
    ) -> Result[str, AppError]:
        lookup = LookupTools(self._store, references)
        result = await self._run(
            "Memory decision",
            "memory_decision_completed",
            DEFAULT_CONVERSATION_ID,
            lambda: self._memory.run(
                prompt,
                instructions=instructions,
                toolsets=[lookup.toolset()],
            ),
            # A tool may have already persisted a file before a model failure.
            can_retry=lambda: False,
        )
        if lookup.error is not None:
            return Err(AppError(lookup.error.kind, self.redact(lookup.error.message)))
        return result
