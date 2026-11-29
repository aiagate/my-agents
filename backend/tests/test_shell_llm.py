import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastmcp import FastMCP
from flow_res import Ok
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from my_agents.core.types import (
    AppErrorKind,
    CharacterDecision,
    MemoryDecision,
    RecordKind,
    SecretStr,
)
from my_agents.shell.llm import Llm, LookupTools, static_secrets
from my_agents.shell.logger import LogEntry
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.settings import Settings
from my_agents.shell.store import Store
from tests.helpers import assert_err


@dataclass
class _Logger:
    lines: list[LogEntry] = field(default_factory=list)

    def log(self, entry: LogEntry) -> None:
        self.lines.append(entry)

    def close(self) -> None:
        return


def _never_start_tool(
    _name: str, _tool: Awaitable[object], _purpose: str = "", /
) -> str:
    raise AssertionError("Unexpected external tool")


@pytest.mark.anyio
@pytest.mark.parametrize("fails_after_tool", [False, True])
async def test_external_tool_is_scheduled_while_model_can_reply(
    tmp_path: Path, fails_after_tool: bool
) -> None:
    release = asyncio.Event()
    tasks: list[asyncio.Future[object]] = []
    registered: list[str] = []
    toolkit: FunctionToolset[None] = FunctionToolset()

    @toolkit.tool_plain(description="Look up the weather.")
    async def weather() -> str:
        await release.wait()
        return "Kyoto: sunny"

    def start_tool(name: str, work: Awaitable[object], _purpose: str = "", /) -> str:
        registered.append(name)
        tasks.append(asyncio.ensure_future(work))
        return "Scheduled; completion will arrive separately."

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        results = [
            part for part in messages[-1].parts if isinstance(part, ToolReturnPart)
        ]
        if not results:
            assert "weather" in [item.name for item in info.function_tools]
            return ModelResponse(parts=[ToolCallPart("weather", {})])
        assert results[0].content == "Scheduled; completion will arrive separately."
        if fails_after_tool:
            raise TimeoutError("provider deadline ended")
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"speech": "I’ll check."})]
        )

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=_Logger(),
        external_toolsets=[toolkit],
    )
    assert await llm.start() == Ok(None)
    assert await llm.start() == Ok(None)
    try:
        async with asyncio.timeout(3):
            decision = await llm.decide("Weather?", "Character", start_tool)
            if fails_after_tool:
                assert_err(
                    decision,
                    kind=AppErrorKind.LLM,
                    message_contains="provider deadline ended",
                )
            else:
                assert decision == Ok(CharacterDecision(speech="I’ll check."))
            assert registered == ["weather"]
            assert not tasks[0].done()
            release.set()
            assert await tasks[0] == "Kyoto: sunny"
    finally:
        await llm.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("field_belongs_to_provider", [False, True])
async def test_mcp_background_purpose_is_local_metadata(
    tmp_path: Path, field_belongs_to_provider: bool
) -> None:
    mcp = FastMCP("weather")
    received: list[str] = []
    note = "Rain earlier; checking if it has cleared."

    @mcp.tool
    async def forecast(city: str) -> str:
        received.append(city)
        return "Sunny"

    @mcp.tool
    async def provider_forecast(city: str, my_agents_purpose: str) -> str:
        received.extend((city, my_agents_purpose))
        return "Sunny"

    scheduled: list[tuple[str, asyncio.Future[object]]] = []

    def start(_name: str, work: Awaitable[object], purpose: str = "", /) -> str:
        scheduled.append((purpose, asyncio.ensure_future(work)))
        return "Scheduled."

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])
        name = "provider_forecast" if field_belongs_to_provider else "forecast"
        definition = next(item for item in info.function_tools if item.name == name)
        assert "my_agents_purpose" in definition.parameters_json_schema["properties"]
        return ModelResponse(
            parts=[ToolCallPart(name, {"city": "Kyoto", "my_agents_purpose": note})],
        )

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=_Logger(),
        external_toolsets=[MCPToolset(mcp)],
    )
    assert await llm.start() == Ok(None)
    try:
        assert await llm.decide("Weather?", "Character", start) == Ok(
            CharacterDecision()
        )
        [(purpose, result)] = scheduled
        assert await result == "Sunny"
        if field_belongs_to_provider:
            assert purpose == f'{{"city": "Kyoto", "my_agents_purpose": "{note}"}}'
            assert received == ["Kyoto", note]
        else:
            assert purpose == note
            assert received == ["Kyoto"]
    finally:
        await llm.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("broken", [False, True])
async def test_model_can_recall_records_and_memory_failure_blocks_output(
    tmp_path: Path, broken: bool
) -> None:
    root = tmp_path / "memory"
    store = Store(tmp_path / "state.db")
    workspace = MemoryWorkspace(root)
    assert workspace.ensure_initialized() == Ok(None)
    original = store.append_record(
        RecordKind.USER,
        source="user",
        name="message",
        content="It closes at eight.",
        occurred_at=datetime.now(UTC),
        received_at=datetime.now(UTC),
    )
    assert isinstance(original, Ok)
    note = root / "notes" / "shop.md"
    note.write_bytes(b"\xff" if broken else b"Open on Sundays.")
    calls = 0

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart("search_records", {"query": "closes"}, "record"),
                    ToolCallPart("search_memory", {"query": "no match"}, "memory"),
                ]
            )
        found = {
            part.tool_call_id: part.content
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart)
        }
        assert "It closes at eight." in str(found["record"])
        expected = "Cannot read memory file" if broken else "No memories matched."
        assert expected in str(found["memory"])
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name, {"speech": "It closes at eight."}
                )
            ]
        )

    llm = Llm(
        FunctionModel(generate), store=store, workspace=workspace, logger=_Logger()
    )
    result = await llm.decide(
        "When does it close?", "Look up original evidence", _never_start_tool
    )
    if broken:
        assert_err(
            result,
            kind=AppErrorKind.STORAGE,
            message_contains="Cannot read memory file",
        )
    else:
        assert result == Ok(CharacterDecision(speech="It closes at eight."))
    assert calls == 2


@pytest.mark.anyio
async def test_lookup_tools_distinguish_absent_records_and_memory_from_hits(
    tmp_path: Path,
) -> None:
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)
    store = Store(tmp_path / "state.db")
    lookup = LookupTools(store, workspace)
    assert await lookup.read_record("unlisted") == "The record was not found."
    assert await lookup.search_records("unlisted") == "No original records matched."
    assert "SOUL.md: 対話方針" in await lookup.list_memory()
    assert await lookup.read_memory("SOUL.md", 1, 1) == "L1: # Sora"
    assert await lookup.read_memory("SOUL.md", 100, 110) == "No lines matched."
    assert "Memory file not found" in await lookup.read_memory("unknown.md")

    now = datetime.now(UTC)
    original = store.append_record(
        RecordKind.USER,
        source="user",
        name="message",
        content="Interview tomorrow.",
        occurred_at=now,
        received_at=now,
    )
    assert isinstance(original, Ok)
    assert "Interview tomorrow." in await lookup.read_record(
        original.value[0].record_id
    )
    assert "Sora" in await lookup.search_memory("Sora")


@pytest.mark.anyio
async def test_memory_model_may_choose_no_change_after_transient_error(
    tmp_path: Path,
) -> None:
    attempts = 0
    delays: list[float] = []
    logger = _Logger()

    async def sleep(delay: float) -> None:
        delays.append(delay)

    def generate(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ModelHTTPError(503, "function", "temporary sk-secret")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
        retry_base_delay=0.25,
        sleep=sleep,
        redactions=[SecretStr("sk-secret")],
    )
    assert await llm.remember("No significant event", "Instructions") == Ok(
        MemoryDecision()
    )
    assert attempts == 2
    assert delays == [0.25]
    assert [line.event for line in logger.lines] == [
        "llm_retry",
        "memory_decision_completed",
    ]
    assert all("sk-secret" not in line.message for line in logger.lines)


@pytest.mark.anyio
async def test_permanent_model_error_is_reported_and_redacted(tmp_path: Path) -> None:
    logger = _Logger()

    def generate(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(400, "function", "invalid credential")

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
        redactions=[SecretStr("credential")],
    )
    result = await llm.decide("Hello", "Instructions", _never_start_tool)
    error = assert_err(result, kind=AppErrorKind.LLM, message_contains="invalid ***")
    assert "credential" not in error.message
    assert [entry.event for entry in logger.lines] == ["llm_failed"]


def test_secrets_include_mcp_and_runtime_credentials() -> None:
    settings = Settings.model_validate(
        {
            "LLM_API_KEY": "llm",
            "VAPID_PRIVATE_KEY": "push",
            "MCP_SERVERS_JSON": '{"stdio":{"command":"server","env":{"TOKEN":"stdio"}},"remote":{"url":"https://example.test/mcp","headers":{"Authorization":"remote"}}}',
        }
    )
    assert {item.get_secret_value() for item in static_secrets(settings)} == {
        "llm",
        "push",
        "stdio",
        "remote",
        "https://example.test/mcp",
    }


@pytest.mark.anyio
async def test_lookup_failures_preserve_storage_error_and_no_files_is_normal(
    tmp_path: Path,
) -> None:
    workspace = MemoryWorkspace(tmp_path / "memory")
    broken_db = tmp_path / "state.db"
    broken_db.write_text("invalid SQLite data")
    lookup = LookupTools(Store(broken_db), workspace)
    assert await lookup.list_memory() == "No Markdown memories found."
    assert "file is not a database" in await lookup.search_records("sample")
    assert "file is not a database" in await lookup.read_record("sample")
    assert workspace.ensure_initialized() == Ok(None)
    (tmp_path / "memory" / "bad.md").write_bytes(b"\xff")
    assert "Cannot read memory file bad.md" in await lookup.list_memory()


@pytest.mark.anyio
async def test_memory_model_fails_if_its_read_tool_finds_corrupt_markdown(
    tmp_path: Path,
) -> None:
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)
    (tmp_path / "memory" / "bad.md").write_bytes(b"\xff")

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [
            part for part in messages[-1].parts if isinstance(part, ToolReturnPart)
        ]
        if not returns:
            return ModelResponse(
                parts=[ToolCallPart("read_memory", {"path": "bad.md"})]
            )
        assert "Cannot read memory file" in str(returns[0].content)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {})])

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=_Logger(),
    )
    assert_err(
        await llm.remember("Something happened", "Instructions"),
        kind=AppErrorKind.STORAGE,
        message_contains="Cannot read memory file",
    )
    await llm.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("detail", ["", "provider deadline ended"])
async def test_timeout_is_retried_and_reports_model_failure(
    tmp_path: Path, detail: str
) -> None:
    logger = _Logger()

    def generate(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise TimeoutError(detail)

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
        max_retries=1,
        retry_base_delay=0,
    )
    assert_err(
        await llm.decide("Hello", "Instructions", _never_start_tool),
        kind=AppErrorKind.LLM,
        message_contains=detail or "timed out after",
    )
    assert [entry.event for entry in logger.lines] == ["llm_retry", "llm_failed"]


@pytest.mark.anyio
async def test_unexpected_model_failure_is_not_retried(tmp_path: Path) -> None:
    logger = _Logger()

    def generate(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise RuntimeError("Unexpected configuration")

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
    )
    assert_err(
        await llm.decide("Hello", "Instructions", _never_start_tool),
        kind=AppErrorKind.LLM,
        message_contains="Unexpected configuration",
    )
    assert [entry.event for entry in logger.lines] == ["llm_failed"]


@pytest.mark.anyio
async def test_external_toolset_start_failure_returns_error(tmp_path: Path) -> None:
    class FailingToolset(FunctionToolset[None]):
        async def __aenter__(self) -> FailingToolset:
            raise RuntimeError("provider startup failed")

    llm = Llm(
        FunctionModel(lambda _messages, _info: ModelResponse(parts=[])),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=_Logger(),
        external_toolsets=[FailingToolset()],
    )
    assert_err(
        await llm.start(),
        kind=AppErrorKind.LLM,
        message_contains="provider startup failed",
    )
    await llm.aclose()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"LLM_API_KEY": "model-secret"}, "LLM_MODEL is required"),
        ({"MCP_SERVERS_JSON": "{"}, "MCP_SERVERS_JSON"),
    ],
)
def test_llm_configuration_fails_before_client_setup(
    tmp_path: Path, options: dict[str, str], message: str
) -> None:
    settings = Settings.model_validate(options)
    assert_err(
        Llm.from_settings(
            settings,
            store=Store(tmp_path / "state.db"),
            workspace=MemoryWorkspace(tmp_path / "memory"),
            logger=_Logger(),
            base_env={},
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains=message,
    )
