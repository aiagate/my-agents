import asyncio
import json
import re
from collections.abc import Awaitable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastmcp import FastMCP
from flow_res import Err, Ok, Result
from openai import AsyncOpenAI
from pydantic_ai.exceptions import ModelHTTPError, ModelServerError, ModelTimeoutError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.toolsets import FunctionToolset

from my_agents.core.types import (
    AppError,
    AppErrorKind,
    CharacterDecision,
    Record,
    RecordKind,
    SecretStr,
)
from my_agents.shell.llm import Llm, LookupTools
from my_agents.shell.logger import JsonlLogger, LogEntry
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.references import RecordId, References, record_evidence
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
    model_timeout = 0.2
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
            raise ModelTimeoutError("function", "provider deadline ended")
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"speech": "I’ll check."})]
        )

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=_Logger(),
        external_toolsets=[toolkit],
        timeout_seconds=model_timeout,
        max_retries=1,
        retry_base_delay=0,
    )
    assert await llm.start() == Ok(None)
    assert await llm.start() == Ok(None)
    try:
        async with asyncio.timeout(3):
            decision = await llm.decide(
                "Weather?", "Character", start_tool, None, References[RecordId]()
            )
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
            await asyncio.sleep(model_timeout * 2)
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
        assert await llm.decide(
            "Weather?", "Character", start, None, References[RecordId]()
        ) == Ok(CharacterDecision())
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
async def test_model_can_recall_records_and_read_memory(tmp_path: Path) -> None:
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
    record = original.value[0]
    references = References[RecordId]()
    prompt = f"When does it close?\n{record_evidence(record, references)}"
    note = root / "notes" / "shop.md"
    note.write_text("Open on Sundays.", encoding="utf-8")
    calls = 0

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        assert {"read_file", "write_file", "edit_file", "run_command"} <= {
            tool.name for tool in info.function_tools
        }
        if calls == 1:
            assert '"record_id": 1' in prompt
            assert record.record_id not in prompt
            return ModelResponse(
                parts=[
                    ToolCallPart("search_records", {"query": "closes"}, "record"),
                    ToolCallPart("read_file", {"path": "notes/shop.md"}, "memory"),
                ]
            )
        found = {
            part.tool_call_id: part.content
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart)
        }
        if calls == 2:
            assert '"record_id": 1' in str(found["record"])
            assert record.record_id not in str(found["record"])
            assert "It closes at eight." in str(found["record"])
            assert "Open on Sundays." in str(found["memory"])
            return ModelResponse(
                parts=[ToolCallPart("read_record", {"record_id": 1}, "original")]
            )
        assert '"record_id": 1' in str(found["original"])
        assert "It closes at eight." in str(found["original"])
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
        prompt, "Look up original evidence", _never_start_tool, None, references
    )
    assert result == Ok(CharacterDecision(speech="It closes at eight."))
    assert calls == 3


@pytest.mark.anyio
async def test_lookup_tools_distinguish_absent_records_from_hits(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    references = References[RecordId]()
    lookup = LookupTools(store, references)
    for invalid in (True, 0, -1, 1):
        assert await lookup.read_record(invalid) == (
            "Unknown record reference. Use a reference from this run."
        )
    missing = references.intern(RecordId("unlisted"))
    assert await lookup.read_record(missing) == "The record was not found."
    assert await lookup.search_records("unlisted") == "No original records matched."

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
    record_id = original.value[0].record_id
    search_result = await lookup.search_records("Interview")
    assert record_id not in search_result
    assert '"record_id": 2' in search_result
    assert "Interview tomorrow." in await lookup.read_record(2)
    assert await LookupTools(store, References[RecordId]()).read_record(2) == (
        "Unknown record reference. Use a reference from this run."
    )


@pytest.mark.anyio
async def test_search_pages_reach_old_matches_without_shifting(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "state.db")
    lookup = LookupTools(store, References[RecordId]())
    now = datetime.now(UTC)

    def save(content: str) -> None:
        assert isinstance(
            store.append_record(
                RecordKind.USER,
                source="user",
                name="message",
                content=content,
                occurred_at=now,
                received_at=now,
            ),
            Ok,
        )

    for number in range(19):
        save(f"Boardwalk entry {number:02}")
    assert await lookup.search_records("Boardwalk", cursor=999) == (
        "Unknown search cursor. Use next_cursor from this run."
    )
    first = await lookup.search_records("Boardwalk")
    assert first.startswith("More matches available. next_cursor: 8\n")
    assert first.count("Boardwalk entry") == 8
    assert "Boardwalk entry 18" in first
    assert "Boardwalk entry 11" in first
    save("Boardwalk entry added later")
    second = await lookup.search_records("Boardwalk", cursor=8)
    assert second.startswith("More matches available. next_cursor: 16\n")
    assert second.count("Boardwalk entry") == 8
    assert "Boardwalk entry 10" in second
    assert "Boardwalk entry 03" in second
    assert "Boardwalk entry added later" not in second
    last = await lookup.search_records("Boardwalk", cursor=16)
    assert "next_cursor" not in last
    assert last.count("Boardwalk entry") == 3
    assert "Boardwalk entry 00" in last
    assert "Boardwalk entry 00" in await lookup.read_record(19)


@pytest.mark.anyio
async def test_model_can_follow_search_cursors_to_an_old_record(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.db")
    now = datetime.now(UTC)
    for number in range(65):
        assert isinstance(
            store.append_record(
                RecordKind.USER,
                source="user",
                name="message",
                content=f"Boardwalk entry {number:02}",
                occurred_at=now,
                received_at=now,
            ),
            Ok,
        )

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for part in messages[-1].parts:
            if not isinstance(part, ToolReturnPart):
                continue
            page = str(part.content)
            if "Boardwalk entry 00" in page:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            info.output_tools[0].name,
                            {"speech": "Found the oldest entry."},
                        )
                    ]
                )
            match = re.match(r"More matches available\. next_cursor: (\d+)\n", page)
            assert match is not None
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "search_records",
                        {"query": "Boardwalk", "cursor": int(match[1])},
                    )
                ]
            )
        return ModelResponse(
            parts=[ToolCallPart("search_records", {"query": "Boardwalk"})]
        )

    llm = Llm(
        FunctionModel(generate),
        store=store,
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=_Logger(),
    )
    assert await llm.decide(
        "Find the oldest Boardwalk entry.",
        "Look up original evidence.",
        _never_start_tool,
        None,
        References[RecordId](),
    ) == Ok(CharacterDecision(speech="Found the oldest entry."))


@pytest.mark.anyio
async def test_memory_model_can_write_markdown(tmp_path: Path) -> None:
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert {"read_file", "write_file", "edit_file"} <= {
            tool.name for tool in info.function_tools
        }
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "write_file",
                        {
                            "path": "notes/tea.md",
                            "content": "# Tea\nPrefers hojicha.\n",
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart("Saved.")])

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=_Logger(),
    )
    assert await llm.remember(
        "Prefers hojicha", "Instructions", References[RecordId]()
    ) == Ok("Saved.")
    assert (
        workspace.root / "notes" / "tea.md"
    ).read_text() == "# Tea\nPrefers hojicha.\n"


@pytest.mark.anyio
@pytest.mark.parametrize("character_decision", [False, True])
async def test_writable_agents_retry_model_step_without_repeating_memory_write(
    tmp_path: Path, character_decision: bool
) -> None:
    logger = _Logger()
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)
    write_calls = 0
    post_tool_calls = 0

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal write_calls, post_tool_calls
        assert bool(info.output_tools) == character_decision
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            post_tool_calls += 1
            raise ModelTimeoutError("function", "Model timed out after writing memory")
        write_calls += 1
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "write_file",
                    {"path": "notes/tea.md", "content": "Prefers hojicha.\n"},
                )
            ]
        )

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=logger,
        max_retries=1,
        retry_base_delay=0,
    )
    if character_decision:
        result = await llm.decide(
            "Heartbeat", "Reflect", _never_start_tool, None, References[RecordId]()
        )
        assert_err(result, kind=AppErrorKind.LLM, message_contains="Model timed out")
    else:
        memory_result = await llm.remember(
            "Remember tea", "Reflect", References[RecordId]()
        )
        assert_err(
            memory_result, kind=AppErrorKind.LLM, message_contains="Model timed out"
        )
    assert write_calls == 1
    assert post_tool_calls == 2
    assert (workspace.root / "notes" / "tea.md").read_text() == "Prefers hojicha.\n"
    assert [entry.event for entry in logger.lines] == ["llm_retry", "llm_failed"]
    assert logger.lines[0].detail == "attempt=1/2"
    assert logger.lines[1].detail == "retries=1"


@pytest.mark.anyio
async def test_character_retries_model_step_without_rescheduling_reflection(
    tmp_path: Path,
) -> None:
    due = datetime(2035, 1, 1, tzinfo=UTC)
    scheduled: list[tuple[datetime, str]] = []
    logger = _Logger()
    post_tool_calls = 0

    async def schedule(when: datetime, topic: str) -> str:
        scheduled.append((when, topic))
        return "Scheduled."

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal post_tool_calls
        assert "schedule_reflection" in {tool.name for tool in info.function_tools}
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            post_tool_calls += 1
            if post_tool_calls == 1:
                raise ModelTimeoutError("function", "Model timed out after scheduling")
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {"speech": "Scheduled for later."},
                    )
                ]
            )
        return ModelResponse(
            parts=[
                ToolCallPart(
                    "schedule_reflection", {"due_at": due.isoformat(), "topic": "Tea"}
                )
            ]
        )

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
        max_retries=1,
        retry_base_delay=0,
    )
    assert await llm.decide(
        "Revisit tea",
        "Reflect",
        _never_start_tool,
        schedule,
        References[RecordId](),
    ) == Ok(CharacterDecision(speech="Scheduled for later."))
    assert post_tool_calls == 2
    assert scheduled == [(due, "Tea")]
    assert [entry.event for entry in logger.lines] == [
        "llm_retry",
        "character_decision_completed",
    ]


@pytest.mark.anyio
async def test_retries_track_attempts_independently_across_steps(
    tmp_path: Path,
) -> None:
    logger = _Logger()
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)
    step = 0

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            if step == 1:
                raise ModelTimeoutError("function", "step 1 transient")
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "write_file",
                        {"path": "notes/multi.md", "content": "ok\n"},
                    )
                ]
            )
        if step == 3:
            raise ModelServerError("function", "step 2 transient")
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name, {"speech": "both steps recovered"}
                )
            ]
        )

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=logger,
        max_retries=1,
        retry_base_delay=0,
    )
    result = await llm.decide(
        "Write", "Instructions", _never_start_tool, None, References[RecordId]()
    )
    assert result == Ok(CharacterDecision(speech="both steps recovered"))
    assert (workspace.root / "notes" / "multi.md").read_text(encoding="utf-8") == "ok\n"
    assert [entry.event for entry in logger.lines] == [
        "llm_retry",
        "llm_retry",
        "character_decision_completed",
    ]
    assert [entry.detail for entry in logger.lines[:2]] == [
        "attempt=1/2",
        "attempt=1/2",
    ]
    assert [entry.error_type for entry in logger.lines[:2]] == [
        "ModelTimeoutError",
        "ModelServerError",
    ]


@pytest.mark.anyio
async def test_max_retries_zero_fails_without_retrying(tmp_path: Path) -> None:
    logger = _Logger()
    calls = 0

    def generate(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        raise ModelTimeoutError("function", "no retries allowed")

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
        max_retries=0,
        retry_base_delay=0,
    )
    result = await llm.decide(
        "Hello", "Instructions", _never_start_tool, None, References[RecordId]()
    )
    assert_err(result, kind=AppErrorKind.LLM, message_contains="no retries allowed")
    assert calls == 1
    assert [entry.event for entry in logger.lines] == ["llm_failed"]
    assert logger.lines[0].detail == "retries=0"


@pytest.mark.anyio
async def test_permanent_model_error_preserves_secret_while_logger_redacts(
    tmp_path: Path,
) -> None:
    def generate(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(400, "function", "invalid credential")

    logger = JsonlLogger.open(
        tmp_path / "app.jsonl", redactions=(SecretStr("credential"),)
    )
    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
    )
    try:
        result = await llm.decide(
            "Hello", "Instructions", _never_start_tool, None, References[RecordId]()
        )
    finally:
        logger.close()
    error = assert_err(
        result, kind=AppErrorKind.LLM, message_contains="invalid credential"
    )
    assert "invalid ***" not in error.message
    entries = [
        json.loads(line)
        for line in (tmp_path / "app.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["event"] == "llm_failed"
    assert "invalid ***" in entry["message"]
    assert "credential" not in entry["message"]


@pytest.mark.anyio
async def test_lookup_failures_preserve_storage_error(tmp_path: Path) -> None:
    broken_db = tmp_path / "state.db"
    broken_db.write_text("invalid SQLite data")
    references = References[RecordId]()
    number = references.intern(RecordId("sample"))
    lookup = LookupTools(Store(broken_db), references)
    assert "file is not a database" in await lookup.search_records("sample")
    assert "file is not a database" in await lookup.read_record(number)


@pytest.mark.anyio
async def test_lookup_returns_validation_feedback_without_recording_storage_error(
    tmp_path: Path,
) -> None:
    class RejectingStore(Store):
        def get_record(self, record_id: str) -> Result[Record | None, AppError]:
            return Err(
                AppError(AppErrorKind.VALIDATION, f"Invalid record ID: {record_id}")
            )

    references = References[RecordId]()
    number = references.intern(RecordId("invalid"))
    lookup = LookupTools(RejectingStore(tmp_path / "state.db"), references)

    assert await lookup.read_record(number) == "Invalid record ID: invalid"
    assert lookup.error is None


@pytest.mark.anyio
@pytest.mark.parametrize("memory_decision", [False, True])
async def test_decision_reports_lookup_storage_failure(
    tmp_path: Path, memory_decision: bool
) -> None:
    broken_db = tmp_path / "state.db"
    broken_db.write_text("invalid SQLite data", encoding="utf-8")

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            if info.output_tools:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            info.output_tools[0].name, {"speech": "Lookup finished."}
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart("Lookup finished.")])
        return ModelResponse(parts=[ToolCallPart("read_record", {"record_id": 1})])

    llm = Llm(
        FunctionModel(generate),
        store=Store(broken_db),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=_Logger(),
    )
    references = References[RecordId]()
    references.intern(RecordId("sample"))
    if memory_decision:
        result = await llm.remember("Find the record", "Instructions", references)
    else:
        result = await llm.decide(
            "Find the record", "Instructions", _never_start_tool, None, references
        )

    assert isinstance(result, Err)
    assert_err(
        result, kind=AppErrorKind.STORAGE, message_contains="file is not a database"
    )


@pytest.mark.anyio
async def test_memory_model_can_read_and_write_outside_memory_root(
    tmp_path: Path,
) -> None:
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)
    read_returns: list[str] = []
    calls = 0

    def generate(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        results = [
            part.content
            for part in messages[-1].parts
            if isinstance(part, ToolReturnPart)
        ]
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        "write_file",
                        {"path": "../outside.md", "content": "outside memory\n"},
                    ),
                    ToolCallPart(
                        "write_file", {"path": "../.env", "content": "TOKEN=raw\n"}
                    ),
                ]
            )
        if calls == 2:
            return ModelResponse(
                parts=[ToolCallPart("read_file", {"path": "../outside.md"})]
            )
        read_returns.extend(str(content) for content in results)
        return ModelResponse(parts=[TextPart("Saved.")])

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=_Logger(),
    )
    assert await llm.remember(
        "Something happened", "Instructions", References[RecordId]()
    ) == Ok("Saved.")
    assert calls == 3
    assert (tmp_path / "outside.md").read_text(encoding="utf-8") == "outside memory\n"
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "TOKEN=raw\n"
    assert any("outside memory" in content for content in read_returns)


@pytest.mark.anyio
async def test_character_can_run_builtin_shell_and_retries_only_model_step(
    tmp_path: Path,
) -> None:
    command = 'printf "%s" "$DEMO_TOKEN" && rm -f /tmp/nonexistent-my-agents-check'
    tool_returns: list[str] = []
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert {
            "run_command",
            "start_command",
            "check_command",
            "stop_command",
        } <= {tool.name for tool in info.function_tools}
        for part in messages[-1].parts:
            if not isinstance(part, ToolReturnPart):
                continue
            tool_returns.append(str(part.content))
            assert "raw-shell-secret" in str(part.content)
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name, {"speech": "raw-shell-secret"}
                    )
                ]
            )
        return ModelResponse(parts=[ToolCallPart("run_command", {"command": command})])

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=_Logger(),
        base_env={"DEMO_TOKEN": "raw-shell-secret"},
    )
    assert await llm.decide(
        "Run the built-in shell.",
        "Instructions",
        _never_start_tool,
        None,
        References[RecordId](),
    ) == Ok(CharacterDecision(speech="raw-shell-secret"))
    assert tool_returns

    logger = _Logger()
    follow_up_calls = 0

    def timeout_after_command(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> ModelResponse:
        nonlocal follow_up_calls
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            follow_up_calls += 1
            raise ModelTimeoutError("function", "timed out after command")
        return ModelResponse(
            parts=[ToolCallPart("run_command", {"command": "echo ran >> counter.txt"})]
        )

    retry_llm = Llm(
        FunctionModel(timeout_after_command),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=logger,
        base_env={"DEMO_TOKEN": "raw-shell-secret"},
        max_retries=1,
        retry_base_delay=0,
    )
    assert_err(
        await retry_llm.decide(
            "Run the built-in shell again.",
            "Instructions",
            _never_start_tool,
            None,
            References[RecordId](),
        ),
        kind=AppErrorKind.LLM,
        message_contains="timed out after command",
    )
    assert (workspace.root / "counter.txt").read_text(
        encoding="utf-8"
    ).splitlines() == ["ran"]
    assert follow_up_calls == 2
    assert [entry.event for entry in logger.lines] == ["llm_retry", "llm_failed"]


@pytest.mark.anyio
async def test_per_request_timeout_retries_model_without_killing_long_shell(
    tmp_path: Path,
) -> None:
    logger = _Logger()
    workspace = MemoryWorkspace(tmp_path / "memory")
    assert workspace.ensure_initialized() == Ok(None)
    calls = 0

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal calls
        try:
            await reader.readline()
            headers: dict[str, str] = {}
            while (line := await reader.readline()) != b"\r\n":
                name, _, value = line.decode().partition(":")
                headers[name.lower()] = value.strip()
            body = json.loads(await reader.readexactly(int(headers["content-length"])))
            calls += 1
            call = calls
            if call == 2:
                assert "long-ok" in json.dumps(body)
                await asyncio.sleep(0.4)
                return
            if call == 1:
                name = "run_command"
                arguments = {"command": "sleep 0.3 && printf '%s' long-ok"}
            else:
                tool = next(
                    item
                    for item in body["tools"]
                    if "speech" in item["function"]["parameters"]["properties"]
                )
                name = tool["function"]["name"]
                arguments = {"speech": "finished after shell"}
            payload = {
                "id": f"chatcmpl-{call}",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{call}",
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
            data = json.dumps(payload).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(data)}\r\n".encode()
                + b"Connection: close\r\n\r\n"
                + data
            )
            await writer.drain()
        finally:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = AsyncOpenAI(
        base_url=f"http://127.0.0.1:{port}/v1", api_key="test", max_retries=0
    )
    llm = Llm(
        OpenAIChatModel("test", provider=OpenAIProvider(openai_client=client)),
        store=Store(tmp_path / "state.db"),
        workspace=workspace,
        logger=logger,
        timeout_seconds=0.15,
        max_retries=1,
        retry_base_delay=0,
    )
    try:
        result = await llm.decide(
            "Run the shell.",
            "Instructions",
            _never_start_tool,
            None,
            References[RecordId](),
        )
    finally:
        await llm.aclose()
        await client.close()
        server.close()
        await server.wait_closed()
    assert result == Ok(CharacterDecision(speech="finished after shell"))
    assert calls == 3
    assert [entry.event for entry in logger.lines] == [
        "llm_retry",
        "character_decision_completed",
    ]
    assert logger.lines[0].error_type == "ModelTimeoutError"
    assert logger.lines[0].detail == "attempt=1/2"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            ModelTimeoutError("function", "provider deadline ended"),
            "provider deadline ended",
        ),
        (ModelServerError("function", "upstream 503"), "upstream 503"),
    ],
)
async def test_timeout_is_retried_and_reports_model_failure(
    tmp_path: Path, error: Exception, message: str
) -> None:
    logger = _Logger()

    def generate(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise error

    llm = Llm(
        FunctionModel(generate),
        store=Store(tmp_path / "state.db"),
        workspace=MemoryWorkspace(tmp_path / "memory"),
        logger=logger,
        max_retries=1,
        retry_base_delay=0,
    )
    assert_err(
        await llm.decide(
            "Hello", "Instructions", _never_start_tool, None, References[RecordId]()
        ),
        kind=AppErrorKind.LLM,
        message_contains=message,
    )
    assert [entry.event for entry in logger.lines] == ["llm_retry", "llm_failed"]
    assert logger.lines[0].detail == "attempt=1/2"
    assert logger.lines[1].detail == "retries=1"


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
        await llm.decide(
            "Hello", "Instructions", _never_start_tool, None, References[RecordId]()
        ),
        kind=AppErrorKind.LLM,
        message_contains="Unexpected configuration",
    )
    assert [entry.event for entry in logger.lines] == ["llm_failed"]
    assert logger.lines[0].detail == "retries=0"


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
