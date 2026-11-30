import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from flow_res import Ok
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from my_agents.core.types import RecordKind
from my_agents.shell.engine import CharacterEngine
from my_agents.shell.llm import Llm
from my_agents.shell.logger import NOOP_LOGGER
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.settings import Settings
from my_agents.shell.store import Store


@pytest.mark.anyio
async def test_next_day_recall_distinguishes_search_results_from_spoken_advice(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    yesterday = datetime(2026, 5, 8, 17, tzinfo=UTC)
    today = datetime(2026, 5, 9, 9, tzinfo=UTC)
    trigger = "Find a Boardwalk attraction for four people who can take turns."
    spoken = "At the Boardwalk, try the River Boats in pairs."
    candidates = "River Boats seats two per boat. Sky Wheel seats four per gondola."
    summary = "We looked at attractions for a group outing."
    question = (
        "Yesterday, why did we look for an attraction, and which did you tell me about?"
    )

    previous_store = Store(settings.db_path)
    original = previous_store.append_record(
        RecordKind.USER,
        source="user",
        name="message",
        content=trigger,
        occurred_at=yesterday,
        received_at=yesterday,
    )
    assert isinstance(original, Ok)
    trigger_id = original.value[0].record_id
    for kind, source, name, content, data_json in (
        (
            RecordKind.TOOL_RESULT,
            "tool",
            "find_attractions",
            "",
            json.dumps({"result": candidates}),
        ),
        (RecordKind.ASSISTANT, "character", "proactive", spoken, "{}"),
    ):
        assert isinstance(
            previous_store.append_record(
                kind,
                source=source,
                name=name,
                content=content,
                occurred_at=yesterday,
                received_at=yesterday,
                data_json=data_json,
                related_id=trigger_id,
            ),
            Ok,
        )
    assert MemoryWorkspace(settings.memory_dir).ensure_initialized() == Ok(None)
    (settings.memory_dir / "MEMORY.md").write_text(f"# Memory\n\n{summary}\n")

    model_input: asyncio.Future[tuple[str, str, str, int]] = (
        asyncio.get_running_loop().create_future()
    )

    def generate(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not info.output_tools:
            return ModelResponse(parts=[TextPart("Done.")])
        output = info.output_tools[0].name
        history = str(messages[0])
        if question in history and not model_input.done():
            evidence = {
                part.tool_name: str(part.content)
                for message in messages
                for part in message.parts
                if isinstance(part, ToolReturnPart)
            }
            if "search_records" not in evidence:
                return ModelResponse(
                    parts=[ToolCallPart("search_records", {"query": "Boardwalk"})]
                )
            search_result = evidence["search_records"]
            match = re.search(r'"related_id": (\d+)', search_result)
            assert match is not None
            reference = int(match[1])
            if "read_record" not in evidence:
                return ModelResponse(
                    parts=[ToolCallPart("read_record", {"record_id": reference})]
                )
            model_input.set_result(
                (history, search_result, evidence["read_record"], reference)
            )
        return ModelResponse(parts=[ToolCallPart(output, {})])

    store = Store(settings.db_path)
    workspace = MemoryWorkspace(settings.memory_dir)
    llm = Llm(
        FunctionModel(generate), store=store, workspace=workspace, logger=NOOP_LOGGER
    )
    engine = CharacterEngine(
        store, workspace, llm, settings, NOOP_LOGGER, clock=lambda: today
    )
    assert await engine.start() == Ok(None)
    try:
        assert isinstance(await engine.submit_message(question), Ok)
        context, evidence, read_result, reference = await asyncio.wait_for(
            model_input, timeout=5
        )
        assert question in context
        assert summary in context
        assert candidates in context
        assert '"kind": "tool_result"' in context
        assert trigger_id not in context
        assert f'"related_id": {reference}' in context
        assert today.date().isoformat() in context
        assert trigger in evidence
        assert spoken in evidence
        assert '"kind": "user"' in evidence
        assert '"kind": "assistant"' in evidence
        assert trigger_id not in evidence
        assert f'"related_id": {reference}' in evidence
        assert "Sky Wheel" not in evidence
        assert trigger in read_result
        assert trigger_id not in read_result
        assert f'"record_id": {reference}' in read_result
    finally:
        await engine.aclose()
