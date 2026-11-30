import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pytest
from flow_res import Ok, Result

from my_agents.core.types import (
    AppError,
    CharacterDecision,
    RecordKind,
    TimelineKind,
)
from my_agents.shell.engine import CharacterEngine, ScheduleReflection, StartTool
from my_agents.shell.logger import NOOP_LOGGER
from my_agents.shell.memory_workspace import MemoryWorkspace
from my_agents.shell.references import RecordId, References
from my_agents.shell.settings import Settings
from my_agents.shell.store import Store

_BIRD = "A sparrow landed on the windowsill."
_WEEKEND = "I’m dreading this weekend."
_WINDOW = "What did you notice at the window?"
_CANDIDATE = "Look at the sparrow!"


@dataclass
class _GatedModel:
    bird_started: asyncio.Event = field(default_factory=asyncio.Event)
    release_bird: asyncio.Event = field(default_factory=asyncio.Event)
    weekend_context: asyncio.Future[str] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )
    window_context: asyncio.Future[str] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )

    async def start(self) -> Result[None, AppError]:
        return Ok(None)

    async def aclose(self) -> None:
        pass

    async def decide(
        self,
        prompt: str,
        _instructions: str,
        _start_tool: StartTool,
        _schedule_reflection: ScheduleReflection | None,
        _references: References[RecordId],
    ) -> Result[CharacterDecision, AppError]:
        current = prompt.partition("Current stimulus:\n")[2]
        if _BIRD in current and _WEEKEND not in prompt:
            self.bird_started.set()
            await self.release_bird.wait()
            return Ok(CharacterDecision(speech=_CANDIDATE))
        if _WEEKEND in current and not self.weekend_context.done():
            self.weekend_context.set_result(prompt)
        if _WINDOW in current and not self.window_context.done():
            self.window_context.set_result(prompt)
        return Ok(CharacterDecision())

    async def introspect(
        self,
        _prompt: str,
        _instructions: str,
        _start_tool: StartTool,
        _schedule_reflection: ScheduleReflection | None,
        _references: References[RecordId],
    ) -> Result[CharacterDecision, AppError]:
        return Ok(CharacterDecision())

    async def remember(
        self, _prompt: str, _instructions: str, _references: References[RecordId]
    ) -> Result[str, AppError]:
        return Ok("Done.")


@pytest.mark.anyio
async def test_weekend_disclosure_can_take_priority_over_pending_bird_candidate(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path)
    store = Store(settings.db_path)
    model = _GatedModel()
    engine = CharacterEngine(
        store, MemoryWorkspace(settings.memory_dir), model, settings, NOOP_LOGGER
    )
    assert await engine.start() == Ok(None)
    try:
        observation = await engine.ingest_observation(
            "window-sensor", "bird-1", "bird.seen", datetime.now(UTC), {"detail": _BIRD}
        )
        assert isinstance(observation, Ok)
        await asyncio.wait_for(model.bird_started.wait(), timeout=3)

        async with aclosing(engine.subscribe()) as timeline:
            await anext(timeline)
            disclosure = await engine.submit_message(_WEEKEND)
            assert isinstance(disclosure, Ok)
            try:
                context = await asyncio.wait_for(model.weekend_context, timeout=3)
            except TimeoutError as error:
                raise AssertionError(
                    "The accepted weekend disclosure did not reach judgment "
                    "while the bird model call was blocked."
                ) from error
            assert _WEEKEND in context
            assert _BIRD in context

            model.release_bird.set()
            async with asyncio.timeout(3):
                async for item in timeline:
                    if item.kind is TimelineKind.STATUS and item.content == "idle":
                        break

        followup = await engine.submit_message(_WINDOW)
        assert isinstance(followup, Ok)
        context = await asyncio.wait_for(model.window_context, timeout=3)
        assert _BIRD in context

        records = store.recent_records(limit=20)
        assert isinstance(records, Ok)
        assert all(
            record.content != _CANDIDATE
            for record in records.value
            if record.kind is RecordKind.ASSISTANT
        )
    finally:
        await engine.aclose()
