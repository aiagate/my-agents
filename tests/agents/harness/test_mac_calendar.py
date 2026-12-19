import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from my_agents.agents.harness.mac_calendar import (
    Alarm,
    EventDetails,
    Recurrence,
    ReminderDetails,
    calendar_tools,
    create_calendar_event,
    delete_calendar_event,
    get_calendar_events,
    manage_calendars,
    manage_reminders,
    update_calendar_event,
)
from my_agents.config import load_settings


def test_calendar_opt_in():
    assert not load_settings({}).mac_calendar_enabled
    assert load_settings({"MAC_CALENDAR_ENABLED": "true"}).mac_calendar_enabled
    assert set(calendar_tools().tools) == {
        "get_calendar_events",
        "create_calendar_event",
        "update_calendar_event",
        "delete_calendar_event",
        "manage_calendars",
        "manage_reminders",
    }


@pytest.mark.anyio
async def test_calendar_read(mocker):
    events = '[{"title":"Demo","start":"2026-12-19","end":"2026-12-20","allDay":true}]'

    requests = []

    def launch(args, **kwargs):
        requests.append(json.loads(Path(args[5]).read_bytes()))
        Path(args[3]).write_text(events)
        # open -W may fail to attach its watcher after the helper has already replied.
        return subprocess.CompletedProcess(args, 1)

    run = mocker.patch("subprocess.run", side_effect=launch)
    assert await get_calendar_events(date(2026, 12, 19), 7) == events
    assert requests == [
        {"action": "read", "day": "2026-12-19", "through_day": "2026-12-19", "view": "summary", "calendars": None}
    ]
    assert not Path(run.call_args.args[0][5]).exists()
    assert not Path(run.call_args.args[0][3]).exists()
    assert run.call_args.kwargs["timeout"] == 7

    day = date(2026, 12, 19)
    await get_calendar_events(day, 7, date(2027, 1, 1))
    assert requests[-1]["through_day"] == "2027-01-01"
    await create_calendar_event("Private", "2026-12-19", "2026-12-20", 7)
    assert requests[-1]["action"] == "create"
    assert "Private" not in str(run.call_args)
    await update_calendar_event(day, "a", 7, title="New")
    assert requests[-1] == dict(
        action="update", day="2026-12-19", event_id="a", title="New", start=None, end=None, calendar=None, details=None
    )
    await delete_calendar_event(day, "a", 7)
    assert requests[-1] == dict(action="delete", day="2026-12-19", event_id="a")

    await update_calendar_event(day, "a", 7, start="2026-12-19T10:00:00+09:00", scope="series")
    assert requests[-1]["action"] == "updateSeries"
    assert requests[-1]["start"] == "2026-12-19T10:00:00+09:00"
    await delete_calendar_event(day, "a", 7, scope="series")
    assert requests[-1] == dict(action="deleteSeries", day="2026-12-19", event_id="a")

    run.side_effect = None
    run.return_value = subprocess.CompletedProcess([], 0)
    assert "Full Access" in await get_calendar_events(date.today(), 7)
    run.side_effect = subprocess.TimeoutExpired([], 7)
    assert "timed out" in await get_calendar_events(date.today(), 7)


@pytest.mark.anyio
async def test_calendar_write_targets_and_scope(mocker):
    call = mocker.patch("my_agents.agents.harness.mac_calendar._call", return_value="OK")
    for tool in (manage_calendars, manage_reminders):
        for action in ("delete", "update", "create"):
            assert await tool(action, 10) != "OK"
    call.assert_not_called()
    day = date(2026, 12, 19)
    await update_calendar_event(
        day,
        "item",
        10,
        scope="future",
        calendar="target",
        details=EventDetails(
            recurrence=[Recurrence(frequency="weekly", count=4)], alarms=[Alarm(offset_seconds=-300)], notes=""
        ),
    )
    args = call.call_args.kwargs
    assert args["action"] == "updateFuture" and args["calendar"] == "target"
    assert args["details"] == dict(
        notes="", alarms=[dict(offset_seconds=-300)], recurrence=[dict(frequency="weekly", count=4, interval=1)]
    )
    await delete_calendar_event(day, "item", 10, scope="future")
    assert call.call_args.kwargs["action"] == "deleteFuture"
    await manage_reminders(
        "update", 10, reminder_id="r", details=ReminderDetails(completed=False, priority=0, alarms=[])
    )
    assert call.call_args.kwargs["details"] == {"completed": False, "priority": 0, "alarms": []}
    await manage_calendars("delete", 10, "reminder", calendar_id="list")
    assert call.call_args.kwargs["kind"] == "reminder" and call.call_args.kwargs["calendar"] == "list"


@pytest.mark.anyio
async def test_calendar_tools_reach_conversation_model(tmp_path):
    from models import ScriptedModel, reply

    from my_agents.config import Settings
    from my_agents.main import create_app

    model = ScriptedModel([reply("OK")])
    settings = Settings(
        mac_calendar_enabled=True,
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "bus.db",
    )
    app = create_app(settings, llm=model, enable_scheduler=False)
    await app.state.session.run_turn("calendar tools", turn_id="calendar-test")
    schemas = {t.name: t.parameters_json_schema for t in model.respond.await_args_list[0].kwargs["tools"]}
    for name in calendar_tools().tools:
        assert "timeout_sec" in schemas[name]["required"]
    assert schemas["update_calendar_event"]["properties"]["scope"]["enum"] == ["single", "future", "series"]
