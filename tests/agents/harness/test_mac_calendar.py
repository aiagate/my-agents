import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from my_agents.agents.harness.mac_calendar import (
    calendar_tools,
    create_calendar_event,
    delete_calendar_event,
    get_calendar_events,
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
    assert requests == [{"action": "read", "day": "2026-12-19", "through_day": "2026-12-19"}]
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
    assert requests[-1] == dict(action="update", day="2026-12-19", event_id="a", title="New", start=None, end=None)
    await delete_calendar_event(day, "a", 7)
    assert requests[-1] == dict(action="delete", day="2026-12-19", event_id="a")

    await update_calendar_event(day, "a", 7, start="2026-12-19T10:00:00+09:00", entire_series=True)
    assert requests[-1]["action"] == "updateSeries"
    assert requests[-1]["start"] == "2026-12-19T10:00:00+09:00"
    await delete_calendar_event(day, "a", 7, entire_series=True)
    assert requests[-1] == dict(action="deleteSeries", day="2026-12-19", event_id="a")

    run.side_effect = None
    run.return_value = subprocess.CompletedProcess([], 0)
    assert "Full Access" in await get_calendar_events(date.today(), 7)
    run.side_effect = subprocess.TimeoutExpired([], 7)
    assert "timed out" in await get_calendar_events(date.today(), 7)
