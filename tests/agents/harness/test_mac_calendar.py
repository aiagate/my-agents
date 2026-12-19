import subprocess
from datetime import date
from pathlib import Path

import pytest

from my_agents.agents.harness.mac_calendar import calendar_tools, get_calendar_events
from my_agents.config import load_settings


def test_calendar_opt_in():
    assert not load_settings({}).mac_calendar_enabled
    assert load_settings({"MAC_CALENDAR_ENABLED": "true"}).mac_calendar_enabled
    assert set(calendar_tools().tools) == {"get_calendar_events"}


@pytest.mark.anyio
async def test_calendar_read(mocker):
    events = '[{"title":"Demo","start":"2026-12-19","end":"2026-12-20","allDay":true}]'

    def launch(args, **kwargs):
        Path(args[3]).write_text(events)
        return subprocess.CompletedProcess(args, 0)

    run = mocker.patch("subprocess.run", side_effect=launch)
    assert await get_calendar_events(date(2026, 12, 19), 7) == events
    assert run.call_args.args[0][-1] == "2026-12-19"
    assert not Path(run.call_args.args[0][3]).exists()
    assert run.call_args.kwargs["timeout"] == 7

    run.side_effect = None
    run.return_value = subprocess.CompletedProcess([], 0)
    assert "Full Access" in await get_calendar_events(date.today(), 7)
    run.side_effect = subprocess.TimeoutExpired([], 7)
    assert "timed out" in await get_calendar_events(date.today(), 7)
