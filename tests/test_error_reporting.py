import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from my_agents.error_reporting import ErrorReporter


@pytest.mark.anyio
async def test_webhook_sends_only_kind_and_keeps_failure_private(tmp_path: Path, monkeypatch, caplog) -> None:
    webhook = tmp_path / "hook"
    webhook.write_text("https://example.org/private-token")
    log = tmp_path / "events.jsonl"
    connection = Mock()
    connection.getresponse.side_effect = OSError("private-token")
    monkeypatch.setattr("my_agents.error_reporting.HTTPSConnection", Mock(return_value=connection))
    reporter = ErrorReporter(webhook, log)
    reporter.report("turn_failed", RuntimeError("private message"))
    await asyncio.gather(*reporter.tasks)
    assert json.loads(connection.request.call_args.args[2]) == {"kind": "turn_failed"}
    assert json.loads(log.read_text())["exception"] == "RuntimeError"
    assert "delivery failed" in caplog.text
    assert "private" not in log.read_text() + caplog.text


@pytest.mark.anyio
async def test_unconfigured_reporter_does_nothing(tmp_path: Path, monkeypatch) -> None:
    post = Mock()
    monkeypatch.setattr("my_agents.error_reporting._post", post)
    log = tmp_path / "events.jsonl"
    reporter = ErrorReporter(None, log)
    reporter.report("turn_failed", RuntimeError("private message"))
    await asyncio.gather(*reporter.tasks)
    assert not reporter.tasks
    assert not post.called
    assert not log.exists()


@pytest.mark.anyio
async def test_delivery_failure_does_not_raise(tmp_path: Path, monkeypatch, caplog) -> None:
    webhook = tmp_path / "missing-hook"
    log = tmp_path / "events.jsonl"
    reporter = ErrorReporter(webhook, log)
    reporter.report("event_failed")
    await asyncio.gather(*reporter.tasks)
    assert json.loads(log.read_text())["kind"] == "event_failed"
    assert "delivery failed" in caplog.text
