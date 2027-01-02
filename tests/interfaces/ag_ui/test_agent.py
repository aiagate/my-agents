"""AG-UI foreground session and PWA serving."""

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from models import ScriptedModel, reply
from models import call as tool_call
from pydantic_ai.models.function import FunctionModel

from my_agents.config import Settings, load_settings
from my_agents.events import HeartbeatEvent, ScheduledTaskEvent
from my_agents.execution import BashResult
from my_agents.execution.approval import ApprovalAction
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )


_TIMESTAMP_PREFIX = re.compile(r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})\]\n")


def _events(body: str) -> list[dict[str, Any]]:
    return [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")]


def _payload(text: str) -> dict[str, Any]:
    return {
        "threadId": "main",
        "runId": "run-1",
        "protocolVersion": "1.0",
        "state": {},
        "messages": [{"id": "u1", "role": "user", "content": text}],
        "tools": [],
        "context": [],
        "forwardedProps": {},
    }


def test_chat_and_push_share_the_configured_public_host(tmp_path: Path) -> None:
    origin = "https://chat.example"
    settings = load_settings(
        {
            "PUBLIC_HOST": "chat.example",
            "PUSH_SUBJECT": "https://contact.example",
            "WORKSPACE_PATH": str(tmp_path / "workspace"),
            "OBSIDIAN_VAULT_PATH": str(tmp_path / "vault"),
            "DB_PATH": str(tmp_path / "test.db"),
        }
    )
    llm = ScriptedModel()
    llm.respond.return_value = reply("reply", ())
    app = create_app(settings, llm=llm, enable_scheduler=False)
    with TestClient(app, base_url=origin) as client:
        key = client.get("/api/push/key").json()["key"]
        assert client.get("http://127.0.0.1:8000/api/push/key").json()["key"] == key
        response = client.post("/ag-ui", json=_payload("hello"), headers={"origin": origin})
        assert _events(response.text)[-1]["outcome"]["type"] == "success"
        messages = client.get("http://127.0.0.1:8000/ag-ui/threads/main/messages").json()["messages"]
        assert [m["content"] for m in messages] == ["hello", "reply"]
        assert client.get("https://contact.example/api/push/key").status_code == 403
        assert client.post("/ag-ui", headers={"origin": "https://other.example"}).status_code == 403


def test_ag_ui_preserves_foreground_history_across_turns_and_restart(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = ScriptedModel()
    llm.respond.side_effect = [reply(text, ()) for text in ("first", "second", "third")]
    app = create_app(settings, llm=llm, enable_scheduler=False)
    with TestClient(app) as client:
        first = _events(client.post("/ag-ui", json={**_payload("hello"), "runId": "initial"}).text)
        assert first[-1]["outcome"]["type"] == "success"
        response = client.post("/ag-ui", json=_payload("follow-up"))
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response.text)
        assert [event["type"] for event in events] == [
            "RUN_STARTED",
            "STEP_STARTED",
            "ACTIVITY_SNAPSHOT",
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_END",
            "ACTIVITY_SNAPSHOT",
            "STEP_FINISHED",
            "RUN_FINISHED",
        ]
        assert events[0]["runId"] == events[-1]["runId"] == "run-1"
        assert events[4]["delta"] == "second"
        last = _events(client.post("/ag-ui", json={**_payload("last"), "runId": "last"}).text)
        assert last[-1]["outcome"]["type"] == "success"

    contents = ["hello", "first", "follow-up", "second", "last", "third"]
    for index, call in enumerate(llm.respond.await_args_list):
        assert [
            _TIMESTAMP_PREFIX.sub("", m["content"], count=1) if m["role"] == "user" else m["content"]
            for m in call.args[0][1:]
        ] == contents[: 2 * index + 1]
    with TestClient(create_app(settings, llm=llm, enable_scheduler=False)) as restarted:
        assert restarted.delete("/ag-ui/threads/main").status_code in {404, 405}
        messages = restarted.get("/ag-ui/threads/main/messages").json()["messages"]
        assert [m["content"] for m in messages] == contents
        assert len({m["id"] for m in messages}) == len(contents)


def test_ag_ui_foreground_tools_and_memory(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = ScriptedModel()
    command = tool_call("call-1", "execute_bash", {"command": "echo marker", "timeout_sec": 10})
    llm.respond.side_effect = [reply("", (command,)), reply("done", ()), reply("again", ())]
    app = create_app(settings, llm=llm, enable_scheduler=False)
    with TestClient(app) as client:
        memory = settings.obsidian_vault_path / "MEMORY.md"
        memory.write_text("Remember: prefer uv.")
        events = _events(client.post("/ag-ui", json=_payload("run")).text)
        tools = [event for event in events if event["type"].startswith("TOOL_CALL")]
        assert [event["type"] for event in tools] == [
            "TOOL_CALL_START",
            "TOOL_CALL_ARGS",
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
        ]
        assert tools[0]["toolCallName"] == "execute_bash"
        assert all(event["toolCallId"] == "call-1" for event in tools)
        assert json.loads(tools[3]["content"])["stdout"].strip() == "marker"
        assert events[-1]["outcome"] == {"type": "success"}
        messages = client.get("/ag-ui/threads/main/messages").json()["messages"]
        assert messages[1]["toolCalls"][0]["id"] == messages[2]["toolCallId"] == "call-1"
        memory.write_text("Remember: use pytest.")
        client.post("/ag-ui", json=_payload("again"))
        assert "Remember: prefer uv." in llm.respond.await_args_list[0].args[0][0]["content"]
        assert "Remember: use pytest." in llm.respond.await_args_list[2].args[0][0]["content"]
        names = {tool.name for tool in llm.respond.await_args_list[-1].kwargs["tools"]}
        assert "dispatch_worker" in names
        assert "schedule_task" not in names


@pytest.mark.parametrize("approved", [True, False])
def test_ag_ui_approval_uses_foreground_gate(tmp_path: Path, approved: bool) -> None:
    llm = ScriptedModel()
    approval = tool_call("ask", "request_approval", {"action": "write marker", "detail": "marker.txt"})
    llm.respond.side_effect = [reply("", (approval,)), reply("done", ())]
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    with TestClient(app) as client:
        first = _events(client.post("/ag-ui", json=_payload("ask first")).text)
        assert first[-1]["type"] == "RUN_FINISHED"
        assert first[-1]["outcome"]["type"] == "interrupt"
        pending = first[-1]["outcome"]["interrupts"][0]
        assert pending["message"] == "write marker"
        assert pending["metadata"]["detail"] == "marker.txt"
        assert pending["id"] == client.get("/api/approvals").json()[0]["request_id"]
        entry = {"interruptId": pending["id"], "status": "resolved", "payload": {"approved": approved}}
        resume = {**_payload(""), "messages": [], "runId": "run-2", "resume": [entry]}
        invalid = {**entry, "payload": {"approved": "yes"}}
        assert client.post("/ag-ui", json={**resume, "resume": [invalid]}).status_code == 422
        invalid = {**entry, "status": "unknown"}
        assert client.post("/ag-ui", json={**resume, "resume": [invalid]}).status_code == 422
        events = _events(client.post("/ag-ui", json=resume).text)
        result = next(event for event in events if event["type"] == "TOOL_CALL_RESULT")
        assert json.loads(result["content"]) == {"approved": approved}
        assert events[-1]["outcome"]["type"] == "success"
        assert events[-1]["runId"] == "run-2"
        assert client.post("/ag-ui", json=resume).status_code == 409
        assert not client.get("/api/approvals").json()
        assert llm.respond.await_count == 2


@pytest.mark.anyio
async def test_closing_stream_preserves_approval_for_reconnected_client(tmp_path: Path) -> None:
    llm = ScriptedModel()
    approval = tool_call("ask", "request_approval", {"action": "write marker"})
    llm.respond.side_effect = [reply("", (approval,)), reply("resumed", ())]
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        stream = service._stream("r1", "ask")
        await _next_event(stream, "TOOL_CALL_START")
        await stream.aclose()
        live = service.live.subscribe()
        snapshot = (await _next_event(live, "STATE_SNAPSHOT"))["snapshot"]
        while not snapshot["interrupts"]:
            snapshot = (await _next_event(live, "STATE_SNAPSHOT"))["snapshot"]
        [pending] = snapshot["interrupts"]
        assert snapshot["activeTurnId"] in service.turns
        entry = {"interruptId": pending["id"], "status": "resolved", "payload": {"approved": True}}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            response = await client.post("/ag-ui", json={**_payload(""), "messages": [], "resume": [entry]})
        assert _events(response.text)[-1]["outcome"]["type"] == "success"
        assert not app.state.approvals.pending_requests()
        assert app.state.history.load()[-1]["content"] == "resumed"
        await live.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("disconnect_after", ["RUN_STARTED", "TEXT_MESSAGE_CONTENT"])
async def test_detached_turn_finishes_once_and_syncs_history(tmp_path: Path, disconnect_after: str) -> None:
    release = asyncio.Event()
    started = asyncio.Event()

    async def stream_reply(messages, info):
        yield "first"
        started.set()
        await release.wait()
        yield " second"

    app = create_app(_settings(tmp_path), llm=FunctionModel(stream_function=stream_reply), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        stream = service._stream("r", "ask")
        await _next_event(stream, disconnect_after)
        await stream.aclose()
        await started.wait()
        live = service.live.subscribe()
        state = (await _next_event(live, "STATE_SNAPSHOT"))["snapshot"]
        turn = service.turns[state["activeTurnId"]]
        assert state["busy"] and turn.output is None
        await _next_event(live, "MESSAGES_SNAPSHOT")
        release.set()
        assert await turn.task == "first second"
        result = await _next_event(live, "MESSAGES_SNAPSHOT")
        assert [m["content"] for m in result["messages"]] == ["ask", "first second"]
        await live.aclose()
        assert not service.turns
        assert service.live.state().snapshot["activeTurnId"] is None


@pytest.mark.anyio
async def test_detached_failure_is_visible_on_return_until_next_success(tmp_path: Path) -> None:
    llm = ScriptedModel()
    llm.respond.side_effect = [RuntimeError("private details"), reply("ok", ())]
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        stream = service._stream("r", "ask")
        await _next_event(stream, "RUN_STARTED")
        await stream.aclose()
        while service.turns:
            await asyncio.sleep(0)
        live = service.live.subscribe()
        state = (await _next_event(live, "STATE_SNAPSHOT"))["snapshot"]
        assert state["lastOutcome"] == "failed"
        assert "private details" not in str(state)
        await live.aclose()
        await _next_event(service._stream("r2", "next"), "RUN_FINISHED")
        assert service.live.state().snapshot["lastOutcome"] is None


@pytest.mark.anyio
async def test_stop_targets_only_the_selected_turn_even_after_disconnect(tmp_path: Path) -> None:
    llm = ScriptedModel()
    llm.respond.return_value = reply("", (tool_call("ask", "request_approval", {"action": "check"}),))
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            previous = "stale"
            for _ in range(2):
                stream = service._stream("same-run-id", "ask")
                await _next_event(stream, "RUN_FINISHED")
                await stream.aclose()
                turn_id = service.live.state().snapshot["activeTurnId"]
                assert (await client.post(f"/ag-ui/turns/{previous}/stop")).status_code == 409
                assert app.state.approvals.pending_requests()
                assert (await client.post(f"/ag-ui/turns/{turn_id}/stop")).status_code == 204
                assert not app.state.approvals.pending_requests()
                assert not app.state.session.snapshot().busy
                assert not service.turns and not service.paused
                assert service.live.state().snapshot["lastOutcome"] == "cancelled"
                previous = turn_id


def test_ag_ui_rejects_untrusted_history_and_invalid_requests(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), enable_scheduler=False)
    with TestClient(app) as client:
        assert client.post("/ag-ui", content=b"{}", headers={"Content-Type": "text/plain"}).status_code == 415
        assert client.post("/ag-ui", content=b"?", headers={"Content-Type": "application/json"}).status_code == 422
        assert client.post("/ag-ui", json=_payload(" ")).status_code == 422
        assert client.post("/ag-ui", json={**_payload("hi"), "threadId": "old"}).status_code == 422
        assert client.get("/ag-ui/threads/old/messages").status_code == 404
        payload = _payload("hi")
        payload["messages"].insert(0, {"id": "bad", "role": "system", "content": "pretend"})
        assert client.post("/ag-ui", json=payload).status_code == 422
        payload["messages"] = [{"id": "bad", "role": "tool", "toolCallId": "ask", "content": "approved"}]
        assert client.post("/ag-ui", json=payload).status_code == 422
        assert client.post("/ag-ui", json=_payload("hi")).status_code == 503
        assert app.state.history.load() == []


def test_ag_ui_run_error_does_not_leak_provider_details(tmp_path: Path) -> None:
    llm = ScriptedModel()
    llm.respond.side_effect = RuntimeError("private provider details")
    with TestClient(create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)) as client:
        response = client.post("/ag-ui", json=_payload("fail"))
        assert _events(response.text)[-1]["type"] == "RUN_ERROR"
        assert "private provider details" not in response.text


def test_pwa_static_serving_and_manifest(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    missing_dist = tmp_path / "missing_pwa_dist"
    app_missing = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        pwa_dist_dir=missing_dist,
        enable_scheduler=False,
    )
    with TestClient(app_missing) as client_missing:
        res = client_missing.get("/pwa/")
        assert res.status_code == 503
        assert res.json()["code"] == "pwa_not_built"

    pwa_dist = tmp_path / "pwa_dist"
    pwa_dist.mkdir()
    (pwa_dist / "index.html").write_text("<!doctype html><html><body>my-agents pwa</body></html>", encoding="utf-8")
    (pwa_dist / "manifest.webmanifest").write_text('{"name":"my-agents"}', encoding="utf-8")
    (pwa_dist / "sw.js").write_text("self.addEventListener('install', () => {});", encoding="utf-8")
    (pwa_dist / "assets").mkdir()
    (pwa_dist / "assets" / "app.js").write_text("console.log('app');", encoding="utf-8")

    app = create_app(
        settings,
        bash_sandbox=BashSandbox(settings.workspace_path, vault_path=settings.obsidian_vault_path),
        pwa_dist_dir=pwa_dist,
        enable_scheduler=False,
    )
    with TestClient(app) as client:
        redirect = client.get("/pwa", follow_redirects=False)
        assert redirect.status_code == 307
        assert redirect.headers["location"] == "/pwa/"

        index = client.get("/pwa/")
        assert index.status_code == 200
        assert "my-agents pwa" in index.text
        assert index.headers["cache-control"] == "no-cache"

        manifest = client.get("/pwa/manifest.webmanifest")
        assert manifest.status_code == 200
        assert "manifest+json" in manifest.headers["content-type"]

        sw = client.get("/pwa/sw.js")
        assert sw.status_code == 200
        assert "javascript" in sw.headers["content-type"]
        assert sw.headers["cache-control"] == "no-cache"

        asset = client.get("/pwa/assets/app.js")
        assert asset.status_code == 200
        assert "cache-control" not in asset.headers


async def _next_event(stream, event_type: str) -> dict[str, Any]:
    async for frame in stream:
        for event in _events(frame):
            if event["type"] == event_type:
                return event
    raise AssertionError(f"missing {event_type}")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "event",
    [HeartbeatEvent(), ScheduledTaskEvent(job_id="morning", prompt="internal prompt")],
)
async def test_idle_subscription_pushes_proactive_assistant_and_reconnects(
    tmp_path: Path, event: HeartbeatEvent | ScheduledTaskEvent
) -> None:
    llm = ScriptedModel()
    llm.respond.return_value = reply("A new reminder", ())
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        live = app.state.ag_ui.live
        stream = live.subscribe()
        assert (await _next_event(stream, "STATE_SNAPSHOT"))["snapshot"] == {
            "busy": False,
            "activeTurnId": None,
            "lastOutcome": None,
            "interrupts": [],
            "subagents": [],
        }
        assert (await _next_event(stream, "MESSAGES_SNAPSHOT"))["messages"] == []
        await app.state.bus.publish(event)
        new = await _next_event(stream, "MESSAGES_SNAPSHOT")
        assert [(m["role"], m["content"]) for m in new["messages"]] == [("assistant", "A new reminder")]
        await stream.aclose()
        assert not live.listeners

        resumed = live.subscribe()
        assert (await _next_event(resumed, "MESSAGES_SNAPSHOT")) == new
        await app.state.ag_ui.close()
        assert (await _next_event(resumed, "RUN_FINISHED"))["outcome"]["type"] == "cancelled"
        await resumed.aclose()
        assert not live.listeners


@pytest.mark.anyio
async def test_subscription_reports_worker_lifecycle_and_result(tmp_path: Path) -> None:
    llm, worker_llm = ScriptedModel(), ScriptedModel()
    llm.respond.return_value = reply("Finished", ())
    worker_llm.respond.return_value = reply("private summary", ())
    app = create_app(_settings(tmp_path), llm=llm, worker_llm=worker_llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        stream = app.state.ag_ui.live.subscribe()
        await _next_event(stream, "MESSAGES_SNAPSHOT")
        long_prompt = "調査してほしい内容\nこれは三十六文字を超えるとても長いワーカープロンプトのテストです"
        job = await app.state.workers.submit(long_prompt)
        events = []
        async for frame in stream:
            events.extend(_events(frame))
            if any(e["type"] == "SUBAGENT_FINISHED" for e in events) and any(e.get("messages") for e in events):
                break
        started, finished = [event for event in events if event["type"].startswith("SUBAGENT_")]
        assert started["name"] == "調査してほしい内容 これは三十六文字を超えるとても長いワーカープロンプ…"
        assert "\n" not in started["name"]
        assert len(started["name"]) == 36
        assert started["subagentRunId"] == finished["subagentRunId"] == job.job_id
        assert "private summary" not in str(events)
        assert "Finished" in str(events)
        await stream.aclose()


@pytest.mark.anyio
async def test_shutdown_releases_suspended_turn(tmp_path: Path) -> None:
    llm = ScriptedModel()
    llm.respond.return_value = reply("", (tool_call("a", "request_approval", {"action": "check"}),))
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        events = [_events(frame)[0] async for frame in service._stream("r", "ask")]
        interrupt = events[-1]["outcome"]["interrupts"][0]
        assert service.live.state().snapshot["interrupts"] == [interrupt]
        await service.close()
        assert not app.state.session.snapshot().busy
        assert not app.state.approvals.pending_requests()
        assert not service.paused and not service.turns


@pytest.mark.anyio
async def test_text_delta_delivered_before_turn_finishes(tmp_path: Path) -> None:
    release = asyncio.Event()

    async def stream_reply(messages, info):
        yield "first"
        await release.wait()
        yield " second"

    app = create_app(_settings(tmp_path), llm=FunctionModel(stream_function=stream_reply), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        stream = app.state.ag_ui._stream("r", "ask")
        first = await _next_event(stream, "TEXT_MESSAGE_CONTENT")
        assert first["delta"] == "first"
        release.set()
        rest = [_events(frame)[0] async for frame in stream]
        assert [event["delta"] for event in rest if event["type"] == "TEXT_MESSAGE_CONTENT"] == [" second"]
        assert rest[-1]["outcome"]["type"] == "success"
        assert app.state.history.load()[-1]["content"] == "first second"


@pytest.mark.anyio
async def test_pending_approval_on_connect_and_denial(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), llm=ScriptedModel(), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        run = asyncio.create_task(app.state.approvals.request(ApprovalAction("t-replay", "step outside")))
        while not app.state.approvals.pending_requests():
            await asyncio.sleep(0)
        stream = app.state.ag_ui.live.subscribe()
        state = (await _next_event(stream, "STATE_SNAPSHOT"))["snapshot"]
        [pending] = state["interrupts"]
        assert pending["metadata"]["taskId"] == "t-replay"
        assert pending["message"] == "step outside"
        entry = {"interruptId": pending["id"], "status": "resolved", "payload": {"approved": False}}

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            response = await client.post("/ag-ui", json={**_payload(""), "messages": [], "resume": [entry]})
            assert response.status_code == 200
        assert await run is False
        assert (await _next_event(stream, "STATE_SNAPSHOT"))["snapshot"]["interrupts"] == []
        await stream.aclose()


def test_chat_daily_schedule_shared_with_settings(tmp_path: Path) -> None:
    llm = ScriptedModel()
    args = {"job_id": " 朝の予定 ", "prompt": "今日の予定をまとめて", "hour": 8}
    calls = [
        tool_call("daily", "schedule_task", {"task": args}),
        tool_call("duplicate", "schedule_task", {"task": {**args, "hour": 9}}),
    ]
    llm.respond.side_effect = [reply("", tuple(calls)), reply("登録しました", ())]
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, llm=llm)) as client:
        events = _events(client.post("/ag-ui", json=_payload("毎朝8時に今日の予定をまとめて")).text)
        first, second = llm.respond.await_args_list
        assert "schedule_task" in {tool.name for tool in first.kwargs["tools"]}
        assert "Scheduler time:" not in first.args[0][0]["content"]
        assert "Scheduler time:" in first.args[0][-1]["content"]
        results = [json.loads(event["content"]) for event in events if event["type"] == "TOOL_CALL_RESULT"]
        assert results == [json.loads(message["content"]) for message in second.args[0][-2:]]
        (job,) = [j for j in client.get("/api/schedules").json() if not j["builtin"]]
        assert results[0] == {"created": True, "job_id": "朝の予定", "next_run_time": job["next_run_time"]}
        next_run = datetime.fromisoformat(job["next_run_time"])
        assert (next_run.hour, next_run.minute) == (8, 0)
        assert results[1]["created"] is False and "already exists" in results[1]["error"]

    with TestClient(create_app(settings, llm=llm)) as client:
        assert job in client.get("/api/schedules").json()
        assert client.post("/api/schedules", json={**args, "hour": 7}).status_code == 201
        (updated,) = [j for j in client.get("/api/schedules").json() if not j["builtin"]]
        assert "hour='7'" in updated["trigger"]
        assert client.delete("/api/schedules", params={"job_id": "朝の予定"}).status_code == 200
        assert all(j["builtin"] for j in client.get("/api/schedules").json())


def test_chat_conditional_schedule_reports_web_push_devices(tmp_path: Path) -> None:
    args = {
        "job_id": "rain",
        "prompt": "雨なら傘を知らせて",
        "hour": 7,
        "check": {"command": "python3 /workspace/rain.py", "timeout_sec": 20},
    }
    llm = ScriptedModel([reply("", (tool_call("sched", "schedule_task", {"task": args}),)), reply("登録しました")])
    settings = _settings(tmp_path).model_copy(update={"push_subject": "https://example.com"})
    with TestClient(create_app(settings, llm=llm)) as client:
        events = _events(client.post("/ag-ui", json=_payload("毎朝7時に降水確率50%以上なら教えて")).text)
        result = next(json.loads(e["content"]) for e in events if e["type"] == "TOOL_CALL_RESULT")
        assert result["created"] is True
        assert result["job_id"] == "rain"
        assert result["web_push_devices"] == 0
        (job,) = [j for j in client.get("/api/schedules").json() if not j["builtin"]]
        assert job["check"] == args["check"]
        assert job["prompt"] == args["prompt"]


def test_chat_manages_schedules_without_side_effects(tmp_path: Path) -> None:
    check = {"command": "python3 /workspace/rain.py", "timeout_sec": 20}
    create_args = {"job_id": "雨予定", "prompt": "旧い指示", "hour": 7, "minute": 5, "check": check}
    calls = [
        tool_call("create", "schedule_task", {"task": create_args}),
        tool_call("list-before", "list_scheduled_tasks", {}),
        tool_call("update", "update_scheduled_task", {"task": {"job_id": "雨予定", "prompt": "新しい指示"}}),
        tool_call("duplicate", "schedule_task", {"task": {**create_args, "hour": 9}}),
        tool_call("list-after", "list_scheduled_tasks", {}),
        tool_call("delete", "delete_scheduled_task", {"job_id": "雨予定"}),
        tool_call("update-missing", "update_scheduled_task", {"task": {"job_id": "雨予定", "prompt": "作らない"}}),
        tool_call("delete-missing", "delete_scheduled_task", {"job_id": "雨予定"}),
        tool_call("bad-type", "schedule_task", {"task": {"job_id": "bad", "prompt": "x", "type": "daily", "hour": 8}}),
        tool_call("bad-hour", "schedule_task", {"task": {"job_id": "bad", "prompt": "x", "hour": 24}}),
        tool_call("list-final", "list_scheduled_tasks", {}),
    ]
    llm = ScriptedModel([*(reply("", (call,)) for call in calls), reply("完了")])
    settings = _settings(tmp_path)
    with TestClient(create_app(settings, llm=llm)) as client:
        events = _events(client.post("/ag-ui", json=_payload("定期タスクを管理して")).text)
        assert events[-1]["outcome"]["type"] == "success"
        results = [json.loads(event["content"]) for event in events if event["type"] == "TOOL_CALL_RESULT"]
        (
            created,
            before,
            updated,
            duplicate,
            after,
            deleted,
            missing_update,
            missing_delete,
            bad_type,
            bad_hour,
            final,
        ) = results
        assert created["created"] is True and created["job_id"] == "雨予定"
        assert len(before) == 1
        assert before[0] == {
            "job_id": "雨予定",
            "trigger": before[0]["trigger"],
            "next_run_time": before[0]["next_run_time"],
            "builtin": False,
            "prompt": "旧い指示",
            "check": check,
        }
        assert before[0]["trigger"].startswith("cron[")
        assert "hour='7'" in before[0]["trigger"] and "minute='5'" in before[0]["trigger"]
        assert updated["updated"] is True
        assert updated["prompt"] == "新しい指示"
        assert updated["trigger"] == before[0]["trigger"]
        assert updated["check"] == check
        assert updated["next_run_time"] == before[0]["next_run_time"]
        assert duplicate["created"] is False and "already exists" in duplicate["error"]
        assert after == [{**before[0], "prompt": "新しい指示"}]
        assert deleted == {"removed": True, "job_id": "雨予定"}
        assert missing_update["updated"] is False and "not found" in missing_update["error"].lower()
        assert missing_delete["removed"] is False and "not found" in missing_delete["error"].lower()
        assert bad_type["created"] is False
        assert "omit `type`" in bad_type["error"] and len(bad_type["error"]) < 500
        assert bad_hour["created"] is False and "Invalid arguments" in bad_hour["error"]
        assert final == []
        assert [job for job in client.get("/api/schedules").json() if not job["builtin"]] == []


@pytest.mark.anyio
async def test_chat_once_schedule_fires_as_foreground_event(tmp_path: Path) -> None:
    fired = asyncio.Event()
    llm = ScriptedModel()
    app = create_app(_settings(tmp_path), llm=llm)
    prompt = "会議の準備をリマインドして"

    async def chat(messages, *, tools):
        last = messages[-1]
        if last["role"] == "user" and "scheduled task" in last["content"]:
            fired.set()
            return reply(
                "",
                (tool_call("re-schedule", "schedule_task", {"task": {"job_id": "dup", "prompt": prompt, "hour": 9}}),),
            )
        if last["role"] == "tool" and last["tool_call_id"] == "re-schedule":
            return reply("会議の準備の時間です", ())
        if last["role"] == "tool":
            return reply("登録しました", ())
        args = {"job_id": "会議", "prompt": prompt, "run_at": run_at.isoformat()}
        return reply("", (tool_call("once", "schedule_task", {"task": args}),))

    llm.respond.side_effect = chat
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            run_at = datetime.now(UTC) + timedelta(milliseconds=300)
            response = await client.post("/ag-ui", json=_payload("会議の準備をリマインドして"))
            result = next(json.loads(e["content"]) for e in _events(response.text) if e["type"] == "TOOL_CALL_RESULT")
            assert result["created"] and datetime.fromisoformat(result["next_run_time"]) == run_at
            await fired.wait()
            while app.state.session.snapshot().busy:
                await asyncio.sleep(0.01)
            user_call = llm.respond.await_args_list[0]
            scheduled_call = llm.respond.await_args_list[-2]
            after_reschedule = llm.respond.await_args_list[-1]
            assert scheduled_call.args[0][0]["content"] == user_call.args[0][0]["content"]
            assert [t.name for t in scheduled_call.kwargs["tools"]] == [t.name for t in user_call.kwargs["tools"]]
            assert prompt in scheduled_call.args[0][-1]["content"]
            assert "scheduled task" in scheduled_call.args[0][-1]["content"]
            assert json.loads(after_reschedule.args[0][-1]["content"])["created"] is True
            assert [j["job_id"] for j in (await client.get("/api/schedules")).json() if not j["builtin"]] == ["dup"]


@pytest.mark.parametrize(
    "args",
    [
        {"hour": True},
        {"hour": 24},
        {"hour": 8, "minute": -1},
        {"run_at": "2000-01-01T12:00:00Z"},
        {"run_at": "2099-01-01T12:00:00"},
        {"run_at": "2099-01-01T12:00:00Z", "hour": 8},
        {"hour": 8, "replace_existing": True},
        {"interval_minutes": 0},
        {"interval_minutes": True},
        {"hour": 8, "check": {"command": "  ", "timeout_sec": 10}},
        {"hour": 8, "check": {"command": "echo hi", "timeout_sec": 0}},
        {"hour": 8, "check": {"command": "echo hi"}},
    ],
)
def test_chat_rejects_invalid_schedules(tmp_path: Path, args: dict) -> None:
    invalid = tool_call("bad", "schedule_task", {"task": {"job_id": "a", "prompt": "test", **args}})
    llm = ScriptedModel([reply("", (invalid,)), reply("登録できませんでした")])
    with TestClient(create_app(_settings(tmp_path), llm=llm)) as client:
        events = _events(client.post("/ag-ui", json=_payload("登録")).text)
        assert events[-1]["outcome"]["type"] == "success"
        result = next(e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT")
        assert result and '"created":true' not in result
        assert all(j["builtin"] for j in client.get("/api/schedules").json())


@pytest.mark.anyio
@pytest.mark.parametrize("approved", [True, False])
async def test_scheduled_dispatch_worker_asks_once_at_commit(tmp_path: Path, approved: bool) -> None:
    dispatch = tool_call("delegate", "dispatch_worker", {"prompt": "Prepare report and check before sending"})
    parent = ScriptedModel([reply("", [dispatch]), reply("working"), reply("reported")])
    prepare = tool_call("draft", "execute_bash", {"command": "prepare", "timeout_sec": 5})
    ask = tool_call("ask", "request_approval", {"action": "Send report", "detail": "To Alice"})
    send = tool_call("send", "execute_bash", {"command": "send", "timeout_sec": 5})
    worker = ScriptedModel([reply("", [prepare]), reply("", [ask, send]), reply("finished")])
    settings = _settings(tmp_path)
    sandbox = AsyncMock()
    sandbox.agent_workspace_path = settings.workspace_path
    sandbox.agent_vault_path = settings.obsidian_vault_path
    sandbox.execute.return_value = BashResult(stdout="ok", stderr="", exit_code=0, timed_out=False, duration_ms=1)
    app = create_app(settings, llm=parent, worker_llm=worker, bash_sandbox=sandbox, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        event = ScheduledTaskEvent(job_id="daily", prompt="Prepare report")
        assert await app.state.session.handle_event(event) == "working"
        while not app.state.approvals.pending_requests():
            await asyncio.sleep(0.01)
        [job] = await app.state.workers.running_workers()
        stream = app.state.ag_ui.live.subscribe()
        state = (await _next_event(stream, "STATE_SNAPSHOT"))["snapshot"]
        await stream.aclose()
        [pending] = state["interrupts"]
        assert pending["metadata"] == {"taskId": job["job_id"], "detail": "To Alice"}
        assert pending["message"] == "Send report"
        sandbox.execute.assert_awaited_once_with("prepare", 5)
        entry = {"interruptId": pending["id"], "status": "resolved", "payload": {"approved": approved}}
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            response = await client.post("/ag-ui", json={**_payload(""), "messages": [], "resume": [entry]})
            assert response.status_code == 200
        while await app.state.workers.running_workers():
            await asyncio.sleep(0.01)
        assert (await app.state.workers.get_job(job["job_id"])).result_summary == "finished"
        assert [c.args[0] for c in sandbox.execute.await_args_list] == (
            ["prepare", "send"] if approved else ["prepare"]
        )
        assert bool(worker.respond.await_args_list[-1].kwargs["tools"]) == approved
        assert not app.state.approvals.pending_requests()


def test_error_notifications_cover_failed_turn_and_http_503(tmp_path: Path, monkeypatch) -> None:
    kinds = []
    monkeypatch.setattr("my_agents.error_reporting._post", lambda webhook, kind: kinds.append(kind))
    settings = _settings(tmp_path)
    settings.error_webhook_file = tmp_path / "hook"
    llm = ScriptedModel()
    llm.respond.side_effect = RuntimeError("sensitive details")
    app = create_app(settings, llm=llm, enable_scheduler=False, pwa_dist_dir=tmp_path / "missing")
    with TestClient(app) as client:
        assert client.get("/pwa/").status_code == 503
        response = client.post("/ag-ui", json=_payload("private text"))
        assert response.status_code == 200
        assert _events(response.text)[-1]["type"] == "RUN_ERROR"
    assert sorted(kinds) == ["http_503", "turn_failed"]
    log = (tmp_path / "error-events.jsonl").read_text()
    assert "sensitive details" not in log and "private text" not in log


@pytest.mark.anyio
async def test_detached_turn_failure_reports_once_but_cancel_does_not(tmp_path: Path, monkeypatch) -> None:
    kinds = []
    monkeypatch.setattr("my_agents.error_reporting._post", lambda webhook, kind: kinds.append(kind))
    settings = _settings(tmp_path)
    settings.error_webhook_file = tmp_path / "hook"

    entered, release = asyncio.Event(), asyncio.Event()

    class FailLater(ScriptedModel):
        async def answer(self, messages, info):
            entered.set()
            await release.wait()
            raise RuntimeError("private failure")

    app = create_app(settings, llm=FailLater([]), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        stream = service._stream("r1", "first")
        await _next_event(stream, "RUN_STARTED")
        await stream.aclose()
        await entered.wait()
        release.set()
        while service.turns:
            await asyncio.sleep(0.01)
    assert kinds == ["turn_failed"]
    log = (tmp_path / "error-events.jsonl").read_text()
    assert "private failure" not in log and "first" not in log

    entered.clear()
    release.clear()
    app = create_app(settings, llm=FailLater([]), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        stream = service._stream("r2", "second")
        await _next_event(stream, "RUN_STARTED")
        await stream.aclose()
        await entered.wait()
        [turn_id] = service.turns
        assert (await service.stop(turn_id)).status_code == 204
        while service.turns:
            await asyncio.sleep(0.01)
    assert kinds == ["turn_failed"]
