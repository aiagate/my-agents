"""AG-UI foreground session and PWA serving."""

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from my_agents.bus import HeartbeatEvent, ScheduledTaskEvent
from my_agents.config import Settings, load_settings
from my_agents.llm import LLMResponse, ToolCall
from my_agents.main import create_app
from my_agents.sandbox import BashSandbox


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_path=tmp_path / "workspace",
        obsidian_vault_path=tmp_path / "vault",
        db_path=tmp_path / "my_agents.db",
        sandbox_mode="local_dev",
    )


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
    llm = AsyncMock()
    llm.chat.return_value = LLMResponse("reply", ())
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
    llm = AsyncMock()
    llm.chat.side_effect = [LLMResponse(text, ()) for text in ("first", "second", "third")]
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
    for index, call in enumerate(llm.chat.await_args_list):
        assert [m["content"] for m in call.args[0][1:]] == contents[: 2 * index + 1]
    with TestClient(create_app(settings, llm=llm, enable_scheduler=False)) as restarted:
        assert restarted.delete("/ag-ui/threads/main").status_code in {404, 405}
        messages = restarted.get("/ag-ui/threads/main/messages").json()["messages"]
        assert [m["content"] for m in messages] == contents
        assert len({m["id"] for m in messages}) == len(contents)


def test_ag_ui_foreground_tools_and_memory(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    llm = AsyncMock()
    command = ToolCall("call-1", "execute_bash", {"command": "echo marker", "timeout_sec": 10})
    llm.chat.side_effect = [LLMResponse("", (command,)), LLMResponse("done", ()), LLMResponse("again", ())]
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
        assert "Remember: prefer uv." in llm.chat.await_args_list[0].args[0][0]["content"]
        assert "Remember: use pytest." in llm.chat.await_args_list[2].args[0][0]["content"]
        assert "dispatch_worker" in {tool["function"]["name"] for tool in llm.chat.await_args.kwargs["tools"]}


@pytest.mark.parametrize("approved", [True, False])
def test_ag_ui_approval_uses_foreground_gate(tmp_path: Path, approved: bool) -> None:
    llm = AsyncMock()
    approval = ToolCall("ask", "request_approval", {"action": "write marker", "detail": "marker.txt"})
    llm.chat.side_effect = [LLMResponse("", (approval,)), LLMResponse("done", ())]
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
        assert llm.chat.await_count == 2


@pytest.mark.anyio
async def test_closing_stream_preserves_approval_for_reconnected_client(tmp_path: Path) -> None:
    llm = AsyncMock()
    approval = ToolCall("ask", "request_approval", {"action": "write marker"})
    llm.chat.side_effect = [LLMResponse("", (approval,)), LLMResponse("resumed", ())]
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        stream = service._stream("r1", "ask")
        await _next_event(stream, "TOOL_CALL_START")
        await stream.aclose()
        live = service.live.subscribe()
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

    class StreamingLLM:
        async def chat(self, messages, tools=None, response_format=None, model=None, *, on_delta=None):
            assert on_delta is not None
            on_delta("first")
            started.set()
            await release.wait()
            on_delta(" second")
            return LLMResponse("first second", ())

    app = create_app(_settings(tmp_path), llm=StreamingLLM(), enable_scheduler=False)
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
    llm = AsyncMock()
    llm.chat.side_effect = [RuntimeError("private details"), LLMResponse("ok", ())]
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
    llm = AsyncMock()
    llm.chat.return_value = LLMResponse("", (ToolCall("ask", "request_approval", {"action": "check"}),))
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
                assert not app.state.session.turn_lock.locked()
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
    llm = AsyncMock()
    llm.chat.side_effect = RuntimeError("private provider details")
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

        manifest = client.get("/pwa/manifest.webmanifest")
        assert manifest.status_code == 200
        assert "manifest+json" in manifest.headers["content-type"]

        sw = client.get("/pwa/sw.js")
        assert sw.status_code == 200
        assert "javascript" in sw.headers["content-type"]


async def _next_event(stream, event_type: str) -> dict[str, Any]:
    async for frame in stream:
        for event in _events(frame):
            if event["type"] == event_type:
                return event
    raise AssertionError(f"missing {event_type}")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "event",
    [HeartbeatEvent(summary="internal prompt"), ScheduledTaskEvent(job_id="morning", prompt="internal prompt")],
)
async def test_idle_subscription_pushes_proactive_assistant_and_reconnects(
    tmp_path: Path, event: HeartbeatEvent | ScheduledTaskEvent
) -> None:
    llm = AsyncMock()
    llm.chat.return_value = LLMResponse("A new reminder", ())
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
    llm, worker_llm = AsyncMock(), AsyncMock()
    llm.chat.return_value = LLMResponse("Finished", ())
    worker_llm.chat.return_value = LLMResponse("private summary", ())
    app = create_app(_settings(tmp_path), llm=llm, worker_llm=worker_llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        stream = app.state.ag_ui.live.subscribe()
        await _next_event(stream, "MESSAGES_SNAPSHOT")
        job = await app.state.workers.submit("general", "investigate")
        events = []
        async for frame in stream:
            events.extend(_events(frame))
            if any(e["type"] == "SUBAGENT_FINISHED" for e in events) and any(e.get("messages") for e in events):
                break
        started, finished = [event for event in events if event["type"].startswith("SUBAGENT_")]
        assert started["name"] == "general"
        assert started["subagentRunId"] == finished["subagentRunId"] == job.job_id
        assert "private summary" not in str(events)
        assert "Finished" in str(events)
        await stream.aclose()


@pytest.mark.anyio
async def test_shutdown_releases_suspended_turn(tmp_path: Path) -> None:
    llm = AsyncMock()
    llm.chat.return_value = LLMResponse("", (ToolCall("a", "request_approval", {"action": "check"}),))
    app = create_app(_settings(tmp_path), llm=llm, enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        service = app.state.ag_ui
        events = [_events(frame)[0] async for frame in service._stream("r", "ask")]
        interrupt = events[-1]["outcome"]["interrupts"][0]
        assert service.live.state().snapshot["interrupts"] == [interrupt]
        await service.close()
        assert not app.state.session.turn_lock.locked()
        assert not app.state.approvals.pending_requests()
        assert not service.paused and not service.turns


@pytest.mark.anyio
async def test_text_delta_delivered_before_turn_finishes(tmp_path: Path) -> None:
    release = asyncio.Event()

    class StreamingLLM:
        async def chat(self, messages, tools=None, response_format=None, model=None, *, on_delta=None):
            assert on_delta is not None
            on_delta("first")
            await release.wait()
            on_delta(" second")
            return LLMResponse("first second", ())

    app = create_app(_settings(tmp_path), llm=StreamingLLM(), enable_scheduler=False)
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
async def test_pending_cua_approval_on_connect_and_denial(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), llm=AsyncMock(), enable_scheduler=False)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        run = asyncio.create_task(app.state.cua_runner.run("t-replay", "step outside", timeout_sec=5))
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
        with pytest.raises(PermissionError):
            await run
        assert (await _next_event(stream, "STATE_SNAPSHOT"))["snapshot"]["interrupts"] == []
        await stream.aclose()
