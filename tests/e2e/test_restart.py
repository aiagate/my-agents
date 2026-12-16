"""Restart the application over the same temporary DB and editable history."""

import asyncio
from pathlib import Path

import pytest
from models import ScriptedModel, call, reply

from my_agents.config import Settings
from my_agents.events import WorkerCompletedEvent
from my_agents.execution import BashResult
from my_agents.main import create_app


class Sandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path = Path("/vault")

    def __init__(self):
        self.commands = []

    async def execute(self, command, timeout_sec):
        self.commands.append(command)
        return BashResult("saved progress", "", 0, False, 1)


def app_for(root: Path, model, *, sandbox=None, worker=None, cua_driver_bin=""):
    settings = Settings(
        workspace_path=root / "workspace",
        obsidian_vault_path=root / "vault",
        db_path=root / "db",
        cua_driver_bin=cua_driver_bin,
    )
    return create_app(settings, llm=model, worker_llm=worker, bash_sandbox=sandbox or Sandbox(), enable_scheduler=False)


async def until(predicate):
    async with asyncio.timeout(4):
        while not predicate():
            await asyncio.sleep(0.01)


def pause_after(response):
    model = ScriptedModel()

    async def answer(messages, **kwargs):
        if len(model.calls) == 1:
            return response
        await asyncio.Event().wait()

    model.respond.side_effect = answer
    return model


def bash():
    return reply("", [call("read", "execute_bash", {"command": "read", "timeout_sec": 10})])


@pytest.mark.anyio
async def test_worker_completed_followup_continues_once(tmp_path):
    sandbox = Sandbox()
    model = pause_after(bash())
    app = app_for(tmp_path, model, sandbox=sandbox)
    event = WorkerCompletedEvent(task_id="one", kind="general", status="completed", summary="report")
    async with app.router.lifespan_context(app):
        await app.state.bus.publish(event)
        await until(lambda: len(model.calls) == 2)

    resumed = ScriptedModel([reply("delivered")])
    app = app_for(tmp_path, resumed, sandbox=sandbox)
    async with app.router.lifespan_context(app):
        await until(lambda: resumed.calls and not app.state.session.snapshot().busy)
        assert app.state.history.load()[-1]["content"] == "delivered"
        assert sum(m.get("name") == "agent_event" for m in app.state.history.load()) == 1
        assert "saved progress" in str(resumed.calls[0])
        assert "verify the outcome" in resumed.calls[0][0]["content"]
        assert sandbox.commands == ["read"]

    app = app_for(tmp_path, resumed)
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.05)
        assert len(resumed.calls) == 1


@pytest.mark.anyio
async def test_delegated_worker_owns_resume_and_followup(tmp_path):
    sandbox = Sandbox()
    parent = pause_after(reply("", [call("delegate", "dispatch_worker", {"prompt": "research"})]))
    worker = pause_after(bash())
    app = app_for(tmp_path, parent, sandbox=sandbox, worker=worker)
    async with app.router.lifespan_context(app):
        app.state.ag_ui._stream("run", "do research")
        await until(lambda: len(worker.calls) == len(parent.calls) == 2)
        [job] = await app.state.workers.list_jobs()

    resumed = ScriptedModel([reply("report ready")])
    chat = ScriptedModel([reply("delivered")])
    app = app_for(tmp_path, chat, sandbox=sandbox, worker=resumed)
    async with app.router.lifespan_context(app):
        await app.state.workers.start()
        await until(lambda: chat.calls and not app.state.session.snapshot().busy)
        [done] = await app.state.workers.list_jobs()
        assert (done.job_id, done.status) == (job.job_id, "completed"), done.result_summary
        assert len(resumed.calls) == len(chat.calls) == 1
        assert "saved progress" in str(resumed.calls[0])
        assert "report ready" in chat.calls[0][-1]["content"]
        assert sandbox.commands == ["read"]


@pytest.mark.anyio
@pytest.mark.parametrize("decision", ["stop", "deny", "wait"])
async def test_only_unresolved_approval_returns_with_fresh_id(tmp_path, decision):
    model = ScriptedModel([reply("", [call("ask", "request_approval", {"action": "send report"})])])
    app = app_for(tmp_path, model)
    async with app.router.lifespan_context(app):
        app.state.ag_ui._stream("run", "prepare")
        await until(app.state.approvals.pending_requests)
        [old] = app.state.approvals.pending_requests()
        if decision == "stop":
            assert await app.state.session.stop_turn(old.task_id)
        if decision == "deny":
            assert app.state.approvals.resolve(old.request_id, False)

    resumed = ScriptedModel([reply("ok")])
    app = app_for(tmp_path, resumed)
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.05)
        assert not resumed.calls
        if decision == "wait":
            [new] = app.state.approvals.pending_requests()
            assert new.request_id != old.request_id
            assert new.action_summary == old.action_summary
            assert not app.state.approvals.resolve(old.request_id, True)
            assert app.state.approvals.resolve(new.request_id, True)
            await until(lambda: resumed.calls and not app.state.session.snapshot().busy)
            assert app.state.history.load()[-1]["content"] == "ok"
        else:
            assert not app.state.approvals.pending_requests()


@pytest.mark.anyio
@pytest.mark.parametrize("finished", [False, True])
async def test_crash_before_tool_result_or_after_final_reply(tmp_path, finished):
    from my_agents.events import UserMessageEvent

    model = ScriptedModel([reply("checked records")])
    app = app_for(tmp_path, model)
    async with app.router.lifespan_context(app):
        event = UserMessageEvent(text="send report")
        app.state.bus.accept(event)
        app.state.bus.checkpoint(event.event_id).save(offset=0, started=True)
        history = app.state.history
        history.append(
            {"role": "user", "content": event.text},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "send", "type": "function", "function": {"name": "execute_bash", "arguments": "{}"}}
                ],
            },
        )
        if finished:
            history.append(
                {"role": "tool", "tool_call_id": "send", "content": "ok"},
                {"role": "assistant", "content": "delivered"},
            )

    app = app_for(tmp_path, model)
    async with app.router.lifespan_context(app):
        await until(lambda: not app.state.bus.checkpoint(event.event_id).data)
        messages = app.state.history.load()
        assert len(messages) == 4
        if finished:
            assert not model.calls
            assert messages[-1]["content"] == "delivered"
        else:
            assert messages[2]["content"] == "interrupted"
            assert messages[-1]["content"] == "checked records"
            assert "explicit user confirmation" in model.calls[0][0]["content"]


@pytest.mark.anyio
@pytest.mark.parametrize("published", [False, True])
async def test_completion_survives_crash_on_either_side_of_publish(tmp_path, published):
    from my_agents.agents.worker.sqlite import SQLiteJobStore
    from my_agents.events import EventBus

    store = SQLiteJobStore(tmp_path / "db")
    await store.create_job("job", "general", {"prompt": "work", "timeout_sec": None}, status="running")
    event = WorkerCompletedEvent(task_id="job", kind="general", status="completed", summary="saved")
    store.checkpoint("job").save(completion=event.model_dump())
    if published:
        await store.update_job("job", status="completed", result_summary="saved")
        bus = EventBus(tmp_path / "db")
        await bus.publish(event)
        await bus.close()
    await store.close()

    model = ScriptedModel([reply("delivered")])
    worker = ScriptedModel([])
    app = app_for(tmp_path, model, worker=worker)
    async with app.router.lifespan_context(app):
        await until(lambda: model.calls and not app.state.session.snapshot().busy)
        assert not worker.calls
        assert len(model.calls) == 1
        assert "saved" in model.calls[0][-1]["content"]
        assert (await app.state.workers.get_job("job")).status == "completed"


@pytest.mark.anyio
async def test_cua_does_not_replay_unknown_backend_result(tmp_path):
    from my_agents.execution import CuaResult

    calls = []

    async def send(action):
        calls.append(action.prompt)
        await asyncio.Event().wait()
        return CuaResult("sent")

    model = ScriptedModel([reply("stopped")])
    app = app_for(tmp_path, model, cua_driver_bin="/unused")
    app.state.cua_runner.backend = send
    async with app.router.lifespan_context(app):
        job = await app.state.workers.submit("cua", "send", timeout_sec=60)
        await until(app.state.approvals.pending_requests)
        [request] = app.state.approvals.pending_requests()
        assert app.state.approvals.resolve(request.request_id, True)
        await until(lambda: calls)

    app = app_for(tmp_path, model, cua_driver_bin="/unused")
    app.state.cua_runner.backend = send
    async with app.router.lifespan_context(app):
        await until(app.state.approvals.pending_requests)
        [request] = app.state.approvals.pending_requests()
        assert request.task_id == job.job_id
        assert "outcome unknown" in request.action_summary
        assert app.state.approvals.resolve(request.request_id, False)
        await until(lambda: model.calls and not app.state.session.snapshot().busy)
        assert calls == ["send"]
        assert (await app.state.workers.get_job(job.job_id)).status == "failed"
        assert not model.respond.call_args.kwargs["tools"]


@pytest.mark.anyio
async def test_accepted_turn_survives_shutdown_before_first_task_step(tmp_path):
    model = ScriptedModel([reply("recovered")])
    app = app_for(tmp_path, model)
    async with app.router.lifespan_context(app):
        app.state.ag_ui._stream("run", "accepted")
        await app.state.ag_ui.close()
    assert not model.calls

    app = app_for(tmp_path, model)
    async with app.router.lifespan_context(app):
        await until(lambda: model.calls and not app.state.session.snapshot().busy)
        assert [m["content"] for m in app.state.history.load()] == ["accepted", "recovered"]


@pytest.mark.anyio
async def test_failed_worker_notifies_chat_before_followup_and_survives_stop(tmp_path):
    parent = ScriptedModel()
    entered = asyncio.Event()

    async def wait_for_stop(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    parent.respond.side_effect = wait_for_stop
    worker = ScriptedModel([TimeoutError("private provider details")])
    app = app_for(tmp_path, parent, worker=worker)
    async with app.router.lifespan_context(app), asyncio.timeout(5):
        job = await app.state.workers.submit("general", "fixture")
        await entered.wait()
        session = app.state.session
        [(_, notice)] = list(session.visible_messages())
        assert notice["role"] == "assistant"
        assert job.job_id in notice["content"]
        assert "タイムアウト" in notice["content"]
        assert "private provider details" not in str(parent.calls)
        assert notice["content"] in str(parent.calls[0])
        assert await session.stop_turn(session.snapshot().active_turn_id)

    restarted = ScriptedModel()
    app = app_for(tmp_path, restarted)
    async with app.router.lifespan_context(app):
        assert list(app.state.session.visible_messages()) == [(0, notice)]
        assert not restarted.calls
