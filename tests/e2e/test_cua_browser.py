"""Exercise the real CUA worker against a loopback-only fixture with a local model."""

import os
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import BinaryImage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel as AgentTestModel

from my_agents.config import Settings
from my_agents.execution.sandbox import BashSandbox
from my_agents.main import create_app

FORM = """
    <body><script>
    document.body.innerHTML = `
    <input type="password" value="private-fixture">
    <input id="msg" aria-label="Your message">
    <select id="color" aria-label="Color"><option>Red</option><option>Blue</option></select>
    <button>Go now!</button>`;
    document.querySelector("button").onclick = () => {
        document.body.innerText = "Done " + msg.value + " " + color.value;
        document.body.insertAdjacentHTML("beforeend", '<input type="search" value="private-fixture">');
    };
    </script></body>"""


@contextmanager
def _serve(html: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html.encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/"
        try:
            yield url
        finally:
            server.shutdown()
            thread.join()


def _client(tmp_path: Path, binary: str, url: str):
    settings = Settings(
        obsidian_vault_path=tmp_path / "vault",
        workspace_path=tmp_path / "workspace",
        db_path=tmp_path / "db" / "events.db",
        dev_disposable=True,
        dev_no_external_accounts=True,
        cua_driver_bin=binary,
    )

    def respond(messages, info):
        def call(name, **kwargs):
            return ModelResponse(parts=[ToolCallPart(name, kwargs)])

        assert "private-fixture" not in str(messages)
        if not info.function_tools:
            return call(
                info.output_tools[0].name,
                authorized=True,
                risky_navigation=False,
                inputs=["DEMO"],
                selections=["Blue"],
                clicks=1,
                pointers=["hover"],
            )
        assert {tool.name for tool in info.function_tools} == {
            "get_browser_state",
            "browser_navigate",
            "browser_click",
            "browser_type",
            "browser_select",
            "browser_pointer",
        }
        for tool in info.function_tools:
            assert not {"session", "pid", "tab_id", "target_id", "x", "y"}.intersection(
                tool.parameters_json_schema["properties"]
            )
        history = [part for m in messages for part in m.parts if isinstance(part, ToolReturnPart)]
        if not history:
            return call("browser_navigate", url=url)
        if history[-1].tool_name != "get_browser_state":
            return call("get_browser_state")
        view = history[-1].content
        names = {e["name"]: e["ref"] for e in view["refs"]}
        assert "Password" not in names
        if "Done DEMO Blue" in names:
            if not any(
                isinstance(item, BinaryImage)
                for m in messages
                for p in m.parts
                if isinstance(getattr(p, "content", None), list)
                for item in p.content
            ):
                return call("get_browser_state", include_screenshot=True)
            return call(info.output_tools[0].name, status="completed", observation=view["observation"])
        if "Your message" not in names:
            return call("get_browser_state")
        done = {p.tool_name for p in history if p.content.get("status") == "ok"}
        if "browser_type" not in done:
            return call("browser_type", ref=names["Your message"], text="DEMO")
        if "browser_select" not in done:
            return call("browser_select", ref=names["Color"], label="Blue")
        if "browser_pointer" not in done:
            return call("browser_pointer", ref=names["Go now!"], action="hover")
        if "browser_click" not in done:
            return call("browser_click", ref=names["Go now!"])
        return call("get_browser_state")

    return TestClient(
        create_app(
            settings,
            llm=AgentTestModel(custom_output_text="ack", call_tools=[]),
            worker_llm=FunctionModel(respond),
            bash_sandbox=BashSandbox(settings.workspace_path),
        )
    )


def _job(client: TestClient, url: str, approve: bool):
    prompt = f"{url} type DEMO in Message, select Blue, hover and click Go, verify Done DEMO Blue"
    response = client.post("/api/jobs", json={"kind": "cua", "prompt": prompt, "timeout_sec": 30})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 30
    seen = []
    while time.monotonic() < deadline:
        if pending := client.get("/api/approvals").json():
            (request,) = pending
            summary = request["action_summary"]
            assert request["task_id"] == job_id
            assert url in summary
            assert ["browser_type", "browser_select", "browser_pointer", "browser_click", "画像"][len(seen)] in summary
            seen.append(request["request_id"])
            assert client.post(
                "/api/approvals",
                json={"request_id": request["request_id"], "approved": approve or "browser_click" not in summary},
            ).json()["resolved"]
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("failed", "completed"):
            assert job["status"] == "completed", job["result_summary"]
            assert len(seen) == (5 if approve else 4)
            return job
        time.sleep(0.05)
    pytest.fail("job did not finish")


@pytest.mark.skipif(not os.getenv("TEST_CUA_DRIVER_BIN"), reason="opt-in local Chrome smoke test")
def test_isolated_browser(tmp_path: Path, monkeypatch):
    calls = []
    direct = MCPToolset.direct_call_tool
    profile = "my-agents-test-" + uuid4().hex

    async def trace(self, name, args, **kwargs):
        calls.append((name, args))
        result = await direct(self, name, args, **kwargs)
        if name == "browser_prepare":
            assert args["profile"] == {"mode": "isolated_named", "name": profile}
            assert result["lifecycle"]["profile_persists_after_session"]
        return result

    monkeypatch.setattr(MCPToolset, "direct_call_tool", trace)
    monkeypatch.setattr("my_agents.execution.browser._PROFILE", profile)
    with _serve(FORM) as url:
        with _client(tmp_path, os.environ["TEST_CUA_DRIVER_BIN"], url) as client:
            for approve in (False, True):
                calls.clear()
                job = _job(client, url, approve)
                assert calls[-1][0] == "end_session"
                actions = [(name, args) for name, args in calls if "tab_id" in args]
                assert len({(a["session"], a["target_id"], a["tab_id"]) for _, a in actions}) == 1
                assert all(a["url"] == url for n, a in actions if n == "browser_navigate")
                if approve is False:
                    assert "stopped by user" in job["result_summary"]
                    assert not any(n == "browser_click" for n, a in actions)
                else:
                    assert any(a.get("include_screenshot") for n, a in actions)


@pytest.mark.anyio
@pytest.mark.skipif(not os.getenv("TEST_CUA_DRIVER_BIN"), reason="opt-in local Chrome smoke test")
async def test_driver_owned_profile_keeps_only_dummy_marker_across_sessions(monkeypatch):
    import asyncio

    from my_agents.execution.browser import Scope, _Tab, _transport

    marker = """<body><script>
            const db = indexedDB.open("fixture", 1);
            db.onupgradeneeded = () => db.result.createObjectStore("markers");
            db.onsuccess = () => {
                const tx = db.result.transaction("markers", "readwrite", {durability: "strict"});
                const store = tx.objectStore("markers");
                const marker = store.get("fixture");
                store.put("retained", "fixture");
                tx.oncomplete = () => { document.body.innerText = marker.result || "fresh"; };
            };
            </script></body>"""
    monkeypatch.setattr("my_agents.execution.browser._PROFILE", "my-agents-test-" + uuid4().hex)
    with _serve(marker) as url:
        for expected in ("fresh", "retained"):
            async with asyncio.timeout(30), MCPToolset(_transport(os.environ["TEST_CUA_DRIVER_BIN"])) as driver:
                scope = Scope(authorized=True, risky_navigation=False, clicks=0, inputs=[], selections=[], pointers=[])
                tab = _Tab(driver, [url], scope, "fixture", None, set(), 8000)
                try:
                    await tab.call("start_session", capture_scope="window")
                    await tab.open()
                    await tab.call("browser_navigate", url=url)
                    while True:
                        state = await tab.call(
                            "get_browser_state", snapshot_format="semantic_v2", include_screenshot=False
                        )
                        names = {e["name"] for e in state["content_refs"]}
                        if names.intersection({"fresh", "retained"}):
                            assert expected in names
                            break
                        await asyncio.sleep(0.1)
                finally:
                    await driver.direct_call_tool("end_session", {"session": tab.session})
