import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import UUID, uuid4

from tools.mcp_location_fixture import (
    LOCATION_AUTHORIZATION,
    LocationEvents,
    location_fixture,
    send_webhook,
)


def emit(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_until[T](description: str, probe: Callable[[], T | None]) -> T:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        value = probe()
        if value is not None:
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {description}")


def completion(
    body: dict[str, object],
    name: str | None = None,
    arguments: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "id": f"chatcmpl-{uuid4()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop" if name is None else "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Done." if name is None else None,
                    "tool_calls": []
                    if name is None
                    else [
                        {
                            "id": f"call-{uuid4()}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


_SECOND_PURPOSE = "River boats seat two; checking whether groups can take turns."
_HAIL = "Hey, can you hear me?"
_CORRECTION = "Actually there are four of us."
_ADVICE = "All four can ride the river boats by taking turns."
_OUTSIDE_MEMORY = "Outside the memory directory."


def mock_handler(
    heartbeat: threading.Event,
    *,
    observe_only: bool = False,
    alternative_seen: threading.Event | None = None,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            assert self.path == "/v1/chat/completions", self.path
            prompt = "\n".join(
                message["content"]
                for message in body["messages"]
                if isinstance(message.get("content"), str)
            )
            stimulus = prompt.rsplit("Current stimulus:", maxsplit=1)[-1]
            function = next(
                (
                    tool["function"]
                    for tool in body["tools"]
                    if "speech" in tool["function"]["parameters"].get("properties", {})
                ),
                None,
            )
            status = 200
            if function is None:
                assert '"kind": "heartbeat"' not in stimulus
                if '"Hill tram"' in stimulus:
                    assert "What you said:" not in stimulus
                    assert alternative_seen is not None
                    alternative_seen.set()
                if "reject memory" in prompt:
                    result = completion(
                        body,
                        "edit_file",
                        {
                            "path": "MEMORY.md",
                            "old_text": "Missing passage",
                            "new_text": "Unexpected edit",
                        },
                    )
                elif "remember this" in prompt and not any(
                    msg["role"] == "tool" for msg in body["messages"]
                ):
                    result = completion(
                        body,
                        "edit_file",
                        {
                            "path": "MEMORY.md",
                            "old_text": "# MEMORY",
                            "new_text": "# MEMORY\n\nPrefers hojicha.",
                        },
                    )
                else:
                    result = completion(body)
            elif '"kind": "heartbeat"' in stimulus:
                assert "private opportunity for introspection" in prompt
                assert {
                    "read_file",
                    "write_file",
                    "edit_file",
                    "run_command",
                    "search_records",
                } <= {tool["function"]["name"] for tool in body["tools"]}
                if observe_only or any(
                    msg["role"] == "tool" for msg in body["messages"]
                ):
                    heartbeat.set()
                    result = completion(body, function["name"], {})
                else:
                    result = completion(
                        body,
                        "edit_file",
                        {
                            "path": "MEMORY.md",
                            "old_text": "# MEMORY",
                            "new_text": "# MEMORY\n\nReflected during startup.",
                        },
                    )
            elif observe_only:
                result = completion(body, function["name"], {})
            else:
                if any(msg["role"] == "tool" for msg in body["messages"]) and (
                    '"kind": "observation"' in stimulus
                    or '"seats_per_boat": 2' in stimulus
                    or _CORRECTION in stimulus
                ):
                    result = completion(body, function["name"], {})
                elif '"kind": "observation"' in stimulus or (
                    '"seats_per_boat": 2' in stimulus or _CORRECTION in stimulus
                ):
                    if '"kind": "observation"' in stimulus:
                        assert "35.2" in stimulus
                        assert '"party_size": 2' in stimulus
                    tools = {item["function"]["name"] for item in body["tools"]}
                    assert {"read_file", "mcp1_read_file", "mcp2_read_file"} <= tools
                    prefix = "mcp2" if _CORRECTION in stimulus else "mcp1"
                    tool = next(
                        item["function"]
                        for item in body["tools"]
                        if item["function"]["name"] == f"{prefix}_movement_history"
                    )
                    assert "my_agents_purpose" in tool["parameters"]["properties"]
                    purpose = (
                        _SECOND_PURPOSE
                        if '"seats_per_boat": 2' in stimulus
                        else "Looking up attractions for four."
                        if _CORRECTION in stimulus
                        else "Looking up attractions for two."
                    )
                    result = completion(
                        body, tool["name"], {"my_agents_purpose": purpose}
                    )
                elif _HAIL in stimulus:
                    active = prompt.partition("Active work:\n")[2].partition(
                        "Recent records:"
                    )[0]
                    assert _SECOND_PURPOSE in active
                    assert '"seats_per_boat": 2' in prompt
                    result = completion(
                        body,
                        function["name"],
                        {
                            "speech": "I hear you. Checking if we can take turns.",
                            "reaction": "👍",
                        },
                    )
                elif '"rotation_allowed": true' in stimulus:
                    assert _CORRECTION in prompt
                    result = completion(body, function["name"], {"speech": _ADVICE})
                elif '"Hill tram"' in stimulus:
                    history = prompt.partition("Recent records:\n")[2].partition(
                        "Current stimulus:"
                    )[0]
                    assert _CORRECTION in history
                    assert _ADVICE in history
                    assert '"kind": "user"' not in history.split(_ADVICE)[-1]
                    result = completion(body, function["name"], {})
                elif "read outside memory" in stimulus:
                    if _OUTSIDE_MEMORY in prompt:
                        result = completion(
                            body, function["name"], {"speech": _OUTSIDE_MEMORY}
                        )
                    else:
                        result = completion(
                            body, "read_file", {"path": "../outside.md"}
                        )
                elif "run shell" in stimulus:
                    if "shell-ok:mock-secret-key" not in prompt:
                        result = completion(
                            body,
                            "run_command",
                            {"command": 'printf "shell-ok:%s" "$LLM_API_KEY"'},
                        )
                    else:
                        result = completion(
                            body,
                            function["name"],
                            {"speech": "shell-ok:mock-secret-key"},
                        )
                elif "fail decision" in stimulus:
                    status = 500
                    result = {"error": {"message": "mock failure mock-secret-key"}}
                elif "remember this" in stimulus:
                    result = completion(
                        body, function["name"], {"speech": "I will remember."}
                    )
                elif "reject memory" in stimulus:
                    assert "Prefers hojicha." in prompt
                    result = completion(
                        body, function["name"], {"speech": "Reply persisted."}
                    )
                else:
                    assert "location.recorded" in prompt
                    result = completion(
                        body,
                        function["name"],
                        {"speech": "I heard the correction.", "reaction": "👍"},
                    )
            payload = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    return Handler


def server_env(
    root: Path,
    port: int,
    llm_port: int,
    extra: Mapping[str, str],
    ambient: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if ambient is None else ambient
    return {
        key: source[key]
        for key in ("PATH", "LANG", "LC_ALL", "TMPDIR", "SystemRoot")
        if key in source
    } | {
        "HOME": str(root),
        "XDG_STATE_HOME": str(root),
        "PYTHONUNBUFFERED": "1",
        "LLM_MODEL": "mock-model",
        "LLM_BASE_URL": f"http://127.0.0.1:{llm_port}/v1",
        "LLM_API_KEY": "mock-secret-key",
        "LLM_MAX_RETRIES": "0",
        "DATA_DIR": str(root),
        "LOG_PATH": str(root / "app.jsonl"),
        "WEB_DIST_DIR": str(root / "no-web-dist"),
        "SERVER_HOST": "127.0.0.1",
        "SERVER_PORT": str(port),
        **extra,
    }


def request(
    port: int, method: str, path: str, body: object | None = None
) -> tuple[int, object]:
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as connection:
        connection.request(
            method,
            path,
            body=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, json.loads(response.read())


def submit(port: int, message: str) -> str:
    status, payload = request(port, "POST", "/chat", {"message": message})
    assert status == 202, payload
    assert isinstance(payload, dict)
    message_id = str(payload["message_id"])
    assert UUID(message_id).version == 7
    emit(f"POST /chat {message!r} -> {status} {payload}")
    return message_id


def timeline(port: int) -> list[dict[str, object]]:
    status, payload = request(port, "GET", "/timeline")
    assert status == 200, payload
    assert isinstance(payload, dict)
    return payload["items"]


def find_item(
    port: int, kind: str, content: str | None = None
) -> dict[str, object] | None:
    return next(
        (
            item
            for item in timeline(port)
            if item["kind"] == kind and (content is None or item["content"] == content)
        ),
        None,
    )


def check_replay(port: int, cursor: str, expected: dict[str, object]) -> None:
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        conn.request("GET", "/stream", headers={"Last-Event-ID": cursor})
        response = conn.getresponse()
        assert response.status == 200
        assert response.headers["Content-Type"].startswith("text/event-stream")
        while True:
            line = response.readline()
            assert line, "SSE closed before replay"
            if line.startswith(b"data:") and json.loads(line[5:]) == expected:
                break
    emit(f"GET /stream Last-Event-ID={cursor} -> replayed {expected}")


def drive(
    port: int,
    root: Path,
    heartbeat: threading.Event,
    tool_started: threading.Event,
    extension: LocationEvents,
    release: threading.Event,
    alternative_release: threading.Event,
    alternative_seen: threading.Event,
) -> None:
    assert heartbeat.wait(timeout=15), "startup heartbeat did not reach the model"
    memory = root / "memory" / "MEMORY.md"
    assert "Reflected during startup." in memory.read_text()
    assert timeline(port) == []
    emit("Startup HEARTBEAT updated memory without adding a turn")

    status, payload = request(port, "POST", "/chat", {})
    assert (status, payload) == (422, {"error": "message_required"})
    assert request(port, "GET", "/stream?since=bad") == (
        400,
        {"error": "invalid_since"},
    )
    assert request(port, "GET", "/")[0] == 404

    delivery = extension.subscribed.get(timeout=15)
    event = {
        "eventId": "sample-location",
        "name": "location.recorded",
        "timestamp": datetime.now(UTC).isoformat(),
        "data": {"tid": "IP", "latitude": 35.2, "party_size": 2},
    }
    invalid, _ = send_webhook(port, delivery, "sample-location", event, tamper=True)
    assert invalid == 401

    def send() -> int | None:
        status, _ = send_webhook(port, delivery, "sample-location", event)
        return None if status == 503 else status

    assert wait_until("signed MCP webhook", send) == 204
    assert send_webhook(port, delivery, "sample-location", event)[0] == 410
    emit("MCP Events webhook: tampered 401, signed 204, duplicate 410")
    assert tool_started.wait(timeout=15), "character did not call MCP movement history"

    cursor = submit(port, _HAIL)
    reply = wait_until(
        "reply while the MCP tool is blocked",
        lambda: find_item(port, "turn", "I hear you. Checking if we can take turns."),
    )
    wait_until("reaction", lambda: find_item(port, "reaction", "👍"))
    assert any(item["item_id"] == cursor for item in timeline(port))
    check_replay(port, cursor, reply)
    submit(port, _CORRECTION)
    release.set()
    result = wait_until(
        "advice from the rotation result", lambda: find_item(port, "turn", _ADVICE)
    )
    assert result["origin"] == "proactive"
    alternative_release.set()
    assert alternative_seen.wait(timeout=15), (
        "alternative decision did not see the committed advice"
    )
    assert timeline(port)[-1]["content"] == _ADVICE
    emit(
        "MCP conversation: first result, follow-up purpose, hail, correction, committed advice, silent alternative"
    )

    submit(port, "remember this")
    wait_until(
        "Markdown update",
        lambda: True if "Prefers hojicha." in memory.read_text() else None,
    )
    emit("MEMORY.md persisted 'Prefers hojicha.'")

    submit(port, "reject memory")
    reply = wait_until(
        "reply before memory failure",
        lambda: find_item(port, "turn", "Reply persisted."),
    )
    error = wait_until("memory update failure", lambda: find_item(port, "error"))
    assert reply in timeline(port)
    emit(f"Memory update failed after reply: {error}")

    submit(port, "fail decision")
    wait_until(
        "decision failure",
        lambda: next(
            (
                item
                for item in timeline(port)
                if item["kind"] == "error" and item != error
            ),
            None,
        ),
    )
    assert find_item(port, "turn", "fail decision") is not None
    log = (root / "app.jsonl").read_text()
    assert "character_decision_failed" in log
    assert "memory_update_failed" in log
    assert "mock-secret-key" not in log
    emit(
        "Model failure recorded, original message preserved, and token absent from logs"
    )

    outside = root / "outside.md"
    outside.write_text(_OUTSIDE_MEMORY, encoding="utf-8")
    errors_before = [item for item in timeline(port) if item["kind"] == "error"]
    submit(port, "read outside memory")
    wait_until(
        "outside memory read",
        lambda: find_item(port, "turn", _OUTSIDE_MEMORY),
    )
    assert [item for item in timeline(port) if item["kind"] == "error"] == errors_before
    emit("The character read a file outside the memory directory")

    submit(port, "run shell")
    wait_until(
        "built-in shell command",
        lambda: find_item(port, "turn", "shell-ok:mock-secret-key"),
    )
    assert "mock-secret-key" not in (root / "app.jsonl").read_text()
    emit("The character ran a built-in shell command with the secret kept out of logs")


def run(root: Path) -> None:
    heartbeat = threading.Event()
    tool_started = threading.Event()
    release = threading.Event()
    alternative_release = threading.Event()
    alternative_seen = threading.Event()
    port = free_port()
    with (
        location_fixture(
            root, port, tool_started, release, alternative_release=alternative_release
        ) as (
            mcp_port,
            extension,
            cert,
        ),
        ThreadingHTTPServer(
            ("127.0.0.1", 0), mock_handler(heartbeat, alternative_seen=alternative_seen)
        ) as mock,
    ):
        worker = threading.Thread(target=mock.serve_forever, daemon=True)
        worker.start()
        try:
            mcp = {
                "location": {
                    "url": f"https://127.0.0.1:{mcp_port}/mcp",
                    "headers": {"Authorization": LOCATION_AUTHORIZATION},
                    "events": {
                        "name": "location.recorded",
                        "arguments": {"tid": "IP"},
                        "callback_url": "https://agent.example/mcp/webhooks/location",
                    },
                },
                "場所の別名": {
                    "url": f"https://127.0.0.1:{mcp_port}/mcp",
                    "headers": {"Authorization": LOCATION_AUTHORIZATION},
                },
            }
            env = server_env(
                root,
                port,
                int(mock.server_address[1]),
                {"MCP_SERVERS_JSON": json.dumps(mcp), "SSL_CERT_FILE": str(cert)},
            )
            transcript = root / "server.log"
            command = Path(sys.executable).with_name("my-agents")
            with (
                transcript.open("wb") as output,
                subprocess.Popen(
                    [str(command)],
                    cwd=root,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                ) as process,
            ):
                try:

                    def health() -> object | None:
                        assert process.poll() is None, transcript.read_text()
                        try:
                            return request(port, "GET", "/health")[1]
                        except OSError:
                            return None

                    payload = wait_until("server health", health)
                    assert payload == {"status": "ok", "service": "my-agents"}, payload
                    assert (
                        f"my-agents listening on http://127.0.0.1:{port}"
                        in transcript.read_text()
                    )
                    emit(f"GET /health -> {payload}")
                    drive(
                        port,
                        root,
                        heartbeat,
                        tool_started,
                        extension,
                        release,
                        alternative_release,
                        alternative_seen,
                    )
                except AssertionError, OSError, ValueError:
                    emit(transcript.read_text())
                    emit(
                        (root / "app.jsonl").read_text()
                        if (root / "app.jsonl").exists()
                        else ""
                    )
                    raise
                finally:
                    release.set()
                    alternative_release.set()
                    if process.poll() is None:
                        process.send_signal(signal.SIGINT)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                assert process.returncode == 0, transcript.read_text()
                emit("SIGINT -> exit 0")
        finally:
            mock.shutdown()
            worker.join()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="verify-my-agents-") as raw:
        run(Path(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
