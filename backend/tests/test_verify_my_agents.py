from pathlib import Path

from tools.e2e_event_chat import server_env


def test_e2e_server_env_ignores_ambient_settings() -> None:
    root = Path("/tmp/verify-my-agents-test")
    env = server_env(
        root,
        18123,
        18234,
        {"MCP_SERVERS_JSON": '{"mock":{}}'},
        ambient={
            "PATH": "/usr/bin",
            "DATA_DIR": "/ambient",
            "LOG_PATH": "/ambient/leak.jsonl",
            "SERVER_HOST": "0.0.0.0",
            "SERVER_PORT": "8080",
            "LLM_BASE_URL": "http://ambient.example/v1",
            "HEARTBEAT_INTERVAL_SECONDS": "1",
            "MCP_SERVERS_JSON": '{"ambient":{}}',
            "WEB_DIST_DIR": "/ambient/dist",
        },
    )
    assert env["DATA_DIR"] == str(root)
    assert env["LOG_PATH"] == str(root / "app.jsonl")
    assert env["WEB_DIST_DIR"] == str(root / "no-web-dist")
    assert env["SERVER_HOST"] == "127.0.0.1"
    assert env["SERVER_PORT"] == "18123"
    assert env["LLM_BASE_URL"] == "http://127.0.0.1:18234/v1"
    assert env["MCP_SERVERS_JSON"] == '{"mock":{}}'
    assert env["PATH"] == "/usr/bin"
    assert "HEARTBEAT_INTERVAL_SECONDS" not in env
