from pathlib import Path

from tools.e2e_event_chat import server_env


def test_e2e_server_env_ignores_ambient_and_pins_test_paths() -> None:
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
            "PERSONA_PATH": "/ambient/persona.json",
            "RECENT_MESSAGES_LIMIT": "5",
            "SERVER_HOST": "0.0.0.0",
            "SERVER_PORT": "8080",
            "LLM_MODEL": "ambient-model",
            "LLM_BASE_URL": "http://ambient.example/v1",
            "LLM_TIMEOUT_SECONDS": "1",
            "LLM_MAX_RETRIES": "0",
            "EMBEDDING_MODEL": "ambient-embedding",
            "EMBEDDING_BASE_URL": "http://ambient.example/v1",
            "EMBEDDING_API_KEY": "ambient-embedding-secret",
            "TIMEZONE": "UTC",
            "EVENT_MAX_CONCURRENCY": "1",
            "PROMPT_TIMEZONE": "UTC",
            "CONTEXT_INPUT_BUDGET_TOKENS": "1",
            "COMPACTION_TRIGGER_TOKENS": "1",
            "RECALL_TOKEN_BUDGET": "1",
            "CORE_MEMORY_MAX_CHARS": "1",
            "PROACTIVE_QUIET_HOURS_START_UTC": "1",
            "PROACTIVE_QUIET_HOURS_END_UTC": "1",
            "MCP_SERVERS_JSON": '{"ambient":{}}',
            "WEB_DIST_DIR": "/ambient/dist",
            "KEEP_ME": "1",
        },
    )
    assert env["DATA_DIR"] == str(root)
    assert env["LOG_PATH"] == str(root / "app.jsonl")
    assert env["WEB_DIST_DIR"] == str(root / "no-web-dist")
    assert env["SERVER_HOST"] == "127.0.0.1"
    assert env["SERVER_PORT"] == "18123"
    assert env["LLM_MODEL"] == "mock-model"
    assert env["LLM_BASE_URL"] == "http://127.0.0.1:18234/v1"
    assert env["LLM_TIMEOUT_SECONDS"] == "60"
    assert env["LLM_MAX_RETRIES"] == "2"
    assert env["EMBEDDING_MODEL"] == "mock-embedding"
    assert env["EMBEDDING_BASE_URL"] == "http://127.0.0.1:18234/v1"
    assert env["EMBEDDING_API_KEY"] == "mock-embedding-secret"
    assert env["TIMEZONE"] == "Asia/Tokyo"
    assert env["EVENT_MAX_CONCURRENCY"] == "4"
    assert env["CONTEXT_INPUT_BUDGET_TOKENS"] == "16000"
    assert env["COMPACTION_TRIGGER_TOKENS"] == "6000"
    assert env["RECALL_TOKEN_BUDGET"] == "1500"
    assert env["CORE_MEMORY_MAX_CHARS"] == "4096"
    assert env["PROACTIVE_QUIET_HOURS_START"] == "0"
    assert env["PROACTIVE_QUIET_HOURS_END"] == "0"
    assert env["MCP_SERVERS_JSON"] == '{"mock":{}}'
    assert env["KEEP_ME"] == "1"
    assert env["PATH"] == "/usr/bin"
    for retired in (
        "PERSONA_PATH",
        "RECENT_MESSAGES_LIMIT",
        "PROMPT_TIMEZONE",
        "PROACTIVE_QUIET_HOURS_START_UTC",
        "PROACTIVE_QUIET_HOURS_END_UTC",
        "DB_PATH",
        "CORS_ALLOW_ORIGINS",
        "VAPID_PUBLIC_KEY",
        "EVENT_EVAL_DELAY_MS",
    ):
        assert retired not in env, retired
