from my_agents.core.types import SecretStr, redact_secrets


def test_redact_secrets_masks_tokens_and_url_credentials() -> None:
    raw = "key=sk-12345 url=https://alice:topsecret@example.com/v1 empty="
    redacted = redact_secrets(
        raw,
        (SecretStr(""), SecretStr("sk-12345"), SecretStr("topsecret")),
    )
    assert "sk-12345" not in redacted
    assert "topsecret" not in redacted
    assert "https://***@example.com/v1" in redacted
    assert "key=***" in redacted


def test_redact_secrets_deduplicates_sorts_and_handles_any_scheme() -> None:
    raw = (
        "long=supersecretvalue short=secret "
        "one=postgres://u:p@db/x two=https://user:p@ss@host/x "
        "three=https://host/path"
    )
    redacted = redact_secrets(
        raw,
        (
            SecretStr("secret"),
            SecretStr("supersecretvalue"),
            SecretStr("secret"),
            SecretStr(""),
        ),
    )
    assert "supersecretvalue" not in redacted
    assert "secretvalue" not in redacted
    assert redacted.count("***") == 4
    assert "postgres://***@db/x" in redacted
    assert "https://***@host/x" in redacted
    assert "https://host/path" in redacted


def test_all_exports_sorted_and_public() -> None:
    module = __import__("my_agents.core.types", fromlist=["__all__"])
    exported = module.__all__
    assert exported == sorted(exported)
    assert len(set(exported)) == len(exported)
    assert "SecretStr" in exported
    assert "CharacterPersona" not in exported
    assert "DEFAULT_PERSONA" not in exported
    assert "MemoryBlocks" not in exported
    assert "ProactiveNotice" in exported
    assert "PushPayload" not in exported
    assert "PushSubscription" not in exported
    assert all(not name.startswith("_") for name in exported)
    for name in exported:
        assert hasattr(module, name), name
