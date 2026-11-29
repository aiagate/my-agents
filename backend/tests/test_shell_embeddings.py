import json
from collections.abc import Callable, Coroutine

import httpx2
import pytest
from flow_res import Ok

from my_agents.core.types import AppErrorKind, SecretStr
from my_agents.shell.embeddings import OpenAIEmbeddingProvider
from my_agents.shell.settings import Settings
from tests.helpers import assert_err

_API_KEY = "sk-test-secret-123"


def _settings(**values: object) -> Settings:
    return Settings.model_validate(values)


type _Handler = Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]


def _client(handler: _Handler) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def _response_handler(text: str, *, status_code: int = 200) -> _Handler:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(status_code, text=text)

    return handler


@pytest.mark.anyio
async def test_from_settings_requires_model_and_api_key() -> None:
    assert_err(
        OpenAIEmbeddingProvider.from_settings(
            _settings(LLM_API_KEY=_API_KEY),
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="EMBEDDING_MODEL is required",
    )
    assert_err(
        OpenAIEmbeddingProvider.from_settings(
            _settings(EMBEDDING_MODEL="text-embed-3"),
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="EMBEDDING_API_KEY or LLM_API_KEY is required",
    )


@pytest.mark.anyio
async def test_from_settings_builds_provider_and_falls_back_to_llm_config() -> None:
    settings = _settings(
        EMBEDDING_MODEL="text-embed-3",
        LLM_BASE_URL="https://llm.example/v1",
        LLM_API_KEY=_API_KEY,
    )
    built = OpenAIEmbeddingProvider.from_settings(settings)

    assert isinstance(built, Ok)
    provider = built.value
    assert provider.model == "text-embed-3"
    assert settings.resolved_embedding_base_url == "https://llm.example/v1"
    await provider.aclose()


@pytest.mark.anyio
async def test_from_settings_accepts_explicit_client_and_extra_redactions() -> None:
    client = _client(_response_handler('{"data": []}'))
    settings = _settings(
        EMBEDDING_MODEL="text-embed-3",
        EMBEDDING_BASE_URL="https://embed.example/v1/",
        EMBEDDING_API_KEY=_API_KEY,
    )
    built = OpenAIEmbeddingProvider.from_settings(
        settings,
        http_client=client,
        redactions=(SecretStr("other-secret"),),
    )

    assert isinstance(built, Ok)
    provider = built.value
    assert provider.model == "text-embed-3"
    assert settings.resolved_embedding_base_url == "https://embed.example/v1/"
    await provider.aclose()
    assert client.is_closed


@pytest.mark.anyio
async def test_embed_posts_json_and_returns_vectors_sorted_by_index() -> None:
    seen: dict[str, object] = {}

    async def handler(request: httpx2.Request) -> httpx2.Response:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx2.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [3, 4]},
                    {"index": 0, "embedding": [0.5, -1.25]},
                ]
            },
        )

    client = _client(handler)
    provider = OpenAIEmbeddingProvider(
        model="text-embed-3",
        base_url="https://api.test/v1/",
        api_key=SecretStr(_API_KEY),
        http_client=client,
    )

    embedded = await provider.embed(("first", "second"))

    assert isinstance(embedded, Ok)
    assert embedded.value == ((0.5, -1.25), (3.0, 4.0))
    assert seen["url"] == "https://api.test/v1/embeddings"
    assert seen["authorization"] == f"Bearer {_API_KEY}"
    assert seen["body"] == {
        "model": "text-embed-3",
        "input": ["first", "second"],
    }
    await provider.aclose()
    assert client.is_closed


@pytest.mark.anyio
async def test_embed_skips_http_for_empty_inputs() -> None:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError(f"unexpected request: {request.url}")

    client = _client(handler)
    provider = OpenAIEmbeddingProvider(
        model="text-embed-3",
        base_url="https://api.test/v1",
        api_key=SecretStr(_API_KEY),
        http_client=client,
    )

    embedded = await provider.embed(())

    assert isinstance(embedded, Ok)
    assert embedded.value == ()
    await provider.aclose()


@pytest.mark.anyio
async def test_embed_redacts_http_status_and_transport_failures() -> None:
    async def status_handler(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(500, text=f"upstream failed for {_API_KEY}")

    status_client = _client(status_handler)
    built = OpenAIEmbeddingProvider.from_settings(
        _settings(
            EMBEDDING_MODEL="text-embed-3",
            EMBEDDING_BASE_URL="https://api.test/v1",
            EMBEDDING_API_KEY=_API_KEY,
        ),
        http_client=status_client,
    )
    assert isinstance(built, Ok)
    status_provider = built.value
    status_error = assert_err(
        await status_provider.embed(("hello",)),
        kind=AppErrorKind.LLM,
        message_contains="HTTP 500",
    )
    assert "***" in status_error.message
    assert _API_KEY not in status_error.message
    await status_provider.aclose()

    async def transport_handler(request: httpx2.Request) -> httpx2.Response:
        del request
        raise httpx2.ConnectError(f"cannot connect with {_API_KEY}")

    transport_client = _client(transport_handler)
    built_transport = OpenAIEmbeddingProvider.from_settings(
        _settings(
            EMBEDDING_MODEL="text-embed-3",
            EMBEDDING_BASE_URL="https://api.test/v1",
            EMBEDDING_API_KEY=_API_KEY,
        ),
        http_client=transport_client,
    )
    assert isinstance(built_transport, Ok)
    transport_provider = built_transport.value
    transport_error = assert_err(
        await transport_provider.embed(("hello",)),
        kind=AppErrorKind.LLM,
        message_contains="ConnectError",
    )
    assert "***" in transport_error.message
    assert _API_KEY not in transport_error.message
    await transport_provider.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "inputs", "message"),
    [
        ("not-json", ("one", "two"), "not valid JSON data"),
        ("{}", ("one", "two"), "not valid JSON data"),
        ('{"data": 5}', ("one", "two"), "not valid JSON data"),
        (
            '{"data": [{"index": 0, "embedding": [1.0]}]}',
            ("one", "two"),
            "returned 1 vectors",
        ),
        ('{"data": [{"embedding": [1.0]}]}', ("one",), "not valid JSON data"),
        (
            '{"data": [{"index": "0", "embedding": [1.0]}]}',
            ("one",),
            "not valid JSON data",
        ),
        ('{"data": [{"index": 0, "embedding": []}]}', ("one",), "empty vector"),
        (
            '{"data": [{"index": 0, "embedding": ["1.5"]}]}',
            ("one",),
            "not valid JSON data",
        ),
        (
            '{"data": [{"index": 0, "embedding": [true]}]}',
            ("one",),
            "not valid JSON data",
        ),
        (
            '{"data": [{"index": 0, "embedding": [NaN]}]}',
            ("one",),
            "not valid JSON data",
        ),
        (
            '{"data": [{"index": 0, "embedding": [1.0]}, '
            '{"index": 1, "embedding": [1.0, 2.0, 3.0]}]}',
            ("one", "two"),
            "mismatched dimensions",
        ),
        (
            '{"data": [{"index": 0, "embedding": [1.0]}, '
            '{"index": 0, "embedding": [1.0]}]}',
            ("one", "two"),
            "indices must cover 0..N-1 without duplicates",
        ),
        (
            '{"data": [{"index": 1, "embedding": [1.0]}, '
            '{"index": 2, "embedding": [1.0]}]}',
            ("one", "two"),
            "indices must cover 0..N-1 without duplicates",
        ),
    ],
)
async def test_embed_rejects_invalid_payloads(
    payload: str, inputs: tuple[str, ...], message: str
) -> None:
    client = _client(_response_handler(payload))
    provider = OpenAIEmbeddingProvider(
        model="text-embed-3",
        base_url="https://api.test/v1",
        api_key=SecretStr(_API_KEY),
        http_client=client,
    )

    assert_err(
        await provider.embed(inputs),
        kind=AppErrorKind.LLM,
        message_contains=message,
    )
    await provider.aclose()


@pytest.mark.anyio
async def test_embed_accepts_integer_and_float_embedding_values() -> None:
    client = _client(
        _response_handler('{"data": [{"index": 0, "embedding": [2, 0.25, -0.0]}]}')
    )
    provider = OpenAIEmbeddingProvider(
        model="text-embed-3",
        base_url="https://api.test/v1",
        api_key=SecretStr(_API_KEY),
        http_client=client,
    )

    embedded = await provider.embed(("one",))

    assert isinstance(embedded, Ok)
    assert embedded.value == ((2.0, 0.25, -0.0),)
    await provider.aclose()
