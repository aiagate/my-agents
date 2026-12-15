"""Public requests use the checked socket path, never the browser network stack."""

import asyncio
import socket
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession

from my_agents.execution.models import CuaAction
from my_agents.execution.public_web import BrowserError, Declined, Page, Reader, check_url, request


@pytest.mark.anyio
@pytest.mark.parametrize(
    "host", ["127.0.0.1", "[::1]", "[::ffff:127.0.0.1]", "10.0.0.1", "169.254.169.254", "100.64.0.1"]
)
async def test_no_connection_to_internal_address(host, mocker):
    connect = mocker.patch.object(asyncio.get_running_loop(), "sock_connect")
    with pytest.raises(BrowserError, match="public Internet"):
        await request(f"http://{host}/", None)
    connect.assert_not_called()


@pytest.mark.anyio
async def test_redirect_dns_is_checked_at_socket_creation(mocker):
    loop = asyncio.get_running_loop()
    connect = mocker.patch.object(loop, "sock_connect")
    resolve = mocker.patch.object(
        loop,
        "getaddrinfo",
        return_value=[(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("192.168.1.2", 80))],
    )

    async def redirected(url, data):
        if url == "https://example.org/":
            return "http://public.example/", ""
        return await request(url, data)

    mocker.patch("my_agents.execution.public_web.request", side_effect=redirected)
    async with Reader(CuaAction("job", "read"), None) as reader:
        with pytest.raises(BrowserError, match="public Internet"):
            await reader.load("https://example.org/")
    resolve.assert_awaited_once()
    connect.assert_not_called()


@pytest.mark.parametrize("url", ["file:///tmp/x", "https://a:b@example.org", "https://example.org/?token=xxx"])
def test_unsafe_url_rejected(url):
    with pytest.raises(BrowserError):
        check_url(url)


@pytest.mark.anyio
async def test_anonymous_cross_site_read_strips_active_content_and_values(mocker):
    gate = AsyncMock()
    outbound = mocker.patch(
        "my_agents.execution.public_web.request",
        side_effect=[
            (
                None,
                """<script>fetch('http://localhost/')</script><style>body{background:url(//localhost)}</style>
        <iframe src="http://localhost"></iframe><img src="http://localhost/x">
        <input value="private"><form><input type=password value=private></form>
        <meta http-equiv="refresh" content="0;url=http://localhost">
        <p>API key: private</p><a href="https://other.example/">News</a>""",
            ),
            (None, "Public result"),
        ],
    )
    async with Reader(CuaAction("job", "read"), gate) as reader, ClientSession() as client:
        url = await reader.load("https://example.org/")
        async with client.get(url) as response:
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]
            text = await response.text()
            assert "News" in text and "private" not in text and "localhost" not in text
        await reader.load(reader.page.links["News"][0])
        assert "Public result" in reader.page.html
        async with client.get(url) as stale:
            assert stale.status == 404
    assert outbound.await_count == 2
    gate.request.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("post", [True, False])
async def test_decline_before_mutation_or_uncertain_get(mocker, post):
    gate = AsyncMock()
    gate.request.return_value = False
    send = mocker.patch("my_agents.execution.public_web.request")
    click = AsyncMock()
    async with Reader(CuaAction("job", "task"), gate) as reader:
        reader.values["message"] = "demo"
        with pytest.raises(Declined):
            await reader.load("https://example.org/update?id=1", submit=click if post else None)
    gate.request.assert_awaited_once()
    assert "https://example.org/update?id=1" in gate.request.await_args.args[0].prompt
    click.assert_not_called()
    send.assert_not_called()


def test_hidden_and_authenticated_fields_never_replayed():
    page = Page("https://example.org/")
    page.render("<form method=post><input name=csrf type=hidden value=private><button>Send</button></form>")
    assert not page.submit and "private" not in page.html
