import asyncio
import json
import socket
from collections.abc import Generator, Mapping
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from ipaddress import IPv4Address
from pathlib import Path
from queue import Queue
from threading import Event, Thread

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastmcp.server import FastMCP
from fastmcp.server.auth import StaticTokenVerifier
from fastmcp.server.extensions import MethodBinding, ServerExtension
from mcp.types import RequestParams
from pydantic import HttpUrl, JsonValue, SecretStr
from standardwebhooks.webhooks import Webhook
from uvicorn import Config, Server

_EXTENSION = "io.modelcontextprotocol/events"
_EVENT = "location.recorded"
_SUBSCRIPTION_ID = "sub_location"
LOCATION_AUTHORIZATION = "Bearer fixture-mcp-key"


class Delivery(RequestParams):
    mode: str
    url: HttpUrl
    secret: SecretStr


class Subscribe(RequestParams):
    name: str
    arguments: dict[str, JsonValue]
    delivery: Delivery
    cursor: str | None = None


def send_webhook(
    port: int,
    delivery: Delivery,
    message_id: str,
    data: Mapping[str, object],
    *,
    tamper: bool = False,
) -> tuple[int, bytes]:
    now = datetime.now(UTC)
    body = json.dumps(dict(data)).encode()
    signature = Webhook(delivery.secret.get_secret_value()).sign(message_id, now, body)
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as connection:
        connection.request(
            "POST",
            delivery.url.path or "/",
            body=body + b" " if tamper else body,
            headers={
                "content-type": "application/json",
                "x-mcp-subscription-id": _SUBSCRIPTION_ID,
                "webhook-id": message_id,
                "webhook-timestamp": str(int(now.timestamp())),
                "webhook-signature": signature,
            },
        )
        response = connection.getresponse()
        return response.status, response.read()


class LocationEvents(ServerExtension):
    identifier = _EXTENSION

    def __init__(self, callback_port: int) -> None:
        self.callback_port = callback_port
        self.subscribed: Queue[Delivery] = Queue()

    def methods(self) -> tuple[MethodBinding, ...]:
        return (
            MethodBinding("events/list", RequestParams, self.list_events),
            MethodBinding("events/subscribe", Subscribe, self.subscribe),
        )

    async def list_events(
        self, _context: object, _params: RequestParams
    ) -> dict[str, JsonValue]:
        return {
            "resultType": "complete",
            "events": [
                {
                    "name": _EVENT,
                    "delivery": ["webhook"],
                    "inputSchema": {
                        "type": "object",
                        "properties": {"tid": {"type": "string"}},
                    },
                    "payloadSchema": {"type": "object"},
                }
            ],
        }

    async def subscribe(
        self, _context: object, params: Subscribe
    ) -> dict[str, JsonValue]:
        assert params.name == _EVENT
        assert params.arguments == {"tid": "IP"}
        assert params.delivery.mode == "webhook"
        status, body = await asyncio.to_thread(
            send_webhook,
            self.callback_port,
            params.delivery,
            "verify-location",
            {"type": "verification", "challenge": "location-check"},
        )
        assert status == 200, body
        assert json.loads(body) == {"challenge": "location-check"}
        self.subscribed.put(params.delivery)
        return {
            "resultType": "complete",
            "id": _SUBSCRIPTION_ID,
            "refreshBefore": "2099-01-01T00:00:00Z",
            "cursor": None,
            "truncated": False,
        }


def issue_fixture_certificate(root: Path) -> tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(IPv4Address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path = root / "mock-mcp-cert.pem"
    key_path = root / "mock-mcp-key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert_path, key_path


@contextmanager
def location_fixture(
    root: Path,
    callback_port: int,
    started: Event,
    release: Event,
    *,
    extension: LocationEvents | None = None,
    alternative_release: Event | None = None,
) -> Generator[tuple[int, LocationEvents, Path]]:
    extension = extension or LocationEvents(callback_port)
    verifier = StaticTokenVerifier(
        {LOCATION_AUTHORIZATION.removeprefix("Bearer "): {"client_id": "my-agents"}}
    )
    mcp = FastMCP("mock-location", auth=verifier)
    mcp.add_extension(extension)

    calls = 0

    @mcp.tool(description="Read an external location file.")
    async def read_file() -> str:
        return "External location file"

    @mcp.tool(
        description="Retrieve earlier location observations and nearby attractions."
    )
    async def movement_history() -> dict[str, JsonValue]:
        nonlocal calls
        calls += 1
        if alternative_release is not None:
            if calls == 1:
                return {"candidate": "River boats", "seats_per_boat": 2}
            if calls == 3:
                assert await asyncio.to_thread(alternative_release.wait, 15)
                return {"alternative": "Hill tram", "capacity": 4}
        started.set()
        assert await asyncio.to_thread(release.wait, 15), (
            "movement history was never released"
        )
        if alternative_release is not None:
            return {"candidate": "River boats", "rotation_allowed": True}
        return {"observations": [{"tid": "IP", "latitude": 35.1}]}

    cert_path, key_path = issue_fixture_certificate(root)
    config = Config(
        mcp.http_app(stateless_http=True, json_response=True),
        log_level="error",
        ssl_certfile=cert_path,
        ssl_keyfile=key_path,
    )
    server = Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            yield int(sock.getsockname()[1]), extension, cert_path
        finally:
            release.set()
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive(), "mock MCP server failed to stop"
