"""Anonymous public HTTP transport and inert Chrome views.

Driver cannot constrain Chromium's outgoing requests. Never load remote markup,
scripts, frames or resource URLs in Chrome, even after approving a submission.
"""

import re
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from html import escape
from ipaddress import ip_address
from urllib.parse import unquote, urljoin, urlsplit
from uuid import uuid4

from aiohttp import ClientSession, DummyCookieJar, TCPConnector, web
from bs4 import BeautifulSoup, NavigableString, Tag

from .approval import ApprovalGate
from .models import CuaAction


class BrowserError(RuntimeError):
    """Only fixed messages may cross the browser boundary."""


class Declined(Exception):
    pass


_CREDENTIAL = re.compile(
    r"password|passcode|secret|token|api[ _-]?key|authorization|bearer|パスワード|暗証番号|認証コード",
    re.IGNORECASE,
)
SENSITIVE = re.compile(_CREDENTIAL.pattern + r"|\S+@\S+|https?://|[A-Za-z0-9_-]{24,}|\d{6,}", re.IGNORECASE)


def public_socket(address):
    # aiohttp hands the exact resolved sockaddr to both the factory and connect().
    family, kind, proto, _, addr = address
    ip = ip_address(addr[0])
    if (
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or getattr(ip, "is_site_local", False)
        or getattr(ip, "ipv4_mapped", None)
        or getattr(ip, "sixtofour", None)
    ):
        raise BrowserError("CUA requires a public Internet destination")
    return socket.socket(family, kind, proto)


def check_url(url: str) -> None:
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or "\\" in url
        or not url.isprintable()
        or _CREDENTIAL.search(unquote(url))
        or re.search(r"[A-Za-z0-9_-]{32,}", unquote(parts.query + parts.path))
    ):
        raise BrowserError("CUA requires a public URL without credentials")


async def request(url: str, data: dict[str, str] | None) -> tuple[str | None, str]:
    async with ClientSession(
        connector=TCPConnector(socket_factory=public_socket), cookie_jar=DummyCookieJar(), trust_env=False
    ) as client:
        async with client.request("GET" if data is None else "POST", url, data=data, allow_redirects=False) as response:
            if 300 <= response.status < 400:
                if data is not None:
                    raise BrowserError("CUA will not follow a submission redirect")
                return urljoin(url, response.headers["Location"]), ""
            response.raise_for_status()
            if response.content_type not in ("text/html", "text/plain"):
                raise BrowserError("CUA requires a public HTML or text page")
            text = await response.text(errors="replace")
            return None, escape(text) if response.content_type == "text/plain" else text


@dataclass
class Page:
    url: str
    links: dict[str, list[str]] = field(default_factory=dict)
    fields: dict[str, str] = field(default_factory=dict)
    submit: str = ""
    destination: str = ""
    html: str = ""

    def render(self, source: str) -> None:
        soup = BeautifulSoup(source, "html.parser")
        for node in soup.select("head, script, style, template, noscript, iframe, svg, object, [hidden]"):
            node.decompose()
        # Emit only escaped text and controls we construct ourselves. No source attributes survive.
        output = ['<!doctype html><meta charset="utf-8"><title>my-agents</title>']
        for node in soup.find_all(string=True):
            if type(node) is not NavigableString or node.find_parent(["form", "button", "select", "textarea"]):
                continue
            text = node.strip()
            if not text or SENSITIVE.search(text):
                continue
            anchor = node.find_parent("a", href=True)
            if anchor:
                target = urljoin(self.url, str(anchor["href"]))
                try:
                    check_url(target)
                except (ValueError, BrowserError):
                    continue
                if not SENSITIVE.search(unquote(urlsplit(target).path + urlsplit(target).query)):
                    self.links.setdefault(text, []).append(target)
            output.append(f"<div>{escape(text)}</div>")
        forms = soup.find_all("form")
        if len(forms) == 1:
            self._form(forms[0], output)
        self.html = "".join(output)

    def _form(self, form: Tag, output: list[str]) -> None:
        # Only simple anonymous POSTs with explicit visible fields. Never replay
        # hidden values, authentication, script handlers or alternative submitters.
        if str(form.get("method", "")).lower() != "post" or form.select("textarea, [formaction], [formmethod]"):
            return
        buttons = form.find_all("button")
        if len(buttons) != 1 or buttons[0].get("name") or buttons[0].get("type", "submit") != "submit":
            return
        controls = []
        fields = {}
        for item in form.select("input,select"):
            name = str(item.get("name", ""))
            label = str(item.get("aria-label", name))
            if not name or not label or label in fields or name in fields.values() or SENSITIVE.search(name + label):
                return
            fields[label] = name
            attr = f'aria-label="{escape(label)}" autocomplete="off"'
            if item.name == "input" and item.get("type", "text") in ("text", "search"):
                controls.append(f"<input {attr}>")
            elif item.name == "select":
                options = [o.get_text(strip=True) for o in item.find_all("option")]
                if any(
                    o.get("value", v) != v or SENSITIVE.search(v)
                    for o, v in zip(item.find_all("option"), options, strict=True)
                ):
                    return
                choices = "".join(f"<option>{escape(v)}</option>" for v in options)
                controls.append(f"<select {attr}>{choices}</select>")
            else:
                return
        submit = buttons[0].get_text(strip=True)
        if not submit or SENSITIVE.search(submit):
            return
        self.destination = urljoin(self.url, str(form.get("action", "")))
        self.submit = submit
        self.fields = fields
        output.extend(controls)
        output.append(f'<button type="button">{escape(submit)}</button>')


class Reader:
    def __init__(self, action: CuaAction, gate: ApprovalGate | None):
        self.action = action
        self.gate = gate
        self.page = Page("")
        self.view = ""
        self.runner = web.AppRunner(web.Application(), access_log=None)
        self.values: dict[str, str] = {}

    async def __aenter__(self):
        self.runner.app.router.add_get("/{key}", self._serve)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        return self

    async def __aexit__(self, *exc):
        await self.runner.cleanup()

    async def _serve(self, req: web.Request) -> web.Response:
        if f"http://{req.host}{req.raw_path}" != self.view:
            raise web.HTTPNotFound()
        return web.Response(
            text=self.page.html,
            content_type="text/html",
            headers={
                "Content-Security-Policy": (
                    "default-src 'none'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
                ),
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
            },
        )

    async def approve(self, summary: str) -> None:
        if not self.gate or not await self.gate.request(CuaAction(self.action.task_id, summary)):
            raise Declined

    async def load(self, url: str, *, submit: Callable[[], Awaitable[None]] | None = None) -> str:
        data = self.values.copy() if submit is not None else None
        seen = set()
        while url not in seen:
            seen.add(url)
            check_url(url)
            if submit is not None:
                await self.approve(
                    f"外部へ POST 送信します。操作 {self.page.submit!r}\n送信先 {url}\n内容 {data!r}\n"
                    "応答の公開テキストは設定先モデルで確認します。"
                )
                await submit()
            elif urlsplit(url).query or re.search(
                r"delete|remove|logout|unsubscribe|confirm|activate|purchase|submit|reset|revoke", unquote(url), re.I
            ):
                await self.approve(f"副作用の可能性がある URL に GET リクエストを送信します。\n{url}")
            redirect, source = await request(url, data)
            if redirect is None:
                self.page = Page(url)
                self.page.render(source)
                self.values.clear()
                self.view = f"http://127.0.0.1:{self.runner.addresses[0][1]}/{uuid4().hex}"
                return self.view
            url = redirect
        raise BrowserError("CUA redirect loop")
