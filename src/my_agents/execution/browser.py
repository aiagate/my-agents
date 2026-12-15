"""One approved task, one driver-owned Chrome process. Page data stays local."""

import asyncio
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastmcp.client.transports import StdioTransport
from pydantic import BaseModel, ConfigDict, HttpUrl
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models import Model

from my_agents.validation import NonEmpty

from .models import CuaAction, CuaResult


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["click", "type", "verify"]
    label: NonEmpty
    text: str = ""


class Plan(BaseModel):
    url: str
    steps: list[Step]


def _transport(binary: str) -> StdioTransport:
    # MCP otherwise inherits selected parent variables. Use the signed macOS daemon for window identity.
    return StdioTransport(
        "/usr/bin/env",
        [
            "-i",
            f"HOME={Path.home()}",
            "PATH=/usr/bin:/bin:/usr/sbin:/sbin",
            "DO_NOT_TRACK=1",
            "CUA_DRIVER_RS_UPDATE_CHECK=0",
            "CUA_DRIVER_PERMISSION_MODE=standard",
            binary,
            "mcp",
            "--text-only",
        ],
        keep_alive=False,
        log_file=Path("/dev/null"),
    )


class Browser:
    def __init__(self, binary: str, model: Model | None):
        self.binary = binary
        self.planner = (
            Agent(
                model,
                output_type=Plan,
                instructions=(
                    "Translate only the approved public browser task into ordered steps. Copy the complete HTTP(S) "
                    "URL, exact accessible control labels, literal input text and expected visible text verbatim. "
                    "For type use label for the field and text for its value. For verify use label for the expected "
                    "visible text. Never infer additional actions. For private data, credentials, account access, "
                    "missing details or unsupported tasks return empty steps."
                ),
            )
            if model
            else None
        )

    async def __call__(self, action: CuaAction) -> CuaResult:
        if self.planner is None:
            raise RuntimeError("CUA needs a configured model")
        plan = (await self.planner.run(action.prompt)).output
        url = HttpUrl(plan.url)
        if (
            url.username
            or url.password
            or plan.url not in action.prompt
            or not plan.steps
            or not plan.url.startswith(("http://", "https://"))
            or any(c.isspace() for c in plan.url)
        ):
            raise ValueError("CUA needs a public URL and explicit browser steps")
        for step in plan.steps:
            if step.label not in action.prompt or step.text not in action.prompt:
                raise ValueError("CUA labels and input must be literal parts of the approved task")
            if step.action == "type" and (not step.text or "\n" in step.text or "\r" in step.text):
                raise ValueError("CUA requires single-line input")
        async with MCPToolset(_transport(self.binary)) as driver:
            browser = _Tab(driver)
            try:
                scope = await browser.call("start_session", capture_scope="window")
                if scope["desktop_capture_authorized"] or scope["effective_scope"] != "window":
                    raise RuntimeError("CUA needs a window-only session")
                await browser.open(plan.url)
                for index, step in enumerate(plan.steps, 1):
                    await browser.execute(step, index)
            finally:
                await driver.direct_call_tool("end_session", {"session": browser.session})
        return CuaResult(
            output=f"CUA steps completed: {len(plan.steps)}. Visible text checks passed: "
            f"{sum(step.action == 'verify' for step in plan.steps)}."
        )


class _Tab:
    def __init__(self, driver: MCPToolset):
        self.driver = driver
        self.session = uuid4().hex
        self.ids: dict[str, str] = {}
        self.origin: tuple[str, str | None, int | None] | None = None

    async def call(self, name: str, **args: Any) -> dict[str, Any]:
        try:
            result = await self.driver.direct_call_tool(name, {"session": self.session, **self.ids, **args})
        except ModelRetry:
            # Driver errors may include page content. Never forward it to the parent model.
            raise RuntimeError(f"CUA failed to execute {name}") from None
        if not isinstance(result, dict) or "refusal" in result or result.get("status", "ok") != "ok":
            raise RuntimeError(f"CUA refused {name}")
        return result

    async def open(self, url: str) -> None:
        prepared = await self.call("browser_prepare", profile={"mode": "isolated_new"}, allow_launch=True)
        pid = prepared["prepared_pid"]
        if (
            type(pid) is not int
            or pid <= 0
            or prepared["action"] != "launched_isolated_browser"
            or not prepared["prepared"]
            or prepared["endpoint_ownership"]["method"] != "spawned_by_driver"
            or prepared["endpoint_ownership"]["owner_pid"] != pid
            or prepared["lifecycle"]["profile_persists_after_session"]
            or not prepared["lifecycle"]["process_ends_with_session"]
        ):
            raise RuntimeError("Expected a disposable driver-owned browser")
        # WindowServer initially reports a 1x1 placeholder. The task deadline covers startup.
        while True:
            windows = (await self.call("list_windows", pid=pid))["windows"]
            ready = [w for w in windows if w["pid"] == pid and w["layer"] == 0 and w["bounds"]["width"] > 1]
            if len(ready) == 1:
                break
            await asyncio.sleep(0.1)
        (window,) = ready
        bound = await self.call("get_browser_state", pid=pid, window_id=window["window_id"])
        (tab,) = bound["tabs"]
        if (
            bound["binding_quality"] != "exact"
            or bound["endpoint_access_class"] != "driver_owned"
            or not bound["mutation_allowed"]
            or tab["url"] != "about:blank"
        ):
            raise RuntimeError("Expected an exact binding to a new blank tab")
        self.ids = {"target_id": bound["target_id"], "tab_id": tab["tab_id"]}
        destination = HttpUrl(url)
        self.origin = (destination.scheme, destination.host, destination.port)
        await self.call("browser_navigate", url=url)

    async def execute(self, step: Step, index: int) -> None:
        state = await self.call("get_browser_state", snapshot_format="semantic_v2", include_screenshot=False)
        current = HttpUrl(state["page"]["url"])
        if (current.scheme, current.host, current.port) != self.origin:
            raise RuntimeError("CUA stopped after a cross-origin navigation")
        if step.action == "verify":
            if any(
                r["visibility"] == "in_viewport" and r["name"] and step.label in r["name"]
                for r in state["content_refs"] + state["refs"]
            ):
                return
            raise RuntimeError(f"CUA step {index}: expected text not visible")
        matches = [
            r["ref"]
            for r in state["refs"]
            if r["visibility"] == "in_viewport" and r["name"] == step.label and step.action in r["actions"]
        ]
        if len(matches) != 1:
            raise RuntimeError(f"CUA step {index}: expected one visible matching control")
        if step.action == "type":
            result = await self.call("browser_type", ref=matches[0], text=step.text, replace=True)
        else:
            result = await self.call("browser_click", ref=matches[0], input_route="dom_event")
        if result.get("delivery", {}).get("mode") != "background":
            raise RuntimeError(f"CUA step {index}: background delivery not confirmed")
