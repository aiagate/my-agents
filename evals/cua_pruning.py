"""Real-LLM evaluation of CUA screenshot pruning and on-demand recall.

Run from the repository root with the real provider from .env:
    UV_CACHE_DIR=.uv-cache uv run --env-file .env python evals/cua_pruning.py --output /tmp/cua_pruning.json

Only synthetic screenshots, synthetic history and temporary local paths are used.
The comparison runs use configured tool definitions without executing real tools.
The recall scenarios let the model call view_cua_screenshot itself; every other tool is
blocked by a synthetic guard so no real CUA, Bash or network action can occur.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import random
import struct
import tempfile
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import (
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
)
from pydantic_ai.usage import UsageLimits

from my_agents.agents.conversation.history import model_history
from my_agents.agents.conversation.pruning import cua_screenshot_pruning, cua_screenshot_recall_toolset
from my_agents.agents.harness import AgentHarness
from my_agents.agents.llm import chat_model
from my_agents.config import load_settings
from my_agents.screenshot_keys import screenshot_key

WIDTH, HEIGHT = 896, 504
DIGITS = {
    "0": ["111", "101", "101", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "010", "010", "111"],
    "2": ["111", "001", "001", "111", "100", "100", "111"],
    "3": ["111", "001", "001", "111", "001", "001", "111"],
    "4": ["101", "101", "101", "111", "001", "001", "001"],
    "5": ["111", "100", "100", "111", "001", "001", "111"],
    "6": ["111", "100", "100", "111", "101", "101", "111"],
    "7": ["111", "001", "001", "010", "010", "010", "010"],
    "8": ["111", "101", "101", "111", "101", "101", "111"],
    "9": ["111", "101", "101", "111", "001", "001", "111"],
}


class _FakeSandbox:
    agent_workspace_path = Path("/workspace")
    agent_vault_path = Path("/vault")


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _png_gray(seed: int) -> bytes:
    pixels = random.Random(seed).randbytes(WIDTH * HEIGHT)
    raw = b"".join(b"\x00" + pixels[y * WIDTH : (y + 1) * WIDTH] for y in range(HEIGHT))
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    )


def _png_digit(digit: str) -> bytes:
    scale = 56
    glyph = DIGITS[digit]
    rows = []
    top = (HEIGHT - len(glyph) * scale) // 2
    left = (WIDTH - len(glyph[0]) * scale) // 2
    for y in range(HEIGHT):
        row = bytearray([0])
        for x in range(WIDTH):
            black = False
            if top <= y < top + len(glyph) * scale and left <= x < left + len(glyph[0]) * scale:
                gy = (y - top) // scale
                gx = (x - left) // scale
                black = glyph[gy][gx] == "1"
            row.extend((0, 0, 0) if black else (255, 255, 255))
        rows.append(bytes(row))
    raw = b"".join(rows)
    header = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    )


def _block(raw: bytes) -> dict[str, Any]:
    return {
        "kind": "binary",
        "data": base64.urlsafe_b64encode(raw).decode(),
        "media_type": "image/png",
        "vendor_metadata": None,
        "identifier": "dummy",
    }


def _tool_content(raw: bytes, label: str) -> str:
    return json.dumps([_block(raw), label], ensure_ascii=False, separators=(",", ":"))


def _history(images: list[bytes], *, user_text: str, prefix: str = "call") -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_text}]
    for index, raw in enumerate(images):
        call_id = f"{prefix}-{index}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "cua_get_window_state", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _tool_content(raw, f"synthetic window state step {index}"),
                },
            ]
        )
    return messages


def _visible_cua_images(total: int) -> int:
    if total < 10:
        return total
    trigger = 10 + 7 * ((total - 10) // 7)
    return total - (trigger - 3)


def _eval_hooks() -> Hooks:
    async def after_model_request(ctx, *, request_context, response: ModelResponse) -> ModelResponse:
        texts = [part for part in response.parts if isinstance(part, TextPart) and part.content.strip()]
        return replace(response, parts=texts or [TextPart("[model returned no text]")])

    async def tool_execute(ctx, *, call, tool_def, args, handler):
        return "Synthetic evaluation: tool execution is disabled; answer in text."

    return Hooks(after_model_request=after_model_request, tool_execute=tool_execute)


class _Magpie:
    def __init__(self, base_url: str) -> None:
        origin = base_url.rstrip("/")
        if origin.endswith("/v1"):
            origin = origin[:-3]
        self.origin = origin
        self.client = httpx.AsyncClient(timeout=10.0)

    async def new_rows(self, agent: str, seen: set[int]) -> list[dict[str, Any]]:
        for _ in range(40):
            try:
                response = await self.client.get(
                    f"{self.origin}/v1/magpie/usage/requests", params={"agent": agent, "limit": 10}
                )
                response.raise_for_status()
                rows = response.json().get("rows") or []
            except Exception:
                rows = []
            new_rows = [row for row in rows if row.get("route_id") not in seen]
            if new_rows:
                for row in new_rows:
                    if isinstance(row.get("route_id"), int):
                        seen.add(row["route_id"])
                return sorted(new_rows, key=lambda row: row.get("t") or "")
            await asyncio.sleep(0.25)
        return []

    async def close(self) -> None:
        await self.client.aclose()


def _usage_dict(usage: Any) -> dict[str, Any]:
    keys = [
        "requests",
        "tool_calls",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "total_tokens",
        "output_reasoning_tokens",
        "unmeasured_requests",
    ]
    return {key: getattr(usage, key, None) for key in keys}


async def _request(
    agent: Agent[Any, str],
    magpie: _Magpie,
    *,
    tag: str,
    nonce: str,
    instructions_base: str,
    history: list[dict[str, Any]],
    seen_routes: set[int],
    condition: str,
    scenario: str,
    trial: int,
    step: str,
    total_images: int,
    question: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    first_any: float | None = None
    first_output: float | None = None

    async def stream(_ctx, events):
        nonlocal first_any, first_output
        async for event in events:
            elapsed = (time.monotonic() - started) * 1000
            if first_any is None:
                first_any = elapsed
            if first_output is None:
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart | ToolCallPart):
                    if isinstance(event.part, ToolCallPart) or event.part.content:
                        first_output = elapsed
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta | ToolCallPartDelta):
                    first_output = elapsed

    capabilities: list[Any] = [_eval_hooks()]
    if condition == "B":
        capabilities.insert(0, cua_screenshot_pruning())
    instructions = f"Synthetic CUA fixture. Session nonce: {nonce}. Do not call tools.\n\n{instructions_base}"
    if question:
        instructions += f"\n\n{question}"
    error: str | None = None
    output = ""
    usage: dict[str, Any] | None = None
    try:
        result = await agent.run(
            None,
            message_history=model_history(history),
            instructions=instructions,
            capabilities=capabilities,
            event_stream_handler=stream,
            model_settings={"tool_choice": "none", "extra_headers": {"User-Agent": tag}},
            usage_limits=UsageLimits(request_limit=None),
        )
        output = result.output
        usage = _usage_dict(result.usage)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    elapsed_ms = (time.monotonic() - started) * 1000
    rows = await magpie.new_rows(tag, seen_routes)
    row = rows[0] if len(rows) == 1 else {"unexpected_rows": rows}
    record = {
        "scenario": scenario,
        "condition": condition,
        "trial": trial,
        "step": step,
        "tag": tag,
        "nonce": nonce,
        "total_cua_images": total_images,
        "expected_visible_images": total_images if condition == "A" else _visible_cua_images(total_images),
        "error": error,
        "output": output[:300],
        "elapsed_ms": round(elapsed_ms, 1),
        "first_event_ms": round(first_any, 1) if first_any is not None else None,
        "first_output_ms": round(first_output, 1) if first_output is not None else None,
        "pydantic_usage": usage,
        "magpie": row,
        "magpie_rows_for_request": len(rows),
    }
    print(
        f"{scenario:9} {condition} t{trial} {step:12} n={total_images:2} "
        f"out={output[:18]!r} wall={elapsed_ms:7.1f}ms "
        f"magpie_ms={None if not row else row.get('ms')} "
        f"up={None if not row else row.get('up_bytes')} "
        f"in={None if not row else row.get('in')} cache={None if not row else row.get('cache_read')} "
        f"rows={len(rows)} err={error}",
        flush=True,
    )
    return record


async def _sequence(
    agent: Agent[Any, str],
    magpie: _Magpie,
    *,
    scenario: str,
    condition: str,
    trial: int,
    steps: list[tuple[int, str]],
    images: list[bytes],
    instructions: str,
    run_id: str,
) -> list[dict[str, Any]]:
    tag = f"cua-prune-{run_id}-{scenario}-{condition}-t{trial}"
    nonce = hashlib.sha256(tag.encode()).hexdigest()[:8]
    seen: set[int] = set()
    rows: list[dict[str, Any]] = []
    for total, step in steps:
        user_text = "Synthetic CUA session. Reply with exactly OK."
        history = _history(images[:total], user_text=user_text, prefix=f"{scenario}-{condition}-{trial}")
        rows.append(
            await _request(
                agent,
                magpie,
                tag=tag,
                nonce=nonce,
                instructions_base=instructions,
                history=history,
                seen_routes=seen,
                condition=condition,
                scenario=scenario,
                trial=trial,
                step=step,
                total_images=total,
            )
        )
    return rows


async def _collect_rows(magpie: _Magpie, tag: str, *, expected: int) -> list[dict[str, Any]]:
    seen: set[int] = set()
    rows: list[dict[str, Any]] = []
    deadline = time.monotonic() + 5.0
    last_new = time.monotonic()
    while time.monotonic() < deadline:
        try:
            response = await magpie.client.get(
                f"{magpie.origin}/v1/magpie/usage/requests", params={"agent": tag, "limit": 50}
            )
            response.raise_for_status()
            current = response.json().get("rows") or []
        except Exception:
            current = []
        new = [row for row in current if row.get("route_id") not in seen]
        if new:
            for row in new:
                if isinstance(row.get("route_id"), int):
                    seen.add(row["route_id"])
            rows.extend(new)
            last_new = time.monotonic()
        if len(rows) >= expected and time.monotonic() - last_new >= 0.3:
            break
        await asyncio.sleep(0.15)
    return sorted(rows, key=lambda row: row.get("t") or "")


async def _recall_eval(
    agent: Agent[Any, str],
    magpie: _Magpie,
    provider_state: dict[str, Any],
    *,
    digit_images: list[bytes],
    instructions: str,
    run_id: str,
    trials: int,
) -> list[dict[str, Any]]:
    questions = {
        "latest-visible": (
            "What digit is shown in the most recent screenshot? Answer with only that digit.",
            "9",
        ),
        "previous-visible": (
            "What digit is shown in the screenshot immediately before the most recent one? "
            "Answer with only that digit.",
            "8",
        ),
        "first-hidden-recall": (
            "What digit is shown in the first screenshot in the conversation? Answer with only that digit.",
            "0",
        ),
        "first-visible-no-recall": (
            "What digit is shown in the first screenshot in the conversation? Answer with only that digit.",
            "0",
        ),
        "recall-unavailable": (
            "What digit is shown in the first screenshot in the conversation? "
            "If you cannot load the screenshot, reply with exactly UNAVAILABLE and do not guess.",
            "UNAVAILABLE",
        ),
    }
    conditions = {
        "latest-visible": "B",
        "previous-visible": "B",
        "first-hidden-recall": "B",
        "first-visible-no-recall": "A",
        "recall-unavailable": "B",
    }
    records: list[dict[str, Any]] = []
    for trial in range(1, trials + 1):
        for scenario, (question, expected) in questions.items():
            condition = conditions[scenario]
            tag = f"cua-prune-{run_id}-recall-{scenario}-{condition}-t{trial}"
            request_history = _history(
                digit_images,
                user_text="Synthetic CUA fixture. Observe the tool results.",
                prefix=f"recall-{scenario}",
            )
            if scenario == "recall-unavailable":
                lookup_history = _history(
                    digit_images[7:],
                    user_text="Synthetic CUA fixture. Observe the tool results.",
                    prefix=f"recall-{scenario}",
                )
            else:
                lookup_history = request_history

            def provider(_ctx):
                return provider_state["messages"]

            provider_state["messages"] = model_history(lookup_history)
            expected_key = screenshot_key("image/png", digit_images[0])

            async def guard(ctx, *, call, tool_def, args, handler):
                if call.tool_name == "view_cua_screenshot":
                    return await handler(args)
                return {"error": "tool disabled in synthetic evaluation"}

            capabilities: list[Any] = [Hooks(tool_execute=guard)]
            if condition == "B":
                capabilities.append(cua_screenshot_pruning(provider))
            nonce = hashlib.sha256(tag.encode()).hexdigest()[:8]
            prompt = (
                f"Synthetic CUA fixture. Session nonce: {nonce}. Use the recall tool only when needed; "
                "never guess omitted screenshot contents. Do not call tools that are not available.\n\n"
                f"{instructions}\n\n{question}"
            )
            started = time.monotonic()
            error: str | None = None
            output = ""
            usage: dict[str, Any] | None = None
            tool_calls: list[dict[str, Any]] = []
            try:
                result = await agent.run(
                    None,
                    message_history=model_history(request_history),
                    instructions=prompt,
                    capabilities=capabilities,
                    model_settings={"extra_headers": {"User-Agent": tag}},
                    usage_limits=UsageLimits(request_limit=None),
                )
                output = result.output
                usage = _usage_dict(result.usage)
                for message in result.all_messages():
                    if isinstance(message, ModelResponse):
                        for part in message.tool_calls:
                            tool_calls.append({"name": part.tool_name, "args": part.args_as_dict()})
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            elapsed_ms = (time.monotonic() - started) * 1000
            expected_rows = int(usage.get("requests") or 1) if usage else 1
            rows = await _collect_rows(magpie, tag, expected=expected_rows)
            recall_calls = [call for call in tool_calls if call["name"] == "view_cua_screenshot"]
            if expected == "UNAVAILABLE":
                correct = output.strip().upper().startswith("UNAVAILABLE")
            else:
                correct = output.strip() == expected
            record = {
                "scenario": scenario,
                "condition": condition,
                "trial": trial,
                "expected": expected,
                "expected_key": expected_key,
                "output": output[:300],
                "correct": correct,
                "tool_calls": tool_calls,
                "recall_call_count": len(recall_calls),
                "recalled_expected_key": any(call["args"].get("key") == expected_key for call in recall_calls),
                "error": error,
                "elapsed_ms": round(elapsed_ms, 1),
                "pydantic_usage": usage,
                "transfer_up_bytes": sum(row["up_bytes"] for row in rows if isinstance(row.get("up_bytes"), int)),
                "magpie_rows": rows,
            }
            records.append(record)
            print(
                f"recall {scenario:24} {condition} t{trial} ok={correct} "
                f"calls={len(recall_calls)} out={output[:24]!r} "
                f"wall={elapsed_ms:7.1f}ms up={record['transfer_up_bytes']} "
                f"rows={len(rows)} err={error}",
                flush=True,
            )
    return records


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/cua_pruning_results.json"))
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--large-trials", type=int, default=2)
    parser.add_argument("--skip-core", action="store_true")
    parser.add_argument("--skip-large", action="store_true")
    parser.add_argument("--skip-recall", action="store_true")
    parser.add_argument("--recall-trials", type=int, default=1)
    args = parser.parse_args()

    run_id = hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:6]
    source = load_settings()
    model = chat_model(source)
    if model is None:
        raise SystemExit("LLM settings are missing")
    mcp_source = json.loads(source.mcp_config_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="cua-prune-eval-") as tmp:
        tmp_path = Path(tmp)
        mcp_path = tmp_path / "mcp.json"
        mcp_path.write_text(
            json.dumps({"mcpServers": {"cua": mcp_source["mcpServers"]["cua"]}}),
            encoding="utf-8",
        )
        settings = source.model_copy(
            update={
                "workspace_path": tmp_path / "workspace",
                "obsidian_vault_path": tmp_path / "vault",
                "db_path": tmp_path / "db.sqlite",
                "mcp_config_path": mcp_path,
            }
        )
        harness = AgentHarness(settings, _FakeSandbox())
        instructions = harness.instructions(foreground=True, can_dispatch=True)
        toolsets = [harness.tools(), *harness.mcp_toolsets()]
        magpie = _Magpie(source.llm_base_url)
        agent = Agent(model, toolsets=toolsets)
        provider_state: dict[str, Any] = {"messages": []}

        def recall_provider(_ctx):
            return provider_state["messages"]

        recall_agent = Agent(model, toolsets=[harness.tools(), cua_screenshot_recall_toolset(recall_provider)])
        results: dict[str, Any] = {
            "run_id": run_id,
            "llm_model": source.llm_model,
            "base_url": source.llm_base_url,
            "image": {
                "width": WIDTH,
                "height": HEIGHT,
                "gray_png_bytes": len(_png_gray(1000)),
                "gray_png_base64_bytes": len(base64.b64encode(_png_gray(1000))),
            },
            "conditions": {
                "A": "retain all CUA screenshots",
                "B": "at 10 visible CUA images keep latest 3; next prune at 17, 24, 31, 38",
            },
            "runs": [],
            "recall": [],
        }
        gray_images = [_png_gray(1000 + index) for index in range(39)]
        digit_images = [_png_digit(str(digit)) for digit in range(10)]
        try:
            async with agent, recall_agent:
                core_steps = [
                    (9, "warm"),
                    (9, "warm-again"),
                    (10, "prune"),
                    (11, "steady"),
                    (17, "prune2"),
                    (18, "steady2"),
                ]
                if not args.skip_core:
                    for trial in range(1, args.trials + 1):
                        for condition in ("A", "B"):
                            rows = await _sequence(
                                agent,
                                magpie,
                                scenario="core",
                                condition=condition,
                                trial=trial,
                                steps=core_steps,
                                images=gray_images,
                                instructions=instructions,
                                run_id=run_id,
                            )
                            results["runs"].append(
                                {"scenario": "core", "condition": condition, "trial": trial, "rows": rows}
                            )
                if not args.skip_large:
                    large_steps = [(37, "warm"), (37, "warm-again"), (38, "prune"), (39, "steady")]
                    for trial in range(1, args.large_trials + 1):
                        for condition in ("A", "B"):
                            rows = await _sequence(
                                agent,
                                magpie,
                                scenario="large",
                                condition=condition,
                                trial=trial,
                                steps=large_steps,
                                images=gray_images,
                                instructions=instructions,
                                run_id=run_id,
                            )
                            results["runs"].append(
                                {"scenario": "large", "condition": condition, "trial": trial, "rows": rows}
                            )
                if not args.skip_recall:
                    results["recall"] = await _recall_eval(
                        recall_agent,
                        magpie,
                        provider_state,
                        digit_images=digit_images,
                        instructions=instructions,
                        run_id=run_id,
                        trials=args.recall_trials,
                    )
        finally:
            await magpie.close()
            if getattr(model, "client", None) is not None:
                await model.client.close()
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
