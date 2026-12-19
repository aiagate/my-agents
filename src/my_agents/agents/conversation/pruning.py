"""Hide older CUA screenshots from model requests and recall omitted ones on demand."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, TypeGuard

from pydantic_ai import FunctionToolset, RunContext
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext

from my_agents import timing
from my_agents.screenshot_keys import is_screenshot_key, screenshot_key
from my_agents.validation import NonEmpty, Timeout

_CUA_PREFIX = "cua_"
RECALL_TOOL_NAME = "view_cua_screenshot"
_BATCH_THRESHOLD = 10
_KEEP_LATEST = 3
_BATCH_STEP = _BATCH_THRESHOLD - _KEEP_LATEST
_OMITTED = "[CUA screenshot omitted]"

type HistoryProvider = Callable[[RunContext[Any]], Sequence[ModelMessage]]


def _is_cua_image_part(part: Any) -> TypeGuard[ToolReturnPart]:
    return isinstance(part, ToolReturnPart) and part.tool_name.startswith(_CUA_PREFIX)


def _is_image(item: Any) -> bool:
    return isinstance(item, BinaryContent) and item.is_image


def _image_count(content: Any) -> int:
    if _is_image(content):
        return 1
    if isinstance(content, list):
        return sum(1 for item in content if _is_image(item))
    return 0


def _images_in_content(content: Any):
    if _is_image(content):
        yield content
    elif isinstance(content, list):
        for item in content:
            if _is_image(item):
                yield item


def _omitted_text(image: BinaryContent) -> str:
    key = screenshot_key(image.media_type, image.data)
    return f"{_OMITTED} key={key}; call {RECALL_TOOL_NAME} with key and timeout_sec to view it on demand"


def _hidden_count(total: int) -> int:
    if total < _BATCH_THRESHOLD:
        return 0
    # Prune in batches: at each threshold keep only the latest 3 images and leave
    # that retained range unchanged until the next threshold of visible images.
    trigger = _BATCH_THRESHOLD + _BATCH_STEP * ((total - _BATCH_THRESHOLD) // _BATCH_STEP)
    return trigger - _KEEP_LATEST


def _prune_content(content: Any, hidden: int, seen: list[int]) -> tuple[Any, bool]:
    if _is_image(content):
        index = seen[0]
        seen[0] += 1
        return (_omitted_text(content) if index < hidden else content), index < hidden
    if not isinstance(content, list):
        return content, False
    changed = False
    items = []
    for item in content:
        if _is_image(item):
            index = seen[0]
            seen[0] += 1
            if index < hidden:
                items.append(_omitted_text(item))
                changed = True
                continue
        items.append(item)
    return (items if changed else content), changed


def _prune_part(part: Any, hidden: int, seen: list[int]) -> Any:
    if not _is_cua_image_part(part):
        return part
    content, changed = _prune_content(part.content, hidden, seen)
    return replace(part, content=content) if changed else part


def _prune_request(message: ModelRequest, hidden: int, seen: list[int]) -> ModelRequest:
    parts = []
    changed = False
    for part in message.parts:
        new_part = _prune_part(part, hidden, seen)
        if new_part is not part:
            changed = True
        parts.append(new_part)
    return replace(message, parts=parts) if changed else message


def prune_cua_screenshots(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    total = sum(
        _image_count(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if _is_cua_image_part(part)
    )
    hidden = _hidden_count(total)
    if hidden <= 0:
        return list(messages)
    seen = [0]
    result: list[ModelMessage] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            result.append(_prune_request(message, hidden, seen))
        else:
            result.append(message)
    return result


def find_cua_screenshot(messages: Sequence[ModelMessage], key: str) -> tuple[str, bytes] | None:
    """Return the CUA screenshot matching a content key from this history only."""
    if not is_screenshot_key(key):
        return None
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not _is_cua_image_part(part):
                continue
            for image in _images_in_content(part.content):
                if screenshot_key(image.media_type, image.data) == key:
                    return image.media_type, image.data
    return None


def _requested_keys(messages: Sequence[ModelMessage]) -> list[str]:
    if not messages or not isinstance(last := messages[-1], ModelRequest):
        return []
    keys: list[str] = []
    for part in last.parts:
        if not isinstance(part, ToolReturnPart) or part.tool_name != RECALL_TOOL_NAME:
            continue
        content = part.content
        if not isinstance(content, Mapping) or "error" in content:
            continue
        key = content.get("key")
        if isinstance(key, str) and is_screenshot_key(key):
            keys.append(key)
    return keys


def _inject_recalled(
    ctx: RunContext[Any],
    messages: list[ModelMessage],
    provider: HistoryProvider,
) -> list[ModelMessage]:
    keys = _requested_keys(messages)
    if not keys:
        return messages
    try:
        history = provider(ctx)
    except Exception:
        history = ()
    parts: list[Any] = []
    seen: set[str] = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        found = find_cua_screenshot(history, key)
        if found is None:
            parts.append(f"CUA screenshot {key} is unavailable in this history; do not guess its contents.")
            continue
        media_type, raw = found
        parts.append(f"CUA screenshot {key} loaded from history for this request only.")
        parts.append(BinaryContent(data=raw, media_type=media_type))
    if not parts:
        return messages
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    updated = replace(last, parts=[*last.parts, UserPromptPart(content=parts)])
    return [*messages[:-1], updated]


def cua_screenshot_pruning(provider: HistoryProvider | None = None) -> Hooks:
    async def before_model_request(ctx, request_context: ModelRequestContext) -> ModelRequestContext:
        messages = prune_cua_screenshots(request_context.messages)
        if provider is not None:
            messages = _inject_recalled(ctx, messages, provider)
        return replace(request_context, messages=messages)

    return Hooks(before_model_request=before_model_request)


def cua_screenshot_recall_toolset(provider: HistoryProvider) -> FunctionToolset:
    tools = FunctionToolset()

    @tools.tool
    async def view_cua_screenshot(
        ctx: RunContext[Any],
        key: NonEmpty,
        timeout_sec: Timeout,
    ) -> dict[str, Any]:
        """Reload one omitted CUA screenshot from this conversation or worker history.

        Both `key` and `timeout_sec` are required on every call. Use the 64-character key shown in the
        `[CUA screenshot omitted]` marker. The image is attached only to the next model step, not saved again.
        If the key is unknown or no longer in this history, an error is returned; do not guess the image.

        Args:
            key: Content key from the omitted screenshot marker (required).
            timeout_sec: Positive integer timeout in seconds (required), e.g. 10.
        """
        if not is_screenshot_key(key):
            return {"error": "invalid CUA screenshot key; use the 64-character key from the omitted marker"}
        try:
            messages = await asyncio.wait_for(
                asyncio.to_thread(provider, ctx),
                timeout=timeout_sec,
            )
        except TimeoutError:
            timing.mark_failure()
            return {"error": f"view_cua_screenshot timed out after {timeout_sec}s"}
        except Exception:
            return {"error": "CUA screenshot history is unavailable; do not guess the image"}
        found = find_cua_screenshot(messages, key)
        if found is None:
            return {"error": (f"CUA screenshot {key} is not available in this history; do not guess its contents.")}
        media_type, raw = found
        return {"key": key, "media_type": media_type, "bytes": len(raw)}

    return tools
