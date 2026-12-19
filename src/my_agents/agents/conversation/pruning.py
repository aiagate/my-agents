"""Hide older CUA screenshots from model requests in batches without editing history."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models import ModelRequestContext

_CUA_PREFIX = "cua_"
_BATCH_THRESHOLD = 10
_KEEP_LATEST = 3
_BATCH_STEP = _BATCH_THRESHOLD - _KEEP_LATEST
_OMITTED = "[CUA screenshot omitted]"


def _is_cua_image_part(part: Any) -> bool:
    return isinstance(part, ToolReturnPart) and part.tool_name.startswith(_CUA_PREFIX)


def _is_image(item: Any) -> bool:
    return isinstance(item, BinaryContent) and item.is_image


def _image_count(content: Any) -> int:
    if _is_image(content):
        return 1
    if isinstance(content, list):
        return sum(1 for item in content if _is_image(item))
    return 0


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
        return (_OMITTED if index < hidden else content), index < hidden
    if not isinstance(content, list):
        return content, False
    changed = False
    items = []
    for item in content:
        if _is_image(item):
            index = seen[0]
            seen[0] += 1
            if index < hidden:
                items.append(_OMITTED)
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
        if isinstance(part, ToolReturnPart) and part.tool_name.startswith(_CUA_PREFIX)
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


def cua_screenshot_pruning() -> Hooks:
    async def before_model_request(ctx, request_context: ModelRequestContext) -> ModelRequestContext:
        return replace(request_context, messages=prune_cua_screenshots(request_context.messages))

    return Hooks(before_model_request=before_model_request)
