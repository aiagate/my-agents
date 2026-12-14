"""Script native Pydantic AI responses for both streaming and non-streaming agents."""

from unittest.mock import AsyncMock

from pydantic_ai import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.ui.ag_ui import AGUIAdapter


def reply(content="", tool_calls=()):
    return ModelResponse(parts=[*([TextPart(content)] if content else []), *tool_calls])


def call(id_: str, name: str, args: dict) -> ToolCallPart:
    return ToolCallPart(name, args, id_)


class ScriptedModel(FunctionModel):
    def __init__(self, responses=None):
        self.respond = AsyncMock(side_effect=responses)
        self.calls = []
        super().__init__(self.answer, stream_function=self.stream)

    async def answer(self, messages, info):
        snapshot = [{"role": "system", "content": info.instructions}]
        snapshot.extend(
            m.model_dump(exclude_none=True, exclude={"id", "encrypted_value"})
            for m in AGUIAdapter.dump_messages(messages)
        )
        self.calls.append(snapshot)
        return await self.respond(snapshot, tools=info.function_tools)

    async def stream(self, messages, info):
        response = await self.answer(messages, info)
        if response.text:
            yield response.text
        if response.tool_calls:
            yield {
                i: DeltaToolCall(c.tool_name, c.args_as_json_str(), tool_call_id=c.tool_call_id)
                for i, c in enumerate(response.tool_calls)
            }
