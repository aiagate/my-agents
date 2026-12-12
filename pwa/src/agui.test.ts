import { describe, expect, it } from "vitest";
import { randomUUID, type BaseEvent, type RunAgentInput } from "@ag-ui/client";
import {
  APPROVAL_TOOL_NAME,
  FRONTEND_TOOLS,
  ServerHistoryHttpAgent,
  findPendingApproval,
} from "./agui";

function sseResponse(events: BaseEvent[]): Response {
  const body = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("");
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

describe("ServerHistoryHttpAgent", () => {
  it("keeps full local messages while sending only the new turn on subsequent runs", async () => {
    const sentPayloads: RunAgentInput[] = [];
    let callCount = 0;

    const fakeFetch = async (_url: string, init: RequestInit): Promise<Response> => {
      callCount += 1;
      const body = JSON.parse(String(init.body)) as RunAgentInput;
      sentPayloads.push(body);

      if (callCount === 1) {
        return sseResponse([
          { type: "RUN_STARTED", threadId: body.threadId, runId: body.runId, protocolVersion: "1.0" },
          { type: "TEXT_MESSAGE_START", messageId: "m1", role: "assistant" },
          { type: "TEXT_MESSAGE_CONTENT", messageId: "m1", delta: "first reply" },
          { type: "TEXT_MESSAGE_END", messageId: "m1" },
          { type: "RUN_FINISHED", threadId: body.threadId, runId: body.runId, outcome: { type: "success" } },
        ] as BaseEvent[]);
      }

      return sseResponse([
        { type: "RUN_STARTED", threadId: body.threadId, runId: body.runId, protocolVersion: "1.0" },
        { type: "TEXT_MESSAGE_START", messageId: "m2", role: "assistant" },
        { type: "TEXT_MESSAGE_CONTENT", messageId: "m2", delta: "second reply" },
        { type: "TEXT_MESSAGE_END", messageId: "m2" },
        { type: "RUN_FINISHED", threadId: body.threadId, runId: body.runId, outcome: { type: "success" } },
      ] as BaseEvent[]);
    };

    const agent = new ServerHistoryHttpAgent({
      url: "/ag-ui",
      threadId: "t-new-turn",
      fetch: fakeFetch,
    });

    agent.addMessage({ id: "u1", role: "user", content: "first prompt" });
    await agent.runAgent({ tools: FRONTEND_TOOLS });

    expect(sentPayloads[0].messages).toHaveLength(1);
    expect(sentPayloads[0].messages[0]?.id).toBe("u1");

    agent.addMessage({ id: "u2", role: "user", content: "second prompt" });
    await agent.runAgent({ tools: FRONTEND_TOOLS });

    expect(sentPayloads[1].messages).toHaveLength(1);
    expect(sentPayloads[1].messages[0]?.id).toBe("u2");
    expect(agent.messages.map((m) => m.id)).toEqual(["u1", "m1", "u2", "m2"]);
  });

  it("handles frontend approval tool calls and resumes with ToolMessage only", async () => {
    const sentPayloads: RunAgentInput[] = [];
    let callCount = 0;

    const fakeFetch = async (_url: string, init: RequestInit): Promise<Response> => {
      callCount += 1;
      const body = JSON.parse(String(init.body)) as RunAgentInput;
      sentPayloads.push(body);

      if (callCount === 1) {
        return sseResponse([
          { type: "RUN_STARTED", threadId: body.threadId, runId: body.runId, protocolVersion: "1.0" },
          { type: "TEXT_MESSAGE_START", messageId: "a1", role: "assistant" },
          { type: "TEXT_MESSAGE_END", messageId: "a1" },
          {
            type: "TOOL_CALL_START",
            toolCallId: "call_approve_1",
            toolCallName: APPROVAL_TOOL_NAME,
            parentMessageId: "a1",
          },
          {
            type: "TOOL_CALL_ARGS",
            toolCallId: "call_approve_1",
            delta: JSON.stringify({ action: "delete old logs", detail: "rm -f *.log" }),
          },
          { type: "TOOL_CALL_END", toolCallId: "call_approve_1" },
          {
            type: "RUN_FINISHED",
            threadId: body.threadId,
            runId: body.runId,
            outcome: { type: "success", pendingToolCallIds: ["call_approve_1"] },
          },
        ] as BaseEvent[]);
      }

      return sseResponse([
        { type: "RUN_STARTED", threadId: body.threadId, runId: body.runId, protocolVersion: "1.0" },
        { type: "TEXT_MESSAGE_START", messageId: "a2", role: "assistant" },
        { type: "TEXT_MESSAGE_CONTENT", messageId: "a2", delta: "approved and done" },
        { type: "TEXT_MESSAGE_END", messageId: "a2" },
        { type: "RUN_FINISHED", threadId: body.threadId, runId: body.runId, outcome: { type: "success" } },
      ] as BaseEvent[]);
    };

    const agent = new ServerHistoryHttpAgent({
      url: "/ag-ui",
      threadId: "t-approval",
      fetch: fakeFetch,
    });

    agent.addMessage({ id: "u1", role: "user", content: "clean logs" });
    await agent.runAgent({ tools: FRONTEND_TOOLS });

    const pending = findPendingApproval(agent.messages);
    expect(pending).toEqual({
      toolCallId: "call_approve_1",
      action: "delete old logs",
      detail: "rm -f *.log",
      rawArgs: '{"action":"delete old logs","detail":"rm -f *.log"}',
    });

    const toolMsgId = randomUUID();
    agent.addMessage({
      id: toolMsgId,
      role: "tool",
      toolCallId: pending!.toolCallId,
      content: JSON.stringify({ approved: true }),
    });
    await agent.runAgent({ tools: FRONTEND_TOOLS });

    expect(findPendingApproval(agent.messages)).toBeNull();
    expect(sentPayloads[1].tools.map((t) => t.name)).toContain(APPROVAL_TOOL_NAME);
    expect(sentPayloads[1].messages).toHaveLength(1);
    expect(sentPayloads[1].messages[0]).toEqual({
      id: toolMsgId,
      role: "tool",
      toolCallId: "call_approve_1",
      content: '{"approved":true}',
    });
    expect("name" in sentPayloads[1].messages[0]!).toBe(false);
  });
});
