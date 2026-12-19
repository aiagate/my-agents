import { afterEach, describe, expect, it, vi } from "vitest";
import { type BaseEvent, type Message, type RunAgentInput } from "@ag-ui/client";
import {
  THREAD_ID,
  ServerHistoryHttpAgent,
  extractToolResults,
  subscribeSession,
  resumeApproval,
  uploadAttachments,
  attachmentUrl,
  screenshotUrl,
} from "./agui";

afterEach(() => vi.unstubAllGlobals());

it("builds same-origin screenshot URLs without a double slash", () => {
  expect(screenshotUrl("/ag-ui", "a".repeat(64))).toBe(`/ag-ui/threads/main/screenshots/${"a".repeat(64)}`);
  expect(screenshotUrl("https://example.test/ag-ui/", "b".repeat(64)))
    .toBe(`https://example.test/ag-ui/threads/main/screenshots/${"b".repeat(64)}`);
});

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
      threadId: THREAD_ID,
      fetch: fakeFetch,
    });

    agent.addMessage({ id: "u1", role: "user", content: "first prompt" });
    await agent.runAgent();

    expect(sentPayloads[0].messages).toHaveLength(1);
    expect(sentPayloads[0].messages[0]?.id).toBe("u1");

    agent.addMessage({ id: "u2", role: "user", content: "second prompt" });
    await agent.runAgent();

    expect(sentPayloads[1].messages).toHaveLength(1);
    expect(sentPayloads[1].messages[0]?.id).toBe("u2");
    expect(agent.messages.map((m) => m.id)).toEqual(["u1", "m1", "u2", "m2"]);
  });

  it("loads shared history without replaying an interrupted turn and streams server tools", async () => {
    const history: Message[] = [{ id: "old", role: "user", content: "old turn" }];
    const agent = new ServerHistoryHttpAgent({
      url: "/ag-ui",
      threadId: THREAD_ID,
      fetch: async (_url, init) => {
        const body = JSON.parse(String(init.body)) as RunAgentInput;
        expect(body.threadId).toBe("main");
        expect(body.messages.map((m) => m.id)).toEqual(["new"]);
        expect(body.tools).toEqual([]);
        return sseResponse([
          { type: "RUN_STARTED", threadId: body.threadId, runId: body.runId, protocolVersion: "1.0" },
          { type: "TOOL_CALL_START", toolCallId: "call1", toolCallName: "execute_bash", parentMessageId: "a1" },
          { type: "TOOL_CALL_ARGS", toolCallId: "call1", delta: '{"command":"pwd","timeout_sec":1}' },
          { type: "TOOL_CALL_END", toolCallId: "call1" },
          { type: "TOOL_CALL_RESULT", toolCallId: "call1", messageId: "result", role: "tool", content: "/tmp" },
          { type: "RUN_FINISHED", threadId: body.threadId, runId: body.runId, outcome: { type: "success" } },
        ] as BaseEvent[]);
      },
    });
    agent.setMessages(history);
    agent.addMessage({ id: "new", role: "user", content: "pwd" });
    await agent.runAgent();
    expect(agent.messages[0]).toEqual(history[0]);
    expect(extractToolResults(agent.messages).get("call1")?.content).toBe("/tmp");
  });
});

describe("shared session", () => {
  it("receives idle turns, keeps partial replies and uses a fresh snapshot after streaming", async () => {
    const sources: FakeSource[] = [];
    class FakeSource {
      static CLOSED = 2;
      readyState = 1;
      constructor(readonly url: string) { sources.push(this); }
      onmessage?: (event: { data: string }) => void;
      onerror?: () => void;
      close = vi.fn();
      send(event: object) { this.onmessage?.({ data: JSON.stringify(event) }); }
      history(content: string) {
        this.send({ type: "MESSAGES_SNAPSHOT", messages: [{ id: "m", role: "assistant", content }] });
      }
    }
    vi.stubGlobal("EventSource", FakeSource);
    const agent = new ServerHistoryHttpAgent({ url: "/ag-ui", threadId: THREAD_ID });
    const handlers = { state: vi.fn(), connected: vi.fn(), error: vi.fn() };
    const changed = vi.fn();
    agent.subscribe({ onMessagesChanged: ({ messages }) => { changed(messages); } });
    const live = subscribeSession("/ag-ui/", agent, handlers);
    const source = sources[0];
    expect(source.url).toBe("/ag-ui/connect");
    source.history("hello");
    await vi.waitFor(() => expect(changed).toHaveBeenCalled());
    source.history("proactive");
    expect(agent.messages[0].content).toBe("proactive");
    source.onerror?.();
    expect(handlers.connected).toHaveBeenLastCalledWith(false);
    source.history("reconnected");
    expect(handlers.connected).toHaveBeenLastCalledWith(true);
    live.begin();
    source.history("outdated");
    expect(agent.messages[0].content).toBe("reconnected");
    const snapshot = { busy: true, interrupts: [{ id: "confirm", reason: "approval" }], subagents: [] };
    source.send({ type: "STATE_SNAPSHOT", snapshot });
    expect(handlers.state).toHaveBeenCalledWith(snapshot);
    live.finish();
    expect(source.close).toHaveBeenCalled();
    sources[1].history("latest");
    source.history("late packet");
    expect(agent.messages.map((m) => m.content)).toEqual(["latest"]);
    agent.pendingInterrupts = snapshot.interrupts;
    sources[1].send({ type: "STATE_SNAPSHOT", snapshot: { ...snapshot, interrupts: [] } });
    expect(agent.pendingInterrupts).toEqual([]);
    live.begin();
    live.reconnect();
    const idle = { type: "STATE_SNAPSHOT", snapshot: { busy: false, activeTurnId: null, interrupts: [], subagents: [] } };
    sources[2].send(idle);
    // A fresh connection must not abort a message that is still uploading.
    expect(agent.abortController.signal.aborted).toBe(false);
    live.accepted();
    live.reconnect();
    sources[3].send({ type: "STATE_SNAPSHOT", snapshot: { ...snapshot, activeTurnId: "active" } });
    expect(agent.abortController.signal.aborted).toBe(false);
    sources[3].send(idle);
    expect(agent.abortController.signal.aborted).toBe(true);
    live.finish();
    sources[4].history("finished while suspended");
    expect(agent.messages[0].content).toBe("finished while suspended");
    live.close();
    expect(sources.every((source) => source.close.mock.calls.length === 1)).toBe(true);
  });

  it("treats only approvals for the active turn as a foreground pause", () => {
    const sources: FakeSource[] = [];
    class FakeSource {
      static CLOSED = 2;
      readyState = 1;
      constructor(readonly url: string) { sources.push(this); }
      onmessage?: (event: { data: string }) => void;
      onerror?: () => void;
      close = vi.fn();
      send(event: object) { this.onmessage?.({ data: JSON.stringify(event) }); }
    }
    vi.stubGlobal("EventSource", FakeSource);
    const aborted = (taskId: string) => {
      sources.length = 0;
      const agent = new ServerHistoryHttpAgent({ url: "/ag-ui", threadId: THREAD_ID });
      const live = subscribeSession("/ag-ui", agent, { state: vi.fn(), connected: vi.fn(), error: vi.fn() });
      live.begin();
      live.accepted();
      live.reconnect();
      sources.at(-1)!.send({
        type: "STATE_SNAPSHOT",
        snapshot: {
          busy: true,
          activeTurnId: "turn-1",
          interrupts: [{ id: "request", reason: "approval", metadata: { taskId } }],
          subagents: [],
        },
      });
      const result = agent.abortController.signal.aborted;
      live.close();
      return result;
    };
    expect(aborted("turn-1")).toBe(true);
    expect(aborted("worker-1")).toBe(false);
  });

  it.each([true, false])("resumes an interrupted tool without replaying input (%s)", async (approved) => {
    const sent: RunAgentInput[] = [];
    const agent = new ServerHistoryHttpAgent({
      url: "/ag-ui", threadId: THREAD_ID,
      fetch: async (_url, init) => {
        const body: RunAgentInput = JSON.parse(String(init.body));
        sent.push(body);
        const ids = { threadId: body.threadId, runId: body.runId };
        const interrupts = [{ id: "request", reason: "approval", message: "Proceed?" }];
        return sseResponse([
          { type: "RUN_STARTED", ...ids, protocolVersion: "1.0" },
          ...(body.resume ? [
            { type: "TOOL_CALL_RESULT", toolCallId: "call", messageId: "result", role: "tool", content: String(approved) },
            { type: "RUN_FINISHED", ...ids, outcome: { type: "success" } },
          ] : [
            { type: "TOOL_CALL_START", toolCallId: "call", toolCallName: "request_approval" },
            { type: "TOOL_CALL_ARGS", toolCallId: "call", delta: '{"action":"Proceed?"}' },
            { type: "TOOL_CALL_END", toolCallId: "call" },
            { type: "RUN_FINISHED", ...ids, outcome: { type: "interrupt", interrupts } },
          ]),
        ] as BaseEvent[]);
      },
    });
    agent.addMessage({ id: "u", role: "user", content: "do it" });
    await agent.runAgent();
    expect(agent.pendingInterrupts[0].id).toBe("request");
    await agent.runAgent(resumeApproval("request", approved));
    expect(sent[1].messages).toEqual([]);
    expect(sent[1].resume).toEqual([{ interruptId: "request", status: "resolved", payload: { approved } }]);
    expect(extractToolResults(agent.messages).get("call")?.content).toBe(String(approved));
    expect(agent.pendingInterrupts).toEqual([]);
  });

  it("uploads media and PDFs via /api/attachments and sends file parts over AG-UI", async () => {
    let counter = 0;
    const uploadFetch = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      counter += 1;
      const headers = new Headers(init?.headers);
      const mimeType = headers.get("Content-Type") || "application/octet-stream";
      const filename = decodeURIComponent(headers.get("X-Filename") || "attachment");
      const kind = mimeType.startsWith("image/") ? "image" : mimeType.startsWith("audio/") ? "audio" : "document";
      const ext = kind === "image" ? "png" : kind === "audio" ? "wav" : "pdf";
      const id = `20261218_000000_${counter}.${ext}`;
      return new Response(
        JSON.stringify({ id, kind, mimeType, filename, path: `/workspace/attachments/${id}`, size: 3 }),
        { status: 201, headers: { "Content-Type": "application/json" } },
      );
    });
    const files = [
      new File(["PNG"], "pic.png", { type: "image/png" }),
      new File(["WAV"], "memo.wav", { type: "audio/wav" }),
      new File(["PDF"], "flyer.pdf", { type: "" }),
    ];
    const media = await uploadAttachments(files, "/api", uploadFetch as unknown as typeof fetch);
    expect(media).toEqual([
      {
        type: "image",
        source: { type: "file", value: "20261218_000000_1.png", mimeType: "image/png" },
        metadata: { filename: "pic.png", path: "/workspace/attachments/20261218_000000_1.png", size: 3 },
      },
      {
        type: "audio",
        source: { type: "file", value: "20261218_000000_2.wav", mimeType: "audio/wav" },
        metadata: { filename: "memo.wav", path: "/workspace/attachments/20261218_000000_2.wav", size: 3 },
      },
      {
        type: "document",
        source: { type: "file", value: "20261218_000000_3.pdf", mimeType: "application/pdf" },
        metadata: { filename: "flyer.pdf", path: "/workspace/attachments/20261218_000000_3.pdf", size: 3 },
      },
    ]);
    expect(attachmentUrl("a b.pdf")).toBe("/api/attachments/a%20b.pdf");
    const deltas: string[] = [];
    const states: string[] = [];
    const agent = new ServerHistoryHttpAgent({
      url: "/ag-ui", threadId: THREAD_ID,
      fetch: async (_url, init) => {
        const body: RunAgentInput = JSON.parse(String(init.body));
        expect(body.messages[0].content).toEqual(media);
        const ids = { threadId: body.threadId, runId: body.runId };
        return sseResponse([
          { type: "RUN_STARTED", ...ids, protocolVersion: "1.0" },
          { type: "STEP_STARTED", stepName: "foreground" },
          { type: "ACTIVITY_SNAPSHOT", messageId: "p", activityType: "progress", content: { status: "thinking" } },
          { type: "TEXT_MESSAGE_START", messageId: "a", role: "assistant" },
          { type: "TEXT_MESSAGE_CONTENT", messageId: "a", delta: "one" },
          { type: "TEXT_MESSAGE_CONTENT", messageId: "a", delta: "two" },
          { type: "TEXT_MESSAGE_END", messageId: "a" },
          { type: "STEP_FINISHED", stepName: "foreground" },
          { type: "RUN_FINISHED", ...ids, outcome: { type: "success" } },
        ] as BaseEvent[]);
      },
    });
    agent.addMessage({ id: "u", role: "user", content: media });
    await agent.runAgent({}, {
      onTextMessageContentEvent: ({ event }) => { deltas.push(event.delta); },
      onActivitySnapshotEvent: ({ event }) => { states.push(event.content.status); },
    });
    expect(deltas).toEqual(["one", "two"]);
    expect(states).toEqual(["thinking"]);
    expect(agent.messages.at(-1)?.content).toBe("onetwo");
  });

  it("rejects unsupported, empty, or oversized files before uploading", async () => {
    const fetchSpy = vi.fn();
    await expect(
      uploadAttachments([new File(["a"], "a.txt", { type: "text/plain" })], "/api", fetchSpy as unknown as typeof fetch),
    ).rejects.toThrow("PDF");
    await expect(
      uploadAttachments([new File([], "empty.pdf", { type: "application/pdf" })], "/api", fetchSpy as unknown as typeof fetch),
    ).rejects.toThrow("PDF");
    const big = new File([new Uint8Array(10 * 1024 * 1024 + 1)], "huge.pdf", { type: "application/pdf" });
    await expect(
      uploadAttachments([big], "/api", fetchSpy as unknown as typeof fetch),
    ).rejects.toThrow("10 MiB");
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
