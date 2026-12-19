import {
  HttpAgent,
  type AGUIEvent,
  type Interrupt,
  type ImagePart,
  type AudioPart,
  type Message,
  type RunAgentInput,
  type RunAgentParameters,
  type ToolMessage,
} from "@ag-ui/client";
import { noteSnapshotReceived, nowMs } from "./timing";

export const THREAD_ID = "main";

export function screenshotUrl(url: string, key: string): string {
  return `${url.replace(/\/+$/, "")}/threads/main/screenshots/${encodeURIComponent(key)}`;
}

// The session owns history. Never replay a previous, interrupted user turn.
export class ServerHistoryHttpAgent extends HttpAgent {
  protected override prepareRunAgentInput(parameters?: RunAgentParameters): RunAgentInput {
    const input = super.prepareRunAgentInput(parameters);
    return {
      ...input,
      messages: input.resume?.length ? [] : input.messages.slice(-1),
    };
  }

  override clone(): ServerHistoryHttpAgent {
    return super.clone() as ServerHistoryHttpAgent;
  }
}

export function extractToolResults(messages: readonly Message[]): Map<string, ToolMessage> {
  const results = new Map<string, ToolMessage>();
  for (const msg of messages) {
    if (msg.role === "tool") {
      results.set(msg.toolCallId, msg);
    }
  }
  return results;
}

export interface SessionState {
  busy: boolean;
  activeTurnId: string | null;
  lastOutcome: "failed" | "cancelled" | null;
  interrupts: Interrupt[];
  subagents: { id: string; name: string }[];
}

export async function stopTurn(url: string, id: string) {
  const response = await fetch(`${url.replace(/\/+$/, "")}/turns/${encodeURIComponent(id)}/stop`, {
    method: "POST",
    redirect: "error",
  });
  // The selected turn may have finished while the stop request was in flight.
  if (response.status !== 204 && response.status !== 409) throw new Error("停止できませんでした");
}

export function resumeApproval(id: string, approved: boolean): RunAgentParameters {
  return { resume: [{ interruptId: id, status: "resolved", payload: { approved } }] };
}

// Keep subscription and run lifetimes separate. A fresh snapshot after every
// run reconciles concurrent turns without overwriting the SDK's partial text.
export function subscribeSession(url: string, agent: ServerHistoryHttpAgent, handlers: {
  state: (state: SessionState) => void;
  connected: (ready: boolean) => void;
  error: (message: string) => void;
}) {
  let source: EventSource;
  let retry: ReturnType<typeof setTimeout> | undefined;
  let run: "sending" | "receiving" | "recovering" | undefined;
  let closed = false;
  function disconnected() {
    handlers.connected(false);
    if (run === "receiving") run = "recovering";
  }
  function reconnect() {
    if (closed) return;
    disconnected();
    source.close();
    connect();
  }
  function connect() {
    clearTimeout(retry);
    const current = new EventSource(url.replace(/\/+$/, "") + "/connect");
    source = current;
    current.onerror = () => {
      if (current !== source || closed) return;
      disconnected();
      // Network interruptions reconnect natively. A proxy returning HTTP 503
      // instead leaves EventSource permanently CLOSED.
      if (current.readyState === EventSource.CLOSED) retry = setTimeout(connect, 3000);
    };
    current.onmessage = ({ data }) => {
      if (current !== source || closed) return;
      const receivedAt = nowMs();
      try {
        const event: AGUIEvent = JSON.parse(data);
        switch (event.type) {
          case "MESSAGES_SNAPSHOT":
            if (!run) {
              noteSnapshotReceived(receivedAt);
              agent.setMessages(event.messages);
            }
            handlers.connected(true);
            break;
          case "STATE_SNAPSHOT": {
            const state = event.snapshot as SessionState;
            handlers.state(state);
            // iOS can leave a suspended POST reader open even after the turn
            // has finished. Only detach that reader, never repeat the POST.
            const paused = state.activeTurnId != null
              && state.interrupts.some((item) => item.metadata?.taskId === state.activeTurnId);
            if (run === "recovering" && (!state.activeTurnId || paused)) {
              run = "receiving";
              agent.abortRun();
            }
            // Another device can have answered an interrupt.
            if (!run) agent.pendingInterrupts = agent.pendingInterrupts.filter(
              (item) => state.interrupts.some((pending) => pending.id === item.id),
            );
            break;
          }
          case "SUBAGENT_ERROR":
            handlers.error(`サブエージェントの実行に失敗しました（${event.message}）`);
            break;
          case "RUN_ERROR":
            handlers.error(event.message);
            break;
        }
      } catch {
        handlers.error("セッションの更新を読み込めませんでした");
      }
    };
  }
  connect();
  return {
    reconnect,
    begin() { run = "sending"; },
    accepted() { run = "receiving"; },
    finish() {
      run = undefined;
      reconnect();
    },
    close() {
      closed = true;
      clearTimeout(retry);
      source.close();
    },
  };
}

export const ACCEPTED_MEDIA = [
  "image/jpeg", "image/png", "image/gif", "image/webp", "audio/mpeg", "audio/wav", "audio/mp3", "audio/x-wav",
];

export async function readAttachments(files: File[]): Promise<(ImagePart | AudioPart)[]> {
  if (files.some((file) => !ACCEPTED_MEDIA.includes(file.type) || !file.size)) {
    throw new Error("JPEG、PNG、GIF、WebP、MP3、WAV の空でないファイルを選んでください");
  }
  if (files.reduce((sum, file) => sum + file.size, 0) > 10 * 1024 * 1024) {
    throw new Error("添付ファイルは合計 10 MiB までです");
  }
  return Promise.all(files.map((file) => new Promise<ImagePart | AudioPart>((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("添付ファイルを読み込めませんでした"));
    reader.onload = () => resolve({
      type: file.type.startsWith("image/") ? "image" : "audio",
      source: { type: "data", mimeType: file.type, value: String(reader.result).split(",")[1] },
    });
    reader.readAsDataURL(file);
  })));
}
