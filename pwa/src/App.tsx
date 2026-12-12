import { AssistantMarkdown } from "./AssistantMarkdown";
import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  randomUUID,
  type AgentSubscriber,
  type Message,
  type RunAgentParameters,
  type ToolCall,
  type ToolMessage,
} from "@ag-ui/client";
import {
  THREAD_ID,
  type SessionState,
  subscribeSession,
  resumeApproval,
  readAttachments,
  ACCEPTED_MEDIA,
  ServerHistoryHttpAgent,
  extractToolResults,
} from "./agui";

const AG_UI_URL = import.meta.env.VITE_AG_UI_URL || "/ag-ui";

interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

function renderMessageText(content: Message["content"]): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  return content
    .map((part) => (part.type === "text" ? part.text : `[${part.type}]`))
    .join("\n");
}

function formatToolArgs(name: string, rawArgs: string): string {
  const trimmed = rawArgs.trim();
  if (!trimmed) {
    return "";
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (name === "execute_bash" && parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const record = parsed as Record<string, unknown>;
      if (typeof record.command === "string") {
        const timeout = typeof record.timeout_sec === "number" ? ` (timeout: ${record.timeout_sec}s)` : "";
        return `$ ${record.command}${timeout}`;
      }
    }
    return JSON.stringify(parsed, null, 2);
  } catch {
    return trimmed;
  }
}

function formatToolOutput(name: string, result: ToolMessage): string {
  const text = renderMessageText(result.content);
  if (name !== "execute_bash") {
    return text;
  }
  try {
    const parsed: unknown = JSON.parse(text);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const rec = parsed as Record<string, unknown>;
      const parts: string[] = [];
      if (typeof rec.stdout === "string" && rec.stdout) {
        parts.push(rec.stdout.trimEnd());
      }
      if (typeof rec.stderr === "string" && rec.stderr) {
        parts.push(`[stderr]\n${rec.stderr.trimEnd()}`);
      }
      if (typeof rec.exit_code === "number") {
        const timedOut = rec.timed_out === true ? " (timed out)" : "";
        parts.push(`exit ${rec.exit_code}${timedOut}`);
      }
      if (parts.length > 0) {
        return parts.join("\n");
      }
    }
  } catch {
    // Fallback to raw output.
  }
  return text;
}

export function App() {
  const [session, setSession] = useState<SessionState>({ busy: false, interrupts: [], subagents: [] });
  const approvals = session.interrupts.filter((item) => item.reason === "approval");
  const [progress, setProgress] = useState("");
  const [connected, setConnected] = useState(false);
  const [attachments, setAttachments] = useState<Awaited<ReturnType<typeof readAttachments>>>([]);
  const [reading, setReading] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const subscription = useRef<ReturnType<typeof subscribeSession> | null>(null);
  const [responding, setResponding] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isRunning, setIsRunning] = useState(false);
  const [streamingId, setStreamingId] = useState<string | null>(null);
  const [isHydrating, setIsHydrating] = useState(true);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);

  const agentRef = useRef<ServerHistoryHttpAgent | null>(null);
  const blocked = isRunning || isHydrating || !connected || session.busy || approvals.length > 0 || reading;
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const onBeforeInstallPrompt = (event: Event) => {
      event.preventDefault();
      setInstallPrompt(event as BeforeInstallPromptEvent);
    };
    window.addEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const agent = new ServerHistoryHttpAgent({
      url: AG_UI_URL,
      threadId: THREAD_ID,
    });
    agentRef.current = agent;
    setMessages([]);
    setErrorText(null);
    setIsHydrating(true);

    const subscriber: AgentSubscriber = {
      onMessagesChanged: ({ messages: nextMessages }) => {
        if (!cancelled) {
          setMessages([...nextMessages]);
        }
      },
      onRunErrorEvent: ({ event }) => {
        if (!cancelled) {
          setErrorText(event.message || "エージェント実行エラーが発生しました");
        }
      },
      onRunFailed: ({ error }) => {
        if (!cancelled && error.name !== "AbortError") {
          setErrorText(error.message || "通信エラーが発生しました");
        }
      },
      onStepStartedEvent: ({ event }) => {
        if (!cancelled) setProgress(event.stepName === "foreground" ? "応答を準備中" : event.stepName);
      },
      onStepFinishedEvent: () => { if (!cancelled) setProgress(""); },
      onActivitySnapshotEvent: ({ event }) => {
        if (cancelled || event.activityType !== "progress") return;
        const { status, tool } = event.content;
        setProgress(status === "tool" ? `${tool} を実行中` : status === "thinking" ? "考えています…" : "");
      },
      onTextMessageStartEvent: ({ event }) => {
        if (cancelled) return;
        setStreamingId(event.messageId);
        setProgress("応答を受信中");
      },
      onTextMessageEndEvent: () => { if (!cancelled) setStreamingId(null); },
      onRunFinishedEvent: (result) => {
        if (!cancelled && result.outcome === "interrupt") {
          setSession((current) => ({ ...current, interrupts: result.interrupts }));
        }
      },
    };
    const { unsubscribe } = agent.subscribe(subscriber);
    const live = subscribeSession(AG_UI_URL, agent, {
      state: setSession,
      connected: (ready) => {
        setConnected(ready);
        if (ready) setIsHydrating(false);
      },
      error: setErrorText,
    });
    subscription.current = live;

    return () => {
      cancelled = true;
      live.close();
      unsubscribe();
      agent.abortRun();
      if (agentRef.current === agent) {
        agentRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isRunning, approvals.length]);

  const toolResults = useMemo(() => extractToolResults(messages), [messages]);

  const executeRun = async (parameters?: RunAgentParameters) => {
    const agent = agentRef.current;
    const live = subscription.current;
    if (!agent || !live || isRunning) return;
    live.begin();
    setErrorText(null);
    setIsRunning(true);
    try {
      await agent.runAgent(parameters);
    } catch (err: unknown) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setErrorText(err instanceof Error ? err.message : "リクエストに失敗しました");
      }
    } finally {
      setProgress("");
      setIsRunning(false);
      setStreamingId(null);
      live.finish();
    }
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = input.trim();
    const agent = agentRef.current;
    if ((!trimmed && !attachments.length) || !agent || blocked) return;
    agent.addMessage({
      id: randomUUID(),
      role: "user",
      content: attachments.length
        ? [...(trimmed ? [{ type: "text" as const, text: trimmed }] : []), ...attachments]
        : trimmed,
    });
    setInput("");
    setAttachments([]);
    setMessages([...agent.messages]);
    await executeRun();
  };

  const handleDecision = async (id: string, approved: boolean) => {
    setResponding(true);
    try {
      const decision = resumeApproval(id, approved);
      if (isRunning || agentRef.current?.pendingInterrupts.some((item) => item.id !== id)) {
        // An independent approval must not consume this client's pending interrupt.
        const responder = new ServerHistoryHttpAgent({ url: AG_UI_URL, threadId: THREAD_ID });
        await responder.runAgent(decision);
      } else {
        await executeRun(decision);
      }
    } catch (error) {
      if (error instanceof Error) setErrorText(error.message);
    } finally {
      setResponding(false);
    }
  };

  const selectAttachments = async (files: File[]) => {
    if (!files.length) return;
    setReading(true);
    try {
      setAttachments(await readAttachments(files));
      setErrorText(null);
    } catch (error) {
      if (error instanceof Error) setErrorText(error.message);
    } finally {
      setReading(false);
    }
  };

  const handleInstall = async () => {
    if (!installPrompt) {
      return;
    }
    await installPrompt.prompt();
    await installPrompt.userChoice;
    setInstallPrompt(null);
  };

  const renderToolCall = (call: ToolCall) => {
    const result = toolResults.get(call.id);
    const argsText = formatToolArgs(call.function.name, call.function.arguments);
    const outputText = result ? formatToolOutput(call.function.name, result) : "";
    return (
      <div key={call.id} className="tool-card">
        <div className="tool-header">
          <span className="tool-name">{call.function.name}</span>
          <span className={`tool-status ${result ? "tool-status-done" : ""}`}>
            {result ? "完了" : "実行中"}
          </span>
        </div>
        {argsText ? <pre className="tool-pre">{argsText}</pre> : null}
        {result ? (
          <details className="tool-details">
            <summary>結果を表示</summary>
            <pre className="tool-pre">{outputText || "(empty)"}</pre>
          </details>
        ) : null}
      </div>
    );
  };

  return (
    <div className="app">
      <header className="header">
        <div className="header-title">
          <h1>my-agents</h1>
          {isRunning || session.busy ? <span className="status-dot" aria-label="実行中" /> : null}
          {!connected && <span className="session-status" role="status">接続中…</span>}
        </div>
        <div className="header-actions">
          {installPrompt ? (
            <button type="button" className="btn btn-primary" onClick={() => void handleInstall()}>
              インストール
            </button>
          ) : null}
        </div>
      </header>

      {errorText ? (
        <div className="error-banner" role="alert">
          <span>{errorText}</span>
          <button
            type="button"
            className="error-close"
            aria-label="エラーを閉じる"
            onClick={() => setErrorText(null)}
          >
            ×
          </button>
        </div>
      ) : null}

      <main className="messages">
        {isHydrating ? (
          <div className="empty-state">履歴を読み込んでいます…</div>
        ) : messages.length === 0 ? (
          <div className="empty-state">
            メッセージを送って会話を開始してください。
          </div>
        ) : (
          messages.map((message) => {
            if (message.role === "user") {
              return (
                <div key={message.id} className="msg-row">
                  <div className="bubble bubble-user">{typeof message.content === "string" ? message.content : message.content.map((part, i) => {
                    if (part.type === "text") return part.text;
                    if ((part.type === "image" || part.type === "audio") && part.source.type === "data") {
                      const src = `data:${part.source.mimeType};base64,${part.source.value}`;
                      return part.type === "image"
                        ? <img key={i} src={src} alt="添付画像" loading="lazy" />
                        : <audio key={i} src={src} controls preload="none" />;
                    }
                    return `[${part.type}]`;
                  })}</div>
                </div>
              );
            }
            if (message.role === "assistant") {
              const text = renderMessageText(message.content);
              const hasText = text.trim().length > 0;
              const toolCalls = message.toolCalls ?? [];
              if (!hasText && toolCalls.length === 0) {
                return null;
              }
              return (
                <div key={message.id} className="msg-row">
                  {hasText ? <AssistantMarkdown text={text} streaming={message.id === streamingId} /> : null}
                  {toolCalls.map((call) => renderToolCall(call))}
                </div>
              );
            }
            if (message.role === "reasoning") {
              const text = renderMessageText(message.content);
              if (!text.trim()) {
                return null;
              }
              return (
                <div key={message.id} className="tool-card">
                  <details className="tool-details" style={{ marginTop: 0 }}>
                    <summary>思考プロセス</summary>
                    <pre className="tool-pre">{text}</pre>
                  </details>
                </div>
              );
            }
            return null;
          })
        )}
        {approvals.map((request) => (
          <div key={request.id} className="approval-card">
            <div className="approval-label">承認リクエスト {request.metadata?.taskId}</div>
            <div className="approval-action">{request.message}</div>
            {request.metadata?.detail && <pre className="tool-pre">{request.metadata?.detail}</pre>}
            <button type="button" className="btn btn-primary" disabled={responding || !connected}
              onClick={() => void handleDecision(request.id, true)}>承認</button>
            <button type="button" className="btn btn-danger" disabled={responding || !connected}
              onClick={() => void handleDecision(request.id, false)}>拒否</button>
          </div>
        ))}
        <div ref={bottomRef} />
      </main>

      <div className="session-status" role="status">
        {progress || (session.busy && !approvals.length ? "処理中…" : "")}
        {session.subagents.length > 0 && <div>サブエージェント実行中 · {session.subagents.map((item) => item.name).join("、")}</div>}
      </div>
      {attachments.length > 0 && (
        <div className="attachments">
          {attachments.map((part, index) => (
            <button key={index} className="btn" type="button"
              onClick={() => setAttachments((items) => items.filter((_, i) => i !== index))}>
              {part.type === "image" ? "画像" : "音声"} {index + 1} ×
            </button>
          ))}
        </div>
      )}
      <form className="composer" onSubmit={(e) => void handleSubmit(e)}>
        <input type="file" multiple hidden ref={fileRef} accept={ACCEPTED_MEDIA.join(",")}
          onChange={(event) => {
            void selectAttachments(Array.from(event.target.files ?? []));
            event.target.value = "";
          }} />
        <button className="btn" type="button" onClick={() => fileRef.current?.click()} disabled={blocked}
          aria-label="画像・音声ファイルを添付" title="画像・音声ファイルを添付">＋</button>
        <input
          className="composer-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={blocked}
          placeholder={
            approvals.length > 0
              ? "上のリクエストを承認または拒否してください"
              : isRunning
                ? "応答を受信中…"
                : "メッセージを入力"
          }
          autoComplete="off"
        />
        {isRunning ? (
          <button
            type="button"
            className="btn btn-danger"
            onClick={() => {
              agentRef.current?.abortRun();
            }}
          >
            停止
          </button>
        ) : (
          <button
            type="submit"
            className="btn btn-primary"
            disabled={blocked || (!input.trim() && !attachments.length)}
          >
            送信
          </button>
        )}
      </form>
    </div>
  );
}
