import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  randomUUID,
  type AgentSubscriber,
  type Message,
  type ToolCall,
  type ToolMessage,
} from "@ag-ui/client";
import {
  APPROVAL_TOOL_NAME,
  FRONTEND_TOOLS,
  ServerHistoryHttpAgent,
  extractToolResults,
  findPendingApproval,
  loadThreadMessages,
  parseApprovalArgs,
} from "./agui";

const THREAD_STORAGE_KEY = "my-agents:ag-ui:threadId";
const AG_UI_URL = import.meta.env.VITE_AG_UI_URL || "/ag-ui";

interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

function readOrCreateThreadId(): string {
  try {
    const existing = window.localStorage.getItem(THREAD_STORAGE_KEY);
    if (existing && existing.trim()) {
      return existing;
    }
  } catch {
    // Ignore storage unavailability.
  }
  const fresh = randomUUID();
  persistThreadId(fresh);
  return fresh;
}

function persistThreadId(threadId: string): void {
  try {
    window.localStorage.setItem(THREAD_STORAGE_KEY, threadId);
  } catch {
    // Ignore storage unavailability.
  }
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
  const [threadId, setThreadId] = useState<string>(() => readOrCreateThreadId());
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isRunning, setIsRunning] = useState(false);
  const [isHydrating, setIsHydrating] = useState(true);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);

  const agentRef = useRef<ServerHistoryHttpAgent | null>(null);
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
      threadId,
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
      onRunFinalized: () => {
        if (!cancelled) {
          setIsRunning(false);
        }
      },
    };
    const { unsubscribe } = agent.subscribe(subscriber);

    loadThreadMessages(AG_UI_URL, threadId)
      .then((history) => {
        if (cancelled) {
          return;
        }
        agent.setMessages(history);
        setMessages([...history]);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setErrorText(err instanceof Error ? err.message : "履歴の読み込みに失敗しました");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsHydrating(false);
        }
      });

    return () => {
      cancelled = true;
      unsubscribe();
      agent.abortRun();
      if (agentRef.current === agent) {
        agentRef.current = null;
      }
    };
  }, [threadId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isRunning]);

  const toolResults = useMemo(() => extractToolResults(messages), [messages]);
  const pendingApproval = useMemo(() => findPendingApproval(messages), [messages]);

  const executeRun = useCallback(async () => {
    const agent = agentRef.current;
    if (!agent || isRunning) {
      return;
    }
    setErrorText(null);
    setIsRunning(true);
    try {
      await agent.runAgent({ tools: FRONTEND_TOOLS });
    } catch (err: unknown) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setErrorText(err instanceof Error ? err.message : "リクエストに失敗しました");
      }
    } finally {
      setIsRunning(false);
    }
  }, [isRunning]);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = input.trim();
    const agent = agentRef.current;
    if (!trimmed || !agent || isRunning || pendingApproval !== null) {
      return;
    }
    setInput("");
    agent.addMessage({
      id: randomUUID(),
      role: "user",
      content: trimmed,
    });
    setMessages([...agent.messages]);
    await executeRun();
  };

  const handleApprove = async (toolCallId: string) => {
    const agent = agentRef.current;
    if (!agent || isRunning) {
      return;
    }
    agent.addMessage({
      id: randomUUID(),
      role: "tool",
      toolCallId,
      content: JSON.stringify({ approved: true }),
    });
    setMessages([...agent.messages]);
    await executeRun();
  };

  const handleNewThread = () => {
    agentRef.current?.abortRun();
    const nextThreadId = randomUUID();
    persistThreadId(nextThreadId);
    setThreadId(nextThreadId);
    setInput("");
    setIsRunning(false);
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
    if (call.function.name === APPROVAL_TOOL_NAME) {
      const parsed = parseApprovalArgs(call.function.arguments);
      if (result) {
        return (
          <div key={call.id} className="approval-resolved">
            承認済み: {parsed.action}
          </div>
        );
      }
      return (
        <div key={call.id} className="approval-card">
          <div className="approval-label">承認リクエスト</div>
          <div className="approval-action">{parsed.action}</div>
          {parsed.detail ? <pre className="tool-pre">{parsed.detail}</pre> : null}
          <button
            type="button"
            className="btn btn-primary"
            disabled={isRunning}
            onClick={() => {
              void handleApprove(call.id);
            }}
          >
            承認
          </button>
        </div>
      );
    }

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
          <span className="thread-chip">{threadId.slice(0, 8)}</span>
          {isRunning ? <span className="status-dot" aria-label="実行中" /> : null}
        </div>
        <div className="header-actions">
          {installPrompt ? (
            <button type="button" className="btn btn-primary" onClick={() => void handleInstall()}>
              インストール
            </button>
          ) : null}
          <button type="button" className="btn" onClick={handleNewThread}>
            新規
          </button>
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
            AG-UI サーバー履歴モードで接続しています。メッセージを送って会話を開始してください。
          </div>
        ) : (
          messages.map((message) => {
            if (message.role === "user") {
              return (
                <div key={message.id} className="msg-row">
                  <div className="bubble bubble-user">{renderMessageText(message.content)}</div>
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
                  {hasText ? <div className="bubble bubble-assistant">{text}</div> : null}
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
        <div ref={bottomRef} />
      </main>

      <form className="composer" onSubmit={(e) => void handleSubmit(e)}>
        <input
          className="composer-input"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={isRunning || isHydrating || pendingApproval !== null}
          placeholder={
            pendingApproval !== null
              ? "上の承認ボタンを押してください"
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
            disabled={isHydrating || pendingApproval !== null || !input.trim()}
          >
            送信
          </button>
        )}
      </form>
    </div>
  );
}
