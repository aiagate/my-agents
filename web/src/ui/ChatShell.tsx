import {
  AssistantRuntimeProvider,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useExternalStoreRuntime,
} from "@assistant-ui/react";
import { useIsMutating, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, TriangleAlert } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { ApiError, getTimeline, getVapidPublicKey, sendChat } from "../client/api";
import { ForegroundNotificationManager } from "../client/notifications";
import { ConversationStream } from "../client/stream";
import type { ConnectionStatus, TimelineItem, TimelineResponse } from "../client/types";
import { MarkdownMessage } from "./Markdown";
import { PushSettings } from "./PushSettings";
import { mergeTimeline, type TimelineCache } from "./timeline";
import { useProactivePush } from "./usePush";

const TIMELINE_KEY = ["timeline"] as const;
const SEND_KEY = ["send-chat"] as const;
const STATUS: Record<ConnectionStatus, { label: string; dot: string }> = {
  connecting: { label: "接続中", dot: "bg-amber-400" },
  live: { label: "接続済み", dot: "bg-teal-400" },
  reconnecting: { label: "再接続中", dot: "bg-amber-400 status-pulse" },
  offline: { label: "オフライン", dot: "bg-rose-400" },
};

function describeSendError(cause: unknown): string {
  if (cause instanceof ApiError) {
    return `送信に失敗しました。${cause.message}（${cause.kind} / ${cause.status}）`;
  }
  return "送信に失敗しました。もう一度お試しください。";
}

const UserMessage = () => (
  <MessagePrimitive.Root className="flex justify-end">
    <div className="max-w-[85%] rounded-2xl rounded-br-md border border-violet-glow/25 bg-violet-glow/10 px-4 py-2.5 text-[0.9375rem] leading-relaxed text-ink">
      <MessagePrimitive.Parts components={{ Text: ({ text }) => <p className="whitespace-pre-wrap break-words">{text}</p> }} />
    </div>
  </MessagePrimitive.Root>
);

const AssistantMessage = ({ reaction }: { reaction: boolean }) => (
  <MessagePrimitive.Root className="flex justify-start">
    <div className="max-w-[92%] rounded-2xl rounded-bl-md border border-line bg-panel-raised px-4 py-3">
      <MessagePrimitive.Parts components={{
        Text: ({ text }) => reaction ? <p className="text-xl">{text}</p> : <MarkdownMessage text={text} />,
      }} />
    </div>
  </MessagePrimitive.Root>
);

function ErrorNotice({ children }: { children: string }) {
  return (
    <p role="alert" className="mx-auto flex w-full max-w-3xl items-start gap-2 px-4 py-2 text-xs text-rose-300">
      <TriangleAlert size={14} className="shrink-0" aria-hidden="true" />
      {children}
    </p>
  );
}

export function ChatShell() {
  const queryClient = useQueryClient();
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>("connecting");
  const [working, setWorking] = useState(false);
  const timelineQuery = useQuery<TimelineCache>({
    queryKey: TIMELINE_KEY,
    queryFn: ({ signal }) => getTimeline(signal),
    structuralSharing: (previous, incoming) =>
      mergeTimeline(previous as TimelineCache | undefined, incoming as TimelineCache),
  });
  // Fetched ahead of the click so Web Push can subscribe inside the tap task.
  const vapidQuery = useQuery({
    queryKey: ["push", "vapid-public-key"],
    queryFn: getVapidPublicKey,
    staleTime: Number.POSITIVE_INFINITY,
  });
  const push = useProactivePush(
    vapidQuery.isLoading ? undefined : (vapidQuery.data ?? { public_key: null }),
  );
  useEffect(() => {
    const notifications = new ForegroundNotificationManager();
    let stream: ConversationStream | undefined;
    try {
      stream = new ConversationStream({
        onItem: (item) => {
          if (item.kind === "status") {
            setWorking(item.content === "working");
            return;
          }
          const previous = queryClient.getQueryData<TimelineCache>(TIMELINE_KEY);
          if (previous?.items.some((existing) => existing.item_id === item.item_id)) return;
          queryClient.setQueryData<TimelineCache>(TIMELINE_KEY, { items: [item] });
          notifications.handleItem(item);
        },
        onStatusChange: setConnectionStatus,
        onOpen: () => {
          void queryClient.invalidateQueries({ queryKey: TIMELINE_KEY });
        },
      });
    } catch {
      setConnectionStatus("offline");
    }
    return () => {
      stream?.close();
      notifications.dispose();
    };
  }, [queryClient]);
  const [sendError, setSendError] = useState<string | null>(null);
  const isSending = useIsMutating({ mutationKey: SEND_KEY }) > 0;
  const mutation = useMutation({
    mutationKey: SEND_KEY,
    mutationFn: sendChat,
    onError: (cause) => setSendError(describeSendError(cause)),
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: TIMELINE_KEY });
    },
  });
  const [history, setHistory] = useState<TimelineResponse>();
  const loadHistory = useMutation({
    mutationFn: (before: string) => getTimeline(undefined, before),
    onSuccess: (page) => setHistory((previous) => ({
      items: mergeTimeline(previous, page).items,
      next_before: page.next_before,
    })),
  });
  const before = history === undefined ? timelineQuery.data?.next_before : history.next_before;
  const entries = useMemo(() => {
    const latest = timelineQuery.data;
    const items = history && latest ? mergeTimeline(history, latest).items : (latest ?? history)?.items;
    return (items ?? []).filter((item) => item.kind === "turn" || item.kind === "reaction");
  }, [history, timelineQuery.data]);
  const lastError = timelineQuery.data?.items.filter((item) => item.kind === "error").at(-1);
  const [dismissedError, setDismissedError] = useState<string | null>(null);
  const runtime = useExternalStoreRuntime<TimelineItem>({
    messages: entries,
    isRunning: false,
    onNew: async (message) => {
      const text = message.content.map((part) => (part.type === "text" ? part.text : "")).join("").trim();
      if (text === "") return;
      setSendError(null);
      mutation.mutate(text);
    },
    convertMessage: (item) => ({
      id: item.item_id,
      role: item.origin === "user" ? "user" : "assistant",
      content: [{ type: "text", text: item.content }],
      createdAt: new Date(item.created_at),
      metadata: { custom: { reaction: item.kind === "reaction" } },
    }),
  });

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <main className="flex h-full min-h-0 flex-col bg-void text-ink">
        <header
          className="flex items-center justify-between gap-3 border-b border-line/80 bg-void/80 px-4 pb-3"
          style={{ paddingTop: "calc(0.75rem + env(safe-area-inset-top))" }}
        >
          <div>
            <h1 className="text-sm font-semibold">Sora</h1>
            <p role="status" className="flex items-center gap-1.5 text-xs text-ink-muted">
              <span aria-hidden="true" className={`h-1.5 w-1.5 rounded-full ${STATUS[connectionStatus].dot}`} />
              {STATUS[connectionStatus].label}
              {connectionStatus === "live" && working ? " · 作業中" : null}
            </p>
          </div>
          <PushSettings {...push} />
        </header>
        {lastError && lastError.item_id !== dismissedError ? (
          <div className="flex items-center gap-3 border-b border-rose-400/25 bg-panel px-4">
            <ErrorNotice>{lastError.content}</ErrorNotice>
            <button type="button" className="text-xs text-ink-muted" onClick={() => setDismissedError(lastError.item_id)}>
              閉じる
            </button>
          </div>
        ) : null}

        <ThreadPrimitive.Root className="flex min-h-0 flex-1 flex-col">
          <ThreadPrimitive.Viewport className="flex-1 overflow-y-auto px-4 py-5">
            {timelineQuery.isLoading ? <p className="text-center text-xs text-ink-muted">読み込み中…</p> : null}
            {timelineQuery.isError ? <ErrorNotice>会話履歴を取得できませんでした。</ErrorNotice> : null}
            {before ? (
              <div className="mb-4 flex justify-center">
                <button
                  type="button"
                  className="rounded-md border border-line px-3 py-1.5 text-xs text-ink-muted hover:text-ink disabled:opacity-50"
                  disabled={loadHistory.isPending}
                  onClick={() => loadHistory.mutate(before)}
                >
                  {loadHistory.isPending ? "読み込み中…" : "以前の会話を読み込む"}
                </button>
              </div>
            ) : null}
            {loadHistory.isError ? <ErrorNotice>以前の会話を取得できませんでした。</ErrorNotice> : null}
            {entries.length === 0 && !timelineQuery.isLoading && !timelineQuery.isError ? (
              <p className="px-6 py-10 text-center text-sm text-ink-muted">Sora に話しかけてみましょう。</p>
            ) : null}
            <div className="mx-auto flex w-full max-w-3xl flex-col gap-4">
              <ThreadPrimitive.Messages>
                {({ message }) => message.role === "user" ? <UserMessage /> : (
                  <AssistantMessage reaction={message.metadata.custom["reaction"] === true} />
                )}
              </ThreadPrimitive.Messages>
            </div>
            <ThreadPrimitive.ViewportFooter />
          </ThreadPrimitive.Viewport>

          <div
            className="border-t border-line/80 bg-void/85 px-3 pt-3"
            style={{
              paddingBottom: "calc(0.75rem + env(safe-area-inset-bottom))",
              paddingLeft: "calc(0.75rem + env(safe-area-inset-left))",
              paddingRight: "calc(0.75rem + env(safe-area-inset-right))",
            }}
          >
            <ComposerPrimitive.Root className="mx-auto flex w-full max-w-3xl items-end gap-2 rounded-2xl border border-line bg-panel px-3 py-2 focus-within:border-violet-glow/45">
              <ComposerPrimitive.Input
                aria-label="メッセージ" placeholder="メッセージを送信…" rows={1}
                className="max-h-40 min-h-8 flex-1 resize-none bg-transparent py-1 text-[0.9375rem] leading-relaxed text-ink outline-none placeholder:text-ink-muted/70"
              />
              <ComposerPrimitive.Send
                aria-label="送信"
                className="mb-0.5 rounded-xl bg-violet-glow p-2 text-[#0b0716] transition hover:bg-[#a294ff] disabled:cursor-not-allowed disabled:opacity-35"
              >
                <ArrowUp size={17} strokeWidth={2.5} aria-hidden="true" />
              </ComposerPrimitive.Send>
            </ComposerPrimitive.Root>
            {isSending ? <p role="status" className="mx-auto mt-1.5 max-w-3xl text-xs text-ink-muted">送信中…</p> : null}
            {sendError ? <ErrorNotice>{sendError}</ErrorNotice> : null}
          </div>
        </ThreadPrimitive.Root>
      </main>
    </AssistantRuntimeProvider>
  );
}
