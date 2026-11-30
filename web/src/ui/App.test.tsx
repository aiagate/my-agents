import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { TimelineItem } from "../client/types";
import { App } from "./App";

interface ServerState {
  items: TimelineItem[];
  nextBefore?: string;
  history?: Record<string, TimelineItem[]>;
  posts: Array<{ message: string }>;
  vapidFailure: boolean;
  vapidPublicKey: string | null;
  chatFailure: boolean;
  pushDeleteFailure: boolean;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function item(
  item_id: string,
  origin: TimelineItem["origin"],
  content: string,
  kind: TimelineItem["kind"] = "turn",
): TimelineItem {
  return { item_id, kind, content, origin, created_at: "2025-01-01T00:00:00Z", event_id: null };
}

class FakeEventSource {
  static instance: FakeEventSource;
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;

  constructor(readonly url: string) {
    FakeEventSource.instance = this;
  }

  close() {}

  static open() {
    act(() => FakeEventSource.instance.onopen?.());
  }

  static deliver(record: TimelineItem) {
    act(() => FakeEventSource.instance.onmessage?.({ data: JSON.stringify(record) }));
  }
}

function installFetch(state: ServerState) {
  const fetchMock = vi.fn(async (input: string, init?: RequestInit) => {
    if (input.startsWith("/timeline?before=")) {
      const before = new URL(input, "https://local.test").searchParams.get("before") ?? "";
      const items = state.history?.[before];
      if (items !== undefined) {
        const nextBefore = items[0]?.item_id;
        return jsonResponse({ items, next_before: nextBefore && state.history?.[nextBefore] ? nextBefore : null });
      }
    }
    switch (input) {
      case "/timeline":
        return jsonResponse({ items: state.items, next_before: state.nextBefore ?? null });
      case "/push/vapid-public-key":
        return state.vapidFailure
          ? jsonResponse({ error: "vapid_error", message: "vapid unavailable" }, 500)
          : jsonResponse({ public_key: state.vapidPublicKey });
      case "/push/subscriptions":
        if (init?.method === "DELETE" && state.pushDeleteFailure) {
          return jsonResponse({ error: "storage", message: "delete failed" }, 500);
        }
        return jsonResponse({ status: "ok" });
      case "/chat": {
        const body = JSON.parse(String(init?.body)) as { message: string };
        state.posts.push(body);
        if (state.chatFailure) {
          return jsonResponse({ error: "chat_failed", message: "chat unavailable" }, 500);
        }
        const id = String(state.items.length + 1);
        state.items.push(item(id, "user", body.message));
        return jsonResponse({ message_id: id }, 202);
      }
      default:
        return jsonResponse({ error: "not_found", message: input }, 404);
    }
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const PUSH_P256DH = new Uint8Array([1, 2, 3]).buffer;
const PUSH_AUTH = new Uint8Array([4, 5, 6]).buffer;

function fakePushSubscription(
  applicationServerKey: ArrayBuffer = new Uint8Array([1, 2, 3]).buffer,
): PushSubscription {
  return {
    endpoint: "https://push.example.test/subscription",
    options: { userVisibleOnly: true, applicationServerKey },
    getKey: (name: string) => (name === "p256dh" ? PUSH_P256DH : PUSH_AUTH),
    unsubscribe: vi.fn(async () => true),
  } as unknown as PushSubscription;
}

function stubBrowser(subscription?: PushSubscription): void {
  const registration =
    subscription === undefined
      ? undefined
      : { pushManager: { getSubscription: vi.fn(async () => subscription) } };
  vi.stubGlobal("navigator", {
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
    maxTouchPoints: 0,
    onLine: true,
    serviceWorker: {
      getRegistration: vi.fn(async () => registration),
      ready: Promise.resolve(registration),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    },
  });
  vi.stubGlobal("Notification", {
    permission: "default",
    requestPermission: vi.fn(async () => "default"),
  });
  vi.stubGlobal("PushManager", class {});
}


let state: ServerState;

beforeEach(() => {
  stubBrowser();
  vi.stubGlobal("EventSource", FakeEventSource);
  state = {
    items: [],
    posts: [],
    vapidFailure: false,
    vapidPublicKey: null,
    chatFailure: false,
    pushDeleteFailure: false,
  };
});

afterEach(() => {
  vi.unstubAllGlobals();
});

function send(message: string) {
  fireEvent.change(screen.getByLabelText("メッセージ"), { target: { value: message } });
  fireEvent.click(screen.getByLabelText("送信"));
}

describe("App", () => {
  it("renders one history with user speech, safe Markdown, and reactions", async () => {
    state.items = [
      item("1", "user", "こんにちは"),
      item("2", "reply", "**bold** reply with <script>bad()</script>"),
      item("3", "proactive", "プロアクティブな声"),
      item("4", "reply", "👋", "reaction"),
    ];
    const fetchMock = installFetch(state);
    render(<App />);

    expect(await screen.findByText("bold")).toBeInTheDocument();
    expect(screen.getByText("こんにちは")).toBeInTheDocument();
    expect(screen.getByText("プロアクティブな声")).toBeInTheDocument();
    expect(screen.getByText("👋")).toBeInTheDocument();
    expect(screen.getByText(/<script>bad\(\)<\/script>/)).toBeInTheDocument();
    expect(document.querySelector(".prose script")).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith("/timeline", { signal: expect.any(AbortSignal) });
    expect(FakeEventSource.instance.url).toBe("/stream");
  });

  it("retries older pages, preserving their order across live items and refreshes", async () => {
    state.items = [item("04", "user", "Latest page")];
    state.nextBefore = "04";
    const fetchMock = installFetch(state);
    render(<App />);

    const more = await screen.findByRole("button", { name: "以前の会話を読み込む" });
    fireEvent.click(more);
    expect(await screen.findByText("以前の会話を取得できませんでした。")).toBeInTheDocument();

    state.history = {
      "04": [item("02", "reply", "Previous page"), item("03", "user", "Third message")],
      "02": [item("01", "user", "Oldest message")],
    };
    fireEvent.click(more);
    const previous = await screen.findByText("Previous page");
    const latest = screen.getByText("Latest page");
    expect(previous.compareDocumentPosition(latest)).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(screen.queryByText("以前の会話を取得できませんでした。")).toBeNull();

    FakeEventSource.deliver(item("05", "reply", "Live message"));
    state.items = [item("05", "reply", "Live message")];
    state.nextBefore = "05";
    FakeEventSource.open();
    await waitFor(() => {
      expect(fetchMock.mock.calls.filter(([path]) => path === "/timeline")).toHaveLength(2);
    });
    expect(screen.getAllByText("Live message")).toHaveLength(1);
    expect(screen.getByText("Third message")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "以前の会話を読み込む" }));
    const oldest = await screen.findByText("Oldest message");
    expect(oldest.compareDocumentPosition(screen.getByText("Previous page"))).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    expect(screen.queryByRole("button", { name: "以前の会話を読み込む" })).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith("/timeline?before=02", { signal: undefined });
  });

  it("accepts a correction while Sora is working and renders only delivered replies", async () => {
    installFetch(state);
    render(<App />);
    FakeEventSource.open();

    send("明日の天気は？");
    expect(await screen.findByText("明日の天気は？")).toBeInTheDocument();
    FakeEventSource.deliver(item("status-working", null, "working", "status"));
    expect(screen.getByRole("status")).toHaveTextContent("作業中");

    send("京都のほうね");
    expect(await screen.findByText("京都のほうね")).toBeInTheDocument();
    expect(state.posts).toEqual([{ message: "明日の天気は？" }, { message: "京都のほうね" }]);

    const reply = item("3", "reply", "京都のほうですね", "turn");
    FakeEventSource.deliver(reply);
    FakeEventSource.deliver(reply);
    FakeEventSource.deliver(item("4", "reply", "👍", "reaction"));
    FakeEventSource.deliver(item("status-idle", null, "idle", "status"));

    expect(await screen.findAllByText("京都のほうですね")).toHaveLength(1);
    expect(screen.getByText("👍")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("接続済み");
    expect(screen.getByRole("status")).not.toHaveTextContent("作業中");
  });

  it("recovers missed messages when the stream reconnects", async () => {
    state.items = [item("1", "user", "前の発言")];
    installFetch(state);
    render(<App />);
    expect(await screen.findByText("前の発言")).toBeInTheDocument();

    FakeEventSource.open();
    state.items.push(item("2", "proactive", "画面を閉じている間の声"));
    FakeEventSource.open();

    expect(await screen.findByText("画面を閉じている間の声")).toBeInTheDocument();
    expect(screen.getAllByText("前の発言")).toHaveLength(1);
  });

  it("shows a background failure outside the conversation while keeping the reply", async () => {
    state.items = [item("1", "reply", "既存の返信")];
    installFetch(state);
    render(<App />);
    expect(await screen.findByText("既存の返信")).toBeInTheDocument();

    FakeEventSource.deliver(item("2", null, "記憶を更新できませんでした", "error"));
    expect(await screen.findByRole("alert")).toHaveTextContent("記憶を更新できませんでした");
    expect(screen.getByText("既存の返信")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "閉じる" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("reports a send failure without adding a conversation message", async () => {
    state.chatFailure = true;
    installFetch(state);
    render(<App />);

    send("失敗する質問");

    expect(await screen.findByRole("alert")).toHaveTextContent("chat unavailable");
    expect(screen.queryByText("失敗する質問")).not.toBeInTheDocument();
    expect(state.posts).toEqual([{ message: "失敗する質問" }]);
  });

  it("falls back to tab notifications when the VAPID fetch fails", async () => {
    state.vapidFailure = true;
    installFetch(state);
    render(<App />);

    expect(await screen.findByText("通知オフ")).toBeInTheDocument();
    expect(screen.queryByText("通知を確認中…")).not.toBeInTheDocument();
  });

  it("re-registers a matching push subscription on load", async () => {
    const subscription = fakePushSubscription();
    stubBrowser(subscription);
    state.vapidPublicKey = "AQID";
    const fetchMock = installFetch(state);

    render(<App />);
    expect(await screen.findByText("通知オン")).toBeInTheDocument();

    await waitFor(() => {
      const posts = fetchMock.mock.calls.filter(
        (call) =>
          String(call[0]) === "/push/subscriptions" &&
          call[1]?.method === "POST",
      );
      expect(posts).toHaveLength(1);
    });
    const post = fetchMock.mock.calls.find(
      (call) =>
        String(call[0]) === "/push/subscriptions" &&
        call[1]?.method === "POST",
    );
    expect(JSON.parse(String(post?.[1]?.body))).toEqual({
      endpoint: subscription.endpoint,
      keys: { p256dh: "AQID", auth: "BAUG" },
    });
  });

  it("drops a subscription created with a stale VAPID key on load", async () => {
    const subscription = fakePushSubscription(new Uint8Array([9, 9, 9]).buffer);
    stubBrowser(subscription);
    state.vapidPublicKey = "AQID";
    installFetch(state);

    render(<App />);

    await waitFor(() => {
      expect(subscription.unsubscribe).toHaveBeenCalledTimes(1);
    });
    expect(await screen.findByText("通知オフ")).toBeInTheDocument();
    expect(screen.queryByText("通知オン")).not.toBeInTheDocument();
  });

  it("retries a failed disable with DELETE instead of POST", async () => {
    const subscription = fakePushSubscription();
    stubBrowser(subscription);
    state.vapidPublicKey = "AQID";
    state.pushDeleteFailure = true;
    const fetchMock = installFetch(state);

    render(<App />);
    fireEvent.click(screen.getByText("通知"));
    fireEvent.click(await screen.findByRole("button", { name: "通知をオフにする" }));

    expect(await screen.findByText("通知の設定に失敗")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "再試行" }));

    await waitFor(() => {
      const deletes = fetchMock.mock.calls.filter(
        (call) => call[1]?.method === "DELETE",
      );
      expect(deletes).toHaveLength(2);
    });
    const posts = fetchMock.mock.calls.filter(
      (call) =>
        String(call[0]) === "/push/subscriptions" && call[1]?.method === "POST",
    );
    expect(posts).toHaveLength(1);
  });
});
