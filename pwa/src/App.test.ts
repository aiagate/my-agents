// @vitest-environment jsdom
import { flushSync, mount, tick, unmount } from "svelte";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import App from "./App.svelte";
import indexHtml from "../index.html?raw";
import stylesCss from "./styles.css?raw";

class SessionSource {
  static instances: SessionSource[] = [];
  onmessage?: (event: { data: string }) => void;
  close = vi.fn();
  constructor(readonly url: string) {
    SessionSource.instances.push(this);
  }
  sync(activeTurnId: string | null = null, lastOutcome: string | null = null) {
    const snapshot = { busy: !!activeTurnId, activeTurnId, lastOutcome, interrupts: [], subagents: [] };
    this.onmessage?.({ data: JSON.stringify({ type: "STATE_SNAPSHOT", snapshot }) });
    this.onmessage?.({ data: JSON.stringify({ type: "MESSAGES_SNAPSHOT", messages: [] }) });
    flushSync();
  }
}

function render() {
  vi.stubGlobal("EventSource", SessionSource);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  const fetch = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
  vi.stubGlobal("fetch", fetch);
  const target = document.createElement("div");
  document.body.append(target);
  const app = mount(App, { target });
  flushSync();
  onTestFinished(async () => {
    await unmount(app);
    target.remove();
  });
  return {
    fetch,
    target,
    editor: target.querySelector("textarea")!,
    button: (label: string) => [...target.querySelectorAll("button")].find((b) =>
      b.getAttribute("aria-label") === label || b.textContent?.trim() === label),
    source: () => SessionSource.instances.at(-1)!,
  };
}

afterEach(() => {
  SessionSource.instances = [];
  sessionStorage.clear();
  localStorage.clear();
  document.documentElement.removeAttribute("data-theme");
  vi.unstubAllGlobals();
});

it("toggles the desktop sidebar once per shortcut without intercepting mobile input", async () => {
  vi.stubGlobal("innerWidth", 1280);
  const { target, editor } = render();
  const press = (options: KeyboardEventInit) => {
    const event = new KeyboardEvent("keydown", { key: "b", bubbles: true, cancelable: true, ...options });
    editor.dispatchEvent(event);
    flushSync();
    return event.defaultPrevented;
  };
  expect(press({ metaKey: true })).toBe(true);
  press({ metaKey: true, repeat: true });
  expect(target.querySelector(".sidebar-collapsed")).toBeTruthy();
  expect(press({ ctrlKey: true })).toBe(true);
  expect(target.querySelector(".sidebar-collapsed")).toBeNull();
  expect(press({ ctrlKey: true, shiftKey: true })).toBe(false);
  expect(press({ metaKey: true, isComposing: true })).toBe(false);
  vi.stubGlobal("innerWidth", 390);
  expect(press({ metaKey: true })).toBe(false);
  await tick();
});

it("toggles the desktop sidebar from its header button while keeping the draft", () => {
  vi.stubGlobal("innerWidth", 1280);
  const { target, editor, button } = render();
  editor.value = "下書き";
  editor.dispatchEvent(new Event("input", { bubbles: true }));
  flushSync();
  const toggle = button("サイドバーを閉じる")!;
  expect(toggle.getAttribute("aria-expanded")).toBe("true");
  toggle.click();
  flushSync();
  expect(target.querySelector(".sidebar-collapsed")).toBeTruthy();
  expect(button("サイドバーを開く")?.getAttribute("aria-expanded")).toBe("false");
  expect(localStorage.getItem("my-agents-sidebar-collapsed")).toBe("true");
  expect(editor.value).toBe("下書き");
  editor.dispatchEvent(new KeyboardEvent("keydown", { key: "b", bubbles: true, cancelable: true, ctrlKey: true }));
  flushSync();
  expect(target.querySelector(".sidebar-collapsed")).toBeNull();
  expect(localStorage.getItem("my-agents-sidebar-collapsed")).toBe("false");
});

it("restores the saved sidebar state and toggles when browser storage is unavailable", () => {
  vi.stubGlobal("innerWidth", 1280);
  localStorage.setItem("my-agents-sidebar-collapsed", "true");
  const restored = render();
  expect(restored.target.querySelector(".sidebar-collapsed")).toBeTruthy();
  expect(restored.button("サイドバーを開く")).toBeTruthy();
  const getItem = vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
    throw new Error("blocked");
  });
  const setItem = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
    throw new Error("blocked");
  });
  onTestFinished(() => {
    getItem.mockRestore();
    setItem.mockRestore();
  });
  const { target, button } = render();
  expect(target.querySelector(".sidebar-collapsed")).toBeNull();
  button("サイドバーを閉じる")!.click();
  flushSync();
  expect(target.querySelector(".sidebar-collapsed")).toBeTruthy();
  expect(button("サイドバーを開く")).toBeTruthy();
});

it("refreshes on return, ignores old snapshots, and stops only the server turn shown", async () => {
  const { fetch, button, source, target } = render();
  const old = source();
  old.sync("before-lock");
  document.dispatchEvent(new Event("visibilitychange"));
  flushSync();
  expect(old.close).toHaveBeenCalledOnce();
  expect(source().url).toBe("/ag-ui/connect");
  expect(button("停止")?.disabled).toBe(true);
  source().sync("after-lock");
  old.sync("obsolete");
  expect(fetch).not.toHaveBeenCalled();
  button("停止")!.click();
  await vi.waitFor(() => expect(SessionSource.instances).toHaveLength(3));
  expect(fetch).toHaveBeenCalledExactlyOnceWith("/ag-ui/turns/after-lock/stop", { method: "POST", redirect: "error" });
  source().sync(null, "cancelled");
  expect(target.textContent).toContain("応答を停止しました");
  expect(button("停止")).toBeUndefined();
});

it("labels worker approvals but not approvals for the active turn", () => {
  const { source, target } = render();
  source().onmessage?.({
    data: JSON.stringify({
      type: "STATE_SNAPSHOT",
      snapshot: {
        busy: true,
        activeTurnId: "turn-1",
        lastOutcome: null,
        interrupts: [
          { id: "main", reason: "approval", message: "main action", metadata: { taskId: "turn-1" } },
          { id: "worker", reason: "approval", message: "worker action", metadata: { taskId: "worker-1" } },
        ],
        subagents: [],
      },
    }),
  });
  flushSync();
  expect([...target.querySelectorAll(".approval-label")].map((el) => el.textContent?.replace(/\s+/g, " ").trim()))
    .toEqual(["承認リクエスト", "承認リクエスト worker-1"]);
});

it("displays running subagent prompt summaries", () => {
  const { source, target } = render();
  source().onmessage?.({
    data: JSON.stringify({
      type: "STATE_SNAPSHOT",
      snapshot: {
        busy: false,
        activeTurnId: null,
        lastOutcome: null,
        interrupts: [],
        subagents: [
          { id: "job-1", name: "競合調査をまとめる" },
          { id: "job-2", name: "ドキュメントの差分を確認して要約…" },
        ],
      },
    }),
  });
  flushSync();
  expect(target.querySelector(".app > .session-status")?.textContent).toContain(
    "サブエージェント実行中 · 競合調査をまとめる、ドキュメントの差分を確認して要約…",
  );
});

it("collapses tool calls with name and status, revealing args and result on expand", () => {
  const { source, target } = render();
  source().onmessage?.({
    data: JSON.stringify({
      type: "MESSAGES_SNAPSHOT",
      messages: [
        {
          id: "assistant-1",
          role: "assistant",
          content: "",
          toolCalls: [{
            id: "call-1",
            type: "function",
            function: { name: "dispatch_worker", arguments: JSON.stringify({ task: "調査" }) },
          }],
        },
        { id: "tool-1", role: "tool", toolCallId: "call-1", content: "RESULT_TEXT" },
      ],
    }),
  });
  flushSync();
  const card = target.querySelector<HTMLDetailsElement>("details.tool-card")!;
  expect(card).toBeTruthy();
  expect(card.open).toBe(false);
  expect(card.querySelector(".tool-name")?.textContent).toBe("dispatch_worker");
  expect(card.querySelector(".tool-header .tool-chevron svg")).toBeTruthy();
  expect(card.querySelector('[aria-label="完了"]')).toBeTruthy();
  expect(card.querySelector(".tool-details")).toBeNull();

  card.open = true;
  card.dispatchEvent(new Event("toggle"));
  flushSync();
  const pres = [...card.querySelectorAll(".tool-body .tool-pre")].map((el) => el.textContent);
  expect(pres).toEqual(['{\n  "task": "調査"\n}', "RESULT_TEXT"]);
});

it("keeps multiline drafts editable during a turn and offline without sending on IME confirmation or reconnection", () => {
  sessionStorage.setItem("my-agents.draft", "前の下書き");
  const { fetch, editor, button, source } = render();
  source().sync("in-progress");
  expect(editor.value).toBe("前の下書き");
  expect(editor.disabled).toBe(false);
  editor.value = "次の質問\n変換中";
  editor.dispatchEvent(new Event("input", { bubbles: true }));
  window.dispatchEvent(new Event("offline"));
  flushSync();
  expect(sessionStorage.getItem("my-agents.draft")).toBe(editor.value);
  expect(button("停止")?.disabled).toBe(true);
  window.dispatchEvent(new Event("online"));
  source().sync();
  expect(button("送信")?.disabled).toBe(false);
  editor.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true, metaKey: true, isComposing: true }));
  expect(editor.value).toBe("次の質問\n変換中");
  expect(fetch).not.toHaveBeenCalled();
});

it("submits with Enter on desktop, keeps Shift/Option+Enter and mobile Enter as newlines, and ignores IME confirmation", async () => {
  vi.stubGlobal("innerWidth", 1024);
  const { fetch, editor, source } = render();
  source().sync();
  editor.value = "一行目";
  editor.dispatchEvent(new Event("input", { bubbles: true }));
  flushSync();
  const press = (options: KeyboardEventInit = {}) => {
    const event = new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true, ...options });
    editor.dispatchEvent(event);
    flushSync();
    return event.defaultPrevented;
  };
  expect(press({ shiftKey: true })).toBe(false);
  expect(press({ altKey: true })).toBe(false);
  expect(press({ isComposing: true })).toBe(false);
  expect(press({ keyCode: 229 })).toBe(false);
  vi.stubGlobal("innerWidth", 1023);
  expect(press()).toBe(false);
  vi.stubGlobal("innerWidth", 1024);
  expect(fetch).not.toHaveBeenCalled();
  expect(editor.value).toBe("一行目");
  source().sync("in-progress");
  expect(press()).toBe(true);
  expect(fetch).not.toHaveBeenCalled();
  expect(editor.value).toBe("一行目");
  expect(press({ altKey: true })).toBe(false);
  expect(press({ ctrlKey: true })).toBe(true);
  expect(press({ metaKey: true })).toBe(true);
  expect(fetch).not.toHaveBeenCalled();
  expect(editor.value).toBe("一行目");
  fetch.mockImplementation(async (url, init) => {
    if (url !== "/ag-ui" || init?.method !== "POST") return new Response(null, { status: 204 });
    const body = JSON.parse(String(init.body));
    const ids = { threadId: body.threadId, runId: body.runId };
    const events = [
      { type: "RUN_STARTED", ...ids, protocolVersion: "1.0" },
      { type: "RUN_FINISHED", ...ids, outcome: { type: "success" } },
    ];
    return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  });
  source().sync();
  expect(press()).toBe(true);
  await vi.waitFor(() => expect(editor.value).toBe(""));
  await vi.waitFor(() => expect(fetch).toHaveBeenCalledWith("/ag-ui", expect.objectContaining({ method: "POST" })));
});

it("keeps the standalone viewport on the screen bottom with an opaque status bar and cover insets", () => {
  // black-translucent makes iOS lay the fixed containing block out short of
  // the screen bottom; black puts its bottom edge on the glass while cover
  // still exposes env(safe-area-inset-bottom).
  const meta = (name: string) => indexHtml.match(new RegExp(`<meta name="${name}" content="([^"]*)"`))?.[1];
  expect(meta("viewport")).toContain("viewport-fit=cover");
  expect(meta("apple-mobile-web-app-status-bar-style")).toBe("black");
});

it("sizes standalone layout to 100vh without losing the keyboard view height", () => {
  const standalone = stylesCss.match(/@media \(display-mode: standalone\) \{([\s\S]*?)\n\}/)?.[1];
  expect(standalone).toBeDefined();
  expect(standalone).toMatch(/height:\s*100vh;/);
  expect(standalone).toMatch(/height:\s*var\(--view-height,\s*100vh\);/);
});

it("uses the full layout at rest and confines keyboard panning to the visual viewport", () => {
  vi.useFakeTimers();
  onTestFinished(() => { vi.useRealTimers(); });
  const viewport = Object.assign(new EventTarget(), { width: 390, height: 912, offsetTop: 0, scale: 1 });
  vi.stubGlobal("visualViewport", viewport);
  const scrollTo = vi.fn();
  vi.stubGlobal("scrollTo", scrollTo);
  const { target, editor } = render();
  const style = target.querySelector<HTMLElement>(".app")!.style;
  const height = () => style.getPropertyValue("--view-height");
  expect(height()).toBe("");

  editor.focus();
  viewport.height = 500;
  viewport.offsetTop = 100;
  viewport.dispatchEvent(new Event("resize"));
  expect(height()).toBe("500px");
  expect(style.top).toBe("100px");

  // Blurring the editor (e.g. tapping the send button) while the keyboard is
  // still visible must not snap the composer down synchronously before click.
  editor.blur();
  expect(height()).toBe("500px");
  expect(style.top).toBe("100px");

  // Pinch zoom leaves the viewport under user control.
  vi.stubGlobal("scrollY", 32);
  window.dispatchEvent(new Event("scroll"));
  expect(scrollTo).toHaveBeenCalledWith(0, 0);
  viewport.scale = 2;
  viewport.height = 220;
  viewport.dispatchEvent(new Event("resize"));
  window.dispatchEvent(new Event("scroll"));
  expect(scrollTo).toHaveBeenCalledTimes(1);
  expect(height()).toBe("500px");

  // In iOS standalone, visualViewport.height can settle ~62px short of restingHeight
  // (missing safe-area-inset-top) after the keyboard closes. Clear --view-height anyway.
  viewport.scale = 1;
  viewport.height = 850;
  viewport.offsetTop = 0;
  viewport.dispatchEvent(new Event("resize"));
  expect(height()).toBe("");
  expect(style.top).toBe("");

  // Even if WebKit omits the final resize on keyboard dismiss, deferred blur cleanup clears it.
  editor.focus();
  viewport.height = 500;
  viewport.offsetTop = 40;
  viewport.dispatchEvent(new Event("resize"));
  expect(height()).toBe("500px");
  editor.blur();
  expect(height()).toBe("500px");
  vi.advanceTimersByTime(350);
  expect(height()).toBe("");
  expect(style.top).toBe("");

  // Orientation change resets resting bounds.
  viewport.width = 912;
  viewport.height = 390;
  viewport.dispatchEvent(new Event("resize"));
  expect(height()).toBe("");
  expect(style.top).toBe("");
});

it("measures streamed text only after the reply is rendered", async () => {
  const displayed: string[] = [];
  const info = vi.spyOn(console, "info").mockImplementation((line) => {
    if (String(line).includes('"span":"pwa_receive_to_display"')) {
      displayed.push(document.body.textContent ?? "");
    }
  });
  onTestFinished(() => info.mockRestore());
  const { fetch, editor, button, source } = render();
  source().sync();
  await vi.waitFor(() => expect(displayed).toHaveLength(1));
  displayed.length = 0;
  info.mockClear();
  fetch.mockImplementation(async (url, init) => {
    if (url !== "/ag-ui" || init?.method !== "POST") return new Response(null, { status: 204 });
    const body = JSON.parse(String(init.body));
    const ids = { threadId: body.threadId, runId: body.runId };
    const events = [
      { type: "RUN_STARTED", ...ids, protocolVersion: "1.0" },
      { type: "TEXT_MESSAGE_START", messageId: "reply", role: "assistant" },
      { type: "TEXT_MESSAGE_CONTENT", messageId: "reply", delta: "STREAMED_REPLY" },
      { type: "TEXT_MESSAGE_END", messageId: "reply" },
      { type: "RUN_FINISHED", ...ids, outcome: { type: "success" } },
    ];
    return new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""), {
      status: 200,
      headers: { "Content-Type": "text/event-stream" },
    });
  });
  editor.value = "hello";
  editor.dispatchEvent(new Event("input", { bubbles: true }));
  flushSync();
  button("送信")!.click();
  await vi.waitFor(() => expect(displayed).toHaveLength(1));
  expect(displayed[0]).toContain("STREAMED_REPLY");
});

it("logs local receive-to-display timing without message content", async () => {
  const info = vi.spyOn(console, "info").mockImplementation(() => {});
  onTestFinished(() => info.mockRestore());
  const { source } = render();
  source().onmessage?.({
    data: JSON.stringify({
      type: "STATE_SNAPSHOT",
      snapshot: { busy: false, activeTurnId: "a".repeat(32), lastOutcome: null, interrupts: [], subagents: [] },
    }),
  });
  source().onmessage?.({
    data: JSON.stringify({
      type: "MESSAGES_SNAPSHOT",
      messages: [{ id: "m", role: "assistant", content: "SECRET_MESSAGE" }],
    }),
  });
  flushSync();
  await vi.waitFor(() => expect(info.mock.calls.some(([line]) => String(line).includes("my-agents-timing"))).toBe(true));
  const lines = info.mock.calls.map(([line]) => String(line)).join("\n");
  expect(lines).toContain("pwa_receive_to_display");
  expect(lines).toContain('"clock":"performance"');
  expect(lines).toContain('"turn_id":"' + "a".repeat(32) + '"');
  expect(lines).not.toContain("SECRET_MESSAGE");
});

function stubColorScheme(initialDark: boolean) {
  let matches = initialDark;
  const listeners = new Set<(event: MediaQueryListEvent) => void>();
  const media = {
    get matches() { return matches; },
    addEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => listeners.add(listener),
    removeEventListener: (_type: string, listener: (event: MediaQueryListEvent) => void) => listeners.delete(listener),
  };
  vi.stubGlobal("matchMedia", () => media);
  return {
    set(dark: boolean) {
      matches = dark;
      for (const listener of listeners) listener({ matches: dark } as MediaQueryListEvent);
      flushSync();
    },
  };
}

it("cycles the theme, persists it, and updates data-theme and theme-color", () => {
  const meta = document.createElement("meta");
  meta.name = "theme-color";
  document.head.append(meta);
  onTestFinished(() => meta.remove());
  stubColorScheme(false);
  const { button } = render();
  const theme = () => button("テーマ: OS に合わせる") ?? [...document.querySelectorAll<HTMLButtonElement>("button")]
    .find((b) => b.getAttribute("aria-label")?.startsWith("テーマ: "))!;
  expect(theme().getAttribute("aria-label")).toBe("テーマ: OS に合わせる");
  expect(theme().title).toBe("テーマ: OS に合わせる");
  expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  expect(meta.content).toBe("#f6f8fa");

  theme().click();
  flushSync();
  expect(theme().getAttribute("aria-label")).toBe("テーマ: ライト");
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(meta.content).toBe("#f6f8fa");
  expect(localStorage.getItem("my-agents-theme")).toBe("light");

  theme().click();
  flushSync();
  expect(theme().getAttribute("aria-label")).toBe("テーマ: ダーク");
  expect(document.documentElement.dataset.theme).toBe("dark");
  expect(meta.content).toBe("#0f1115");
  expect(localStorage.getItem("my-agents-theme")).toBe("dark");

  theme().click();
  flushSync();
  expect(theme().getAttribute("aria-label")).toBe("テーマ: OS に合わせる");
  expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  expect(meta.content).toBe("#f6f8fa");
  expect(localStorage.getItem("my-agents-theme")).toBe("system");
});

it("restores the saved theme before render", () => {
  localStorage.setItem("my-agents-theme", "dark");
  stubColorScheme(false);
  render();
  expect(document.documentElement.dataset.theme).toBe("dark");
});

it("follows OS color-scheme changes while using the system theme", () => {
  const meta = document.createElement("meta");
  meta.name = "theme-color";
  document.head.append(meta);
  onTestFinished(() => meta.remove());
  const colorScheme = stubColorScheme(false);
  render();
  expect(meta.content).toBe("#f6f8fa");

  colorScheme.set(true);
  expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  expect(meta.content).toBe("#0f1115");

  const theme = [...document.querySelectorAll<HTMLButtonElement>("button")]
    .find((b) => b.getAttribute("aria-label")?.startsWith("テーマ: "))!;
  theme.click();
  flushSync();
  theme.click();
  flushSync();
  expect(document.documentElement.dataset.theme).toBe("dark");
  expect(theme.getAttribute("aria-label")).toBe("テーマ: ダーク");

  colorScheme.set(false);
  expect(document.documentElement.dataset.theme).toBe("dark");
  expect(meta.content).toBe("#0f1115");

  theme.click();
  flushSync();
  expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  expect(meta.content).toBe("#f6f8fa");
});

it("icon-only buttons keep accessible names", () => {
  const { button, source, target } = render();
  expect(button("画像・音声・PDFファイルを添付")?.title).toBe("画像・音声・PDFファイルを添付");
  expect(button("送信")?.title).toBe("送信");
  expect(button("定時タスク")?.title).toBe("定時タスク");
  expect(button("通知")?.title).toBe("通知");
  expect(button("再接続")?.title).toBe("再接続");
  expect(target.querySelector('svg[aria-hidden="true"]')).toBeTruthy();
  source().sync("turn-1");
  expect(button("停止")?.title).toBe("停止");
});

it("keeps screenshots out of closed tool cards until explicitly requested", async () => {
  const first = "a".repeat(64);
  const second = "b".repeat(64);
  const createObjectURL = vi.fn(() => "blob:image");
  const originalCreate = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
  const originalRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
  Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
  Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
  onTestFinished(() => {
    if (originalCreate) Object.defineProperty(URL, "createObjectURL", originalCreate);
    else delete (URL as unknown as Record<string, unknown>).createObjectURL;
    if (originalRevoke) Object.defineProperty(URL, "revokeObjectURL", originalRevoke);
    else delete (URL as unknown as Record<string, unknown>).revokeObjectURL;
  });
  const { fetch, source, target } = render();
  fetch.mockImplementation(async (url) => {
    if (String(url).endsWith(first)) {
      return new Response(new Blob(["png"], { type: "image/png" }), {
        status: 200,
        headers: { "Content-Type": "image/png" },
      });
    }
    return new Response(null, { status: 404 });
  });
  source().onmessage?.({
    data: JSON.stringify({
      type: "MESSAGES_SNAPSHOT",
      messages: [
        {
          id: "assistant-1",
          role: "assistant",
          content: "",
          toolCalls: [{
            id: "call-1",
            type: "function",
            function: { name: "cua_get_window_state", arguments: "{}" },
          }],
        },
        {
          id: "tool-1",
          role: "tool",
          toolCallId: "call-1",
          content: JSON.stringify([
            { type: "screenshot", key: first, mediaType: "image/png" },
            "window text",
            { type: "screenshot", key: second, mediaType: "image/png" },
          ]),
        },
      ],
    }),
  });
  flushSync();
  const card = target.querySelector<HTMLDetailsElement>("details.tool-card")!;
  expect(card.open).toBe(false);
  expect(card.textContent).toContain("window text");
  expect(card.querySelector("img")).toBeNull();
  expect(fetch).not.toHaveBeenCalled();

  card.querySelector<HTMLButtonElement>('button')!.click();
  await vi.waitFor(() => expect(card.querySelector("img")?.getAttribute("src")).toBe("blob:image"));
  expect(fetch).toHaveBeenCalledExactlyOnceWith(`/ag-ui/threads/main/screenshots/${first}`, {
    cache: "no-store",
    redirect: "error",
  });
  expect(card.querySelector("img")?.getAttribute("alt")).toBe("スクリーンショット 1");
  expect(card.querySelectorAll("button")).toHaveLength(1);
  expect(createObjectURL).toHaveBeenCalledOnce();
});

it("shows an error and allows retrying a screenshot fetch", async () => {
  const key = "c".repeat(64);
  const { fetch, source, target } = render();
  fetch
    .mockRejectedValueOnce(new Error("offline"))
    .mockResolvedValueOnce(new Response(new Blob(["png"], { type: "image/png" }), {
      status: 200,
      headers: { "Content-Type": "image/png" },
    }));
  const createObjectURL = vi.fn(() => "blob:retry");
  const originalCreate = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
  const originalRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
  Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createObjectURL });
  Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
  onTestFinished(() => {
    if (originalCreate) Object.defineProperty(URL, "createObjectURL", originalCreate);
    else delete (URL as unknown as Record<string, unknown>).createObjectURL;
    if (originalRevoke) Object.defineProperty(URL, "revokeObjectURL", originalRevoke);
    else delete (URL as unknown as Record<string, unknown>).revokeObjectURL;
  });
  source().onmessage?.({
    data: JSON.stringify({
      type: "MESSAGES_SNAPSHOT",
      messages: [
        {
          id: "assistant-1",
          role: "assistant",
          content: "",
          toolCalls: [{
            id: "call-1",
            type: "function",
            function: { name: "cua_get_window_state", arguments: "{}" },
          }],
        },
        {
          id: "tool-1",
          role: "tool",
          toolCallId: "call-1",
          content: JSON.stringify([{ type: "screenshot", key, mediaType: "image/png" }]),
        },
      ],
    }),
  });
  flushSync();
  const initial = [...target.querySelectorAll<HTMLButtonElement>("button")]
    .find((button) => button.textContent?.trim() === "スクリーンショット 1を表示")!;
  initial.click();
  await vi.waitFor(() => expect(target.querySelector('[role="alert"]')?.textContent).toBe("画像を取得できませんでした"));
  expect(target.querySelector("img")).toBeNull();
  const retry = [...target.querySelectorAll<HTMLButtonElement>("button")]
    .find((button) => button.textContent?.trim() === "スクリーンショット 1を再試行")!;
  retry.click();
  await vi.waitFor(() => expect(target.querySelector("img")?.getAttribute("src")).toBe("blob:retry"));
  expect(fetch).toHaveBeenCalledTimes(2);
});

it("renders uploaded image, audio, and PDF file attachments via /api/attachments", () => {
  const { source, target } = render();
  source().onmessage?.({
    data: JSON.stringify({
      type: "MESSAGES_SNAPSHOT",
      messages: [
        {
          id: "u-1",
          role: "user",
          content: [
            { type: "text", text: "確認して" },
            {
              type: "image",
              source: { type: "file", value: "img-1.png", mimeType: "image/png" },
              metadata: { filename: "flyer.png" },
            },
            {
              type: "audio",
              source: { type: "file", value: "aud-1.wav", mimeType: "audio/wav" },
              metadata: { filename: "memo.wav" },
            },
            {
              type: "document",
              source: { type: "file", value: "doc-1.pdf", mimeType: "application/pdf" },
              metadata: { filename: "chirashi.pdf" },
            },
          ],
        },
      ],
    }),
  });
  flushSync();
  const img = target.querySelector<HTMLImageElement>(".bubble-user img");
  const audio = target.querySelector<HTMLAudioElement>(".bubble-user audio");
  const link = target.querySelector<HTMLAnchorElement>(".bubble-user a.attachment-link");
  expect(img?.getAttribute("src")).toBe("/api/attachments/img-1.png");
  expect(img?.alt).toBe("flyer.png");
  expect(audio?.getAttribute("src")).toBe("/api/attachments/aud-1.wav");
  expect(link?.getAttribute("href")).toBe("/api/attachments/doc-1.pdf");
  expect(link?.textContent).toContain("chirashi.pdf");
});

it("automatically renders restored widgets and reviews frame suggestions before adding to the draft", async () => {
  const { source, target, editor, button, fetch } = render();
  source().sync();
  const content = "計算結果\n\n```ui\n<button>計算</button>\n```";
  source().onmessage?.({ data: JSON.stringify({
    type: "MESSAGES_SNAPSHOT", messages: [{ id: "answer", role: "assistant", content }],
  }) });
  flushSync();
  expect(target.textContent).not.toMatch(/生成 UI を開く|パスワード|コードを表示/);
  const frame = target.querySelector("iframe")!;
  expect(frame.getAttribute("sandbox")).toBe("allow-scripts");
  expect(frame.srcdoc).toContain("default-src 'none'");
  expect(frame.srcdoc).toContain("<button>計算</button>");
  editor.value = "既存";
  editor.dispatchEvent(new Event("input"));
  function suggest(source: Window, origin: string, value: unknown) {
    window.dispatchEvent(new MessageEvent("message", { source, origin, data: { type: "draft", value } }));
    flushSync();
  }
  suggest(window, "null", "別の送信元");
  suggest(frame.contentWindow!, "https://example.org", "別のオリジン");
  suggest(frame.contentWindow!, "null", { bad: true });
  expect(button("下書きに追加")).toBeUndefined();
  suggest(frame.contentWindow!, "null", "選択した条件");
  expect(editor.value).toBe("既存");
  button("下書きに追加")!.click();
  flushSync();
  expect(editor.value).toBe("既存\n選択した条件");
  expect(fetch).not.toHaveBeenCalled();
  for (const height of [1600, 320]) {
    window.dispatchEvent(new MessageEvent("message", {
      source: frame.contentWindow, origin: "null", data: { type: "height", value: height },
    }));
    flushSync();
    expect(frame.style.height).toBe(height + "px");
  }
});

it("attaches files dropped on the conversation, shows feedback, and blocks duplicate uploads", async () => {
  const { target, fetch } = render();
  const zone = target.querySelector<HTMLElement>(".conversation-drop")!;
  let resolveUpload!: (response: Response) => void;
  fetch.mockImplementationOnce(() => new Promise<Response>((resolve) => { resolveUpload = resolve; }));
  const file = new File(["hello"], "note.pdf", { type: "application/pdf" });
  const dragEvent = (type: string, transfer: { types: string[]; files: File[] }) => {
    const event = new Event(type, { bubbles: true, cancelable: true });
    Object.defineProperty(event, "dataTransfer", { value: { ...transfer, dropEffect: "" } });
    return event as DragEvent;
  };
  const enter = dragEvent("dragenter", { types: ["Files"], files: [file] });
  zone.dispatchEvent(enter);
  flushSync();
  expect(enter.defaultPrevented).toBe(true);
  expect(zone.classList.contains("drag-over")).toBe(true);
  expect(zone.querySelector(".drop-overlay")?.textContent).toContain("ドロップ");
  const over = dragEvent("dragover", { types: ["Files"], files: [file] });
  zone.dispatchEvent(over);
  expect(over.defaultPrevented).toBe(true);
  const drop = dragEvent("drop", { types: ["Files"], files: [file] });
  zone.dispatchEvent(drop);
  flushSync();
  expect(drop.defaultPrevented).toBe(true);
  expect(zone.classList.contains("drag-over")).toBe(false);
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(fetch.mock.calls[0][0]).toBe("/api/attachments");
  expect(target.textContent).not.toContain("note.pdf");
  const duplicate = dragEvent("drop", { types: ["Files"], files: [file] });
  zone.dispatchEvent(duplicate);
  flushSync();
  expect(fetch).toHaveBeenCalledTimes(1);
  resolveUpload(new Response(JSON.stringify({
    id: "doc-1.pdf",
    kind: "document",
    mimeType: "application/pdf",
    filename: "note.pdf",
    path: "/tmp/note.pdf",
    size: 5,
  }), { status: 200, headers: { "Content-Type": "application/json" } }));
  await vi.waitFor(() => expect(target.querySelector(".attachments")?.textContent).toContain("PDF: note.pdf"));
  expect(target.querySelector("form")?.textContent).not.toContain("送信中");
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("prevents page navigation only for file drags and keeps validation errors visible", async () => {
  const { target, fetch } = render();
  const zone = target.querySelector<HTMLElement>(".conversation-drop")!;
  const dragEvent = (target: EventTarget, type: string, transfer: { types: string[]; files: File[] }) => {
    const event = new Event(type, { bubbles: true, cancelable: true });
    Object.defineProperty(event, "dataTransfer", { value: { ...transfer, dropEffect: "" } });
    target.dispatchEvent(event);
    return event;
  };
  const fileOver = dragEvent(window, "dragover", { types: ["Files"], files: [] });
  expect(fileOver.defaultPrevented).toBe(true);
  const fileDrop = dragEvent(window, "drop", { types: ["Files"], files: [new File(["x"], "x.csv", { type: "text/csv" })] });
  expect(fileDrop.defaultPrevented).toBe(true);
  expect(fetch).not.toHaveBeenCalled();
  const textDrop = dragEvent(zone, "drop", { types: ["text/plain"], files: [] });
  expect(textDrop.defaultPrevented).toBe(false);
  const invalid = dragEvent(zone, "drop", { types: ["Files"], files: [new File(["x"], "x.csv", { type: "text/csv" })] });
  expect(invalid.defaultPrevented).toBe(true);
  await vi.waitFor(() => expect(target.querySelector('[role="alert"]')?.textContent)
    .toContain("JPEG、PNG、GIF、WebP、MP3、WAV、PDF の空でないファイルを選んでください"));
  expect(fetch).not.toHaveBeenCalled();
});
