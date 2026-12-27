<script lang="ts">
  import {
    mdiArrowUp,
    mdiCheck,
    mdiChevronRight,
    mdiClose,
    mdiDownload,
    mdiMenuOpen,
    mdiPlus,
    mdiRefresh,
    mdiStop,
    mdiThemeLightDark,
    mdiWeatherNight,
    mdiWhiteBalanceSunny,
  } from "@mdi/js";
  import Icon from "./Icon.svelte";
  import PushSettings from "./settings/PushSettings.svelte";
  import ScheduleSettings from "./settings/ScheduleSettings.svelte";
  import AssistantMarkdown from "./chat/AssistantMarkdown.svelte";
  import Screenshot from "./chat/Screenshot.svelte";
  import MessageFeed from "./chat/MessageFeed.svelte";
  import { onMount, tick } from "svelte";
  import {
    randomUUID,
    type AgentSubscriber,
    type Message,
    type RunAgentParameters,
    type ToolMessage,
  } from "@ag-ui/client";
  import {
    THREAD_ID,
    type SessionState,
    subscribeSession,
    resumeApproval,
    stopTurn,
    uploadAttachments,
    attachmentUrl,
    ACCEPTED_MEDIA,
    ServerHistoryHttpAgent,
    extractToolResults,
    screenshotUrl,
  } from "./chat/agui";
  import { emitTiming, newTimingId, nowMs, takeSnapshotReceived } from "./chat/timing";

  const AG_UI_URL = import.meta.env.VITE_AG_UI_URL || "/ag-ui";
  const DRAFT_KEY = "my-agents.draft";
  const THEME_KEY = "my-agents-theme";
  const SIDEBAR_KEY = "my-agents-sidebar-collapsed";

  type ThemeMode = "system" | "light" | "dark";
  const themeLabels: Record<ThemeMode, string> = { system: "OS に合わせる", light: "ライト", dark: "ダーク" };
  const themeIcons: Record<ThemeMode, string> = {
    system: mdiThemeLightDark,
    light: mdiWhiteBalanceSunny,
    dark: mdiWeatherNight,
  };
  const themeColors: Record<"light" | "dark", string> = { light: "#f6f8fa", dark: "#0f1115" };

  function readTheme(): ThemeMode {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === "system" || saved === "light" || saved === "dark") return saved;
    } catch {
      // Fall back to the OS theme when browser storage is unavailable.
    }
    return "system";
  }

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

  type ToolResultPart = { type: "text"; text: string } | { type: "screenshot"; key: string; text: string };

  function parseToolResult(content: string): ToolResultPart[] | null {
    if (!content.startsWith("[")) return null;
    let parsed: unknown;
    try {
      parsed = JSON.parse(content);
    } catch {
      return null;
    }
    if (!Array.isArray(parsed) || !parsed.some((item) =>
      item && typeof item === "object" && (item as Record<string, unknown>).type === "screenshot"
      && typeof (item as Record<string, unknown>).key === "string"
      && /^[0-9a-f]{64}$/.test((item as Record<string, unknown>).key as string)
    )) {
      return null;
    }
    let imageIndex = 0;
    return parsed.map((item) => {
      const record = item && typeof item === "object" ? item as Record<string, unknown> : null;
      if (record?.type === "screenshot" && typeof record.key === "string" && /^[0-9a-f]{64}$/.test(record.key)) {
        imageIndex += 1;
        return { type: "screenshot" as const, key: record.key, text: `スクリーンショット ${imageIndex}` };
      }
      return { type: "text" as const, text: typeof item === "string" ? item : JSON.stringify(item, null, 2) };
    });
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

  let session = $state.raw<SessionState>({
    busy: false, activeTurnId: null, lastOutcome: null, interrupts: [], subagents: [],
  });
  const approvals = $derived(session.interrupts.filter((item) => item.reason === "approval"));
  let progress = $state("");
  let connected = $state(false);
  let offline = $state(!navigator.onLine);
  let stopping = $state(false);
  let attachments = $state.raw<Awaited<ReturnType<typeof uploadAttachments>>>([]);
  let reading = $state(false);
  let dragDepth = $state(0);
  let fileRef: HTMLInputElement;
  let subscription: ReturnType<typeof subscribeSession>;
  let responding = $state(false);
  let messages = $state.raw<Message[]>([]);
  let input = $state("");
  let streamingId = $state<string | null>(null);
  let isRunning = $state(false);
  let isHydrating = $state(true);
  let errorText = $state<string | null>(null);
  let installPrompt = $state<BeforeInstallPromptEvent | null>(null);
  let theme = $state<ThemeMode>(readTheme());
  let systemDark = $state(false);
  const resolvedTheme: "light" | "dark" = $derived(theme === "system" ? (systemDark ? "dark" : "light") : theme);
  let timingLocalId = "";
  let sendStartedAt = 0;
  let firstDisplayMeasured = false;
  let pendingFirstChunkAt: number | null = null;

  function measureReceiveToDisplay(startedAt: number, localId = timingLocalId || newTimingId()) {
    const turnId = session.activeTurnId;
    void tick()
      .then(() => emitTiming("pwa_receive_to_display", startedAt, { local_id: localId, turn_id: turnId }))
      .catch(() => {});
  }

  const agent = new ServerHistoryHttpAgent({ url: AG_UI_URL, threadId: THREAD_ID });
  const blocked = $derived(isRunning || !connected || session.busy || approvals.length > 0 || reading || stopping);
  const status = $derived.by(() => {
    if (stopping) return "停止中…";
    if (approvals.length) return "";
    if (progress) return progress;
    if (session.busy) return "処理中…";
    if (isRunning) return "送信中…";
    if (session.lastOutcome === "failed") return "前の応答の生成に失敗しました";
    if (session.lastOutcome === "cancelled") return "応答を停止しました";
    return "";
  });
  let feed: ReturnType<typeof MessageFeed>;
  let editor: HTMLTextAreaElement;

  // On iOS the keyboard can shrink and pan the visual viewport without
  // resizing the layout viewport. Leave pinch zoom under the user's control.
  function fitViewport(node: HTMLElement) {
    const viewport = window.visualViewport;
    if (!viewport) return;
    // A standalone PWA can settle shorter than 100vh by safe-area-inset-top (~60px)
    // after the keyboard closes. Treat only larger shrinks as an open keyboard, and
    // defer blur cleanup so tapping the send button never moves it before click fires.
    const KEYBOARD_MIN_SHRINK = 100;
    const isEditable = (el: Element | null) =>
      el instanceof HTMLTextAreaElement || el instanceof HTMLInputElement;
    let restingHeight = viewport.height;
    let restingWidth = viewport.width;
    let blurTimer: ReturnType<typeof setTimeout> | undefined;
    const clear = () => {
      node.style.removeProperty("top");
      node.style.removeProperty("--view-height");
    };
    const fit = () => {
      if (viewport.scale !== 1) return;
      // WebKit can scroll the document independently of the visual viewport.
      if (window.scrollY !== 0) window.scrollTo(0, 0);
      if (viewport.width !== restingWidth) {
        restingWidth = viewport.width;
        restingHeight = viewport.height;
      } else if (viewport.height > restingHeight) {
        restingHeight = viewport.height;
      }
      const keyboardOpen = restingHeight - viewport.height > KEYBOARD_MIN_SHRINK || viewport.offsetTop > 0;
      if (!keyboardOpen || (!isEditable(document.activeElement) && blurTimer === undefined)) {
        clear();
        return;
      }
      node.style.top = `${viewport.offsetTop}px`;
      node.style.setProperty("--view-height", `${viewport.height}px`);
    };
    const onFocusIn = () => {
      if (!isEditable(document.activeElement)) return;
      clearTimeout(blurTimer);
      blurTimer = undefined;
      fit();
    };
    const onFocusOut = () => {
      clearTimeout(blurTimer);
      blurTimer = setTimeout(() => {
        blurTimer = undefined;
        fit();
      }, 350);
    };
    fit();
    node.addEventListener("focusin", onFocusIn);
    node.addEventListener("focusout", onFocusOut);
    window.addEventListener("scroll", fit);
    viewport.addEventListener("resize", fit);
    viewport.addEventListener("scroll", fit);
    return {
      destroy() {
        clearTimeout(blurTimer);
        node.removeEventListener("focusin", onFocusIn);
        node.removeEventListener("focusout", onFocusOut);
        window.removeEventListener("scroll", fit);
        viewport.removeEventListener("resize", fit);
        viewport.removeEventListener("scroll", fit);
      },
    };
  }

  onMount(() => {
    const media = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    if (!media) return;
    systemDark = media.matches;
    const onChange = (event: MediaQueryListEvent) => { systemDark = event.matches; };
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  });

  onMount(() => {
    const onBeforeInstallPrompt = (event: Event) => {
      event.preventDefault();
      installPrompt = event as BeforeInstallPromptEvent;
    };
    window.addEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    return () => {
      window.removeEventListener("beforeinstallprompt", onBeforeInstallPrompt);
    };
  });

  onMount(() => {
    try {
      input = sessionStorage.getItem(DRAFT_KEY) ?? "";
    } catch {
      // Drafting still works in memory when browser storage is unavailable.
    }
    const subscriber: AgentSubscriber = {
      onMessagesChanged: ({ messages: nextMessages }) => {
        messages = [...nextMessages];
        const snapshotAt = takeSnapshotReceived();
        if (snapshotAt !== null) {
          measureReceiveToDisplay(snapshotAt, newTimingId());
        } else if (pendingFirstChunkAt !== null) {
          const startedAt = pendingFirstChunkAt;
          pendingFirstChunkAt = null;
          firstDisplayMeasured = true;
          measureReceiveToDisplay(startedAt);
        }
      },
      onRunErrorEvent: ({ event }) => {
        if (agent.abortController.signal.aborted || event.code === "turn_failed") return;
        errorText = event.message || "エージェント実行エラーが発生しました";
      },
      onStepStartedEvent: ({ event }) => {
        progress = event.stepName === "foreground" ? "応答を準備中" : event.stepName;
      },
      onStepFinishedEvent: () => { progress = ""; },
      onActivitySnapshotEvent: ({ event }) => {
        if (event.activityType !== "progress") return;
        const { status, tool } = event.content;
        progress = status === "tool" ? `${tool} を実行中` : status === "thinking" ? "考えています…" : "";
      },
      onTextMessageStartEvent: ({ event }) => {
        streamingId = event.messageId;
        progress = "応答を受信中";
      },
      onTextMessageContentEvent: () => {
        if (firstDisplayMeasured || pendingFirstChunkAt !== null) return;
        pendingFirstChunkAt = nowMs();
      },
      onTextMessageEndEvent: () => { streamingId = null; },
      onRunFinishedEvent: (result) => {
        if (result.outcome === "interrupt") {
          session = { ...session, interrupts: result.interrupts };
        }
      },
    };
    const { unsubscribe } = agent.subscribe(subscriber);
    const live = subscribeSession(AG_UI_URL, agent, {
      state: (state) => { session = state; },
      connected: (ready) => {
        connected = ready;
        if (ready) {
          isHydrating = false;
          offline = false;
        }
      },
      error: (message) => { errorText = message; },
    });
    subscription = live;

    return () => {
      live.close();
      unsubscribe();
      agent.abortRun();
    };
  });

  $effect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.dataset.theme = theme;
    document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')
      ?.setAttribute("content", themeColors[resolvedTheme]);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Theme switching still works in memory when browser storage is unavailable.
    }
  });

  function cycleTheme() {
    theme = theme === "system" ? "light" : theme === "light" ? "dark" : "system";
  }

  function reconnect() {
    offline = !navigator.onLine;
    subscription.reconnect();
  }

  async function stop() {
    const id = session.activeTurnId;
    if (!id || stopping) return;
    stopping = true;
    try {
      await stopTurn(AG_UI_URL, id);
    } catch {
      errorText = "停止を確認できませんでした。接続を確認してもう一度お試しください。";
    } finally {
      stopping = false;
      reconnect();
    }
  }

  function addToDraft(text: string) {
    input = input ? input + "\n" + text : text;
    editor.focus();
    void tick().then(() => editor.setSelectionRange(input.length, input.length));
  }

  function readSidebarCollapsed(): boolean {
    try {
      return localStorage.getItem(SIDEBAR_KEY) === "true";
    } catch {
      return false;
    }
  }

  let sidebarCollapsed = $state(readSidebarCollapsed());
  const sidebarLabel = $derived(sidebarCollapsed ? "サイドバーを開く" : "サイドバーを閉じる");

  function toggleSidebar() {
    sidebarCollapsed = !sidebarCollapsed;
    try {
      localStorage.setItem(SIDEBAR_KEY, String(sidebarCollapsed));
    } catch {
      // Keep toggling in memory when browser storage is unavailable.
    }
    void tick().then(resizeEditor);
  }

  function handleSidebarShortcut(event: KeyboardEvent) {
    if (event.defaultPrevented || event.isComposing || event.altKey || event.shiftKey ||
        event.metaKey === event.ctrlKey || event.key.toLowerCase() !== "b" || window.innerWidth < 1024) return;
    event.preventDefault();
    if (event.repeat) return;
    toggleSidebar();
  }

  function resizeEditor() {
    editor.style.height = "auto";
    editor.style.height = `${editor.scrollHeight + editor.offsetHeight - editor.clientHeight}px`;
  }

  $effect(() => {
    const draft = input;
    resizeEditor();
    try {
      if (draft) sessionStorage.setItem(DRAFT_KEY, draft);
      else sessionStorage.removeItem(DRAFT_KEY);
    } catch {
      // Keep the editor usable if the storage quota is exhausted.
    }
  });

  const toolResults = $derived(extractToolResults(messages));

  const executeRun = async (parameters?: RunAgentParameters) => {
    const live = subscription;
    if (!live || isRunning) return;
    timingLocalId = newTimingId();
    sendStartedAt = nowMs();
    firstDisplayMeasured = false;
    pendingFirstChunkAt = null;
    live.begin();
    errorText = null;
    isRunning = true;
    let accepted = false;
    try {
      await agent.runAgent(parameters, {
        onRunStartedEvent: () => {
          accepted = true;
          emitTiming("pwa_send_to_accept", sendStartedAt, {
            local_id: timingLocalId, turn_id: session.activeTurnId,
          });
          live.accepted();
        },
      });
    } catch {
      // After acceptance the server continues independently, even if iOS
      // drops this response. Reconcile with the shared session in finally.
      if (!accepted) errorText = "送信を確認できませんでした。再送する前に履歴を確認してください。";
    } finally {
      progress = "";
      isRunning = false;
      streamingId = null;
      live.finish();
    }
    return accepted;
  };

  const handleSubmit = async (event: SubmitEvent) => {
    event.preventDefault();
    const trimmed = input.trim();
    if ((!trimmed && !attachments.length) || blocked) return;
    feed.showLatest();
    agent.addMessage({
      id: randomUUID(),
      role: "user",
      content: attachments.length
        ? [...(trimmed ? [{ type: "text" as const, text: trimmed }] : []), ...attachments]
        : trimmed,
    });
    const draft = input;
    const files = attachments;
    input = "";
    attachments = [];
    messages = [...agent.messages];
    if (!(await executeRun()) && !input && !attachments.length) {
      input = draft;
      attachments = files;
    }
  };

  const handleDecision = async (id: string, approved: boolean) => {
    responding = true;
    try {
      const decision = resumeApproval(id, approved);
      if (isRunning || agent.pendingInterrupts.some((item) => item.id !== id)) {
        // An independent approval must not consume this client's pending interrupt.
        const responder = new ServerHistoryHttpAgent({ url: AG_UI_URL, threadId: THREAD_ID });
        await responder.runAgent(decision);
      } else {
        await executeRun(decision);
      }
    } catch (error) {
      if (error instanceof Error) errorText = error.message;
    } finally {
      responding = false;
    }
  };

  const selectAttachments = async (files: File[]) => {
    if (!files.length || reading) return;
    reading = true;
    try {
      const uploaded = await uploadAttachments(files);
      attachments = [...attachments, ...uploaded];
      errorText = null;
    } catch (error) {
      if (error instanceof Error) errorText = error.message;
    } finally {
      reading = false;
    }
  };

  const isFileDrag = (event: DragEvent) =>
    !!event.dataTransfer && Array.from(event.dataTransfer.types).includes("Files");
  const preventFileNavigation = (event: DragEvent) => {
    if (isFileDrag(event)) event.preventDefault();
  };
  const handleWindowDrop = (event: DragEvent) => {
    if (!isFileDrag(event)) return;
    event.preventDefault();
    dragDepth = 0;
  };
  const handleDragEnter = (event: DragEvent) => {
    if (!isFileDrag(event) || reading) return;
    event.preventDefault();
    dragDepth += 1;
  };
  const handleDragOver = (event: DragEvent) => {
    if (!isFileDrag(event)) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = reading ? "none" : "copy";
  };
  const handleDragLeave = (event: DragEvent) => {
    if (!isFileDrag(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
  };
  const handleDrop = (event: DragEvent) => {
    if (!isFileDrag(event)) return;
    event.preventDefault();
    dragDepth = 0;
    if (reading) return;
    void selectAttachments(Array.from(event.dataTransfer?.files ?? []));
  };

  const handleInstall = async () => {
    if (!installPrompt) {
      return;
    }
    await installPrompt.prompt();
    await installPrompt.userChoice;
    installPrompt = null;
  };
</script>

<svelte:document onvisibilitychange={() => { if (document.visibilityState === "visible") reconnect(); }} />
<svelte:window
  onkeydown={handleSidebarShortcut}
  onresize={resizeEditor}
  onpageshow={(event) => { if (event.persisted) reconnect(); }}
  ononline={reconnect}
  onoffline={() => { offline = true; connected = false; }}
  ondragover={preventFileNavigation}
  ondrop={handleWindowDrop}
/>

<div class="app" class:sidebar-collapsed={sidebarCollapsed} use:fitViewport>
  <header class="header">
    <div class="header-title">
      <h1>my-agents</h1>
      {#if isRunning || session.busy}
        <span class="status-dot" role="img" aria-label="実行中"></span>
      {/if}
      {#if !connected}
        <span class="session-status" role="status">{offline ? "オフライン" : "接続中…"}</span>
      {/if}
    </div>
    <div class="header-actions">
      <button type="button" class="btn icon-btn sidebar-toggle" onclick={toggleSidebar}
        aria-label={sidebarLabel} title={sidebarLabel} aria-expanded={!sidebarCollapsed}>
        <Icon path={mdiMenuOpen} />
      </button>
      <button type="button" class="btn icon-btn" onclick={cycleTheme}
        aria-label={`テーマ: ${themeLabels[theme]}`} title={`テーマ: ${themeLabels[theme]}`}>
        <Icon path={themeIcons[theme]} />
      </button>
      {#if !connected}
        <button type="button" class="btn icon-btn" aria-label="再接続" title="再接続" onclick={reconnect}>
          <Icon path={mdiRefresh} />
        </button>
      {/if}
      <ScheduleSettings />
      <PushSettings />
      {#if installPrompt}
        <button type="button" class="btn btn-primary icon-btn" aria-label="インストール" title="インストール"
          onclick={handleInstall}>
          <Icon path={mdiDownload} />
        </button>
      {/if}
    </div>
  </header>

  {#if errorText}
    <div class="error-banner" role="alert">
      <span>{errorText}</span>
      <button type="button" class="error-close" aria-label="エラーを閉じる" title="エラーを閉じる"
        onclick={() => errorText = null}>
        <Icon path={mdiClose} />
      </button>
    </div>
  {/if}

  <div class="conversation-drop" class:drag-over={dragDepth > 0} role="region" aria-label="会話"
    ondragenter={handleDragEnter} ondragover={handleDragOver} ondragleave={handleDragLeave} ondrop={handleDrop}>
  <MessageFeed bind:this={feed} awaitingApproval={approvals.length > 0}>
    {#if isHydrating}
      <div class="empty-state">{offline ? "接続が戻ると履歴を読み込みます。" : "履歴を読み込んでいます…"}</div>
    {:else if messages.length === 0}
      <div class="empty-state">メッセージを送って会話を開始してください。</div>
    {:else}
      {#each messages as message (message.id)}
        {#if message.role === "user"}
          <div class="msg-row">
            <div class="bubble bubble-user">
              {#if typeof message.content === "string"}
                {message.content}
              {:else}
                {#each message.content as part}
                  {#if part.type === "text"}
                    {part.text}
                  {:else if (part.type === "image" || part.type === "audio" || part.type === "document") && part.source.type === "file"}
                    {@const src = attachmentUrl(part.source.value)}
                    {@const label = typeof part.metadata?.filename === "string" && part.metadata.filename ? part.metadata.filename : part.source.value}
                    {#if part.type === "image"}
                      <img {src} alt={label} loading="lazy" />
                    {:else if part.type === "audio"}
                      <audio {src} controls preload="none"></audio>
                    {:else}
                      <a class="attachment-link" href={src} target="_blank" rel="noopener noreferrer">PDF: {label}</a>
                    {/if}
                  {:else}
                    [{part.type}]
                  {/if}
                {/each}
              {/if}
            </div>
          </div>
        {:else if message.role === "assistant"}
          {@const text = renderMessageText(message.content)}
          {@const calls = message.toolCalls ?? []}
          {#if text.trim() || calls.length}
            <div class="msg-row">
              {#if text.trim()}
                <AssistantMarkdown {addToDraft} {text} streaming={message.id === streamingId} theme={resolvedTheme} />
              {/if}
              {#each calls as call (call.id)}
                {@const result = toolResults.get(call.id)}
                {@const args = formatToolArgs(call.function.name, call.function.arguments)}
                <details class="tool-card">
                  <summary class="tool-header">
                    <span class="tool-chevron"><Icon path={mdiChevronRight} size={16} /></span>
                    <span class="tool-name">{call.function.name}</span>
                    {#if result}
                      <span class="tool-status tool-status-done" role="img" aria-label="完了" title="完了">
                        <Icon path={mdiCheck} size={16} />
                      </span>
                    {:else}
                      <span class="tool-status tool-status-running" role="img" aria-label="実行中" title="実行中">
                        <span class="spinner"></span>
                      </span>
                    {/if}
                  </summary>
                  <div class="tool-body">
                    {#if args}<pre class="tool-pre">{args}</pre>{/if}
                    {#if result}
                      {@const parts = parseToolResult(renderMessageText(result.content))}
                      {#if parts}
                        {#each parts as part, index (index)}
                          {#if part.type === "screenshot"}
                            <Screenshot url={screenshotUrl(AG_UI_URL, part.key)} label={part.text} />
                          {:else if part.text}
                            <pre class="tool-pre">{part.text}</pre>
                          {/if}
                        {/each}
                      {:else}
                        <pre class="tool-pre">{formatToolOutput(call.function.name, result) || "(empty)"}</pre>
                      {/if}
                    {/if}
                  </div>
                </details>
              {/each}
            </div>
          {/if}
        {/if}
      {/each}
    {/if}
    {#each approvals as request (request.id)}
      <div class="approval-card">
        <div class="approval-label">
          承認リクエスト {session.activeTurnId && request.metadata?.taskId === session.activeTurnId ? "" : request.metadata?.taskId}
        </div>
        <div class="approval-action">{request.message}</div>
        {#if request.metadata?.detail}<pre class="tool-pre">{request.metadata.detail}</pre>{/if}
        <button type="button" class="btn btn-primary" disabled={responding || stopping || !connected}
          onclick={() => handleDecision(request.id, true)}>承認</button>
        <button type="button" class="btn btn-danger" disabled={responding || stopping || !connected}
          onclick={() => handleDecision(request.id, false)}>拒否</button>
      </div>
    {/each}
  </MessageFeed>
  {#if dragDepth > 0}
    <div class="drop-overlay" aria-hidden="true">ここにドロップして添付</div>
  {/if}
  </div>

  {#if status || session.subagents.length}
    <div class="session-status" role="status">
      {status}
      {#if session.subagents.length}
        <div>サブエージェント実行中 · {session.subagents.map((item) => item.name).join("、")}</div>
      {/if}
    </div>
  {/if}
  {#if attachments.length}
    <div class="attachments">
      {#each attachments as part, index}
        {@const kindLabel = part.type === "image" ? "画像" : part.type === "audio" ? "音声" : "PDF"}
        {@const label = typeof part.metadata?.filename === "string" && part.metadata.filename ? part.metadata.filename : `${kindLabel} ${index + 1}`}
        <button class="btn" type="button" onclick={() => attachments = attachments.filter((_, i) => i !== index)}>
          {kindLabel}: {label} ×
        </button>
      {/each}
    </div>
  {/if}
  <form class="composer" onsubmit={handleSubmit}>
    <input type="file" multiple hidden bind:this={fileRef} accept={[...ACCEPTED_MEDIA, ".pdf"].join(",")}
      onchange={(event) => {
        void selectAttachments(Array.from(event.currentTarget.files ?? []));
        event.currentTarget.value = "";
      }} />
    <button class="btn attach icon-btn" type="button" onclick={() => fileRef.click()} disabled={reading}
      aria-label="画像・音声・PDFファイルを添付" title="画像・音声・PDFファイルを添付">
      <Icon path={mdiPlus} />
    </button>
    <textarea
      bind:this={editor}
      class="composer-input"
      rows="1"
      aria-label="メッセージ"
      bind:value={input}
      placeholder={offline ? "オフライン・下書き" : isRunning || session.busy ? "次のメッセージを入力" : "メッセージを入力"}
      autocomplete="off"
      onkeydown={(event) => {
        if (event.key !== "Enter" || event.isComposing || event.keyCode === 229) return;
        const desktopSubmit = window.innerWidth >= 1024 && !event.shiftKey && !event.altKey;
        if (!desktopSubmit && !event.metaKey && !event.ctrlKey) return;
        event.preventDefault();
        event.currentTarget.form?.requestSubmit();
      }}
    ></textarea>
    {#if session.activeTurnId}
      <button type="button" class="btn btn-danger icon-btn" disabled={stopping || !connected} onclick={stop}
        aria-label={stopping ? "停止中" : "停止"} title={stopping ? "停止中" : "停止"}>
        <Icon path={mdiStop} />
      </button>
    {:else}
      <button type="submit" class="btn btn-primary icon-btn" aria-label="送信" title="送信"
        disabled={blocked || (!input.trim() && !attachments.length)}>
        <Icon path={mdiArrowUp} />
      </button>
    {/if}
  </form>
</div>
