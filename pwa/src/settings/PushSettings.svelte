<script lang="ts">
  import { mdiBell, mdiBellOutline } from "@mdi/js";
  import { onMount } from "svelte";
  import Icon from "../Icon.svelte";
  import { getServiceWorkerRegistration } from "../sw";

  const kinds = [
    ["approval", "承認待ち"],
    ["completed", "バックグラウンド作業の完了"],
    ["failed", "バックグラウンド作業の失敗"],
    ["reply", "チャットの返信完了"],
    ["scheduled", "リマインダー・定時タスク"],
    ["proactive", "エージェントからの自発的な連絡"],
    ["error", "エラー・処理の中断"],
  ] as const;
  type Kind = typeof kinds[number][0];
  type Preferences = { muted: Kind[]; display: { hide_visible: boolean; preview: boolean } };
  let preferences = $state<Preferences>({ muted: [], display: { hide_visible: true, preview: false } });
  let open = $state(false);
  let busy = $state(true);
  let message = $state("");
  let subscription = $state.raw<PushSubscription | null>(null);
  let registration: ServiceWorkerRegistration;
  let key = $state<Uint8Array<ArrayBuffer>>();

  async function request(path: string, device?: PushSubscription | ({ sub: PushSubscription } & Preferences), method = "POST") {
    const response = await fetch("/api/push/" + path, device ? {
      method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(device),
    } : {});
    if (response.redirected) throw new Error("再ログインしてください");
    if (!response.ok) throw new Error(response.status === 404 ? "通知設定が見つかりません" : "通知サーバーに接続できません");
    return response;
  }

  async function run(action: () => Promise<void>) {
    busy = true;
    message = "";
    try {
      await action();
    } catch (error) {
      message = error instanceof Error ? error.message : "通知の設定に失敗しました";
    } finally {
      busy = false;
    }
  }

  onMount(() => {
    void run(async () => {
      if (!("Notification" in window && "PushManager" in window) || !(await getServiceWorkerRegistration())) {
        throw new Error("対応ブラウザでホーム画面に追加し、アイコンから開いてください");
      }
      registration = await navigator.serviceWorker.ready;
      const data = await (await request("key")).json();
      key = Uint8Array.from(atob(data.key.replace(/-/g, "+").replace(/_/g, "/")), c => c.charCodeAt(0));
      const device = await registration.pushManager.getSubscription();
      if (device) await register(device);
    });
  });

  const hideVisible = $derived(preferences.display.hide_visible);
  $effect(() => {
    const sub = subscription;
    if (!sub || !hideVisible) return;
    const tab = crypto.randomUUID();
    let timer: ReturnType<typeof setInterval> | undefined;
    function report(visible: boolean) {
      void fetch("/api/push/visibility", {
        method: "POST", keepalive: true, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sub, tab, visible }),
      }).catch(() => {});
    }
    function hide() {
      if (timer === undefined) return;
      clearInterval(timer);
      timer = undefined;
      report(false);
    }
    function sync() {
      if (document.visibilityState !== "visible") return hide();
      if (timer !== undefined) return;
      report(true);
      timer = setInterval(() => report(true), 30_000);
    }
    sync();
    document.addEventListener("visibilitychange", sync);
    window.addEventListener("pagehide", hide);
    window.addEventListener("pageshow", sync);
    return () => {
      hide();
      document.removeEventListener("visibilitychange", sync);
      window.removeEventListener("pagehide", hide);
      window.removeEventListener("pageshow", sync);
    };
  });

  async function enable() {
    if (await Notification.requestPermission() !== "granted") {
      throw new Error("端末の設定で my-agents の通知を許可してください");
    }
    const device = await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
    await register(device);
  }

  async function register(device: PushSubscription) {
    preferences = await (await request("subscriptions", device)).json();
    subscription = device;
  }

  async function save(next: Preferences) {
    if (!subscription) return;
    const previous = preferences;
    preferences = next;
    try {
      await request("preferences", { sub: subscription, ...next }, "PUT");
    } catch (error) {
      preferences = previous;
      throw error;
    }
  }

  function toggle(kind: Kind) {
    const { muted } = preferences;
    return save({ ...preferences, muted: muted.includes(kind) ? muted.filter(item => item !== kind) : [...muted, kind] });
  }

  function toggleDisplay(option: keyof Preferences["display"]) {
    const { display } = preferences;
    return save({ ...preferences, display: { ...display, [option]: !display[option] } });
  }

  async function disable() {
    if (!subscription) return;
    await request("subscriptions", subscription, "DELETE");
    await subscription.unsubscribe();
    subscription = null;
  }

  async function test() {
    if (!subscription) return;
    message = "5秒後に送信します。ホーム画面に戻ってください";
    await request("test", subscription);
    message = "通知サービスが送信を受け付けました";
  }
</script>

<button type="button" class="btn icon-btn" aria-label="通知" title="通知" aria-expanded={open}
  onclick={() => open = !open}>
  <Icon path={subscription ? mdiBell : mdiBellOutline} />
</button>
{#if open}
  <section aria-label="通知設定">
    <strong>この端末の通知</strong>
    {#if subscription}
      <fieldset disabled={busy}>
        <legend>受け取る通知</legend>
        {#each kinds as [kind, label]}
          <label>
            <input type="checkbox" checked={!preferences.muted.includes(kind)} onchange={() => run(() => toggle(kind))} />
            {label}
          </label>
        {/each}
      </fieldset>
      <fieldset disabled={busy}>
        <legend>表示方法</legend>
        <label>
          <input type="checkbox" checked={preferences.display.hide_visible}
            onchange={() => run(() => toggleDisplay("hide_visible"))} />
          アプリを見ている間は通知しない
        </label>
        <label>
          <input type="checkbox" checked={preferences.display.preview}
            onchange={() => run(() => toggleDisplay("preview"))} />
          通知に返信の本文を表示する
        </label>
        <p>オンにすると、チャット・定時タスク・自発的な連絡の冒頭がロック画面にも表示される場合があります。</p>
      </fieldset>
      <button class="btn btn-primary" disabled={busy} onclick={() => run(test)}>テスト送信</button>
      <button class="btn" disabled={busy} onclick={() => run(disable)}>通知をオフ</button>
    {:else if key}
      <p>通知を許可すると、受け取る通知と表示方法を選べます。</p>
      <button class="btn btn-primary" disabled={busy} onclick={() => run(enable)}>通知を許可</button>
    {/if}
    <p role="status">{message || (busy ? "確認中…" : "")}</p>
  </section>
{/if}

<style>
  section {
    position: absolute;
    top: 100%;
    right: 10px;
    width: min(330px, calc(100% - 20px));
    max-height: calc(var(--view-height, 100dvh) - 100%);
    overflow-y: auto;
    z-index: 5;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    background: var(--surface);
    box-shadow: 0 8px 28px var(--shadow);
    font-size: 14px;
  }
  fieldset { margin: 12px 0; padding: 0; border: 0; }
  legend { color: var(--muted); }
  label { display: flex; align-items: center; gap: 10px; min-height: 44px; cursor: pointer; }
  input { width: 18px; height: 18px; accent-color: var(--accent); }
  fieldset p { margin: 0 0 0 28px; font-size: 12px; }
  p { line-height: 1.5; color: var(--muted); }
  p:empty { display: none; }
</style>
