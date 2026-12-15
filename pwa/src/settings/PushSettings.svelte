<script lang="ts">
  import { onMount } from "svelte";
  import { getServiceWorkerRegistration } from "../sw";

  const kinds = [
    ["approval", "承認待ち"],
    ["completed", "作業完了"],
    ["failed", "作業失敗"],
  ] as const;
  type Kind = typeof kinds[number][0];
  let muted = $state<Kind[]>([]);
  let open = $state(false);
  let busy = $state(true);
  let message = $state("");
  let subscription = $state.raw<PushSubscription | null>(null);
  let registration: ServiceWorkerRegistration;
  let key = $state<Uint8Array<ArrayBuffer>>();

  async function request(path: string, device?: PushSubscription | { sub: PushSubscription; muted: Kind[] }, method = "POST") {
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

  async function enable() {
    if (await Notification.requestPermission() !== "granted") {
      throw new Error("端末の設定で my-agents の通知を許可してください");
    }
    const device = await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
    await register(device);
  }

  async function register(device: PushSubscription) {
    muted = await (await request("subscriptions", device)).json();
    subscription = device;
  }

  async function toggle(kind: Kind) {
    if (!subscription) return;
    const previous = muted;
    muted = muted.includes(kind) ? muted.filter(item => item !== kind) : [...muted, kind];
    try {
      await request("preferences", { sub: subscription, muted }, "PUT");
    } catch (error) {
      muted = previous;
      throw error;
    }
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

<button type="button" class="btn" aria-expanded={open} onclick={() => open = !open}>通知</button>
{#if open}
  <section aria-label="通知設定">
    <strong>この端末の通知</strong>
    {#if subscription}
      <fieldset disabled={busy}>
        <legend>受け取る通知</legend>
        {#each kinds as [kind, label]}
          <label>
            <input type="checkbox" checked={!muted.includes(kind)} onchange={() => run(() => toggle(kind))} />
            {label}
          </label>
        {/each}
      </fieldset>
      <button class="btn btn-primary" disabled={busy} onclick={() => run(test)}>テスト送信</button>
      <button class="btn" disabled={busy} onclick={() => run(disable)}>通知をオフ</button>
    {:else if key}
      <p>承認待ち・作業完了・作業失敗の通知を個別に選べます。</p>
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
    max-height: calc(var(--view-height) - 100%);
    overflow-y: auto;
    z-index: 5;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    background: var(--surface);
    box-shadow: 0 8px 28px #0006;
    font-size: 14px;
  }
  fieldset { margin: 12px 0; padding: 0; border: 0; }
  legend { color: var(--muted); }
  label { display: flex; align-items: center; gap: 10px; min-height: 44px; cursor: pointer; }
  input { width: 18px; height: 18px; accent-color: var(--accent); }
  p { line-height: 1.5; color: var(--muted); }
  p:empty { display: none; }
</style>
