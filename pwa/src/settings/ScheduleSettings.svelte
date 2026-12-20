<script lang="ts">
  import { mdiClockOutline, mdiClose } from "@mdi/js";
  import Icon from "../Icon.svelte";

  type ScheduleCheck = {
    command: string;
    timeout_sec: number;
  };
  type Schedule = {
    job_id: string;
    builtin: boolean;
    trigger: string;
    next_run_time: string | null;
    prompt?: string;
    check?: ScheduleCheck | null;
  };
  type Frequency = "daily" | "once" | "interval";

  const endpoint = "/api/schedules";
  const dateTime = new Intl.DateTimeFormat("ja-JP", { dateStyle: "medium", timeStyle: "short" });
  let dialog: HTMLDialogElement;
  let tasks = $state.raw<Schedule[] | null>(null);
  let busy = $state(false);
  let error = $state("");
  let notice = $state("");
  let adding = $state(false);
  let name = $state("");
  let mode = $state<Frequency>("daily");
  let promptText = $state("");
  let intervalMinutes = $state("");
  let checkCommand = $state("");
  let checkTimeoutSec = $state("");
  const replacing = $derived(tasks?.some((task) => task.job_id === name.trim()));

  function triggerMode(trigger: string): Frequency {
    if (trigger.startsWith("date[")) return "once";
    if (trigger.startsWith("interval[")) return "interval";
    return "daily";
  }

  function parseIntervalMinutes(trigger: string): string {
    const match = /^interval\[(?:(\d+)\s+days?,\s*)?(\d+):(\d{2}):(\d{2})\]$/.exec(trigger);
    if (!match) return "";
    const minutes = Number(match[1] ?? 0) * 1440 + Number(match[2]) * 60 + Number(match[3]);
    return minutes >= 1 ? String(minutes) : "";
  }

  function taskLabel(task: Schedule): string {
    const kind = task.trigger.startsWith("cron[") ? "毎日" : task.trigger.startsWith("interval[") ? "間隔" : "単発";
    return task.check ? `${kind} · 条件付き` : kind;
  }

  async function request(url: string, init?: RequestInit) {
    const response = await fetch(url, { ...init, redirect: "error" });
    if (response.status === 503) throw new Error("サーバーで定時タスクが無効になっています。");
    if (response.status === 400) throw new Error("タスク名と実行時刻、指示を確認してください。");
    if (!response.ok && !(init?.method === "DELETE" && response.status === 404)) {
      throw new Error(`定時タスクの操作に失敗しました（${response.status}）。`);
    }
    return response;
  }

  async function run(action: () => Promise<void>) {
    if (busy) return;
    busy = true;
    error = notice = "";
    try {
      await action();
    } catch (e) {
      error = e instanceof Error && !(e instanceof TypeError)
        ? e.message : "定時タスクに接続できません。通信状態を確認してください。";
    } finally {
      busy = false;
    }
  }

  async function list() {
    const all: Schedule[] = await (await request(endpoint)).json();
    return all.filter((task) => !task.builtin);
  }

  async function refresh() {
    tasks = null;
    tasks = await list();
  }

  function open() {
    adding = false;
    dialog.showModal();
    void run(refresh);
  }

  function start(task?: Schedule) {
    error = notice = "";
    name = task?.job_id ?? "";
    mode = task ? triggerMode(task.trigger) : "daily";
    promptText = task?.prompt ?? "";
    intervalMinutes = task && mode === "interval" ? parseIntervalMinutes(task.trigger) : "";
    checkCommand = task?.check?.command ?? "";
    checkTimeoutSec = task?.check ? String(task.check.timeout_sec) : "";
    adding = true;
  }

  function save(event: SubmitEvent & { currentTarget: HTMLFormElement }) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const job_id = name.trim();
    const prompt = String(data.get("prompt")).trim();
    if (!job_id) {
      error = "タスク名を入力してください。";
      return;
    }
    if (!prompt) {
      error = "実行する指示を入力してください。";
      return;
    }
    const when = String(data.get("when") ?? "");
    const runAt = mode === "once" ? new Date(when) : null;
    const minutes = mode === "interval" ? Number(intervalMinutes) : null;
    if (minutes !== null && (!Number.isInteger(minutes) || minutes < 1)) {
      error = "実行間隔は1以上の整数（分）で入力してください。";
      return;
    }
    const trimmedCheck = checkCommand.trim();
    let check: ScheduleCheck | undefined;
    if (trimmedCheck) {
      const timeout = Number(checkTimeoutSec);
      if (!Number.isInteger(timeout) || timeout < 1) {
        error = "チェックコマンドのタイムアウトは1以上の整数（秒）で入力してください。";
        return;
      }
      check = { command: trimmedCheck, timeout_sec: timeout };
    }
    void run(async () => {
      // A second device may have registered the same name while the form was open.
      tasks = await list();
      if (replacing && !window.confirm(`「${job_id}」の実行日時と指示を上書きしますか？`)) return;
      if (runAt && !(runAt.getTime() > Date.now())) {
        error = "現在より後の日時を指定してください。";
        return;
      }
      const schedule = runAt
        ? { run_at: runAt.toISOString() }
        : minutes !== null
          ? { interval_minutes: minutes }
          : { hour: Number(when.slice(0, 2)), minute: Number(when.slice(3, 5)) };
      await request(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id, prompt, ...schedule, ...(check ? { check } : {}) }),
      });
      notice = `「${job_id}」を登録しました。`;
      adding = false;
      await refresh();
    });
  }

  function remove(id: string) {
    if (!window.confirm(`「${id}」を削除しますか？`)) return;
    void run(async () => {
      const response = await request(`${endpoint}?job_id=${encodeURIComponent(id)}`, { method: "DELETE" });
      notice = response.ok ? `「${id}」を削除しました。` : `「${id}」はすでに一覧にありません。`;
      await refresh();
    });
  }
</script>

<button class="btn icon-btn" type="button" aria-haspopup="dialog" aria-label="定時タスク" title="定時タスク"
  onclick={open}>
  <Icon path={mdiClockOutline} />
</button>

<dialog bind:this={dialog} aria-labelledby="schedules-title">
  <div class="row">
    <h2 id="schedules-title">{adding ? "タスクの設定" : "定時タスク"}</h2>
    <button class="btn close icon-btn" type="button" aria-label="閉じる" title="閉じる" onclick={() => dialog.close()}>
      <Icon path={mdiClose} />
    </button>
  </div>
  {#if adding}
    <form onsubmit={save}>
      <fieldset disabled={busy}>
        <label>タスク名
          <input type="text" bind:value={name} required placeholder="朝の予定" />
        </label>
        <div class="frequency">
          <label><input type="radio" name="frequency" value="daily" bind:group={mode} />毎日</label>
          <label><input type="radio" name="frequency" value="once" bind:group={mode} />単発</label>
          <label><input type="radio" name="frequency" value="interval" bind:group={mode} />間隔</label>
        </div>
        {#if mode === "once"}
          <label>実行日時（端末時刻）
            <input type="datetime-local" name="when" required />
          </label>
        {:else if mode === "interval"}
          <label>実行間隔（分）
            <input type="number" name="interval_minutes" min="1" step="1" required bind:value={intervalMinutes}
              placeholder="60" />
          </label>
        {:else}
          <label>実行時刻（サーバー時刻）
            <input type="time" name="when" required />
          </label>
        {/if}
        <label>実行する指示
          <textarea name="prompt" rows="3" required bind:value={promptText}
            placeholder="今日の予定をまとめてください"></textarea>
        </label>
        <details class="check-section" open={Boolean(checkCommand)}>
          <summary>発火前の条件チェック（任意）</summary>
          <div class="check-fields">
            <label>チェックコマンド
              <input type="text" name="check_command" bind:value={checkCommand}
                placeholder="python3 /workspace/checks/rain.py" />
            </label>
            <label>タイムアウト（秒）
              <input type="number" name="check_timeout_sec" min="1" step="1" bind:value={checkTimeoutSec}
                placeholder="30" />
            </label>
            <p>終了コード0で標準出力があるときだけ実行します（空なら無通知、エラーは失敗通知）。</p>
          </div>
        </details>
        {#if replacing}<p>同じ名前のタスクの日時と指示を置き換えます。</p>{/if}
        <div class="row">
          <button class="btn" type="button" onclick={() => { adding = false; error = ""; }}>キャンセル</button>
          <button class="btn btn-primary" type="submit">{replacing ? "上書き" : "登録"}</button>
        </div>
      </fieldset>
    </form>
  {:else}
    {#if tasks}
      <p>実行結果はチャットに届きます。</p>
      {#if tasks.length}
        <p>次回の実行日時は端末時刻で表示しています。</p>
        <ul>
          {#each tasks as task (task.job_id)}
            <li class="row">
              <div>
                <strong>{task.job_id}</strong>
                <p>{taskLabel(task)} · {task.next_run_time
                  ? dateTime.format(new Date(task.next_run_time)) : "次回未定"}</p>
              </div>
              <button class="btn" type="button" disabled={busy} onclick={() => start(task)}>再設定</button>
              <button class="btn btn-danger" type="button" disabled={busy} onclick={() => remove(task.job_id)}>削除</button>
            </li>
          {/each}
        </ul>
      {:else}
        <p class="empty">登録したタスクはありません。</p>
      {/if}
    {/if}
    <div class="row">
      <button class="btn" type="button" disabled={busy} onclick={() => run(refresh)}>再読み込み</button>
      {#if tasks}
        <button class="btn btn-primary" type="button" disabled={busy} onclick={() => start()}>タスクを追加</button>
      {/if}
    </div>
  {/if}
  {#if notice || busy}<p role="status">{notice || "通信中…"}</p>{/if}
  {#if error}<p role="alert">{error}</p>{/if}
</dialog>

<style>
  dialog {
    width: min(480px, calc(100% - 24px));
    max-height: calc(var(--view-height, 100dvh) - 32px);
    overflow-y: auto;
    overscroll-behavior: contain;
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 12px 18px 18px;
    font-size: 14px;
    overflow-wrap: anywhere;
  }
  dialog::backdrop { background: #0009; }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .row > div { flex: 1; min-width: 0; }
  h2 { margin: 0; font-size: 18px; }
  .close { margin-right: -10px; background: transparent; border: none; }
  p { margin: 6px 0 0; color: var(--muted); line-height: 1.5; font-size: 13px; }
  .empty { margin: 28px 0; text-align: center; }
  ul { margin: 14px 0; padding: 0; }
  li { padding: 12px 0; border-top: 1px solid var(--border); }
  li .btn { padding-inline: 9px; white-space: nowrap; }
  fieldset { margin: 10px 0 0; padding: 0; min-width: 0; border: none; display: grid; gap: 14px; }
  label { display: grid; gap: 6px; min-width: 0; }
  input:not([type="radio"]), textarea {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    color: var(--text);
    font: inherit;
    font-size: 16px;
    min-height: 44px;
    width: 100%;
    min-width: 0;
    padding: 10px;
    resize: vertical;
  }
  .frequency { display: flex; gap: 8px; }
  .frequency label {
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1;
    min-height: 44px;
    border: 1px solid var(--border);
    border-radius: 10px;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .frequency label:has(:checked) { border-color: var(--accent); background: var(--user-bg); }
  .check-section summary { cursor: pointer; color: var(--muted); }
  .check-fields { display: grid; gap: 10px; margin-top: 10px; }
  [role="alert"] { color: var(--danger-text); }
  [role="status"] { color: var(--tool-status-done); }
</style>
