// @vitest-environment jsdom
import { flushSync, mount, unmount } from "svelte";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import ScheduleSettings from "./ScheduleSettings.svelte";

const daily = {
  job_id: "朝の予定",
  trigger: "cron[hour='7', minute='5']",
  next_run_time: "2035-05-15T07:05:00+09:00",
  builtin: false,
};
const builtin = { ...daily, job_id: "heartbeat", builtin: true, trigger: "interval[0:05:00]" };

async function render(...tasks: (typeof daily)[]) {
  const confirm = vi.fn(() => true);
  vi.stubGlobal("confirm", confirm);
  const write = vi.fn(async (_url: string, _init: RequestInit) => Response.json({}));
  const fetch = vi.fn(async (url: string, init: RequestInit) =>
    init.method ? write(url, init) : Response.json(tasks));
  vi.stubGlobal("fetch", fetch);
  const target = document.createElement("div");
  document.body.append(target);
  const app = mount(ScheduleSettings, { target });
  flushSync();
  onTestFinished(async () => {
    await unmount(app);
    target.remove();
  });
  const dialog = target.querySelector("dialog")!;
  // jsdom doesn't implement the native modal methods.
  dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; };
  const click = (text: string) => {
    const button = [...target.querySelectorAll("button")].find((b) =>
      b.getAttribute("aria-label") === text || b.textContent?.trim() === text);
    expect(button?.disabled, text).toBe(false);
    button!.click();
    flushSync();
  };
  const fill = (selector: string, value: string) => {
    const input = dialog.querySelector<HTMLInputElement | HTMLTextAreaElement>(selector)!;
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
    flushSync();
  };
  expect(fetch).not.toHaveBeenCalled();
  click("定時タスク");
  await vi.waitFor(() => expect(dialog.textContent).toContain("タスクを追加"));
  expect(fetch).toHaveBeenCalledWith("/api/schedules", expect.anything());
  return { dialog, tasks, click, fill, confirm, write, fetch };
}

afterEach(() => vi.unstubAllGlobals());

it("creates a daily user task at server time even if its name matches a built-in", async () => {
  const { dialog, tasks, click, fill, confirm, write } = await render(builtin);
  expect(dialog.textContent).not.toContain("heartbeat");
  click("タスクを追加");
  expect(dialog.textContent).toContain("サーバー時刻");
  fill('input[type="text"]', " heartbeat ");
  fill('input[type="time"]', "07:05");
  fill("textarea", "今日の予定を教えて");
  write.mockImplementationOnce(async () => {
    tasks.push({ ...daily, job_id: "heartbeat" });
    return Response.json({ job_id: "heartbeat" }, { status: 201 });
  });
  click("登録");
  await vi.waitFor(() => expect(dialog.querySelector("strong")?.textContent).toBe("heartbeat"));
  expect(confirm).not.toHaveBeenCalled();
  expect(write).toHaveBeenCalledExactlyOnceWith("/api/schedules", expect.objectContaining({
    method: "POST", headers: { "Content-Type": "application/json" },
  }));
  expect(JSON.parse(String(write.mock.calls[0][1].body))).toEqual({
    job_id: "heartbeat", prompt: "今日の予定を教えて", hour: 7, minute: 5,
  });
  expect(dialog.querySelectorAll("li")).toHaveLength(1);
  expect(dialog.querySelector("li")?.textContent).toContain("毎日");
});

it("confirms a new collision before replacing it with a one-off task in device time", async () => {
  const { dialog, tasks, click, fill, confirm, write } = await render();
  click("タスクを追加");
  fill('input[type="text"]', daily.job_id);
  dialog.querySelectorAll<HTMLInputElement>('input[type="radio"]')[1].click();
  flushSync();
  expect(dialog.textContent).toContain("端末時刻");
  fill('input[type="datetime-local"]', "2099-05-14T23:45");
  fill("textarea", "明日の予定");
  tasks.push(daily);
  confirm.mockReturnValueOnce(false);
  click("登録");
  await vi.waitFor(() => expect(confirm).toHaveBeenCalledWith(expect.stringContaining(daily.job_id)));
  expect(write).not.toHaveBeenCalled();
  expect(dialog.querySelector("textarea")?.value).toBe("明日の予定");
  click("上書き");
  await vi.waitFor(() => expect(write).toHaveBeenCalledOnce());
  expect(JSON.parse(String(write.mock.calls[0][1].body))).toEqual({
    job_id: daily.job_id, prompt: "明日の予定", run_at: new Date(2099, 4, 14, 23, 45).toISOString(),
  });
});

it.each([200, 404])("confirms deletion, encodes the ID, and refreshes after DELETE (%i)", async (status) => {
  const id = "12/15 朝 ?#%";
  const { dialog, tasks, click, confirm, write } = await render({ ...daily, job_id: id }, builtin);
  confirm.mockReturnValueOnce(false);
  click("削除");
  expect(write).not.toHaveBeenCalled();
  tasks.shift();
  write.mockResolvedValueOnce(new Response(null, { status }));
  click("削除");
  await vi.waitFor(() => expect(dialog.querySelector("li")).toBeNull());
  expect(write).toHaveBeenCalledExactlyOnceWith(`/api/schedules?job_id=${encodeURIComponent(id)}`,
    expect.objectContaining({ method: "DELETE" }));
  expect(dialog.textContent).toContain(status === 200 ? "削除しました" : "すでに一覧にありません");
});

it.each([[400, "確認してください"], [503, "無効"]] as const)("keeps the form on HTTP %i", async (status, message) => {
  const { dialog, click, fill, write } = await render(daily);
  click("再設定");
  expect(dialog.querySelector<HTMLInputElement>('input[type="text"]')?.value).toBe(daily.job_id);
  fill('input[type="time"]', "12:00");
  fill("textarea", "新しい指示");
  write.mockResolvedValueOnce(new Response(null, { status }));
  click("上書き");
  await vi.waitFor(() => expect(dialog.querySelector('[role="alert"]')?.textContent).toContain(message));
  expect(dialog.querySelector("textarea")?.value).toBe("新しい指示");
  click("キャンセル");
  expect(dialog.querySelector("strong")?.textContent).toBe(daily.job_id);
});

it("does not overwrite a task with an already expired date", async () => {
  const { dialog, click, fill, write } = await render(daily);
  click("再設定");
  dialog.querySelectorAll<HTMLInputElement>('input[type="radio"]')[1].click();
  flushSync();
  fill('input[type="datetime-local"]', "2000-01-01T00:00");
  fill("textarea", "過去の指示");
  click("上書き");
  await vi.waitFor(() => expect(dialog.querySelector('[role="alert"]')?.textContent).toContain("現在より後"));
  expect(write).not.toHaveBeenCalled();
});

it("allows retrying a failed reload without treating it as an empty schedule", async () => {
  const { dialog, click, fetch } = await render(daily);
  fetch.mockRejectedValueOnce(new TypeError("network failed"));
  click("再読み込み");
  await vi.waitFor(() => expect(dialog.querySelector('[role="alert"]')).not.toBeNull());
  expect(dialog.textContent).not.toContain("タスクを追加");
  click("再読み込み");
  await vi.waitFor(() => expect(dialog.querySelector("strong")?.textContent).toBe(daily.job_id));
});

it("creates an interval task with a preflight check and preserves it on edit", async () => {
  const { dialog, tasks, click, fill, write } = await render();
  click("タスクを追加");
  fill('input[type="text"]', "雨チェック");
  dialog.querySelectorAll<HTMLInputElement>('input[type="radio"]')[2].click();
  flushSync();
  fill('input[name="interval_minutes"]', "60");
  fill("textarea", "傘が必要なら教えて");
  fill('input[name="check_command"]', "python3 /workspace/checks/rain.py");
  fill('input[name="check_timeout_sec"]', "30");
  write.mockImplementationOnce(async () => {
    tasks.push({
      job_id: "雨チェック",
      trigger: "interval[1:00:00]",
      next_run_time: "2035-05-15T08:00:00+09:00",
      builtin: false,
      prompt: "傘が必要なら教えて",
      check: { command: "python3 /workspace/checks/rain.py", timeout_sec: 30 },
    } as typeof daily);
    return Response.json({ job_id: "雨チェック" }, { status: 201 });
  });
  click("登録");
  await vi.waitFor(() => expect(dialog.querySelector("strong")?.textContent).toBe("雨チェック"));
  expect(JSON.parse(String(write.mock.calls[0][1].body))).toEqual({
    job_id: "雨チェック",
    prompt: "傘が必要なら教えて",
    interval_minutes: 60,
    check: { command: "python3 /workspace/checks/rain.py", timeout_sec: 30 },
  });
  expect(dialog.querySelector("li")?.textContent).toContain("間隔 · 条件付き");

  click("再設定");
  expect(dialog.querySelector<HTMLInputElement>('input[name="interval_minutes"]')?.value).toBe("60");
  expect(dialog.querySelector("textarea")?.value).toBe("傘が必要なら教えて");
  expect(dialog.querySelector<HTMLInputElement>('input[name="check_command"]')?.value).toBe(
    "python3 /workspace/checks/rain.py",
  );
  expect(dialog.querySelector<HTMLInputElement>('input[name="check_timeout_sec"]')?.value).toBe("30");
});
