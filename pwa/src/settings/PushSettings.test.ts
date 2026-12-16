// @vitest-environment jsdom
import { flushSync, mount, unmount } from "svelte";
import { expect, it, onTestFinished, vi } from "vitest";
import PushSettings from "./PushSettings.svelte";

vi.mock("../sw", () => ({ getServiceWorkerRegistration: async () => ({}) }));

it("restores device preferences, saves changes and rolls back a failed update", async () => {
  const sub = { endpoint: "https://web.push.apple.com/test" };
  const ready = Promise.resolve({ pushManager: { getSubscription: async () => sub } });
  vi.stubGlobal("navigator", { serviceWorker: { ready } });
  vi.stubGlobal("Notification", {});
  vi.stubGlobal("PushManager", {});
  const display = { hide_visible: true, preview: false };
  const visibility = vi.fn(async (_init: RequestInit) => new Response(null, { status: 204 }));
  const fetch = vi.fn()
    .mockResolvedValueOnce(Response.json({ key: "YQ" }))
    .mockResolvedValueOnce(Response.json({ muted: ["completed"], display }))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
    .mockResolvedValueOnce(new Response(null, { status: 500 }))
    .mockResolvedValue(new Response(null, { status: 204 }));
  vi.stubGlobal("fetch", (url: string, init: RequestInit) =>
    url === "/api/push/visibility" ? visibility(init) : fetch(url, init));
  const target = document.createElement("div");
  document.body.append(target);
  const app = mount(PushSettings, { target });
  onTestFinished(async () => {
    await unmount(app);
    target.remove();
    vi.unstubAllGlobals();
  });
  flushSync();
  const trigger = target.querySelector("button")!;
  expect(trigger.getAttribute("aria-label")).toBe("通知");
  expect(trigger.title).toBe("通知");
  trigger.click();
  const checked = () => [...target.querySelectorAll("input")].map(input => input.checked);
  await vi.waitFor(() => expect(checked()).toEqual([true, false, true, true, true, true, true, true, false]));
  expect(fetch.mock.calls[1][0]).toBe("/api/push/subscriptions");
  expect(JSON.parse(String(visibility.mock.calls[0][0].body))).toMatchObject({ sub, visible: true });
  window.dispatchEvent(new Event("pagehide"));
  expect(JSON.parse(String(visibility.mock.calls[1][0].body))).toMatchObject({ sub, visible: false });
  const [approval, completed] = target.querySelectorAll("input");
  approval.click();
  flushSync();
  await vi.waitFor(() => expect(approval.matches(":disabled")).toBe(false));
  expect(fetch).toHaveBeenLastCalledWith("/api/push/preferences", expect.objectContaining({
    method: "PUT", body: JSON.stringify({ sub, muted: ["completed", "approval"], display }),
  }));
  completed.click();
  await vi.waitFor(() => expect(target.textContent).toContain("通知サーバーに接続できません"));
  expect(checked()).toEqual([false, false, true, true, true, true, true, true, false]);
  const preview = target.querySelectorAll("input")[8];
  preview.click();
  flushSync();
  await vi.waitFor(() => expect(preview.matches(":disabled")).toBe(false));
  expect(JSON.parse(fetch.mock.lastCall![1].body)).toEqual({
    sub, muted: ["completed", "approval"], display: { hide_visible: true, preview: true },
  });
});
