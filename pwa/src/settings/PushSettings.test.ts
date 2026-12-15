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
  const fetch = vi.fn()
    .mockResolvedValueOnce(Response.json({ key: "YQ" }))
    .mockResolvedValueOnce(Response.json(["completed"]))
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
    .mockResolvedValueOnce(new Response(null, { status: 500 }));
  vi.stubGlobal("fetch", fetch);
  const target = document.createElement("div");
  document.body.append(target);
  const app = mount(PushSettings, { target });
  onTestFinished(async () => {
    await unmount(app);
    target.remove();
    vi.unstubAllGlobals();
  });
  flushSync();
  target.querySelector("button")!.click();
  const checked = () => [...target.querySelectorAll("input")].map(input => input.checked);
  await vi.waitFor(() => expect(checked()).toEqual([true, false, true]));
  const [approval, completed] = target.querySelectorAll("input");
  approval.click();
  flushSync();
  await vi.waitFor(() => expect(approval.matches(":disabled")).toBe(false));
  expect(fetch).toHaveBeenLastCalledWith("/api/push/preferences", expect.objectContaining({
    method: "PUT", body: JSON.stringify({ sub, muted: ["completed", "approval"] }),
  }));
  completed.click();
  await vi.waitFor(() => expect(target.textContent).toContain("通知サーバーに接続できません"));
  expect(checked()).toEqual([false, false, true]);
});
