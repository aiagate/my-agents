import { afterEach, describe, expect, it, vi } from "vitest";
import { emitTiming, newTimingId, noteSnapshotReceived, takeSnapshotReceived } from "./timing";

afterEach(() => vi.restoreAllMocks());

describe("local PWA timing", () => {
  it("logs performance-clock duration with allowlisted anonymous IDs", () => {
    const info = vi.spyOn(console, "info").mockImplementation(() => {});
    vi.spyOn(performance, "now").mockReturnValue(137.5);
    const localId = newTimingId();
    expect(localId).toMatch(/^[0-9a-f]{32}$/);
    emitTiming("pwa_receive_to_display", 100, { local_id: localId, turn_id: "a".repeat(32) });
    expect(info).toHaveBeenCalledOnce();
    const line = String(info.mock.calls[0]?.[0]);
    expect(line.startsWith("my-agents-timing ")).toBe(true);
    const payload = JSON.parse(line.slice("my-agents-timing ".length));
    expect(payload).toEqual({
      event: "timing",
      source: "pwa",
      clock: "performance",
      span: "pwa_receive_to_display",
      at_ms: 100,
      duration_ms: 37.5,
      status: "ok",
      local_id: localId,
      turn_id: "a".repeat(32),
    });
  });

  it("drops unsafe IDs and never lets a logging failure affect the UI", () => {
    const info = vi.spyOn(console, "info").mockImplementation(() => {});
    emitTiming("pwa_receive_to_display", 10, {
      local_id: "SECRET_LOCAL",
      turn_id: "https://example.org/SECRET_URL",
    });
    const line = String(info.mock.calls[0]?.[0]);
    expect(line).not.toContain("SECRET");
    expect(JSON.parse(line.slice("my-agents-timing ".length))).not.toHaveProperty("turn_id");
    const failing = vi.spyOn(console, "info").mockImplementation(() => {
      throw new Error("SECRET_LOGGER");
    });
    expect(() => emitTiming("pwa_receive_to_display", 1)).not.toThrow();
    failing.mockRestore();
  });

  it("keeps snapshot receive timestamps isolated per read", () => {
    noteSnapshotReceived(12);
    expect(takeSnapshotReceived()).toBe(12);
    expect(takeSnapshotReceived()).toBeNull();
  });
});
