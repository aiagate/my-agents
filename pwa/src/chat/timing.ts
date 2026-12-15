// Local, monotonic browser timing. Never mixes `performance.now()` with server timestamps.
export type TimingStatus = "ok" | "error" | "cancelled";

const SAFE_ID = /^[0-9a-f]{8,64}$/;
let snapshotReceivedAt: number | null = null;

function roundMs(value: number): number {
  return Number.isFinite(value) ? Math.round(Math.max(0, value) * 1000) / 1000 : 0;
}

export function nowMs(): number {
  try {
    return performance.now();
  } catch {
    return 0;
  }
}

export function newTimingId(): string {
  try {
    return crypto.randomUUID().replaceAll("-", "");
  } catch {
    return Array.from({ length: 32 }, () => Math.floor(Math.random() * 16).toString(16)).join("");
  }
}

export function noteSnapshotReceived(at = nowMs()): void {
  try {
    snapshotReceivedAt = at;
  } catch {
    // Measurement must never affect the UI.
  }
}

export function takeSnapshotReceived(): number | null {
  try {
    const value = snapshotReceivedAt;
    snapshotReceivedAt = null;
    return value;
  } catch {
    return null;
  }
}

export function emitTiming(
  span: string,
  startedAt: number,
  options: { status?: TimingStatus; local_id?: string; turn_id?: string | null; seq?: number } = {},
): void {
  try {
    const endedAt = nowMs();
    const payload: Record<string, unknown> = {
      event: "timing",
      source: "pwa",
      clock: "performance",
      span,
      at_ms: roundMs(startedAt),
      duration_ms: roundMs(endedAt - startedAt),
      status: options.status ?? "ok",
    };
    if (options.local_id && SAFE_ID.test(options.local_id)) payload.local_id = options.local_id;
    if (options.turn_id && SAFE_ID.test(options.turn_id)) payload.turn_id = options.turn_id;
    if (options.seq !== undefined) payload.seq = options.seq;
    console.info(`my-agents-timing ${JSON.stringify(payload)}`);
  } catch {
    // Measurement must never affect the UI.
  }
}
