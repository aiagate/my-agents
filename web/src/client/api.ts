import type {
  ChatResponse,
  PushSubscriptionRequest,
  TimelineResponse,
  VapidPublicKeyResponse,
} from "./types";
export class ApiError extends Error {
  readonly kind: string;
  readonly status: number;
  constructor(kind: string, message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.kind = kind;
    this.status = status;
  }
}
async function requestJson<T>(input: string, init?: RequestInit): Promise<T> {
  const response = await fetch(input, init);
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const record: { error?: unknown; message?: unknown } =
      typeof body === "object" && body !== null
        ? (body as { error?: unknown; message?: unknown })
        : {};
    const kind =
      typeof record.error === "string" && record.error !== ""
        ? record.error
        : "http_error";
    const message =
      typeof record.message === "string" && record.message !== ""
        ? record.message
        : `Request failed with status ${response.status}`;
    throw new ApiError(kind, message, response.status);
  }
  return body as T;
}
function jsonInit(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}
export async function getTimeline(signal?: AbortSignal, before?: string): Promise<TimelineResponse> {
  const path = before === undefined ? "/timeline" : `/timeline?${new URLSearchParams({ before })}`;
  const data = await requestJson<TimelineResponse | null>(path, { signal });
  if (
    data === null || !Array.isArray(data.items) ||
    (data.next_before !== null && typeof data.next_before !== "string")
  ) {
    throw new ApiError("invalid_response", "Timeline response was malformed.", 200);
  }
  return data;
}

export function sendChat(message: string): Promise<ChatResponse> {
  return requestJson<ChatResponse>("/chat", jsonInit("POST", { message }));
}
export function getVapidPublicKey(): Promise<VapidPublicKeyResponse> {
  return requestJson<VapidPublicKeyResponse>("/push/vapid-public-key");
}
export async function registerPushSubscription(
  subscription: PushSubscriptionRequest,
): Promise<void> {
  await requestJson("/push/subscriptions", jsonInit("POST", subscription));
}
export async function unregisterPushSubscription(
  endpoint: string,
): Promise<void> {
  await requestJson("/push/subscriptions", jsonInit("DELETE", { endpoint }));
}
