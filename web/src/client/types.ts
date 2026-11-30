export type MessageOrigin = "user" | "reply" | "proactive";
export type TimelineKind = "turn" | "reaction" | "error" | "status";

export interface TimelineItem {
  item_id: string;
  kind: TimelineKind;
  content: string;
  created_at: string;
  event_id: string | null;
  origin: MessageOrigin | null;
}

export interface VapidPublicKeyResponse {
  public_key: string | null;
}

export interface PushSubscriptionKeys {
  p256dh: string;
  auth: string;
}

export interface PushSubscriptionRequest {
  endpoint: string;
  keys: PushSubscriptionKeys;
}

export interface ChatResponse {
  message_id: string;
}

export type ConnectionStatus = "connecting" | "live" | "reconnecting" | "offline";

export interface TimelineResponse {
  items: TimelineItem[];
  next_before: string | null;
}
