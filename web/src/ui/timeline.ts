import type { TimelineResponse } from "../client/types";

export function mergeTimeline(
  previous: TimelineResponse | undefined,
  incoming: TimelineResponse,
): TimelineResponse {
  const items = new Map(previous?.items.map((item) => [item.item_id, item]));
  for (const item of incoming.items) {
    items.set(item.item_id, item);
  }
  return {
    items: [...items.entries()].sort(([left], [right]) => left.localeCompare(right)).map(([, item]) => item),
  };
}
