import type { TimelineResponse } from "../client/types";

// The stream can populate the cache before the first HTTP page arrives.
export type TimelineCache = Pick<TimelineResponse, "items"> & Partial<Pick<TimelineResponse, "next_before">>;

export function mergeTimeline(
  previous: TimelineCache | undefined,
  incoming: TimelineCache,
): TimelineCache {
  const items = new Map(previous?.items.map((item) => [item.item_id, item]));
  for (const item of incoming.items) {
    items.set(item.item_id, item);
  }
  return {
    next_before: previous?.next_before !== undefined ? previous.next_before : incoming.next_before,
    items: [...items.entries()].sort(([left], [right]) => left.localeCompare(right)).map(([, item]) => item),
  };
}
