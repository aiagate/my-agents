import { describe, expect, it } from "vitest";
import type { TimelineItem } from "../client/types";
import { mergeTimeline } from "./timeline";

const item = (id: string): TimelineItem => ({
  item_id: id,
  kind: "turn",
  content: id,
  created_at: "2025-01-01T00:00:00Z",
  event_id: null,
  origin: "user",
});

describe("mergeTimeline", () => {
  it("keeps live records ahead of a delayed snapshot and deduplicates overlapping records", () => {
    const original = item("01");
    const newest = item("03");
    const combined = mergeTimeline({ items: [original, newest] }, { items: [original, item("02")] });

    expect(combined.items).toEqual([original, item("02"), newest]);
  });
});
