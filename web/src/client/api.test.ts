import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, getTimeline, sendChat } from "./api";
import type { ChatResponse } from "./types";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function stubFetch(body: unknown, status = 200): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async () => jsonResponse(body, status));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("requestJson", () => {
  it("throws ApiError with the kind, message, and status of an error payload", async () => {
    stubFetch({ error: "validation", message: "message is required" }, 422);

    const cause = await getTimeline().catch((error: unknown) => error);
    expect(cause).toBeInstanceOf(ApiError);
    expect(cause).toMatchObject({
      name: "ApiError",
      kind: "validation",
      message: "message is required",
      status: 422,
    });
  });

  it("defaults the kind to http_error when the payload has none", async () => {
    stubFetch(null, 503);

    await expect(getTimeline()).rejects.toMatchObject({
      kind: "http_error",
      message: "Request failed with status 503",
      status: 503,
    });
  });

  it("returns the parsed chat response", async () => {
    const body: ChatResponse = {
      message_id: "01a2204a-0000-7000-8000-000000000000",
    };
    const fetchMock = stubFetch(body, 202);

    await expect(sendChat("こんにちは")).resolves.toEqual(body);
    expect(fetchMock).toHaveBeenCalledWith("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: "こんにちは" }),
    });
  });
});

describe("payload validation", () => {
  it("rejects a malformed timeline payload as ApiError", async () => {
    stubFetch({ items: "not-an-array" });

    await expect(getTimeline()).rejects.toMatchObject({
      name: "ApiError",
      kind: "invalid_response",
    });
  });

});
