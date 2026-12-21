// @vitest-environment jsdom
import { flushSync, mount, unmount } from "svelte";
import { fromStore, writable } from "svelte/store";
import { afterEach, describe, expect, it, onTestFinished, vi } from "vitest";
import AssistantMarkdown from "./AssistantMarkdown.svelte";

function render(text: string, streaming = false) {
  const target = document.createElement("div");
  const state = fromStore(writable({ text, streaming }));
  const component = mount(AssistantMarkdown, {
    target,
    props: {
      get text() { return state.current.text; },
      get streaming() { return state.current.streaming; },
    },
  });
  onTestFinished(() => unmount(component));
  flushSync();
  return { target, state };
}

afterEach(() => vi.unstubAllGlobals());

describe("AssistantMarkdown", () => {
  it("renders tables, emphasis and math in history", async () => {
    const { target } = render("| 名前 | 値 |\n|---|---|\n| **面積** | $x^2$ |");
    expect(target.querySelector("table [data-streamdown-strong]")?.textContent).toBe("面積");
    await vi.waitFor(() => expect(target.querySelector(".katex")).toBeTruthy());
  });

  it("highlights code and provides code actions", async () => {
    const { target } = render("```js\nconst x = 1;\n```");
    expect(target.querySelector('[data-streamdown="code-block-actions"] button')).toBeTruthy();
    await vi.waitFor(() => expect(target.querySelector('code span[style*="color:"]')).toBeTruthy());
  });

  it("keeps Mermaid as code until the streaming message completes", () => {
    vi.stubGlobal("IntersectionObserver", class { observe() {} disconnect() {} });
    const source = "```mermaid\nflowchart TD\nA --> B";
    const { target, state } = render(source, true);
    const diagram = '[data-streamdown-mermaid] [data-streamdown="code-block-body"]';
    expect(target.querySelector("pre")?.textContent).toContain("flowchart TD");
    expect(target.querySelector(diagram)).toBeNull();
    state.current = { text: source + "\n```", streaming: false };
    flushSync();
    expect(target.querySelector(diagram)).toBeTruthy();
  });

  it("does not load remote images or execute embedded HTML", () => {
    const { target } = render(
      '![説明](https://example.org/image)\n\n<img src="https://example.org/raw">\n\n<script>bad()</script>',
    );
    expect(target.textContent).toContain("説明");
    expect(target.querySelector("img,script")).toBeNull();
  });
});

it("only renders a complete ui fence after streaming ends", () => {
  const source = "```ui\n<script>bad()</script>";
  const { target, state } = render(source, true);
  expect(target.textContent).toContain("操作画面を生成中");
  state.current = { text: source, streaming: false };
  flushSync();
  expect(target.querySelector("iframe,script,[aria-label='生成 UI']")).toBeNull();
  state.current = { text: source + "\n```", streaming: false };
  flushSync();
  expect(target.querySelector("iframe")?.srcdoc).toContain("bad()");
  expect(target.textContent).not.toContain("bad()");
});
