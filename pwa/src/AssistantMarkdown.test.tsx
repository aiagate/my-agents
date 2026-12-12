import { renderToStaticMarkup, renderToReadableStream } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AssistantMarkdown } from "./AssistantMarkdown";

function render(text: string, streaming = false) {
  return renderToStaticMarkup(<AssistantMarkdown text={text} streaming={streaming} />);
}

describe("AssistantMarkdown", () => {
  it("renders tables, emphasis and math in history", () => {
    const html = render("| 名前 | 値 |\n|---|---|\n| **面積** | $x^2$ |");
    expect(html).toContain("<table");
    expect(html).toContain('data-streamdown="strong">面積');
    expect(html).toContain('class="katex"');
  });

  it("keeps Mermaid as code while streaming and switches to a diagram when complete", async () => {
    const source = "```mermaid\nflowchart TD\nA --> B";
    expect(render(source, true)).toContain("flowchart TD");
    expect(render(source, true)).not.toContain('data-streamdown="mermaid-block"');
    const stream = await renderToReadableStream(<AssistantMarkdown text={source + "\n```"} streaming={false} />);
    await stream.allReady;
    expect(await new Response(stream).text()).toContain('data-streamdown="mermaid-block"');
  });

  it("does not load remote images or execute embedded HTML", () => {
    const html = render('![説明](https://example.org/image)\n\n<img src="https://example.org/raw">\n\n<script>bad()</script>');
    expect(html).toContain("説明");
    expect(html).not.toMatch(/<(img|script)\b/);
  });
});
