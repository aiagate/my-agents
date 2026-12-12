import { memo } from "react";
import { code } from "@streamdown/code";
import { createMathPlugin } from "@streamdown/math";
import { Streamdown, defaultRehypePlugins, type DiagramPlugin, type MermaidErrorComponentProps } from "streamdown";
import "katex/dist/katex.min.css";
import "./markdown.css";

// Keep the diagram engine out of the initial chat bundle.
const mermaid: DiagramPlugin = {
  name: "mermaid",
  type: "diagram",
  language: "mermaid",
  getMermaid() {
    let config = {};
    return {
      initialize(options) { config = options; },
      async render(id, source) {
        const plugin = await import("@streamdown/mermaid");
        return plugin.mermaid.getMermaid({ ...config, theme: "dark", securityLevel: "strict" }).render(id, source);
      },
    };
  },
};

const streamingPlugins = { code, math: createMathPlugin({ singleDollarTextMath: true }) };
const plugins = { ...streamingPlugins, mermaid };
const { sanitize, undoubleClobberPrefix, harden } = defaultRehypePlugins;
const rehypePlugins = [sanitize, undoubleClobberPrefix, harden];
const components = { img: ({ alt }: { alt?: string }) => <span>{alt || "[画像]"}</span> };

function DiagramError({ chart, retry }: MermaidErrorComponentProps) {
  return (
    <div>
      図を描画できませんでした。<button onClick={retry}>再試行</button>
      <pre>{chart}</pre>
    </div>
  );
}

export const AssistantMarkdown = memo(function AssistantMarkdown(
  { text, streaming }: { text: string; streaming: boolean },
) {
  return (
    <div className="bubble bubble-assistant">
      <Streamdown
        mode={streaming ? "streaming" : "static"}
        isAnimating={streaming}
        shikiTheme={["github-dark", "github-dark"]}
        plugins={streaming ? streamingPlugins : plugins}
        mermaid={{ errorComponent: DiagramError }}
        components={components}
        rehypePlugins={rehypePlugins}
        skipHtml
      >
        {text}
      </Streamdown>
    </div>
  );
});
