<script module lang="ts">
  import { Streamdown, createCodePlugin, createMathPlugin, mermaid } from "streamdown-svelte";
  import DiagramError from "./DiagramError.svelte";
  import "./markdown.css";

  const streamingPlugins = {
    code: createCodePlugin({ themes: ["github-dark", "github-dark"] }),
    math: createMathPlugin({ singleDollarTextMath: true }),
  };
  const plugins = { ...streamingPlugins, mermaid };
</script>

<script lang="ts">
  let { text, streaming }: { text: string; streaming: boolean } = $props();
</script>

<div class="bubble bubble-assistant">
  <Streamdown
    content={text}
    mode={streaming ? "streaming" : "static"}
    isAnimating={streaming}
    plugins={streaming ? streamingPlugins : plugins}
    mermaidConfig={{ theme: "dark", securityLevel: "strict" }}
    mermaid={{ errorComponent: DiagramError }}
    skipHtml
  >
    {#snippet image({ token })}
      <span>{token.text || "[画像]"}</span>
    {/snippet}
  </Streamdown>
</div>
