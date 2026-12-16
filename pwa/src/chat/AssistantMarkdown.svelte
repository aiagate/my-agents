<script module lang="ts">
  import { Streamdown, createCodePlugin, createMathPlugin, mermaid } from "streamdown-svelte";
  import DiagramError from "./DiagramError.svelte";
  import "./markdown.css";
</script>

<script lang="ts">
  let { text, streaming, theme = "dark" }: { text: string; streaming: boolean; theme?: "light" | "dark" } = $props();
  const codeTheme = $derived(theme === "light" ? "github-light" : "github-dark");
  const streamingPlugins = $derived({
    code: createCodePlugin({ themes: [codeTheme, codeTheme] }),
    math: createMathPlugin({ singleDollarTextMath: true }),
  });
  const plugins = $derived({ ...streamingPlugins, mermaid });
</script>

<div class="bubble bubble-assistant">
  <Streamdown
    content={text}
    mode={streaming ? "streaming" : "static"}
    isAnimating={streaming}
    plugins={streaming ? streamingPlugins : plugins}
    mermaidConfig={{ theme: theme === "light" ? "default" : "dark", securityLevel: "strict" }}
    mermaid={{ errorComponent: DiagramError }}
    skipHtml
  >
    {#snippet image({ token })}
      <span>{token.text || "[画像]"}</span>
    {/snippet}
  </Streamdown>
</div>
