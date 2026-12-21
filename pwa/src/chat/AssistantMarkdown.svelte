<script module lang="ts">
  import { hasIncompleteCodeFence, Streamdown, createCodePlugin, createMathPlugin, mermaid } from "streamdown-svelte";
  import DiagramError from "./DiagramError.svelte";
  import "./markdown.css";
</script>

<script lang="ts">
  import { setContext } from "svelte";
  import GeneratedUI from "./GeneratedUI.svelte";

  let { text, streaming, theme = "dark", addToDraft }: {
    text: string;
    streaming: boolean;
    theme?: "light" | "dark";
    addToDraft?: (text: string) => void;
  } = $props();
  setContext("widgetStatus", () => {
    if (streaming) return "操作画面を生成中…";
    return hasIncompleteCodeFence(text) ? "操作画面の生成が完了しませんでした。" : "";
  });
  setContext("widgetDraft", (value: string) => addToDraft?.(value));
  const codeTheme = $derived(theme === "light" ? "github-light" : "github-dark");
  const streamingPlugins = $derived({
    renderers: [{ language: "ui", component: GeneratedUI }],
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
