<script lang="ts">
  import { getContext } from "svelte";

  let { code }: { code: string } = $props();
  const status = getContext<() => string>("widgetStatus");
  const addToDraft = getContext<(text: string) => void>("widgetDraft");
  let frame: HTMLIFrameElement | undefined = $state();
  let height = $state(240);
  let suggestion = $state("");
  let failed = $state(false);

  const documentHtml = $derived(`<!doctype html>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<meta name="referrer" content="no-referrer">
<style>
  :root { color-scheme: light dark; font: 16px/1.5 system-ui; overflow-wrap: anywhere }
  * { box-sizing: border-box }
  html, body { margin: 0 !important; height: auto !important; min-height: 0 !important; overflow-y: hidden !important }
  body { display: flow-root }
  input, select, button, textarea { font: inherit; max-width: 100% }
  svg, canvas, img { max-width: 100% }
</style>
<script>
  (() => {
    const reportWidget = (type, value) => parent.postMessage({ type, value }, '*');
    window.suggestPrompt = text => reportWidget('draft', text);
    addEventListener('error', () => reportWidget('error'));
    addEventListener('unhandledrejection', () => reportWidget('error'));
    addEventListener('DOMContentLoaded', () => {
      const body = document.body;
      new ResizeObserver(() => {
        reportWidget('height', Math.max(body.scrollHeight, Math.ceil(body.getBoundingClientRect().height)));
      }).observe(body, { box: "border-box" });
    });
  })();
<\/script>
<body>${code}`);

  function receive(event: MessageEvent) {
    if (!frame?.contentWindow || event.source !== frame.contentWindow || event.origin !== "null") return;
    const { type, value } = event.data ?? {};
    if (type === "height" && Number.isFinite(value) && value > 0) height = value;
    if (type === "draft" && typeof value === "string") suggestion = value.trim();
    if (type === "error") failed = true;
  }
</script>

<svelte:window onmessage={receive} />

{#if status()}
  <p>{status()}</p>
{:else}
  <section aria-label="生成 UI">
    <iframe bind:this={frame} title="生成 UI" sandbox="allow-scripts" referrerpolicy="no-referrer"
      srcdoc={documentHtml} style:height="{height}px"></iframe>
    {#if failed}
      <p role="alert">UI の実行中にエラーが発生しました。</p>
    {/if}
    {#if suggestion}
      <p>{suggestion}</p>
      <button type="button" onclick={() => { addToDraft(suggestion); suggestion = ""; }}>下書きに追加</button>
    {/if}
  </section>
{/if}

<style>
  section { margin-block: .6rem; min-width: 0; }
  iframe { display: block; width: 100%; border: 0; color-scheme: inherit; }
  section button { padding: .55rem .9rem; border: 1px solid var(--border); border-radius: .75rem;
    color: var(--accent-strong); background: var(--surface-alt); font: inherit; }
  p { white-space: pre-wrap; }
</style>
