<script lang="ts">
  import type { MermaidErrorComponentProps } from "streamdown-svelte";

  let { chart, retry }: MermaidErrorComponentProps = $props();
</script>

<div>
  図を描画できませんでした。<button type="button" onclick={retry}>再試行</button>
  <pre>{chart}</pre>
</div>
