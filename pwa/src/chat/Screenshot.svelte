<script lang="ts">
  import { onDestroy } from "svelte";

  let { url, label }: { url: string; label: string } = $props();
  let phase: "idle" | "loading" | "loaded" | "error" = $state("idle");
  let imageUrl = $state<string | null>(null);

  async function load() {
    if (phase === "loading" || phase === "loaded") return;
    phase = "loading";
    try {
      const response = await fetch(url, { cache: "no-store", redirect: "error" });
      const type = response.headers.get("content-type") ?? "";
      if (!response.ok || !type.startsWith("image/")) throw new Error("image unavailable");
      const blob = await response.blob();
      if (imageUrl) URL.revokeObjectURL?.(imageUrl);
      imageUrl = URL.createObjectURL(blob);
      phase = "loaded";
    } catch {
      phase = "error";
    }
  }

  onDestroy(() => {
    if (imageUrl) URL.revokeObjectURL?.(imageUrl);
  });
</script>

<div class="screenshot">
  {#if phase === "loaded" && imageUrl}
    <img src={imageUrl} alt={label} />
  {:else}
    <button type="button" class="btn screenshot-button" onclick={load} disabled={phase === "loading"}>
      {phase === "loading" ? "読み込み中…" : phase === "error" ? `${label}を再試行` : `${label}を表示`}
    </button>
  {/if}
  {#if phase === "error"}
    <span class="screenshot-error" role="alert">画像を取得できませんでした</span>
  {/if}
</div>

<style>
  .screenshot {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 6px;
  }
  .screenshot img {
    display: block;
    max-width: 100%;
    height: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .screenshot-button {
    min-height: 36px;
    padding: 6px 10px;
    font-size: 12px;
  }
  .screenshot-error {
    color: var(--danger);
    font-size: 12px;
  }
</style>
