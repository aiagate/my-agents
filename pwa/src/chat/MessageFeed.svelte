<script lang="ts">
  import { onMount, type Snippet } from "svelte";

  let { awaitingApproval, children }: { awaitingApproval: boolean; children: Snippet } = $props();
  let scroller: HTMLElement;
  let content: HTMLDivElement;
  let following = $state(true);
  let previousTop = 0;

  function trackPosition() {
    // The reply can grow between a programmatic scroll and its scroll event.
    // Only an upward movement should interrupt following.
    const top = Math.max(0, scroller.scrollTop);
    if (scroller.scrollHeight - scroller.clientHeight - top <= 1) following = true;
    else if (top < previousTop) following = false;
    previousTop = top;
  }

  export function showLatest() {
    following = true;
    scroller.scrollTop = scroller.scrollHeight;
    previousTop = scroller.scrollTop;
  }

  onMount(() => {
    // Includes delayed image/Markdown layout, keyboard and composer resizing.
    const observer = new ResizeObserver(() => {
      if (following) showLatest();
      else trackPosition();
    });
    observer.observe(scroller);
    observer.observe(content);
    return () => observer.disconnect();
  });
</script>

<div class="feed">
  <main bind:this={scroller} onscroll={trackPosition} aria-label="会話">
    <div class="messages" bind:this={content}>
      {@render children()}
    </div>
  </main>
  {#if !following}
    <button type="button" class="btn" onclick={showLatest}>
      <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
        <path d="M8 2v11m-5-5 5 5 5-5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
      </svg>
      {awaitingApproval ? "承認待ち" : "最新へ"}
    </button>
  {/if}
</div>

<style>
  .feed {
    position: relative;
    min-height: 0;
    flex: 1;
  }
  main {
    height: 100%;
    overflow-y: auto;
    overscroll-behavior-y: contain;
  }
  .messages {
    min-height: 100%;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  button {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 5px;
    border-radius: 24px;
    background: var(--surface-alt);
    box-shadow: 0 3px 12px var(--shadow);
  }
</style>
