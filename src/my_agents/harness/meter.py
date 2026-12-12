"""Per-turn resource meter: context usage, cost, and elapsed time."""

import time

from my_agents.llm import TokenUsage


class ResourceMeter:
    def __init__(
        self,
        max_tokens: int,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        self.max_tokens = max_tokens
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m
        self.used_tokens = 0
        self.total_cost = 0.0
        self._started_at = time.monotonic()

    def record(self, usage: TokenUsage) -> None:
        self.record_usage(
            usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
        )

    def record_usage(
        self, prompt_tokens: int, completion_tokens: int, total_tokens: int = 0
    ) -> None:
        self.used_tokens = (
            total_tokens if total_tokens > 0 else prompt_tokens + completion_tokens
        )
        self.total_cost += (prompt_tokens / 1_000_000) * self.input_cost_per_1m + (
            completion_tokens / 1_000_000
        ) * self.output_cost_per_1m

    def elapsed_sec(self) -> float:
        return time.monotonic() - self._started_at

    def format(self, elapsed_sec: float | None = None) -> str:
        sec = elapsed_sec if elapsed_sec is not None else self.elapsed_sec()
        return (
            f"Context: {self.used_tokens}/{self.max_tokens} tokens | "
            f"Cost: ${self.total_cost:.4f} | Elapsed: {sec:.1f}s"
        )
