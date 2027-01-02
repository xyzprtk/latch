from dataclasses import dataclass

from latch.core.events import StopReason


@dataclass(frozen=True)
class Limits:
    max_steps: int = 20
    max_cost_usd: float = 0.50
    max_time_s: float = 300.0


@dataclass
class BudgetState:
    started_at: float
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0

    def add(
        self, input_tokens: int, output_tokens: int, cached_tokens: int, cost_usd: float
    ) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cached_tokens += cached_tokens
        self.cost_usd += cost_usd

    def exhausted_reason(self, limits: Limits, now: float) -> StopReason | None:
        if self.steps >= limits.max_steps:
            return "max_steps"
        if self.cost_usd >= limits.max_cost_usd:
            return "max_cost"
        if now - self.started_at >= limits.max_time_s:
            return "max_time"
        return None
