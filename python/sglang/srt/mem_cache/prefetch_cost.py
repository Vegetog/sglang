"""Admission-time estimates for a single in-flight, full-attention L3 read."""

from dataclasses import dataclass

COST_PREFETCH_POLICIES = ("adaptive", "frozen")


@dataclass
class PrefetchCostDecision:
    """Track the ACK-visible prefix. Rates and times are in tokens/s and seconds."""

    last_progress_time: float
    storage_tokens_per_s: float
    prefill_tokens_per_s: float
    completed_tokens: int = 0
    first_action: str | None = None
    stall_timer_start: float | None = None

    def action(
        self,
        *,
        now: float,
        completed: int,
        target: int,
        ack_batch_tokens: int,
        frozen: bool,
    ) -> str:
        if completed >= target:
            # The final ACK will retire the operation through the normal path.
            return "await_final_ack"
        if frozen and self.first_action is not None:
            return self.first_action
        if self.stall_timer_start is None:
            self.stall_timer_start = now

        elapsed = now - self.last_progress_time
        if completed > self.completed_tokens:
            if elapsed > 0:
                self.storage_tokens_per_s = (
                    completed - self.completed_tokens
                ) / elapsed
            self.last_progress_time = now
            self.stall_timer_start = now
            self.completed_tokens = completed
            elapsed = 0.0

        # The next usable prefix arrives on a batch ACK. Time already spent
        # on that batch reduces the expected remaining transfer time.
        next_tokens = min(ack_batch_tokens, target - completed)
        saved_prefill_s = next_tokens / self.prefill_tokens_per_s
        remaining_read_s = max(0.0, next_tokens / self.storage_tokens_per_s - elapsed)
        if remaining_read_s >= saved_prefill_s:
            action = "recompute_cheaper"
        elif now - self.stall_timer_start >= saved_prefill_s:
            # A separate no-progress budget starts only when admission blocks.
            # It bounds how long an overdue ACK can keep forecasting zero ETA.
            action = "no_progress"
        else:
            action = "wait"
        if self.first_action is None:
            self.first_action = action
        return action
