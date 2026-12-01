"""Admission-time estimates for a single in-flight, full-attention L3 read."""

from dataclasses import dataclass

COST_PREFETCH_POLICIES = ("adaptive", "frozen", "admission")


def choose_storage_prefix(
    candidate_tokens: int,
    page_size: int,
    threshold: int,
    queued_read_tokens: int,
    overlap_tokens: int,
    prefill_rate: float,
    storage_rate: float,
    setup_s: float,
) -> int:
    """Maximize predicted saved TTFT over the page-aligned prefix or no read."""
    pages = candidate_tokens // page_size
    min_pages = max(1, (threshold + page_size - 1) // page_size)
    if pages < min_pages:
        return 0
    overlap_s = overlap_tokens / prefill_rate
    start_s = setup_s + queued_read_tokens / storage_rate
    # Benefit is piecewise linear, changing slope when overlap runs out.
    # Its optimum is an endpoint or one of the two pages around that point.
    covered = int(max(0.0, overlap_s - start_s) * storage_rate / page_size)
    best_tokens, best_gain = 0, 0.0
    for length in sorted(
        {
            min_pages,
            min(pages, max(min_pages, covered)),
            min(pages, max(min_pages, covered + 1)),
            pages,
        }
    ):
        tokens = length * page_size
        visible_read_s = max(0.0, start_s + tokens / storage_rate - overlap_s)
        gain = tokens / prefill_rate - visible_read_s
        if gain > best_gain:
            best_tokens, best_gain = tokens, gain
    return best_tokens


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
