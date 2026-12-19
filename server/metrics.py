"""In-process counters behind GET /metrics.

Only touched from the event-loop thread, so no locking.
"""

import time
from collections import deque


class Metrics:
    WINDOW_S = 10.0

    def __init__(self, engine: str, model: str) -> None:
        self.engine = engine
        self.model = model
        self.requests_total = 0
        self.requests_active = 0
        self.requests_cancelled = 0
        self.queue_depth = 0
        self.tokens_generated_total = 0
        self.ttft_ms_last: float | None = None
        self._started = time.monotonic()
        self._recent: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._recent and self._recent[0] < now - self.WINDOW_S:
            self._recent.popleft()

    def record_delta(self) -> None:
        """One streamed delta, counted as one token for the tok_s_10s window."""
        now = time.monotonic()
        self._recent.append(now)
        self._prune(now)

    def snapshot(self) -> dict:
        now = time.monotonic()
        self._prune(now)
        return {
            "uptime_s": round(now - self._started, 1),
            "engine": self.engine,
            "model": self.model,
            "requests_total": self.requests_total,
            "requests_active": self.requests_active,
            "requests_cancelled": self.requests_cancelled,
            "queue_depth": self.queue_depth,
            "tokens_generated_total": self.tokens_generated_total,
            "tok_s_10s": round(len(self._recent) / self.WINDOW_S, 2),
            "ttft_ms_last": self.ttft_ms_last,
        }
