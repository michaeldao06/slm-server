"""In-process counters behind GET /metrics.

Only touched from the event-loop thread, so no locking.
"""

import functools
import subprocess
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from .config import Config

SERVER_DIR = Path(__file__).resolve().parent


def read_git_state(directory: Path) -> tuple[str, bool]:
    """The short hash of HEAD, and whether anything under `directory` has
    uncommitted changes (untracked files count). ("unknown", True) when git
    cannot say: a result then cannot be tied to a commit."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(directory), *args], capture_output=True, text=True, check=True, timeout=10
        )
        return done.stdout.strip()

    try:
        return git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--", "."))
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


@functools.cache
def code_version() -> tuple[str, bool]:
    """Read once per process: the code that is running is the code as it was at start."""
    return read_git_state(SERVER_DIR)


def server_info(config: Config) -> dict:
    """What GET /metrics reports under "server". The config comes from the
    dataclass's fields, so a field added to Config shows up here by itself."""
    commit, dirty = code_version()
    return {"commit": commit, "dirty": dirty, "config": asdict(config)}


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


def engine_snapshot(engine) -> dict:
    """The /metrics keys that come from engine.stats(). All null for an engine
    without stats(), and the cache's without a prefix cache."""
    read = getattr(engine, "stats", None)
    stats = read() if read else {}
    running, max_seqs = stats.get("running"), stats.get("max_seqs")
    kv = stats.get("kv")
    capacity = kv.get("capacity_tokens") if kv else None  # None for a budget without a limit
    cache = kv.get("cache") if kv else None
    lookups = cache["hits"] + cache["misses"] if cache else 0
    return {
        "running": running,
        "max_seqs": max_seqs,
        "batch_occupancy": round(running / max_seqs, 4) if running is not None and max_seqs else None,
        "waiting": stats.get("waiting"),
        "rejected": stats.get("rejected"),
        "kv": kv,
        "kv_usage": round(kv["used_tokens"] / capacity, 4) if capacity else None,
        "cache_hit_rate": round(cache["hits"] / lookups, 4) if lookups else None,
    }
