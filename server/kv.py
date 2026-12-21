"""KV budget: how many cells the context may hold, what the admitted
sequences are charged, and whether the next one fits.

Pure bookkeeping on the standard library, driven by the scheduler: no model
and no llama.cpp. docs/phase6-design.md has the reasoning.

A cell is one token's keys and values in the KV cache. Three numbers, in
tokens:

    used      charged to running sequences: nothing can take these away
    cached    held only by the prefix cache's entries: all of it evictable
    capacity  used + cached never passes it under the "worst_case" policy

A sequence is admitted only if its worst case fits beside what is used.
Whatever of the cache is then in the way is evicted, so the cache never
makes a sequence wait.

With a PrefixCache, what a sequence is charged depends on the KV layout the
cache was built for. In the shared buffer ("unified") a block held by several
sequences is one set of cells, so a sequence is charged its worst case minus
the blocks it shares, and each shared block is charged once. With a stream
per sequence ("streams") a shared block is a copy in every stream, so every
sequence is charged its whole worst case and the cache saves prefill time
only.
"""

import os
from collections.abc import Hashable

from .prefix_cache import PrefixCache

BUDGET_ENV = "SLM_KV_BUDGET_MB"
MIB = 1 << 20


def kv_bytes_per_token(n_layer: int, n_embd_k: int, n_embd_v: int | None = None, bytes_per_value: int = 2) -> int:
    """Bytes of KV cache one token takes: a key and a value vector in every
    layer. n_embd_k is head size x KV heads (not the model's n_embd when it
    uses grouped-query attention); llama.cpp stores 16-bit floats by default.
    Phi-4-mini: 32 layers x (1024 + 1024) x 2 = 131072."""
    if n_embd_v is None:
        n_embd_v = n_embd_k
    return n_layer * (n_embd_k + n_embd_v) * bytes_per_value


class KVBudget:
    """How many tokens of KV cache the context may hold, and what each
    admitted sequence is charged.

    "worst_case": a sequence reserves prompt_tokens + max_new_tokens when it
    is admitted, the most it can ever hold, less what it shares (see the
    module docstring). Admission is conservative and the total can never
    pass the capacity. This is the policy the server runs.

    "current": a sequence is charged what it holds right now, prompt_tokens +
    generated. More sequences get in, but each keeps growing after admission,
    so the total can pass the capacity; peak_used records it. It is Phase 5's
    yardstick for what worst_case costs, and it takes no cache. In llama.cpp,
    running out of cells is llama_decode() returning 1.

    A sampled token is counted as held at once, though llama.cpp only gives
    it a cell when it is decoded, in the sequence's next step. So a running
    sequence's charge is the cells it will hold after the next
    llama_decode(), which is what an admission has to fit beside, and its
    real peak is one cell under its worst-case reservation.

    capacity is in tokens. bytes_per_token, if given, is only for reporting
    (stats()); for_context() builds a budget from a size in MiB.
    """

    POLICIES = ("worst_case", "current")

    def __init__(
        self,
        capacity: float,
        policy: str = "worst_case",
        cache: PrefixCache | None = None,
        bytes_per_token: int | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1 token, got {capacity}")
        if policy not in self.POLICIES:
            raise ValueError(f"unknown reserve policy {policy!r} (expected one of {self.POLICIES})")
        if cache is not None and policy != "worst_case":
            raise ValueError("a prefix cache needs the worst_case policy")
        if bytes_per_token is not None and bytes_per_token < 1:
            raise ValueError(f"bytes_per_token must be >= 1, got {bytes_per_token}")
        self.capacity = capacity
        self.policy = policy
        self.cache = cache
        self.bytes_per_token = bytes_per_token
        self.peak_used = 0
        self.peak_total = 0
        self._reserved = 0
        self._held: dict[Hashable, int] = {}

    @classmethod
    def for_context(
        cls,
        context_tokens: int,
        bytes_per_token: int,
        budget_mb: float | None = None,
        policy: str = "worst_case",
        cache: PrefixCache | None = None,
    ) -> "KVBudget":
        """The budget for a context of context_tokens cells: all of them, or
        as many as budget_mb MiB hold if that is fewer. Without budget_mb,
        SLM_KV_BUDGET_MB is read; unset or empty means no limit but the
        context. A small budget is how the queueing and rejection paths are
        reached with a handful of requests."""
        if budget_mb is None and os.environ.get(BUDGET_ENV):
            budget_mb = float(os.environ[BUDGET_ENV])
        capacity = context_tokens
        if budget_mb is not None:
            capacity = min(capacity, int(budget_mb * MIB // bytes_per_token))
            if capacity < 1:
                raise ValueError(
                    f"a KV budget of {budget_mb} MiB holds no token at {bytes_per_token} bytes per token"
                )
        return cls(capacity, policy, cache, bytes_per_token)

    @property
    def used(self) -> int:
        """Tokens charged to the admitted sequences."""
        return self._reserved - (self.cache.saved if self.cache is not None else 0)

    @property
    def cached(self) -> int:
        """Tokens only the prefix cache holds."""
        return self.cache.cached if self.cache is not None else 0

    @property
    def total(self) -> int:
        return self.used + self.cached

    def charge_for(self, seq) -> int:
        """Tokens the policy charges this sequence at its current progress, before any sharing."""
        if self.policy == "worst_case":
            return seq.prompt_tokens + seq.max_new_tokens
        return seq.prompt_tokens + seq.generated

    def check(self, seq) -> None:
        """ValueError for a sequence that must not be queued, whatever the load."""
        if self.cache is None:
            return
        if len(seq.block_keys) > seq.prompt_tokens // self.cache.block_tokens:
            raise ValueError(
                f"sequence {seq.id!r} has {len(seq.block_keys)} block keys but its prompt has only "
                f"{seq.prompt_tokens // self.cache.block_tokens} whole blocks"
            )
        if self.cache.holds(seq.id):
            raise ValueError(f"sequence id {seq.id!r} is still in the prefix cache")

    def can_ever_admit(self, seq) -> bool:
        """Whether the sequence could run to max_new_tokens alone in an empty budget."""
        return seq.prompt_tokens + seq.max_new_tokens <= self.capacity

    def can_admit(self, seq) -> bool:
        """Whether the sequence fits beside what is used now. What is cached does not count: it would be evicted."""
        charge = self.charge_for(seq)
        if self.cache is not None:
            charge -= self.cache.saving(seq.block_keys, self._hit_limit(seq))
        return self.used + charge <= self.capacity

    def admit(self, seq) -> int:
        """Charge a sequence that is being admitted, and evict from the
        cache what no longer fits beside it. Returns how many tokens of its
        prompt are in the context already (0 without a cache)."""
        cached_tokens = 0
        if self.cache is not None:
            cached_tokens = self.cache.acquire(seq.id, seq.block_keys, self._hit_limit(seq))
        self._set(seq)
        if self.cache is not None:
            while self.total > self.capacity and self.cache.evict():
                pass
        self._record_peaks()
        return cached_tokens

    def charge(self, seq) -> None:
        """Bring the books up to the sequence's progress after a step: what
        the policy charges it now, and the blocks the step has completed."""
        self._set(seq)
        if self.cache is not None:
            in_context = seq.prefilled + max(seq.generated - 1, 0)  # the newest sampled token is not decoded yet
            self.cache.publish(seq.id, seq.block_keys, in_context // self.cache.block_tokens)
        self._record_peaks()

    def release(self, seq, retain: bool = True) -> None:
        """The sequence is retired. With `retain` the cache may keep its blocks."""
        self._reserved -= self._held.pop(seq.id)
        if self.cache is not None:
            self.cache.release(seq.id, retain)

    def forget(self) -> None:
        """The context has lost what the cache retains: the entries go, and no operation reports it."""
        if self.cache is not None:
            self.cache.clear(report=False)

    def take_ops(self) -> tuple[tuple, ...]:
        """The cache's operations since the last call (see prefix_cache)."""
        return self.cache.take_ops() if self.cache is not None else ()

    def stats(self) -> dict:
        """For /metrics: tokens, and bytes when bytes_per_token is known."""
        tokens = {
            "capacity": self.capacity,
            "used": self.used,
            "cached": self.cached,
            "peak_used": self.peak_used,
            "peak_total": self.peak_total,
        }
        out: dict = {"policy": self.policy}
        for name, value in tokens.items():
            finite = value != float("inf")
            out[f"{name}_tokens"] = value if finite else None
            if self.bytes_per_token is not None:
                out[f"{name}_bytes"] = value * self.bytes_per_token if finite else None
        if self.cache is not None:
            out["cache"] = self.cache.stats()
        return out

    def _hit_limit(self, seq) -> int:
        """The most blocks a hit may cover: one prompt token is always left to decode, for its logits."""
        return max(seq.prompt_tokens - 1, 0) // self.cache.block_tokens

    def _set(self, seq) -> None:
        charge = self.charge_for(seq)
        self._reserved += charge - self._held.get(seq.id, 0)
        self._held[seq.id] = charge

    def _record_peaks(self) -> None:
        self.peak_used = max(self.peak_used, self.used)
        self.peak_total = max(self.peak_total, self.total)
