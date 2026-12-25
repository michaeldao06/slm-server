"""Server configuration: defaults, overridable by SLM_* environment variables."""

import os
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    engine: str = "llama"  # "llama" | "mock"
    model_path: str = "models/phi-4-mini-q4km.gguf"
    model_id: str = ""  # empty -> model file stem
    n_ctx: int = 4096
    n_gpu_layers: int = -1
    flash_attn: bool = True
    # "sequential" | "static" | "continuous". Continuous is the default since the GPU night of 2026-12-24.
    scheduler: str = "continuous"
    max_seqs: int = 8  # sequences decoded together under "static" and "continuous"; each may hold n_ctx tokens
    # "continuous" only: prompt tokens of joining requests per decode step, beside the running requests' tokens.
    # 0 = a joiner's whole prompt at once while the running requests pause (the default: Phase 5.5's gate
    # failed, see NOTES.md). 512 bounds the pause and allows cancelling a prefill, at a cost to short requests.
    prefill_chunk: int = 0
    # "continuous" only: all sequences share one KV buffer (llama.cpp's kv_unified) instead of holding a stream
    # of n_ctx cells each. It has n_ctx x max_seqs cells, or n_ctx x (max_seqs + prefix_cache_entries) with the
    # prefix cache. A request's limit stays n_ctx. A step that carries a prefill chunk is then one pass over the
    # model instead of two. Off by default: see NOTES.md, Phase 6.
    kv_unified: bool = False
    # "continuous" only: a request whose prompt begins like an earlier one starts from that one's KV cells
    # instead of decoding them again (server/prefix_cache.py). None = on under "continuous", off under the
    # other two, which have no such cache; __post_init__ puts the answer here, so this reads as a bool.
    prefix_cache: bool | None = None
    # With prefix_cache: seq ids beyond max_seqs for the prefixes the cache retains, each with room for
    # n_ctx tokens. Idle slots retain prefixes too. Without the shared buffer the context has one stream more than max_seqs plus these,
    # kept free so that streams can be reordered (NOTES.md, 2026-12-24).
    prefix_cache_entries: int = 4
    # "static" and "continuous": the most KV cache the admitted requests and the prefix cache may hold
    # between them, in MiB. A request is admitted only if its worst case fits. None = what the context has.
    kv_budget_mb: float | None = None
    # "static" and "continuous": the most requests that may wait beyond the free slots. One more is refused
    # with a 503. 0 = no bound.
    max_waiting: int = 0
    verbose: bool = False  # llama.cpp load/perf logs on stderr
    host: str = "127.0.0.1"
    port: int = 8000
    mock_token_delay_s: float = 0.02

    def __post_init__(self) -> None:
        if not self.model_id:
            object.__setattr__(self, "model_id", Path(self.model_path).stem)
        if self.prefix_cache is None:
            object.__setattr__(self, "prefix_cache", self.scheduler == "continuous")

    @classmethod
    def from_env(cls) -> "Config":
        """Read SLM_<FIELD> for each field, e.g. SLM_N_CTX=2048, SLM_FLASH_ATTN=0."""
        overrides = {}
        for f in fields(cls):
            raw = os.environ.get(f"SLM_{f.name.upper()}")
            if raw is None:
                continue
            if f.type in (bool | None, float | None) and not raw.strip():
                overrides[f.name] = None
            elif f.type in (bool, bool | None):
                overrides[f.name] = raw.lower() in ("1", "true", "yes", "on")
            elif f.type == (float | None):
                overrides[f.name] = float(raw)
            else:
                overrides[f.name] = f.type(raw)
        return cls(**overrides)
