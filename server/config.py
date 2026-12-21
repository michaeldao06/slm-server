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
    scheduler: str = "sequential"  # "sequential" | "static" | "continuous"
    max_seqs: int = 8  # sequences decoded together under "static" and "continuous"; each may hold n_ctx tokens
    # "continuous" only: prompt tokens of joining requests per decode step, beside the running requests' tokens.
    # 0 = a joiner's whole prompt at once while the running requests pause (the default: Phase 5.5's gate
    # failed, see NOTES.md). 512 bounds the pause and allows cancelling a prefill, at a cost to short requests.
    prefill_chunk: int = 0
    # "continuous" only: all sequences share one KV buffer of n_ctx x max_seqs cells (llama.cpp's kv_unified)
    # instead of holding a stream of n_ctx cells each. A request's limit stays n_ctx. A step that carries a
    # prefill chunk is then one pass over the model instead of two. Off by default: see NOTES.md, Phase 6.
    kv_unified: bool = False
    verbose: bool = False  # llama.cpp load/perf logs on stderr
    host: str = "127.0.0.1"
    port: int = 8000
    mock_token_delay_s: float = 0.02

    def __post_init__(self) -> None:
        if not self.model_id:
            object.__setattr__(self, "model_id", Path(self.model_path).stem)

    @classmethod
    def from_env(cls) -> "Config":
        """Read SLM_<FIELD> for each field, e.g. SLM_N_CTX=2048, SLM_FLASH_ATTN=0."""
        overrides = {}
        for f in fields(cls):
            raw = os.environ.get(f"SLM_{f.name.upper()}")
            if raw is None:
                continue
            if f.type is bool:
                overrides[f.name] = raw.lower() in ("1", "true", "yes", "on")
            else:
                overrides[f.name] = f.type(raw)
        return cls(**overrides)
