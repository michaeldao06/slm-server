# slm-server

An OpenAI-compatible HTTP server for a local small language model on llama.cpp (Metal). Work in progress; the roadmap is in [PLAN.md](PLAN.md) and the measurement log is in [NOTES.md](NOTES.md).

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.12+
pip install -r requirements.txt
./download_models.sh
python -m server                                      # http://127.0.0.1:8000
pytest
```

Configuration is by `SLM_*` environment variables (see `server/config.py`), e.g. `SLM_FLASH_ATTN=1`, `SLM_N_CTX=4096`, `SLM_ENGINE=mock`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="phi-4-mini-q4km",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=64,
)
```

## Changelog

**Phase 0 — first tokens.** Phi-4-mini Q4_K_M generates on Metal with all 33 layers offloaded. Prediction vs. measurement is in NOTES.md.

**Phase 1 — single-request server.** FastAPI app with non-streaming `POST /v1/chat/completions` in OpenAI's wire format, plus `/v1/models`, `/healthz`, and a JSON `/metrics`. The engine sits behind a small interface (`load`, `count_tokens`, blocking `generate_stream`) with two implementations: `LlamaEngine` on llama-cpp-python's high-level API and a deterministic `MockEngine` that the test suite runs against. One global lock serializes the engine, which is the deliberate sequential baseline later phases are measured against; requests waiting on it show up as `queue_depth`. Context overflow and malformed requests return 400 in OpenAI's error shape. The environment moved to Python 3.14 for this phase; the re-check is in NOTES.md.

**Phase 2 — streaming.** `stream=true` returns SSE in OpenAI's chunk format: a role delta, content deltas, a finish chunk, then `data: [DONE]`. `stream_options: {"include_usage": true}` adds the usage chunk before `[DONE]`. A client disconnect cancels the request whether it is queued or generating. Generation runs in a worker thread, and the engine lock is released by that thread's exit rather than by the request coroutine, so a cancelled request cannot hand the engine over while llama.cpp is still working. Measured on Phi-4-mini: killing a client mid-stream freed the engine 19 ms later (one token). Known limit: cancellation lands on token boundaries, and the high-level llama-cpp-python API evaluates the whole prompt in one call, so a client that leaves during prefill holds the engine until prefill ends (6.1 s for a 3,230-token prompt).
