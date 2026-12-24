# SLM Inference Server — Project Plan

**One-line pitch:** An OpenAI-compatible HTTP server that serves a local small language model with continuous batching, prefix caching, and KV-aware admission control — benchmarked, observable, and feeding a real workload.

**Resume target line (numbers to be measured, not promised):** "Built an LLM inference server in Python on llama.cpp with continuous batching, prefix caching, and KV-aware admission control; Nx throughput over sequential serving; benchmarked against Ollama."

## Locked decisions

- Runtime: Python 3.12+, asyncio. C++ port of the hot loop is a stretch goal only.
- Engine: llama.cpp via the low-level llama-cpp-python API, Metal backend.
- Hardware: MacBook M3 Pro, 18 GB unified memory, ~150 GB/s bandwidth. Prediction to verify in Phase 0: ~35–50 tok/s measured single-stream on a 4B Q4 model (60 theoretical).
- Models: Phi-4-mini 3.8B Q4_K_M as primary dev model; one sub-1B model for fast deterministic tests; optional 8B for final generality runs.
- API surface: OpenAI-compatible `/v1/chat/completions`, SSE streaming.
- Deliverables: server, load harness, thin live-metrics dashboard, README with benchmark graphs, Job Market Tracker integration.
- Non-goals: multi-GPU, multi-node, auth, polished UI, any model training.

## Repo layout

```
slm-server/
  server/
    api.py          # HTTP + SSE, OpenAI schema
    engine.py       # llama.cpp wrapper + engine loop
    scheduler.py    # queue, batching policy, slots
    kv.py           # budget accounting, prefix cache, eviction
    metrics.py      # counters, timings, /metrics endpoint
    config.py
  bench/
    loadgen.py      # async load generator
    scenarios/      # workload mixes as config files
    results/        # committed benchmark outputs, append-only
  dashboard/
    index.html      # single page, polls /metrics
  examples/
    chat.py         # demo REPL client with auto-compaction (side quest)
  tests/
  NOTES.md          # predictions written down BEFORE measuring
  PLAN.md           # this file
  README.md
```

## Phases

Every phase ends with: a commit, updated benchmark numbers where relevant, and one paragraph in a README changelog. Estimates assume ~6–10 focused hours/week alongside classes and training.

### Phase 0 — Environment and first tokens (1–2 evenings)

- Init repo and environment; install llama-cpp-python with Metal support.
- Download Phi-4-mini Q4_K_M and the tiny test model; confirm GPU offload in load logs.
- Write a throwaway script: load model, generate 100 tokens, print measured tok/s.
- Before running it, write the bandwidth-based prediction in NOTES.md, then record the real number next to it.

**Done when:** a script generates text on Metal and NOTES.md has prediction vs. measurement.

### Phase 1 — Single-request server (2–3 evenings)

- FastAPI app with `POST /v1/chat/completions`, non-streaming.
- Apply the model's chat template; support `temperature`, `top_p`, `max_tokens`, `stop`.
- Sane errors: malformed requests, context-length overflow.

**Done when:** the official OpenAI Python client, pointed at localhost, gets a valid completion.

### Phase 2 — Streaming (1–2 evenings)

- SSE chunks in the OpenAI delta format, `[DONE]` terminator.
- Client disconnect cancels generation server-side and frees the engine immediately.

**Done when:** `stream=True` works from the OpenAI client, and killing the client stops generation (verify via logs).

### Side quest — chat client with auto-compaction (unlocked after Phase 1, ~1 evening)

- examples/chat.py: a terminal REPL client for the server. It keeps the messages history entirely client-side — the server stays stateless; compaction is a client feature, never a server one.
- Auto-compaction: when history exceeds a token budget (v1 may use a simple turn count), send the transcript to the same server as an ordinary completion request asking for a 100-150 TOKEN summary that preserves names, facts, and decisions. Replace the old turns with a single system message containing the summary; always keep the last 2 turns verbatim.
- Compaction is lossy by design (context cost vs. fidelity). When a compact visibly loses a detail mid-conversation, record it in NOTES.md.
- Phase 6 tie-in: compaction rewrites the prompt prefix and defeats prefix caching. Once the prefix cache exists, measure that tension.
- After Phase 2 ships, upgrade the client to streaming display.

**Done when:** a 10+ turn conversation runs against the server with compaction firing at least once, visible in a debug printout of the messages array before and after.

### Phase 3 — Load harness and honest baseline (3–4 evenings)

- Async load generator: configurable concurrency, arrival pattern, and prompt/output length mixes; scenarios stored as config files so every later benchmark is reproducible.
- Metrics captured: TTFT, per-request tok/s, latency p50/p95/p99, aggregate throughput.
- Engine loop v0: strict one-at-a-time sequential processing behind a queue. This is the baseline everything else gets compared to.
- Methodology rules, enforced from day one: plugged in, warm-up runs, fixed-duration steady-state measurement, medians of 3 runs.

**Done when:** `bench/results/baseline.md` exists with tables and first charts. Baseline numbers are append-only forever.

### Phase 4 — Static batching (2–3 evenings)

- Multi-sequence decode via `llama_batch`; fixed batch sizes.
- Produce the throughput-vs-batch-size chart (1, 2, 4, 8, 16) and find where it plateaus on this hardware.

**Done when:** the chart is committed and shows the near-linear region and the plateau.

### Phase 5 — Continuous batching (1.5–2 weeks — the heart of the project)

- Scheduler: running set + waiting queue, admit/retire every decode step.
- Sequence/slot lifecycle management inside the llama.cpp context.
- Joiner prefill: simple pause-the-world prefill. Chunked prefill was tried afterwards (Phases 5.5 and 6).
- FCFS policy, configurable max concurrent sequences.
- Deterministic scheduler tests using the tiny model with greedy sampling and fixed seeds.
- The money chart: one mixed workload run under sequential vs. static vs. continuous, showing aggregate throughput AND short-request p99 latency.

**Done when:** continuous beats static on short-request latency at equal throughput on the standard scenario, in one committed chart.

### Phase 6 — Memory: KV budget, admission control, prefix cache (1–2 weeks)

- Per-sequence KV accounting against a configurable budget; admission only when worst-case fits.
- Low-budget test mode (e.g. 1 GB) so rejection/queueing paths get exercised on a laptop with a handful of requests.
- Prefix cache: prompt-prefix hashing, retained sequences, LRU eviction, hit/miss metrics.
- Overload stress test proving the server queues and sheds load instead of OOMing.
- Closed (Michael, 2026-12-21): making chunked prefill pay. Two attempts failed their gates, with a KV stream per sequence (Phase 5.5) and with the shared buffer (`SLM_KV_UNIFIED`, bench/results/kv_unified.md). Both switches stay, off by default. The one idea left is on the stretch list.

**Done when:** a committed chart shows warm-prefix TTFT at a fraction of cold TTFT, and the overload test passes with the tiny budget.

### Phase 7 — Observability dashboard (2 evenings, hard cap)

- `/metrics` endpoint: queue depth, batch occupancy, aggregate tok/s, KV usage, cache hit rate.
- One static HTML page with polling charts. No framework, no auth, no styling beyond legible.
- `demo.sh`: split-screen load test + dashboard, with a live toggle between scheduler modes.

**Done when:** the split-screen demo makes continuous vs. sequential visible to a non-programmer. Then stop touching it.

### Phase 8 — Benchmarks and write-up (3–4 evenings)

- Head-to-head vs. Ollama and llama.cpp's own server on identical scenarios.
- Quantization sweep: same model at Q4/Q6/Q8 → tok/s vs. model-bytes chart (verifies the bandwidth equation experimentally).
- Optional: repeat headline runs on an 8B model.
- README: architecture overview, every chart, methodology section, honest limitations.

**Done when:** the README tells the full story to someone who never clones the repo.

### Phase 9 — Real workload: Job Market Tracker extraction (1 week)

- JSON schema for skill extraction → GBNF grammar → grammar-constrained decoding, so output is structurally valid every time.
- Batch client inside the tracker pipeline pointed at the server; measure postings/minute under continuous batching.
- Hand-label ~100 postings; report F1 of model extraction vs. the existing regex baseline.

**Done when:** a full tracker ingest runs through the server and the F1 comparison table appears in both repos' READMEs.

## Stretch goals (only after Phase 9 ships)

Priority scheduling with a starvation guard; a prefill budget that counts the whole step (512 tokens less the running requests), the best chunked configuration measured: +1.2% throughput with 8 clients, -4.0% with 16; speculative decoding using the sub-1B model as draft; C++ port of the engine loop.

## Risks and mitigations

- **Low-level API friction:** llama-cpp-python's batch API is thinly documented. Before Phases 4–5, read its bundled server example and skim llama.cpp's own server code for the batch lifecycle.
- **Benchmark noise from thermals:** methodology rules in Phase 3; medians of 3 runs; note ambient conditions in results files.
- **Scope creep:** the dashboard cap and non-goals list exist for a reason. New feature ideas go to the stretch list, not the current phase.
- **Subtle scheduler bugs:** deterministic tiny-model tests from Phase 5 onward; any correctness fix gets a regression test.

## Status

Phases 0-5 are done. Phase 5.5 (chunked prefill) was built and measured; its gate failed, as did a second attempt with the shared KV buffer, so chunking ships off by default and is closed. Phase 6's KV budget, prefix cache and bounded queue are in the continuous engine and correct on Phi-4-mini; their gate waits for the GPU night (`bench/gpu_night.py`). Phase 7 (dashboard) is built; its gate waits for a demo with the real model. Tool calls and JSON schema output, which Phase 9 needs, are done ahead of it. If the cache's gate passes, decide whether `continuous` becomes the default scheduler.
