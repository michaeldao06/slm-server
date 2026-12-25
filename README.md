# slm-server

An OpenAI-compatible HTTP server for a local small language model on llama.cpp (Metal). The roadmap is in [PLAN.md](PLAN.md) and the measurement log is in [NOTES.md](NOTES.md).

## Results

![Aggregate throughput, latency of the slowest short requests (labelled p99 in the chart) and median time to first token, by mode, for 8 and for 16 clients](bench/results/phase5.money.svg)

- 8 clients, median TTFT 31.7 s -> 1.7 s (1.2 to 2.0 s across later re-runs)
- 16 clients, 58.4 vs 32.1 tok/s sequential (1.8x)
- Slowest short request at 8 clients, 17.1 s vs 36.6 s static (15 different short requests, 3 runs)

Details: [bench/results/phase5.md](bench/results/phase5.md).

![Wait for the first word, total speed and slowest short request with the prefix cache off and on](bench/results/prefix_cache.svg)

Prefix cache, when requests share an opening of about 1,000 tokens:

- 1 client, median TTFT 2.01 s -> 0.40 s
- 8 clients, 45.5 vs 23.3 tok/s (1.95x)
- Requests that share nothing: the same throughput, first token 0.06 s later

Details: [bench/results/prefix_cache.md](bench/results/prefix_cache.md).

## Running

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.12+
pip install -r requirements.txt
./download_models.sh
python -m server                                      # http://127.0.0.1:8000
pytest
```

Configuration is by `SLM_*` environment variables (see `server/config.py`), e.g. `SLM_FLASH_ATTN=0`, `SLM_N_CTX=4096`, `SLM_ENGINE=mock`.

`SLM_SCHEDULER` chooses how requests share the model:

- `sequential`: one request at a time, in arrival order. This is the Phase 1 engine and the baseline.
- `static`: up to `SLM_MAX_SEQS` requests are decoded together, and the next batch is admitted only when every request of this one has finished.
- `continuous` (the default): requests join and leave the running batch at every decode step.

`SLM_MAX_SEQS` (default 8) is the number of sequences decoded together under `static` and `continuous`. `SLM_N_CTX` stays the limit of one request, prompt and completion together, and every sequence gets that many cells of KV cache: 4 GiB for 8 sequences of 4096 tokens on Phi-4-mini, 8 GiB for 16.

`SLM_PREFILL_CHUNK` (default 0, `continuous` only) is the number of prompt tokens of joining requests that one decode step carries beside the running requests' tokens. `0` is the Phase 5 behaviour: each prompt decoded whole while the running requests wait. With chunking on, a request gets its first token from the step that carries the last of its prompt, no running request waits more than one step between tokens, and a client that disconnects during a long prefill frees its slot within one step. It is off by default because on this backend it does not make long requests faster and makes short requests slower (Phase 5.5 below).

`SLM_KV_UNIFIED` (default 0, `continuous` only) gives all sequences one shared KV buffer (llama.cpp's `kv_unified`) instead of a stream of `SLM_N_CTX` cells each. It has `SLM_N_CTX` cells for every slot and, with the prefix cache, for every entry: 6 GiB on Phi-4-mini with the defaults, against 6.5 with streams, and 4 GiB either way without the cache. One request is still limited to `SLM_N_CTX` tokens. What changes is how llama.cpp cuts a step into passes over the model: with the shared buffer a prompt chunk and the running requests' tokens are one pass, with a stream per sequence two. It is off by default; what it does to the benchmark is in NOTES.md (Phase 6) and [bench/results/kv_unified.md](bench/results/kv_unified.md).

`SLM_PREFIX_CACHE` (on by default under `continuous`, the only mode that has it) keeps the KV cells of finished requests, so a prompt that begins like an earlier one, behind the same system prompt or as the next turn of a chat, decodes only the part that is new. `usage.prompt_tokens_details.cached_tokens` says how much was reused. `SLM_PREFIX_CACHE_ENTRIES` (default 4) is how many finished requests can be kept beside the slots. A slot that is idle keeps one too, so an idle server with the defaults can hold 12. Without `SLM_KV_UNIFIED` each of the 4 costs a stream of `SLM_N_CTX` cells (512 MiB on Phi-4-mini), plus one that stays free: 8 slots and 4 entries are 13 streams, 6.5 GiB. `SLM_PREFIX_CACHE=0` brings that down to 4 GiB, and `SLM_SCHEDULER=sequential` to 0.5. With `SLM_MAX_SEQS=16` the cache would make it 10.5 GiB, so lower the entries or turn it off there.

`SLM_KV_BUDGET_MB` (default none) admits a request only if its prompt plus `max_tokens` fits in that much KV memory beside the running ones. `SLM_MAX_WAITING` (default 0, unbounded) is how many requests may wait beyond the free slots: past it a request gets HTTP 503 with `Retry-After` and code `server_overloaded`. Both are for the batching modes.

Tool calls (`tools`, `tool_choice`) and structured output (`response_format` with `json_object` or `json_schema`) follow OpenAI's format; [docs/client-guide.md](docs/client-guide.md) has examples and limits. The server is text only.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="phi-4-mini-q4km",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=64,
)
```

## Benchmarking

```bash
python -m bench.loadgen bench/scenarios/smoke.json                       # quick harness check, against the running server
python -m bench.loadgen bench/scenarios/baseline_mix.json --runs 3 --out <name> --note "<server settings>"
python -m bench.prefill                                                  # prefill tok/s by prompt length
python -m bench.batch_check                                              # batched vs. alone: the same tokens?
python -m bench.batch_sweep --batch-sizes 1 2 4 8 16 32 64 --out <name>  # decode tok/s by batch size
python -m bench.kv_layout --seqs 8 16 --out <name>                       # step time by how running sequences sit on seq ids
python -m bench.continuous_check                                         # the batching server vs. solo runs: the same replies?
python -m bench.compare --out <name> --group "<label>" <mode>=<result> ...  # results side by side, and the chart
```

Scenarios are JSON files in `bench/scenarios/`. Each run writes a markdown report, the raw per-request JSON and chart SVGs to `bench/results/`, and never overwrites an existing result. The sequential baseline that later phases are compared against is the flash_attn-on run, [bench/results/flash_attn.md](bench/results/flash_attn.md): 31.5 tok/s aggregate, TTFT p50 31.7 s. [bench/results/baseline.md](bench/results/baseline.md) is the same workload with flash_attn off (28.9 tok/s, TTFT p50 34.6 s), kept as the historical record. Both were measured when `sequential` was the default: to repeat them, start the server with `SLM_SCHEDULER=sequential`. Sequential, static and continuous batching are compared on that workload, and on `baseline_mix_c16.json` (the same requests from 16 clients), in [bench/results/phase5.md](bench/results/phase5.md).

## Changelog

**Phase 0 — first tokens.** Phi-4-mini Q4_K_M generates on Metal with all 33 layers offloaded. Prediction vs. measurement is in NOTES.md.

**Phase 1 — single-request server.** FastAPI app with non-streaming `POST /v1/chat/completions` in OpenAI's wire format, plus `/v1/models`, `/healthz`, and a JSON `/metrics`. The engine sits behind a small interface (`load`, `count_tokens`, blocking `generate_stream`) with two implementations: `LlamaEngine` on llama-cpp-python's high-level API and a deterministic `MockEngine` that the test suite runs against. One global lock serializes the engine, which is the deliberate sequential baseline later phases are measured against; requests waiting on it show up as `queue_depth`. Context overflow and malformed requests return 400 in OpenAI's error shape. The environment moved to Python 3.14 for this phase; the re-check is in NOTES.md.

**Phase 2 — streaming.** `stream=true` returns SSE in OpenAI's chunk format: a role delta, content deltas, a finish chunk, then `data: [DONE]`. `stream_options: {"include_usage": true}` adds the usage chunk before `[DONE]`. A client disconnect cancels the request whether it is queued or generating. Generation runs in a worker thread, and the engine lock is released by that thread's exit rather than by the request coroutine, so a cancelled request cannot hand the engine over while llama.cpp is still working. Measured on Phi-4-mini: killing a client mid-stream freed the engine 19 ms later (one token). Known limit: cancellation lands on token boundaries, and the high-level llama-cpp-python API evaluates the whole prompt in one call, so a client that leaves during prefill holds the engine until prefill ends (6.1 s for a 3,230-token prompt).

**Phase 3 — load harness and sequential baseline.** `bench/loadgen.py` is a closed-loop async load generator driven by JSON scenarios; `bench/stats.py` turns its per-request records into percentiles, tables and charts. Throughput is computed from the server's `usage.completion_tokens`, every prompt opens with a different word so llama-cpp-python's KV prefix reuse cannot flatter TTFT, and every prompt asks for a long answer so requests run to `max_tokens`. On the standard mix (48 requests, concurrency 8, prompts of ~50/500/1500 words, max_tokens 32/128/256) the sequential server delivers 28.9 tok/s aggregate with p50 TTFT 34.6 s and p99 latency 50.6 s, median of 3 runs on AC power; all requests ended at `max_tokens`. That is [bench/results/baseline.md](bench/results/baseline.md), the number every later phase is compared against. Enabling `flash_attn` measured 9.2% faster on the same mix (31.5 tok/s), with the caveats recorded in NOTES.md; it stays off by default.

**Config — flash_attn on by default.** Phase 3 measured `flash_attn` 9.2% faster on the standard mix, so it is now the default (`SLM_FLASH_ATTN=0` turns it off). The sequential baseline Phase 5 is compared against is therefore the flash_attn-on run in [bench/results/flash_attn.md](bench/results/flash_attn.md): 31.5 tok/s aggregate, TTFT p50 31.7 s. The flash_attn-off numbers in [bench/results/baseline.md](bench/results/baseline.md) stay as the historical record.

**Phase 5 groundwork — scheduler.** `server/scheduler.py` is the continuous-batching policy as pure bookkeeping, with no model behind it yet: a FIFO queue in front of `max_seqs` slots, driven one step at a time, where a step stands for one future `llama_decode()` and runs retire, then admit, then advance. A `KVBudget` gates admission under either a `worst_case` reservation (prompt + max_new_tokens up front) or a `current` one (what the sequence holds now, which admits more and can overcommit). Admission is strictly first-come-first-served, so a head of the queue that does not fit the budget blocks everything behind it. `run_static_batching()` is the reference to compare against: for output lengths [100, 5, 5, 5] on two slots, the three short sequences finish at steps 5, 10 and 15 under continuous batching and at steps 5, 105 and 105 under static. Those are step counts from a simulation, not measurements. Phase 4 and the Phase 5 gate are now done; the two paragraphs below describe them.

**Phase 4 — static batching and the batch-size sweep.** `BatchedLlama` in `server/engine.py` drives llama.cpp's low-level API beside the untouched sequential `LlamaEngine`: one context, one KV stream per sequence, and `generate_static()` admits a batch and advances every sequence by one token per `llama_decode()` until all have finished, as `run_static_batching()` describes. Nothing is wired into the server yet. `bench/batch_sweep.py` measures aggregate decode throughput for static batches (64-token prompts, 128 new tokens each, greedy, median of 3 runs): 48.0, 65.4, 58.4, 59.7, 191.6, 345.5 and 380.0 tok/s at batch sizes 1, 2, 4, 8, 16, 32 and 64, in [bench/results/batch_sweep.md](bench/results/batch_sweep.md). There is no near-linear region on this hardware: 4 or 8 sequences together are slower than 2, throughput jumps at 16 and 32, and it flattens from 32 to 64 at 7.9x one sequence. The steps line up with the Metal backend's choice of matmul kernel by tokens per pass (1–3, 4–8, more than 8), and the flattening with the second block of 32 columns that the largest kernel needs past 32. The sweep ran on battery; NOTES.md has the reasoning and both predictions against the measurement. `bench/batch_check.py` compares every sequence in a batch with the same prompt run alone: on the sweep's prompts, at batch sizes of 4 and up about a third of the generations pick a different token somewhere, each time at a near-tie and with logits within a quarter of a logit of the solo run. That is float drift between kernels, not cross-talk between sequences. Gate closed as amended (Michael, 2026-12-16): the sweep found no near-linear region on this backend, and that finding replaces the gate's assumption.

**Phase 5 — continuous batching.** `BatchedEngine` in `server/engine.py` is one engine thread that owns the llama.cpp context and drives `server/scheduler.py`: every step retires what has finished or been cancelled, admits from the FIFO queue, prefills each joiner's prompt while the others pause, and then advances all running requests by one token in a single `llama_decode()`, each with its own sampler (temperature, top_p, seed). An end-of-turn token or a stop sequence finishes a request, a client disconnect cancels it, and retirement drops its KV cells. `SLM_SCHEDULER=sequential|static|continuous` selects the engine: the sequential one is unchanged and stayed the default until Phase 6, and static is the same loop admitting only into an empty batch. `SLM_MAX_SEQS` is the number of slots, each with the full 4096 tokens, also at 16 slots. Running requests are kept on consecutive llama.cpp seq ids by moving the highest one into a retired request's place: with one KV stream per sequence a gap in the ids splits a step into several passes over the model, which at 16 sequences makes it up to 2.8 times as long, while a move costs about 12 ms ([bench/results/kv_layout.md](bench/results/kv_layout.md)). Greedy replies through the continuous server equal solo runs except for flips at near-ties: 9 of the 48 requests sent to servers of 4, 8 and 16 slots by `bench/continuous_check.py`, none before token 24, and the sequential engine's replies are identical to the batched engine's when a request has it to itself. The gate, on the standard scenario with 8 clients ([bench/results/phase5.md](bench/results/phase5.md), chart in [bench/results/phase5.money.svg](bench/results/phase5.money.svg)): continuous finishes the slowest of the 32-token requests in 17.1 s against 36.6 s for static and 41.3 s for sequential (the reports call this figure p99, but it rests on 15 different requests), at 36.7 tok/s against static's 37.1 (1% behind) and sequential's 31.5, and brings TTFT p50 from 31.7 s down to 1.7 s. Throughput hardly moves at 8 clients because 4 to 8 sequences in a step are no faster per token than 2 on this backend; with 16 clients continuous reaches 58.4 tok/s against 43.3 for static and 32.1 for sequential. Long requests pay for it, since they stand still during every joiner's prefill: with 8 clients a 256-token request takes 53 s at the median under continuous against 36 s sequential. Chunked prefill was the attempt to fix that (Phases 5.5 and 6 below). NOTES.md has both predictions against the measurement. Gate closed (Michael, 2026-12-16): continuous's 1.0% lower throughput than static (36.7 vs 37.1 tok/s) is accepted as equal, given short-request p99 of 17.09 vs 36.65 s.

**Phase 5.5 — chunked prefill (gate failed, off by default).** The continuous engine can split a joiner's prompt into chunks of `SLM_PREFILL_CHUNK` tokens, each sent in the same `llama_decode()` as one token of every running request, so running requests no longer stand still for a whole prompt (the longest pause, about 12 s with 8 clients and 25 s with 16, becomes steps of 0.3 to 0.8 s on average, from the engine logs) and a prefill can be cancelled part-way. The gate was that long requests finish faster while TTFT p50 and short-request p99 stay within 10%. It failed at every chunk size: the 256-token median moved by -1.2% to +6.9% against a same-day chunk 0, short-request p99 got 16 to 54% worse, and throughput fell 0.2 to 7% ([bench/results/chunked_prefill.md](bench/results/chunked_prefill.md)). The reason was predicted before any code was written: with one KV stream per sequence, llama.cpp splits a step that mixes one-token decodes with a prompt chunk into two passes over the model, so the decode tokens do not ride on the chunk's pass and the work is only moved between steps, not reduced. Greedy replies match unchunked solo runs except at near-ties. Decision (Michael, 2026-12-19): gate failed; the code stays, `SLM_PREFILL_CHUNK` defaults to 0, and making chunking pay is a TODO in Phase 6 of PLAN.md.

**Phase 6, first part — chunked prefill with the shared KV buffer (gate failed, off by default).** `SLM_KV_UNIFIED=1` gives the continuous engine llama.cpp's `kv_unified`, where a prompt chunk and the running requests' tokens are one pass over the model (confirmed in the source and counted on Phi-4-mini: one pass against two). The gate, set before measuring, was unified chunk 512 against same-day streams chunk 0 at 8 and 16 clients: 256-token median at least 5% faster, throughput no more than 2% lower, short p99 no more than 10% worse. Measured: 0.2% faster, 0.9% lower and 10.9% worse with 8 clients; 5.6% slower, 5.8% lower and 24.0% worse with 16 ([bench/results/kv_unified.md](bench/results/kv_unified.md)). Two reasons: the running tokens start a further 32-token block of the Metal matmul kernel, which costs about what their own pass did, and the shared buffer by itself costs 1.3% of throughput with 8 clients and 4.7% with 16. A chunk sized so that the whole step is 512 tokens does better (+1.2% throughput and a 1.8% faster 256-token median than streams with 8 clients) but is not what the gate names. The longest pause between two tokens of a request falls from 12.7 s to 1.2 s (8 clients) and from 26.5 s to 1.4 s (16). On the way: with `kv_unified` llama.cpp switches Phi-4-mini to its long-context RoPE factors, which changed 14 of 16 greedy replies; the engine now prevents that and replies match solo runs except at near-ties. Decision (Michael, 2026-12-21): gate failed, no further work on chunked prefill; both switches stay in the code, off by default, for anyone who needs the short pause.

**Phase 6, second part — prefix cache, KV budget and bounded queue.** The bookkeeping (`server/kv.py`, `server/prefix_cache.py`) is wired into the continuous engine for both KV layouts. On Phi-4-mini, greedy replies with the cache on match those with it off except at near-ties, and a cache broken on purpose is caught (checked with 4 slots and 2 entries, before tool calls were merged; not part of the gate). The gate for speed was set before measuring ([docs/gpu-night.md](docs/gpu-night.md)) and every clause passed: with a shared opening of about 1,000 tokens, median TTFT falls to 19.8% of what it was with 1 client (at most 25% asked) and throughput is 1.95x with 8 (at least 1.5x asked); on requests that share nothing throughput is 0.7% higher (at most 2% lower asked); six bursts of 64 requests against a queue of 8 and a 1 GiB budget ended in 77 replies, 307 clean 503s and a server still running ([bench/results/prefix_cache.md](bench/results/prefix_cache.md)). 115 of the 307 refusals took over 11 s, all in the first burst after startup, which the gate did not ask about; with the cause fixed (code review 3, finding 1) the slowest of 288 takes 0.06 s. Gate closed (Michael, 2026-12-24). Design: [docs/phase6-design.md](docs/phase6-design.md).

**Config — continuous batching and the prefix cache by default.** `python -m server` now starts what the benchmarks favour instead of the sequential baseline (Michael, 2026-12-24). It reserves 6.5 GiB of KV cache against 0.5, and long requests still take longer under load than one at a time.

**Tool calls and structured output.** Requests written for the official openai client work unchanged. JSON output and forced calls are enforced while sampling with a llama.cpp grammar, and every other call is checked against the function's parameters before it is returned. On 30 prompts at temperature 0, Phi-4-mini picks the right tool in 30 and also gets every argument right in 28 (`bench/tool_check.py`). Text in a message, a tool result or a tool definition can no longer become one of the model's control tokens.

**Phase 7 — dashboard.** `GET /dashboard` is one static page that polls `/metrics` once a second and charts the wait for the first word, writing speed, requests being answered and waiting, KV memory in use and the prefix cache's hit rate over the last 3 minutes. `./demo.sh` starts the server, opens the page and runs a load against it; `s` switches between sequential and continuous batching.
