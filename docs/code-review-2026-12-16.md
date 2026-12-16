# Code review: slm-server at 9fa85b1

Scope: `server/`, `bench/` and `tests/` as of commit 9fa85b1, read through
`git show` only. Reviewed 2026-12-16.

## How this was done, and what that limits

- **Nothing was executed.** No tests, no benchmarks, no model load. Every
  finding comes from reading, so none is confirmed by a failing run. Confidence
  is stated per finding with that in mind.
- **Library behaviour was read, not assumed, for llama-cpp-python.** I read
  `llama.py`, `_internals.py` and `llama_chat_format.py` of version 0.3.35 from
  the pip wheel cache (`~/Library/Caches/pip`), not from the project's `.venv`.
- **FastAPI, Starlette and uvicorn sources were not available to me.** The
  disconnect handling is judged from the code, the tests, and general ASGI
  behaviour.
- **llama.cpp's C++ was not read.** Claims in `BatchedLlama`'s docstring about
  how llama.cpp lays out passes are taken as written.
- Two findings use small calculations on the committed
  `bench/results/flash_attn.json`; the numbers are quoted where used.

## Verdict

No defect found that corrupts state, deadlocks the engine, or releases the
engine lock early. The concurrency design in `api.py` and `Generation` is sound
and the scheduler is solid. The one correctness bug worth fixing before a
release is in the served text path (finding 1). The rest of the weight is in
`bench/`: the harness is careful about the things it names, but four properties
of the load generator limit what its latency numbers can support (findings
2-5).

| # | Severity | Where | Finding | Confidence |
|---|---|---|---|---|
| 1 | Medium-high | `server/engine.py:193` | Token pieces longer than 32 bytes are silently dropped from served text | High on mechanism, medium on frequency |
| 2 | Medium | `bench/loadgen.py:110-125`, `bench/stats.py:59-77` | Per-bucket TTFT tables and chart show an artifact of one replayed request order | High |
| 3 | Medium | `bench/loadgen.py:197-220` | Closed loop and fixed count only; latency numbers are queue wait and cannot support an equal-load comparison | High |
| 4 | Medium | `bench/stats.py:8-15,44-46` | "p99" from 48 requests is the maximum under another name | High |
| 5 | Medium | `bench/loadgen.py:230-241,325-327` | A result does not identify the server code or settings that produced it, and nothing checks the server was otherwise idle | High |
| 6 | Low-medium | `server/metrics.py:25-32` | Delta timestamps accumulate without bound unless `/metrics` is polled | High |
| 7 | Low-medium | `tests/` | Untested paths: engine failure, real-server disconnect, the sequential real engine | High |
| 8 | Low | `server/engine.py:547-596` | `generate_static()` leaves slots populated after an exception; the next run on that context continues after stale tokens | Medium |
| 9 | Low | `server/api.py:263`, `server/engine.py:168-174` | A chat template that rejects the messages gives a 500, not a 400 | High on mechanism; does not affect Phi-4-mini's template as far as I can tell |
| 10 | Low | `bench/batch_sweep.py:105-131` | Invalid runs are included in the medians; and what the sweep's speedup does not measure | High |
| 11 | Low | `bench/loadgen.py:216-218,329-352` | A failure in a late run discards the completed runs | High |
| 12 | Low | `bench/prefill.py:36-49` | Two unguarded assumptions; the module has no tests | Medium |
| 13 | Low | `server/schemas.py:27-38` | Unsupported request parameters are silently ignored | High |
| 14 | Low | `server/api.py:146-160` | The engine lock is stranded if `Generation()` raises after the lock is taken | High on mechanism; very unlikely in practice |

---

## Findings

### 1. Token pieces longer than 32 bytes are dropped from served text (medium-high)

`server/engine.py:193`:

    yield decoder.decode(llm.detokenize([token]))

`Llama.detokenize` ends up in `_LlamaModel.detokenize` (llama-cpp-python
0.3.35, `_internals.py:191-207`), which uses a fixed 32-byte buffer:

    n = llama_cpp.llama_token_to_piece(self.vocab, token, buffer, size, 0, special)
    assert n <= size
    output += bytes(buffer[:n])

When a piece does not fit, `llama_token_to_piece` returns the negative of the
size it needs. The assert passes (a negative number is `<= 32`), and
`buffer[:n]` with a negative `n` on a 32-byte array is empty. The token is
counted in `completion_tokens` but contributes no text, with no error.

- **Impact.** Silent loss of text in every response served by `LlamaEngine`,
  streaming or not. Candidates are long runs of spaces, dashes or `=` (code
  indentation, markdown table rules) and long words in scripts that take 2-3
  bytes per character.
- **What I could not check.** Whether Phi-4-mini's vocabulary has pieces over
  32 bytes, and how often the model emits them. Its tokenizer has about 200k
  entries, which makes it likely; counting them needs a vocab load, which I did
  not do.
- **Why tests miss it.** `tests/test_batching.py:213-219` compares the two
  paths on four short English prompts only.
- **Fix.** `BatchedLlama._piece` (`engine.py:411-417`) already does this
  correctly, retrying with a buffer of the size asked for. Move it to a shared
  helper and use it in `LlamaEngine._pieces` in place of `llm.detokenize`. Add
  a test that walks the tiny model's vocabulary and asserts no piece comes back
  empty.

### 2. Per-bucket TTFT is an artifact of one replayed order (medium)

`plan()` (`bench/loadgen.py:110-125`) is fully determined by the scenario
seed, so every run of `--runs 3` sends the same 48 requests in the same order.
The server is FIFO behind one lock, so a request's TTFT is set by what happens
to be ahead of it in that order, not by its own `max_tokens` or prompt length.
`breakdown()` then pools the three replays and reports a median per bucket.

Evidence from `bench/results/flash_attn.json`:

- TTFT by request index correlates 0.98 between runs 1 and 2 and 0.96 between
  runs 1 and 3. The three runs are one schedule measured three times.
- The `max_tokens=128` bucket sits 4-7 s above the others in each run
  separately (35.1 / 36.9 / 37.9 s against 30.6-31.1 and 29.6-31.0 s). Dropping
  each run's first 8 requests does not remove it (38.0 against 32.4 and 30.9).

So the gap is stable, and it means nothing about 128-token requests. NOTES.md
records it as "not investigated"; this is the explanation. The table says "45
/ 51 / 48 requests" per bucket where there are 15 / 17 / 16 distinct requests.
`*.ttft_by_max_tokens.svg` draws the same artifact as a bar chart.

- **Fix.** Give each run its own order: keep the mix, seed the shuffle with
  `seed + run index`. Then pooled buckets average over orders. For the
  comparison Phase 5 needs, report a quantity that depends on the request
  itself, such as latency divided by its own service time, or short-request
  latency under two schedulers fed the identical arrival sequence.

### 3. Closed loop, fixed count: what the latency numbers can and cannot support (medium)

`closed_loop()` (`bench/loadgen.py:197-209`) is the only arrival model: 8
workers, each sending its next request when the previous one returns.

- **TTFT is queue wait.** Against a sequential server, TTFT p50 of 31.7 s is
  seven requests of service time. The report says so, which is to its credit,
  but the client cannot separate queueing from prefill. The server logs
  `queued_ms` and `ttft_ms` per request (`api.py:173-183`) and the harness does
  not collect them.
- **The offered load adapts to the server.** A faster scheduler receives
  requests faster. PLAN.md's Phase 5 gate is "continuous beats static on
  short-request latency at equal throughput"; a closed loop cannot hold
  throughput equal. PLAN.md's Phase 3 also lists "arrival pattern" as
  configurable, and there is no open-loop mode.
- **Fixed count, not fixed duration.** PLAN.md's methodology rule is
  "fixed-duration steady-state measurement". A run is 48 requests, and the
  first 8 (17%) start against an idle server and are included. The report
  discloses this too.

- **Fix.** Add an open-loop mode (Poisson arrivals at a stated rate, run for a
  fixed time, discard a ramp-up window). Return the server's own queue and
  prefill timings per request, or scrape them, and record them beside the
  client's.

### 4. p99 from 48 requests is the maximum (medium)

`percentile()` (`bench/stats.py:8-15`) interpolates between closest ranks. At
n=48 the 99th percentile falls at rank 46.53, between the two largest values.
In `flash_attn` run 1 the two largest latencies are 45.04 and 45.88 s and the
reported p99 is 45.48 s. The "median of 3" of that is the median of three
maxima of the same replayed schedule (finding 2).

The headline tables, NOTES.md and the planned Phase 5 chart ("short-request
p99 latency") all use this number.

- **Fix.** Either report it as the maximum, or measure enough requests for a
  p99 to exist (a few hundred per bucket). The function itself is correct.

### 5. A result does not identify what produced it (medium)

- **Commit.** `environment()` (`loadgen.py:230-241`) runs `git rev-parse` in
  the load generator's working directory. That is the harness checkout, not
  the running server, which may be older code or another worktree.
- **Dirty flag.** All three committed reports say "+ uncommitted changes".
  If results are committed together with the code that produced them, the tree
  is always dirty at run time, so the flag carries no information.
- **Server settings.** `n_ctx`, `flash_attn` and `n_gpu_layers` reach the
  report only through the hand-typed `--note`. The flash_attn on/off
  comparison, on which a default was changed, rests on two notes being right.
- **Exclusivity.** The harness reads `/metrics` once, for the engine name
  (`loadgen.py:326`). It does not check that the server was idle at the start
  or that its own requests were the only ones served. Any other client on the
  port during a run distorts the numbers silently.

- **Fix.** Have the server report its own commit and effective config (in
  `/metrics` or a small info endpoint) and record that. Before each run assert
  `requests_active == 0`; after it, assert `requests_total` advanced by exactly
  warm-up plus measured and `requests_cancelled` did not move. Limit the dirty
  check to `server/` and `bench/*.py`.

### 6. `Metrics._recent` grows without bound (low-medium)

`record_delta()` (`server/metrics.py:25-27`) appends a timestamp per streamed
delta. The deque is only pruned inside `snapshot()` (lines 31-32), which runs
when someone requests `/metrics`. The load generator requests it once per
invocation. A server that generates for hours without being polled keeps every
timestamp: roughly 30 bytes each, so about 30 MB per million tokens.

- **Fix.** Prune in `record_delta()` as well, or keep per-second buckets.

### 7. Test gaps (low-medium)

The suite is strong on scheduler semantics, batch layout, stats and the API's
happy and validation paths. What it does not reach:

- **Engine failure mid-generation.** Nothing raises from an engine. The
  `("error", exc)` path in `Generation` (`engine.py:267-275`), the SSE error
  chunk (`api.py:231-233`), the non-streaming 500, and the lock being released
  afterwards are all unexercised. By reading they look right.
- **Disconnect under a real server.** `tests/test_api.py:277-320` drives the
  app with a hand-written ASGI `receive`. Both disconnect paths depend on what
  uvicorn's `receive()` does after the body is consumed. One end-to-end test
  over a real socket would cover that. For the streaming path I can add a data
  point: at 1f99042, against real uvicorn with the mock engine, a client
  disconnect logged "cancelled while generating" and released the engine 62 ms
  later.
- **The sequential real engine.** `LlamaEngine` is reached only by
  `test_batching.py:213-219`, and only when `models/qwen3-0.6b-q8.gguf`
  exists. Everything marked `needs_tiny_model` is skipped silently on a fresh
  clone, since `models/` is not in git. Seed reproducibility, end-of-turn
  handling and multi-byte output on the served path have no test.
- **Timing assumptions.** `test_api.py:197-200`, `:333` and `:371` assert on
  sleeps of 50-100 ms and wall time under 1 s. They will flake on a machine
  that is busy.
- **Untested modules and functions.** `Config.from_env`, the metrics window,
  `loadgen.main_async` (file writing and the overwrite refusal; the sweep's
  equivalent is tested), `bench/prefill.py`.

### 8. `generate_static()` leaves the context dirty after an exception (low)

`generate_static()` (`server/engine.py:547-596`) clears a batch's slots only
on the normal path. If `llm.decode()` raises part-way, slots that were not in
that feed keep their tokens and their `_n_past`. `decode()` itself clears only
the sequences in the failing feed (lines 474-476).

A later `generate_static()` on the same context then appends each new prompt
after the stale tokens. Nothing raises, and the output is wrong. With
`kv_unified` this is reachable without a llama.cpp error: the total-size check
at `engine.py:458-459` can fire in a later batch, after earlier ones ran.

Today's callers do not catch and continue, so nothing is affected yet. The
Phase 5 engine loop will reuse one context across failures.

- **Fix.** Clear the current batch's slots in a `finally`, or clear slots
  `0..batch_size-1` on entry.

### 9. Template errors surface as 500 (low)

`engine.count_tokens()` (`api.py:263`) renders the model's Jinja chat
template. Templates that enforce role order or reject a system message call
`raise_exception`, which llama-cpp-python turns into `ValueError`
(`llama_chat_format.py:267-268`). That reaches the catch-all handler
(`api.py:100-102`) and the client gets "Internal server error" for what is a
bad request.

- **Fix.** Catch `ValueError` and Jinja's `TemplateError` around
  `count_tokens` and raise `APIError(400, ..., param="messages")`.

### 10. Batch sweep: invalid runs in the medians, and the limits of its speedup (low)

- `summarize()` (`bench/batch_sweep.py:105-124`) computes `valid_runs` but
  takes medians over all runs. A run in which a sequence stopped early has a
  different shape and belongs out of the median. The committed sweep has no
  invalid runs, so its numbers are unaffected.
- The speedup column is relative to batch size 1 in the same harness: decode
  steps only, 64-token prompts, 128 new tokens, argmax sampling, no
  detokenizing. The report says "engine numbers, not server numbers", which is
  accurate. Two costs it leaves out scale with batch size and are worth
  measuring before 380 tok/s is treated as a ceiling for the server: the real
  sampler chain per sequence per step, and attention over contexts of the
  baseline mix's size (mean 740 prompt tokens, up to 1,600).

### 11. A late failure discards completed runs (low)

`main_async()` writes everything after the last run (`loadgen.py:343-352`).
`run_once()` raises if a warm-up request fails (`:216-218`). A failure at the
start of run 3 loses runs 1 and 2. The same holds for `batch_sweep.main()`.

- **Fix.** Append each run's raw records to the JSON as it finishes.

### 12. `bench/prefill.py` edge cases (low)

- `next(events)` then filtering the rest for `"done"` (`prefill.py:45-48`)
  assumes the first event is a delta. If the first sampled token is
  end-of-turn or yields no text, the first event is `"done"` and line 48
  raises `IndexError`.
- `openers` (`:34`) is a finite iterator over `WORDS`; enough targets exhaust
  it and `next()` raises `StopIteration`.

### 13. Unsupported parameters are silently ignored (low)

`ChatCompletionRequest` (`server/schemas.py:27-38`) accepts and drops unknown
fields. A client sending `tools`, `response_format`, `frequency_penalty` or
`logit_bias` gets a normal 200 with the parameter not applied. Rejecting the
ones that change output would be safer than ignoring them.

### 14. Lock stranded if `Generation()` raises (low)

In `serve()` the lock is acquired at `api.py:146` and its release is attached
to the worker future at line 160. If `Generation(...)` at line 159 raises (the
executor refusing work during shutdown is the only case I can construct), the
lock is never released. A `try/except` that releases on failure closes it.

### Nits

- `tokens_generated_total` adds `completion_tokens` on completion but the
  number of deltas on cancel (`api.py:172,189`); `tok_s_10s` counts deltas.
  Deltas and tokens differ when a stop sequence holds text back or a token ends
  mid-character.
- Every request is tokenized twice: once for the length check, once in the
  worker.
- `BatchedLlama` has no `__enter__`/`__exit__`; a second `load()` leaks the
  first model and context.
- `os.cpu_count() // 2` (`engine.py:353`) fails if `cpu_count()` returns None.
- A request `seed` of 4294967295 or -1 means "random" to llama.cpp.

---

## What is solid

- **Engine lock lifetime.** Releasing the lock from the worker future's done
  callback, not from the request coroutine, is the right design. I traced
  cancellation while queued, cancellation while generating, engine exceptions
  and normal completion, for both response modes. I found no path that
  releases early, twice, or not at all, other than finding 14.
- **Disconnect handling.** `cancel_on_disconnect` plus the producer task
  covers a client leaving while queued, mid-stream, and before the body
  iterator starts. The non-streaming path correctly distinguishes "the client
  left" from "this handler was cancelled" (`api.py:284-287`).
- **Thread boundaries.** Metrics are only touched on the event loop.
  `count_tokens` runs in a thread while a generation may be running; in 0.3.35
  that path only reads the vocabulary and renders a template, so it is safe.
- **`_StopMatcher` and `_emit`.** Hand-checked on boundary-spanning and
  partial matches; the tests cover the same cases.
- **`server/scheduler.py`.** No defects found. Retire-admit-advance ordering,
  head-of-line blocking, both budget policies and cancel/finish interplay are
  consistent, and the invariant and determinism tests are the best in the
  suite. Neither policy can deadlock: an empty budget always admits the head.
- **`BatchedLlama.decode()`.** Validation before any state change, the
  negative-seq-id guard, chunking past `N_BATCH`, and copying logits rows from
  earlier chunks are all correct. Its context and thread settings do match
  what `Llama.__init__` sets.
- **Prefix-reuse control in the harness.** I checked `Llama.generate()`'s
  prefix-match logic (`llama.py:916-963`). Distinct opening words do limit
  reuse to the template's leading token, as the reports claim.
- **The batch-size sweep's odd shape.** Batch sizes 4 and 8 being slower than
  2 is not a harness error as far as I can tell: the timers bracket
  `llama_decode()` plus the logits fetch, run-to-run spread is under 1%, and
  NOTES.md already attributes it to Metal kernel selection by batch shape.
- **`bench/batch_check.py`.** A careful diagnostic: logits compared before
  tokens, a wrong-prompt control for scale, and a cross-check that the tokens
  agree with the logits it followed.
- **Reports disclose their own caveats.** The idle-start ramp, the
  non-interleaved flash_attn comparison and the engine-versus-server
  distinction are all written down. Findings 2-5 are what remains after that.
