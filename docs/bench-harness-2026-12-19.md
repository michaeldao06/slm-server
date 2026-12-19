# Bench harness: making the load generator trustworthy

Branch `bench-harness`, worked overnight on 2026-12-19 from the findings in
`docs/code-review-2026-12-16.md`. Files touched: `bench/loadgen.py`,
`bench/stats.py`, `bench/batch_sweep.py`, `bench/prefill.py`,
`bench/scenarios/shared_system_prompt.json` (new) and `tests/test_bench.py`.
Nothing under `server/` or in `bench/results/` changed.

No real model was loaded and no timed benchmark was run. The only server
started was the mock engine on port 8002, for an end-to-end check; its results
went to a scratch directory, not `bench/results/`.

## What was done

| # | Review item | Commit | Change |
|---|---|---|---|
| 1 | #5, harness side | `89b3c55` | Records `{"commit", "dirty", "config"}` from `/metrics["server"]` in every loadgen result. Before each run `requests_active` must be 0; after it `requests_total` must have advanced by exactly warm-up + measured and `requests_cancelled` must not have moved. The harness's own dirty check covers `server/` and `bench/*.py` only. |
| 2 | #11 | `3d572cb` | loadgen and batch_sweep write the result JSON before the first run and replace it atomically after every run. |
| 3 | #10 | `542724d` | batch_sweep medians, lowest and highest run are over valid runs only. |
| 4 | #12 | `ed060df` | `prefill.py` no longer raises on a first event of `done` or on running out of opening words. |
| 5 | #4 | `236d028` | Tables and the latency chart report n and call the top percentile "max" below 100 requests. |
| 6 | #3 | `b93f2cf` | Open-loop mode: scenario field `arrival_rate`, seeded Poisson arrivals. |
| 7 | Phase 6 prep | `7212213` | Scenario field `system_prompt_words` and `bench/scenarios/shared_system_prompt.json`. |

`tests/test_bench.py` went from 34 to 69 tests, and the whole suite is 224
passed, 21 skipped (the skipped ones need a model file; this worktree has no
`models/`). For items 2 and 4 I checked that the new tests fail when the fix is
removed.

## Behaviour worth knowing

**Server identity (1).** The server in this worktree has no `server` block in
`/metrics`, so every result I produced records `unknown` for all three fields and
prints a warning to stderr; it does not fail. I assumed the shape
`{"commit": str, "dirty": bool, "config": {...}}`. The other agent's block was
not available to me, so check that its keys and types match: a `config` that is
a dict is printed as `key=value` pairs, anything else is printed as is.

- A run is refused before any request is sent if `requests_active` is not 0
  (`ServerNotIdle`).
- A run whose counters show other traffic is kept in the JSON with a `problems`
  list, and the command stops there with exit code 1. I did not make it
  discard the run, since the numbers may still be wanted, only flagged.
- The `commit` string in results still carries the old "+ uncommitted changes"
  suffix (now "+ uncommitted changes in server/ or bench/*.py") and a separate
  `dirty` boolean is added. Committed results say "+ uncommitted changes" under
  the old whole-tree rule, so their flags are not comparable with new ones.
- git now runs against the repo root, not the working directory.

**Result files (2).** The JSON has a new `status`: `running`, `complete`,
`failed: ...` or `interrupted`. The markdown report and charts are written only
when every run completed, so a failed command leaves a JSON and no `.md`, and
the name stays taken. `bench/compare.py` (not mine) does not check `status`, so
it would read a partial result without complaint.

**Percentiles (5).** `*_p99` keys stay in summaries and JSON because
`compare.py` reads them; `*_max` keys sit beside them. The count compared with
100 is *distinct* requests (by plan `index`), because the runs of a scenario
replay the same plan and pooling them adds none. A 3-run pool of 48 requests
is therefore still "max". If #2 is later fixed with a different order per run,
`index` stops identifying a request across runs and this undercounts, which
errs toward showing "max".

**Open loop (6).** An example; the rate is a placeholder, to be chosen from what a closed-loop run of the
same server achieved.
```json
{"name": "baseline_open", "arrival_rate": 0.5, "num_requests": 48, "warmup_requests": 2,
 "seed": 42, "prompt_words": [50, 500, 1500], "max_tokens": [32, 128, 256]}
```
- Exactly one of `concurrency` and `arrival_rate` must be set, so
  `concurrency` is now optional and `Scenario` is keyword-only. The committed
  scenarios are unchanged, and a test pins their plans to the hashes of
  `bench/loadgen.py` at `86ac2b2`.
- The arrivals come from their own seeded stream, so an open-loop scenario sends
  the same prompts as its closed-loop twin. Every run replays the same arrival
  times; the first arrival is one gap after the start.
- Connections are unlimited so the client cannot queue anything unseen. Each
  record gets `scheduled_s`, and the summary and report get the largest client
  lag (about 2 ms against the mock server). A large lag means the generator
  shaped the arrivals.
- Warm-up requests are sent one at a time before the arrivals start.
- The realised rate of a short plan differs from the nominal one (12 requests
  at 20/s averaged 14.7/s). The report prints the plan's realised rate.

**Shared system prompt (7).** `shared_system_prompt.json` is 8 clients, 48
requests, a 940-word system message, user parts of 50 or 200 words and 32 or
128 output tokens. Nothing was tokenized: 940 words is about 1,001 tokens by the
baseline's measured 1.065 tokens per word at 1500-word prompts (a test checks
that). The first real run's `prompt_tokens` gives the real number.

- The sequential engine already reuses a KV prefix between consecutive prompts
  (llama-cpp-python), so on it this workload is not a cold baseline.
- With `warmup_requests: 2` the warm-up primes any prefix cache, so every
  measured request is warm. A cold comparison needs `warmup_requests: 0` or a
  control scenario with distinct system prompts; I did not add one.
- The report's Method no longer says prompts diverge at the first word for this
  scenario.

## Verified, and how

- Unit and integration tests over the mock app with an in-process transport,
  plus a temporary git repo for the dirty check.
- End to end against `python -m server` with `SLM_ENGINE=mock` on port 8002:
  closed loop (2 runs), open loop (2 runs, identical arrivals, 12.3 s last
  latency against 1.7 s first as the queue built), the shared-prompt scenario,
  and a deliberate extra request during a run, which stopped the command with
  the first run kept and flagged.
- My first attempt at that check left the mock server running about three
  minutes because of a bug in my wrapper script (a bare `wait`). I stopped it
  by its PID after confirming it was the one I started; the port was free
  afterwards and nothing else was touched.

## Not done

- Rest of #3: fixed duration, discarding a ramp-up window, and collecting the
  server's own `queued_ms` and `ttft_ms` per request.
- #2: runs still replay one order, so three runs are three measurements of the
  same schedule, and per-bucket tables still show that artifact.
- `bench/compare.py` and the committed Phase 5 chart still call a pooled
  p99 of about 48 requests "p99". Not mine to change; `compare.py` should also
  refuse a result whose `status` is not `complete`.
- `batch_sweep.measure()` raises `ZeroDivisionError` if every sequence ends at
  the prefill's first token (no decode steps). Found by reading and reproduced
  with a fake run; not reachable with a story prompt, and not fixed.
- batch_sweep results get no server block: the sweep is in-process, so its
  commit and dirty flag are the code under test. Its `date` is now taken before
  the runs, not after.
