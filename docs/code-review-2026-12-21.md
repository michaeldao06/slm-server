# Code review 2: slm-server at 49fd19f

Scope: what changed between 3083974 (the commit that added
`docs/code-review-2026-12-16.md`) and 49fd19f, today's `main`: chunked prefill
in `server/engine.py` and `server/scheduler.py`, the review fixes in
`server/api.py`, `server/metrics.py` and `server/schemas.py`, the harness
changes in `bench/`, and the claims in `README.md`, `NOTES.md` and
`bench/results/*.md` that rest on them. Reviewed 2026-12-21, read-only, on
branch `code-review-2`.

## How this was done, and what that limits

- **Read, then run.** I read every changed file in full, not only the diff.
  Unlike the last review, things were executed: the test suite (355 passed, 28
  skipped; the skips need a model file and this worktree has no `models/`),
  small scripts against the mock engine and the in-process app, and scripts
  that recompute the Phase 5.5 tables from the committed JSON and server logs.
- **No real model, no server process, no benchmark.** Nothing here was
  measured on Phi-4-mini. Claims that need the model are listed under "Not
  checked".
- **llama.cpp's C++ was not available.** Two things the code depends on are
  taken as written: that a mixed step is computed in two passes, and that
  queued stream copies are applied in order (finding 7).
- **Every finding was checked twice, by different readers.** Four subagents
  worked independently of my own pass: two defect hunts that were given the
  scope and no hypotheses (engine and scheduler; API, metrics, schemas and
  harness), and two verifiers that were given my claims and told to refute
  them (the data claims; the idle check, the README items and the test
  coverage). A finding or nit is kept only if one side found it and the other
  reproduced it. Who did what is stated per finding. One of my claims was
  corrected this way (finding 3). What only one side looked at is under
  "Leads not confirmed".
- **Calls made without asking.** (1) The last review covered 9fa85b1, and the
  continuous engine of Phase 5 landed between that commit and 3083974, so it
  is in neither review's diff. I read it as context and the engine hunt was
  told it was in scope; the one defect found there is marked pre-existing.
  (2) In-process use of the app with the mock engine was treated as covered
  by "pytest is fine"; no port was bound. (3) Tests ran with
  `-p no:cacheprovider` and Python with `-B`, so nothing but this file was
  written to the worktree.

## Verdict

No defect found in chunked prefill itself. The scheduler's chunk plan, the
engine's feed, cancellation part-way through a prompt, a refused step and a
step that raises all hold up under reading, under the existing tests and under
a 1,500-run randomized check of the engine's invariants (below, "What is
solid"). The server-side review fixes are correct.

The defects are where the three branches met. `bench/chunked_prefill.py` was
written against the harness as it was before `bench-harness` merged, has no
tests, and on `main` it loses every result it measures (finding 1) and skips
the check that merge added (finding 2).

The Phase 5.5 numbers reproduce exactly from the raw files and the decision
does not change. What the reports call the short requests' p99 is the slowest
of 15 requests, and two of the smaller comparisons built on it and beside it
are not supported run by run (findings 3 and 4).

| # | Severity | Where | Finding | Confirmed by |
|---|---|---|---|---|
| 1 | High (harness) | `bench/chunked_prefill.py:167,186-196`, `bench/loadgen.py:404` | `chunked_prefill run` raises `KeyError: 'server'` after all its runs and keeps none of the data | Reproduced by me and, independently and end to end, by the harness hunt |
| 2 | Medium | `bench/chunked_prefill.py:173-176,198`, `bench/loadgen.py:452` | The runner ignores the only-client check, and its report says the check passed | Found by reading; reproduced by the harness hunt |
| 3 | Medium | `bench/chunked_prefill.py:203-226`, `bench/results/chunked_prefill.md`, README, NOTES | "Short requests' p99" is the slowest of 15 requests, one request of the opening burst; the labels contradict `bench/stats.py` | Computed by me and by the data verifier, which corrected one detail |
| 4 | Low-medium | `bench/results/chunked_prefill.md:11,75`, `NOTES.md:766,823` | "Not noise, including the small ones" fails for two rows: the 16-client chunk 256 "0.3% faster" and the order of chunk sizes on the short p99 with 8 clients | Computed by me and by the data verifier |
| 5 | Low | `README.md:9,79` | "Median TTFT 31.7 s -> 1.7 s": 1.7 s is one session's value from a range of 1.21 to 1.97 s | Computed by me and by the data verifier |
| 6 | Low | `bench/loadgen.py:324-326`, `server/api.py:219-222` | `requests_active == 0` is not "the engine is idle" on the sequential engine after a cancel | Reproduced by me and by a verifier with its own script |
| 7 | Low, pre-existing | `server/engine.py:1006-1007,1053-1064` | Two requests retiring in one step cost a wasted KV stream copy | Found by the engine hunt; reproduced by me |
| 8 | Low | `tests/` | The two new bench scripts have no tests; the batched engine's failure path has none at the API level | Checked by me, the harness hunt and a verifier |

---

## Findings

### 1. `chunked_prefill run` loses every result it measures (high, harness)

`measure()` builds its metadata at `bench/chunked_prefill.py:167`:

    meta = {**environment(), "base_url": BASE_URL, "model": model, "engine": engine, "note": note}

Since the `bench-harness` merge (d082285), `loadgen.report_markdown` reads
`meta['server']` (`bench/loadgen.py:404`). The runner never sets it. It also
writes nothing until every run is done and the server is stopped, in the order
charts, `.md`, `.json`, `.server.log` (`:186-196`). The `.md` step raises, so
the JSON and the engine log are never written.

- **Impact.** Every invocation on `main` spends its whole measurement (about
  10 minutes per result in the committed logs) and leaves two chart SVGs. The
  overwrite check (`:108-110`) does not look at the charts, so a rerun is not
  blocked and fails the same way. This is the tool the Phase 6 TODO in PLAN.md
  will reach for. The eleven committed results are not affected: they were
  produced before the merge.
- **Reproduce.**

      ../slm-server/.venv/bin/python -B - <<'EOF'
      import json
      from pathlib import Path
      from bench.loadgen import Scenario, environment, report_markdown
      raw = json.loads(Path("bench/results/chunked_c8_chunk256.json").read_text())
      meta = {**environment(), "base_url": "", "model": "m", "engine": "e", "note": ""}
      report_markdown("t", meta, Scenario.load(Path("bench/scenarios/baseline_mix.json")), raw["runs"], {})
      EOF

  ends in `KeyError: 'server'`. The harness hunt ran `measure()` itself
  against the mock app, with the server start, the git check and the quiet
  wait faked and `RESULTS_DIR` redirected: both runs completed, then
  `KeyError 'server'`, and the directory held only the two SVGs.
- **Fix.** Add `"server": server_identity(metrics)` to `meta`, from the
  `/metrics` call the runner already makes at `:160`. Write the JSON first and
  after every run, with `loadgen.write_json` and a `status`, as
  `main_async` does (the last review's finding 11 was fixed there and not
  here). Add an end-to-end test over the mock app; one would have caught this.

### 2. The runner skips the only-client check and reports that it passed (medium)

`run_once` now returns `problems`, the server's own counters disagreeing with
what this client sent (`bench/loadgen.py:307-341`). `loadgen.main_async` stops
on it (`:539-540`). `measure()` never reads it (`bench/chunked_prefill.py:173-176`),
and its exit status depends only on its `ps` watcher and the error count
(`:198`). `report_markdown` writes the sentence "so this client was the only
one the server served" unconditionally (`bench/loadgen.py:452`), which is true
through `main_async` only because a problem aborts before the report.

- **Impact.** Once finding 1 is fixed, a chunked-prefill result measured while
  another HTTP client used the port would be written with exit status 0 and a
  Method section saying nobody else was served. The `ps` watcher looks for
  `pytest`, `uvicorn` and `python -m server` processes; a `curl` or a second
  load generator is invisible to it.
- **Related, about the committed results.** The eleven `chunked_*` results
  predate the merge, so they carry neither the server's identity block nor the
  counters. That "Server code is commit 48c6923 in every result"
  (`chunked_prefill.md:16`) is supported another way: `git diff 48c6923
  <result commit> -- server/` is empty for all eleven. For the hand-started
  control `chunked_c8_chunk0_loadgen` the chunk size rests on its numbers
  matching chunk 0 (36.8 tok/s, 52.95 s), since the default at the time was
  256 and nothing in the file records the setting.
- **Reproduce.** The harness hunt ran `measure()` as in finding 1 with
  `meta["server"]` patched in and a second client sending one request during
  run 1: exit status 0, `problems` of run 1 was "the server counted 51
  requests during the run but this client sent 50", and the `.md` contained
  the sentence.
- **Fix.** Stop after a run whose `problems` is not empty, as `main_async`
  does, and make the sentence depend on it.

### 3. The "short requests' p99" is the slowest of 15 requests (medium)

The max_tokens=32 bucket holds 15 distinct requests. Pooled over 3 runs that
is 45 values, and `stats.percentile(..., 99)` lands at rank 43.56 of 0..44:
0.56 of the way from the second-largest value to the largest. In every one of
the 13 result files those are replays of requests from the opening burst:

| result | top three values (request index: latency, s) | fourth |
|---|---|---|
| 8 clients, chunk 0 | 7: 17.31, 3: 17.31, 7: 17.15 | 3: 17.14 |
| chunk 128 | 7: 20.52, 20.51, 20.46 | 3: 15.96 |
| chunk 256 | 7: 21.19, 20.46, 20.46 | 3: 17.30 |
| chunk 512 | 7: 20.69, 19.38, 19.34 | 3: 17.16 |
| 16 clients, chunk 0 | 7: 29.58, 11: 29.58, 15: 29.58 | 3: 29.58 |
| chunk 128 | 15: 45.72, 11: 45.67, 15: 45.50 | 15: 42.94 |
| chunk 256 | 15: 39.60, 39.47, 39.26 | 11: 37.92 |
| chunk 512 | 15: 36.48, 36.35, 36.28 | 11: 35.22 |

So the figure the gate's third clause was judged on is, at each setting, one
or two requests of the first wave measured three times. My first version of
this said "one request in every chunked result"; the verifier showed that at
16 clients and chunk 128 the top two are different requests (15 and 11).

- **The reports know part of this.** `chunked_prefill.md:146` says the p99 is
  set by the first wave, `NOTES.md:635` says the p99 of 15 requests is the
  slowest one, and the decision entry asks for staggered arrivals next time.
  The gap to chunk 0 is real: every chunked run's slowest short request is at
  19.34 s or more with 8 clients, every chunk-0 run's at 17.31 s or less.
- **What is wrong is the name, and it now contradicts the harness.**
  `bench/stats.py:20,98-103,157-161` labels this figure "max" below 100
  distinct requests, since 236d028. Still "p99": `bench/chunked_prefill.py:207-216,224`,
  `bench/compare.py:28-41`, `bench/results/chunked_prefill.md` (lines 5 and 11,
  the tables, lines 144-150), `README.md:7,11,79,81` and the Phase 5.5
  sections of NOTES.md. The whole-run "TTFT p99" and "Latency p99" rows are
  per-run percentiles of 48 requests and fall under the same rule.
- **Check.** For any result: group `runs[*].requests` by `max_tokens == 32`,
  count values and distinct `index`, sort by `latency_s`.
- **Fix.** Report `latency_s_max` under that name in `chunked_prefill.py` and
  `compare.py`, or take the labels from `stats.breakdown_spec`. In the prose,
  "the slowest short request" says what was measured. A p99 needs the
  staggered, larger scenario the Phase 6 TODO already asks for.

### 4. Two small differences are called "not noise" and are inside it (low-medium)

`chunked_prefill.md:75`: "So the differences between chunk sizes in the latency
and throughput rows are not noise, including the small ones". The evidence
given is the agreement of the two chunk-0 results. Run by run:

**Long requests with 16 clients.** Median latency of the 256-token bucket per run:

| result | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| chunk 0 | 56.36 | 56.37 | 56.29 |
| chunk 0, repeated | 56.31 | 56.41 | 56.18 |
| chunk 256 | 56.56 | 56.14 | 56.53 |
| chunk 512 | 55.75 | 55.63 | 56.12 |

Chunk 256 is reported as 0.3% faster (`chunked_prefill.md:11`,
`NOTES.md:766`, and "yes, -0.3%" in the gate table at `NOTES.md:823`). Two of
its three runs are slower than all six chunk-0 runs; the pooled 56.14 is run
2. By the median of runs, which is how the headline rows are computed, it is
56.53 against 56.36, 0.3% slower. Chunk 512's 1.2% does hold: all three runs
are below all six.

**Short "p99" with 8 clients**, 20.52, 20.87 and 20.11 s at chunk 128, 256 and
512. The slowest short request per run is 20.46 to 20.52, 20.46 to 21.19 and
19.34 to 20.69 s. The three ranges overlap, and the reported values for 256
and 512 are each set by one run. The order of the chunk sizes on this row
means nothing; NOTES.md's "Chunk 512 measures better than 256 in every
column" leans on it for one of its columns.

- **Does not change.** The gate verdict (the short figure fails at every
  size), the 0.6 to 1.0% slower long requests with 8 clients (chunked runs
  53.31 to 53.63 s, chunk-0 runs 52.98 to 53.02 s), and the throughput rows.
- **Fix.** In the gate table, "16 | 256 | long requests faster?" is "no
  difference", and line 75 should exempt the short-request row. For by-length
  rows, printing the per-run values beside the pooled one would have shown
  both.

### 5. README's headline TTFT is one draw from a wide range (low)

`README.md:9`: "8 clients, median TTFT 31.7 s -> 1.7 s", repeated at `:79`.
TTFT p50 per run for the same configuration (continuous, chunk 0, 8 clients):

| result | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| `phase5_c8_continuous` (12-16) | 1.68 | 1.69 | 1.68 |
| `chunked_c8_chunk0` | 1.27 | 1.26 | 1.21 |
| `chunked_c8_chunk0_again` | 1.26 | 1.21 | 1.21 |
| `chunked_c8_chunk0_loadgen` | 1.21 | 1.97 | 1.26 |

Eight of twelve runs are at 1.27 s or less. NOTES.md says so itself
(`:771`, "I did not edit it"). The size of the improvement is not in doubt;
the second digit is.

- **Fix.** "31.7 s -> 1.2 to 2.0 s", or quote the mean TTFT after the first
  wave, which `chunked_prefill.md` shows reproducing across sessions (1.98,
  1.91, 1.90 s).

### 6. The idle check can pass while the sequential engine is busy (low)

`run_once` refuses to start only if `requests_active != 0`
(`bench/loadgen.py:324-326`). On the sequential engine `serve()` decrements
that counter when the request coroutine ends (`server/api.py:219-222`), while
the engine lock is released later, by the worker thread's exit
(`:166-168,182`). After a client disconnects, the counter reads 0 while
llama.cpp is still finishing the token or the prefill in flight.

- **Impact.** Small. The wait lands on the first request sent, which is a
  warm-up request in every committed scenario. It reaches a measured request
  only with `warmup_requests: 0`, which `docs/bench-harness-2026-12-19.md:94`
  suggests for a cold run of the shared-prompt workload, and only if another
  client was cancelled within a prefill's length (seconds) of the start.
- **Reproduce.** In process, mock engine with `token_delay_s=0.6`: a streaming
  client leaves at 0.70 s; `read_counters` right after returns
  `requests_active: 0, requests_cancelled: 1`; a one-token request sent then
  takes 1.13 s against 0.6 s alone. The verifier's own version (1.5 s per
  token) got 2.53 s against 1.51 s, saw `queue_depth=1` while it waited, and
  ran `run_once` behind the cancel: with one warm-up request the measured
  latencies were 1.52 and 1.51 s; with none they were 2.52 and 1.51 s, and
  `problems` was empty both times, since the cancel is already in the
  "before" counters.
- **Fix.** Count a request as active until `generation.finished` resolves, or
  have the harness refuse to start when `requests_cancelled` moved in the last
  few seconds. The first is the honest meaning of the counter.

### 7. Two requests retiring in one step cost a wasted stream copy (low, pre-existing)

Not introduced by the diff: it dates from 019c4e4. `_step` retires one request
at a time (`server/engine.py:1006-1007`), and `_retire` (`:1053-1064`) fills
the gap with whichever request holds the highest seq id, without asking
whether that one is retiring in this step too. If it is, it is copied down and
then cleared on its own turn.

- **Reproduce.** Manual engine, `MockBatched` with `clear` and `move`
  recorded, three slots, `max_tokens` of 3, 9 and 3, so seq ids 0 and 2 end
  together. With `prefill_chunk` 0 and 4 alike:

      [('clear', 0), ('move', 2, 0), ('clear', 0), ('move', 1, 0), ...]

  The second request's cells are copied into id 0 and dropped; `clear 0,
  clear 2, move 1 -> 0` would do.
- **Why it matters.** A move is a whole-stream copy inside the next
  `llama_decode()`, about 12 ms by `bench/results/kv_layout.md`. Requests with
  equal `max_tokens` admitted together end together, which is the first wave
  of every loadgen run (finding 3's table shows four requests tied at 29.58 s
  with 16 clients). The cost is a few copies per run, far below anything the
  reports resolve. Output stays correct provided llama.cpp applies queued
  copies in order, which I could not read.
- **Fix.** Clear every retiring id first, then fill the gaps below the new
  count from the survivors above it.

### 8. Test gaps (low)

- **`bench/chunked_prefill.py` and `bench/chunked_check.py` have no tests.**
  Nothing in `tests/` imports either; every other bench module is imported by
  `tests/test_bench.py:21`. The helpers they borrow are tested, their own
  code is not: `measure`, `report`, `logs`, `engine_totals`, `chart_svg` and
  `wait_until_quiet` in the first, `reference`, `followed` and `run` in the
  second, and `continuous_check.Admissions`, which the second relies on.
  Finding 1 is the cost.
- **The batched engine's failure path is not tested through the API.**
  `docs/review-fixes-2026-12-19.md:48-50` says so. The engine-level tests are
  thorough; what is unexercised is the SSE error chunk and the 500 for a
  `BatchedGeneration` that fails.
- **28 tests need a model and skip silently here**, among them the
  vocabulary walk that guards the 32-byte fix (`tests/test_engine.py`) and
  the greedy comparisons of the chunked path with the sequential engine. Same
  point as the last review's finding 7, third bullet.

### Nits

- `README.md:79` still says "Chunked prefill stays on the stretch list",
  directly above the paragraph that describes it as built, and `PLAN.md:100`
  still says "chunked prefill stays a stretch goal" although the stretch list
  at `PLAN.md:144` no longer has it. `README.md:71` calls loadgen closed-loop
  and the README never mentions the open-loop mode; its command list
  (`:50-59`) has neither `bench.chunked_prefill` nor `bench.chunked_check`.
- NOTES.md's step 2 and step 5 entries say the default is 256. True when
  written; the decision entry at the end says 0. A log, so not an error, but
  a reader who stops at step 2 is misled.
- `/metrics` now returns `model_path`, `host` and `port` to any caller
  (`server/metrics.py:45`). Harmless on 127.0.0.1; worth a thought before the
  server binds anything else.

---

## Checked and found supported

- **Both headline tables of `chunked_prefill.md`** (26 rows, 5 columns)
  reproduce from the JSON to the printed digit, by two independent scripts.
  So do the per-run throughputs, the TTFT-after-the-first-wave table, and the
  first-wave table (I get 14.0 s where it prints 14.1 for 8 clients at chunk
  512; rounding).
- **README's Phase 5.5 ranges** follow from those tables: -1.2% to +6.9%,
  16 to 54% (54.48), 0.2 to 7% (0.15 to 6.74).
- **The engine-log table**: step counts, times, the 113,325 prompt tokens, the
  18 to 29 ms per chunk step in five of six comparisons and 2 ms in the sixth,
  and the full-chunk step times all reproduce from the `.server.log` files.
- **Setup claims**: 0 errors in 33 runs, every request ended with "length" and
  6,752 output tokens per run, AC power in every file, GPU readings of 0 to 5%
  at all 40 checks, no "during a run" line in any server log.
- **"Predicted before any code"**: 01d66e0 (the prediction) precedes 48c6923
  (the engine change) in history.
- **The write-ups in `docs/`**: no statement found that the code contradicts,
  apart from the harness doc's general promises that the chunked runner does
  not keep (findings 1 and 2).

## Not checked

- **Chunked prefill's correctness on Phi-4-mini.** The table in NOTES.md
  (step 3) and README's "Greedy replies match unchunked solo runs except at
  near-ties" come from `bench/chunked_check.py`, which by design writes
  nothing to disk. There is no artifact to check them against. Saving its
  output under `bench/results/` would fix that for next time.
- **The paper model** behind the predictions, which the notes say stayed in a
  scratch directory.
- **Anything that needs llama.cpp's source**: the two-pass claim, and the
  order of queued stream copies.
- **The `llama_decode` -3 failure** with two Metal processes (NOTES.md:720).
  Recorded there as an open server finding; nothing in this review bears on
  it.

## Leads not confirmed, so not findings

- **Why the first wave's order differs between sessions** (NOTES.md: "I do not
  know"). One lead from the data: in all fifteen chunk-0 runs of 12-19, at
  both client counts, request 0 is served first and request 1, the longest
  prompt, second to fourth, and in the twelve of those runs that have an
  engine log one request is admitted a step ahead of the rest of the wave. Requests 0 and 1 are the two that can reuse the two
  connections the warm-up left open, while the others open new ones. That
  would explain a head start for exactly those two; it does not explain why
  12-16 differs with the same harness code, and testing it needs a real
  socket. Sending the first wave in a fixed order a few milliseconds apart
  would remove the race whatever its cause.
- **`chunked_check`'s count of "admissions into a running batch"**
  (`bench/chunked_check.py:174`) compares the engine log's "running" with
  "admitted". With a chunk, "running" is `len(result.advanced)`, which leaves
  out a joiner whose prompt is still going in, so the count looks like a lower
  bound. By reading only.

## Status of the last review's findings

| # | Finding | Now |
|---|---|---|
| 1 | Pieces over 32 bytes dropped | Fixed (173c258); its test needs the model |
| 2 | Per-bucket TTFT is one replayed order | Open, as documented |
| 3 | Closed loop only | Open loop added; fixed duration, ramp-up and server-side timings open |
| 4 | p99 from 48 requests | Fixed in loadgen and stats; not in `compare.py` or `chunked_prefill.py` (finding 3) |
| 5 | Results do not identify the server | Fixed in server and loadgen; not in the chunked runner (findings 1, 2) |
| 6 | `Metrics._recent` unbounded | Fixed |
| 7 | Test gaps | First bullet done for the sequential engine; the rest open |
| 8 | `generate_static()` dirty after an exception | Fixed, with a test |
| 9 | Template errors give 500 | Fixed |
| 10 | Invalid runs in sweep medians | Fixed |
| 11 | Late failure discards runs | Fixed in loadgen and batch_sweep; not in the chunked runner (finding 1) |
| 12 | `prefill.py` edge cases | Fixed |
| 13 | Unsupported parameters ignored | Listed ones rejected; `logprobs`, `tool_choice`, `functions` and undeclared fields still ignored, as documented |
| 14 | Lock stranded if `Generation()` raises | Fixed |

The nits (delta count on cancel, tokenizing twice, `BatchedLlama` reload,
`cpu_count()` returning None, seed -1) are unchanged.

## What is solid

- **The chunk plan.** At most one sequence is part-way through its prompt,
  every slot holder is in every step's decode, a sequence gets its first token
  from the step that carries the last of its prompt, and a step's feed is at
  most `prefill_chunk + max_seqs - 1` tokens, under the `n_batch` that
  `build_engine` sets. All four hold by reading and by test.
- **Cancellation and failure in the chunked path.** A cancel during a chunked
  prefill is heard before the next step is planned, which retires the request,
  clears `_joining`, frees its cells and hands the slot and the rest of the
  chunk to the queue. A refused step fails everyone in it and the engine
  carries on. A step that raises reaches every request holding a slot, because
  a joiner always gets at least one prompt token and so is always in
  `prefilled`.
- **Randomized check by the engine hunt.** Chunk sizes 0, 1, 3, 7 and 64, 300
  seeds each, three slots, random arrivals and cancels, 3% refused decodes,
  and in a second variant 2% of `sample()` calls raising. After every tick:
  `_seqs[i].seq_id == i`, no cells at ids past the running count, engine and
  scheduler agree on `prefilled`. At the end: every `admitted` and `finished`
  future resolved, scheduler idle, budget at zero. All 1,500 runs passed in
  both variants.
- **The server fixes.** The lock release on a failed `Generation()`, the
  pruning in `record_delta`, the 400 for a rejecting template and the
  unsupported-parameter check were each traced; no leak, double release or
  drifting counter found. The `server` block reports what it says it does,
  and `__pycache__` is ignored so it does not read as dirty.
- **The harness changes outside the chunked runner.** The "max below 100
  distinct requests" rule, incremental JSON with a status, valid-runs-only
  medians, the open loop's separately seeded arrivals and its lag figure, and
  `prefill.py`'s first-event handling all behave as documented.
- **The Phase 5.5 write-up's candour.** It reports its own failed
  predictions, names the first wave as what sets the short figure, flags the
  one hand edit of a result file, and declines to replace the gate after the
  fact. Findings 3 to 5 are what is left after that.
