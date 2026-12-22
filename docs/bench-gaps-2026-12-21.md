# Bench gaps, 2026-12-21

Branch `bench-gaps`, from 49fd19f. Mock engine only: no model was loaded and no
timed benchmark run. Nothing under `server/` or `bench/results/` changed.
Nothing was pushed or merged.

## Commits

| Item | Commit | Change |
|---|---|---|
| 1. Token gaps | ee7880b | Each request records `max_gap_s`, its longest gap between content deltas. p50 and max appear per run, per bucket and overall in the JSON, the markdown tables and `compare.py`. |
| 2. Review #3 | 3dc3727 | `--duration` (`duration_s`) and `--ramp-up` (`ramp_up_s`), both off by default. |
| 3. Review #2 | aada931 | `--vary-order` (`vary_order`), off by default. |
| 4. compare.py | 08b6848 | Refuses a result whose `status` is not `complete`; a p99 over fewer than 100 distinct requests is shown and labelled as max. |
| 5. batch_sweep.py | a35a2d7 | A batch with no decode step is marked invalid, with `n/a` for its decode numbers. |

## What changes for the committed Phase 5 results

`compare.py` now says "max" for every p99 on them (48 requests a run, 15 distinct
short ones). Seconds, old p99 to max:

| result | TTFT | latency | short latency |
|---|---|---|---|
| `flash_attn` | 42.47 to 43.14 | 46.27 to 46.66 | 41.30 to 41.38 |
| `phase5_c8_static` | 31.18 to 32.54 | 47.38, same | 36.65, same |
| `phase5_c8_continuous` | 11.34 to 12.70 | 65.49, same | 17.09, same |
| `phase5_c16_sequential` | 84.55 to 84.63 | 87.31, same | 85.30 to 85.42 |
| `phase5_c16_static` | 47.76 to 49.14 | 75.24 to 79.67 | 60.75, same |
| `phase5_c16_continuous` | 25.13 to 26.51 | 79.02, same | 29.65, same |

The short-request comparison the Phase 5 gate rests on (17.09 against 36.65 s)
does not move. README, NOTES.md, `phase5.md` and the committed chart still say
p99; I did not edit them.

## Choices worth checking

**Gaps.**
- The wait for the first delta is not a gap. A request with fewer than two
  deltas, or not streamed, has none.
- In a median column, "max" is the median of the runs' maxima, not the worst of
  all runs. The by-bucket tables pool the runs, so their max is the worst.
- The per-bucket figures are in the JSON as `max_gap_by_bucket`, in complete
  results only.

**Duration and ramp-up.** They are command-line flags as well as scenario fields,
so the committed scenarios can use them unchanged.
- The duration is counted from the end of the ramp-up.
- A request belongs to the ramp-up by when it was sent (in an open loop, by when
  it was scheduled). Those records are kept under `discarded` in the JSON.
- Nothing is sent after the end; requests in flight are finished and measured, so
  the last ones run under a draining load.
- Throughput is the output inside the window over its length. Each request's
  `usage.completion_tokens` is split by the share of its deltas that arrived
  inside, including requests sent during ramp-up.
- With a ramp-up and no duration, fewer than `num_requests` are measured.
- A duration run sends the fixed-count requests first, then more, with the mix
  balanced in each further block of `num_requests`.

**Order.** Run 1 keeps the usual order, so it stays comparable with old results.
Each later run shuffles the same requests with a seed made from the scenario seed
and the run number. An open loop keeps its arrival times.

**compare.py.**
- A result with no `status` counts as complete. None of the committed results has
  the field, and they were written only after all runs finished.
- Partial results are refused (exit 2), not flagged.
- If any mode in a row is short of 100 requests, the whole row is max.

## Not done, and limits

- `bench/chunked_prefill.py` was not in my files. Its results will carry the gaps,
  since it calls `run_once`, but its report does not show them, still says p99 and
  does not check `status`. For Phase 6, `bench.compare` on its results shows the
  gaps.
- It also does not pass a run number to `run_once`, so `vary_order` in a scenario
  would have no effect there.
- `compare.py` does not flag a windowed result set beside a whole-run one,
  although their throughput is computed differently.
- In a duration run, a server that fails every request quickly is sent requests
  until the time is up.
- Nothing checks that a ramp-up is long enough for the load to settle.
- The server's `queued_ms` and `ttft_ms` are still not collected.
- Gaps have only been measured against the mock engine.

## Verification

- `tests/test_bench.py`: 69 tests before, 91 after.
- Full suite: 355 passed, 28 skipped before the work; 377 passed, 28 skipped after.
- End to end against `python -m server` with `SLM_ENGINE=mock` on port 8003:
  closed loop with varied order, a closed and an open loop with duration and
  ramp-up, and `compare` on the results, including a hand-made partial one.
  Output went to the scratchpad; the server was stopped and the port is free.
