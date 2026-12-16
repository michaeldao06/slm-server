# baseline (baseline_mix)

> **No longer the comparison baseline (2026-12-15).** `flash_attn` is now on by default, so the sequential baseline that Phase 5 is compared against is the flash_attn-on run in [flash_attn.md](flash_attn.md): 31.5 tok/s aggregate, TTFT p50 31.7 s. Everything below is the flash_attn-off run, unchanged, kept as the historical record.

Sequential baseline: the Phase 1/2 server, one global engine lock, requests served strictly one at a time. Phi-4-mini Q4_K_M, n_ctx 4096, flash_attn disabled, all 33 layers on Metal, llama-cpp-python 0.3.35. Server code as of commit 3c9b895. Laptop on AC power and in normal use during the runs (editor and music player open).

- Date: 2026-12-15T19:01:48-05:00
- Server: engine `llama`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 3c9b895 + uncommitted changes
- Scenario `baseline_mix`: closed loop, concurrency 8, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 28.9 | 28.8 | 28.9 | 29.8 |
| Requests/s | 0.205 | 0.205 | 0.205 | 0.212 |
| TTFT p50 (s) | 34.62 | 35.09 | 34.62 | 33.39 |
| TTFT p95 (s) | 44.37 | 44.37 | 45.52 | 43.85 |
| TTFT p99 (s) | 46.28 | 46.28 | 46.89 | 45.28 |
| Latency p50 (s) | 37.61 | 38.24 | 37.61 | 36.60 |
| Latency p95 (s) | 47.83 | 47.83 | 49.62 | 47.39 |
| Latency p99 (s) | 50.59 | 50.59 | 50.59 | 48.79 |
| Per-request decode tok/s, p50 | 41.5 | 41.5 | 41.4 | 43.6 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 234.0 | 234.5 | 234.0 | 226.4 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 33.54 | 34.26 | 45.61 | 100% |
| 128 | 51 | 769 | 128.0 | 39.35 | 42.62 | 50.06 | 100% |
| 256 | 48 | 722 | 256.0 | 33.17 | 38.91 | 51.05 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 34.08 | 38.48 | 50.07 | 100% |
| 500 | 51 | 537 | 144.9 | 33.18 | 35.73 | 51.05 | 100% |
| 1500 | 48 | 1598 | 138.0 | 37.59 | 42.24 | 49.53 | 100% |

## Charts

![Median time to first token by max_tokens](baseline.ttft_by_max_tokens.svg)

![Request latency, sorted](baseline.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.

## Notes

- Each run starts against an idle server, so its first 8 requests (one per worker) see a shorter queue than the rest. They are included in every number above, which pulls the low end of the TTFT and latency distributions down; the left edge of the sorted-latency chart is that ramp-up.
- Prefix reuse was checked in the server log (`SLM_VERBOSE=1`): all 150 requests across the three runs, warm-up included, logged `1 prefix-match hit`, i.e. only the chat template's leading token was reused from the previous request.
- Predictions for this run were written in NOTES.md before it was measured.
