# flash_attn (baseline_mix)

Same server and scenario as baseline.md with one change: flash_attn enabled (SLM_FLASH_ATTN=1; llama.cpp load log confirms 'flash_attn = enabled'). Phi-4-mini Q4_K_M, n_ctx 4096, all 33 layers on Metal, llama-cpp-python 0.3.35. Server code as of commit 3c9b895. Laptop on AC power and in normal use during the runs. Run immediately after the baseline.

- Date: 2026-12-15T19:14:02-05:00
- Server: engine `llama`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 3c9b895 + uncommitted changes
- Scenario `baseline_mix`: closed loop, concurrency 8, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 31.5 | 31.7 | 31.5 | 31.2 |
| Requests/s | 0.224 | 0.226 | 0.224 | 0.222 |
| TTFT p50 (s) | 31.68 | 31.61 | 31.68 | 31.99 |
| TTFT p95 (s) | 40.76 | 40.29 | 40.76 | 41.93 |
| TTFT p99 (s) | 42.47 | 41.79 | 42.47 | 43.18 |
| Latency p50 (s) | 34.51 | 34.50 | 34.51 | 34.94 |
| Latency p95 (s) | 44.18 | 43.57 | 44.18 | 45.46 |
| Latency p99 (s) | 46.27 | 45.48 | 46.27 | 46.61 |
| Per-request decode tok/s, p50 | 45.6 | 45.7 | 45.6 | 44.0 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 214.3 | 212.8 | 214.3 | 216.6 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 30.98 | 31.68 | 41.30 | 100% |
| 128 | 51 | 769 | 128.0 | 36.84 | 39.61 | 46.01 | 100% |
| 256 | 48 | 722 | 256.0 | 30.81 | 36.38 | 46.84 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 31.65 | 36.32 | 46.03 | 100% |
| 500 | 51 | 537 | 144.9 | 30.93 | 33.10 | 46.83 | 100% |
| 1500 | 48 | 1598 | 138.0 | 34.73 | 39.27 | 45.35 | 100% |

## Charts

![Median time to first token by max_tokens](flash_attn.ttft_by_max_tokens.svg)

![Request latency, sorted](flash_attn.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.

## Notes

- Each run starts against an idle server, so its first 8 requests (one per worker) see a shorter queue than the rest. They are included in every number above, which pulls the low end of the TTFT and latency distributions down.
- Prefix reuse was checked in the server log (`SLM_VERBOSE=1`): every request across the three runs logged `1 prefix-match hit`, except the first after server start, which had nothing to reuse.
- Compare with [baseline.md](baseline.md), measured immediately before on the same server with flash_attn disabled. The comparison is written up in NOTES.md.
- From 2026-12-15, `flash_attn` is on by default and this run is the sequential baseline that Phase 5 is compared against: 31.5 tok/s aggregate, TTFT p50 31.7 s.
