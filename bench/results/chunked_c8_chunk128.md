# chunked_c8_chunk128 (baseline_mix)

Phase 5.5, chunked prefill: SLM_SCHEDULER=continuous SLM_MAX_SEQS=8 SLM_PREFILL_CHUNK=128, server started fresh for this result. AC power, Low Power Mode off, no pytest, uvicorn or other server process before each run; GPU busy before the server started: 3/0/0%.

- Date: 2026-12-19T01:48:35-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: a39282f
- Scenario `baseline_mix`: closed loop, concurrency 8, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 35.3 | 35.3 | 35.3 | 35.3 |
| Requests/s | 0.251 | 0.251 | 0.251 | 0.251 |
| TTFT p50 (s) | 3.24 | 3.23 | 3.25 | 3.24 |
| TTFT p95 (s) | 8.46 | 8.46 | 8.47 | 8.46 |
| TTFT p99 (s) | 16.13 | 16.13 | 16.10 | 16.14 |
| Latency p50 (s) | 28.40 | 28.36 | 28.40 | 28.40 |
| Latency p95 (s) | 63.92 | 63.92 | 63.91 | 63.95 |
| Latency p99 (s) | 71.91 | 71.91 | 71.88 | 71.96 |
| Per-request decode tok/s, p50 | 5.1 | 5.1 | 5.1 | 5.1 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 191.4 | 191.4 | 191.4 | 191.5 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 4.94 | 9.33 | 20.52 | 100% |
| 128 | 51 | 769 | 128.0 | 1.82 | 29.96 | 44.72 | 100% |
| 256 | 48 | 722 | 256.0 | 4.94 | 53.55 | 75.14 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.40 | 22.53 | 53.59 | 100% |
| 500 | 51 | 537 | 144.9 | 1.93 | 31.90 | 68.33 | 100% |
| 1500 | 48 | 1598 | 138.0 | 5.04 | 31.60 | 75.14 | 100% |

## Charts

![Median time to first token by max_tokens](chunked_c8_chunk128.ttft_by_max_tokens.svg)

![Request latency, sorted](chunked_c8_chunk128.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
