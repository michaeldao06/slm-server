# chunked_c8_chunk512 (baseline_mix)

Phase 5.5, chunked prefill: SLM_SCHEDULER=continuous SLM_MAX_SEQS=8 SLM_PREFILL_CHUNK=512, server started fresh for this result. AC power, Low Power Mode off, no pytest, uvicorn or other server process before each run; GPU busy before the server started: 0/0/0%.

- Date: 2026-12-19T02:10:22-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 21f5a14
- Scenario `baseline_mix`: closed loop, concurrency 8, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 36.4 | 36.4 | 36.4 | 36.4 |
| Requests/s | 0.259 | 0.259 | 0.259 | 0.258 |
| TTFT p50 (s) | 1.45 | 1.45 | 1.38 | 1.45 |
| TTFT p95 (s) | 7.53 | 7.52 | 7.73 | 7.53 |
| TTFT p99 (s) | 12.66 | 12.64 | 12.88 | 12.66 |
| Latency p50 (s) | 27.22 | 27.23 | 26.23 | 27.22 |
| Latency p95 (s) | 62.56 | 62.56 | 62.28 | 62.59 |
| Latency p99 (s) | 67.65 | 67.65 | 67.58 | 67.68 |
| Per-request decode tok/s, p50 | 5.1 | 5.1 | 5.0 | 5.1 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 185.7 | 185.6 | 185.7 | 185.7 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 1.44 | 8.30 | 20.11 | 100% |
| 128 | 51 | 769 | 128.0 | 1.46 | 28.06 | 41.52 | 100% |
| 256 | 48 | 722 | 256.0 | 1.45 | 53.34 | 69.14 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.40 | 22.38 | 53.97 | 100% |
| 500 | 51 | 537 | 144.9 | 1.38 | 31.38 | 66.09 | 100% |
| 1500 | 48 | 1598 | 138.0 | 3.65 | 28.39 | 69.14 | 100% |

## Charts

![Median time to first token by max_tokens](chunked_c8_chunk512.ttft_by_max_tokens.svg)

![Request latency, sorted](chunked_c8_chunk512.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
