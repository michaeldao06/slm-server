# chunked_c16_chunk0_again (baseline_mix_c16)

Phase 5.5, chunked prefill: SLM_SCHEDULER=continuous SLM_MAX_SEQS=16 SLM_PREFILL_CHUNK=0, server started fresh for this result. AC power, Low Power Mode off, no pytest, uvicorn or other server process before each run; GPU busy before the server started: 0/0/0%.

- Date: 2026-12-19T03:00:41-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 57dd1ab
- Scenario `baseline_mix_c16`: closed loop, concurrency 16, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 58.6 | 58.6 | 58.6 | 58.8 |
| Requests/s | 0.417 | 0.417 | 0.417 | 0.418 |
| TTFT p50 (s) | 3.65 | 3.65 | 3.66 | 3.65 |
| TTFT p95 (s) | 19.61 | 19.61 | 19.61 | 19.57 |
| TTFT p99 (s) | 25.04 | 25.09 | 25.03 | 25.04 |
| Latency p50 (s) | 32.72 | 32.72 | 32.79 | 32.62 |
| Latency p95 (s) | 78.81 | 78.81 | 78.84 | 78.71 |
| Latency p99 (s) | 78.81 | 78.81 | 78.84 | 78.71 |
| Per-request decode tok/s, p50 | 4.8 | 4.8 | 4.8 | 4.9 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 115.2 | 115.2 | 115.2 | 114.9 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 4.02 | 11.46 | 29.57 | 100% |
| 128 | 51 | 769 | 128.0 | 3.94 | 32.79 | 46.09 | 100% |
| 256 | 48 | 722 | 256.0 | 3.26 | 56.35 | 78.84 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.43 | 27.85 | 78.83 | 100% |
| 500 | 51 | 537 | 144.9 | 4.09 | 35.51 | 78.84 | 100% |
| 1500 | 48 | 1598 | 138.0 | 4.79 | 45.23 | 78.83 | 100% |

## Charts

![Median time to first token by max_tokens](chunked_c16_chunk0_again.ttft_by_max_tokens.svg)

![Request latency, sorted](chunked_c16_chunk0_again.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
