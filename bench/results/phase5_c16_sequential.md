# phase5_c16_sequential (baseline_mix_c16)

Phase 5, the sequential server under 16 clients: SLM_SCHEDULER=sequential, the engine of Phases 1 to 3, one request at a time in arrival order with n_ctx 4096 (SLM_MAX_SEQS does not apply to it). flash_attn on, Phi-4-mini Q4_K_M with all layers on Metal, the pinned 0.3.35 bindings. Server started fresh for this result. The scenario is baseline_mix with 16 clients instead of 8. Compare with phase5_c16_static.md and phase5_c16_continuous.md. Preflight at 06:45: AC power (battery 80%), Low Power Mode off, no other model process, working tree clean, GPU 2 2 3 2 3 2 % busy with no model loaded (six samples, 2 s apart).

- Date: 2026-12-16T06:45:32-05:00
- Server: engine `llama`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 5664d78
- Scenario `baseline_mix_c16`: closed loop, concurrency 16, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 32.1 | 32.1 | 32.1 | 32.2 |
| Requests/s | 0.228 | 0.228 | 0.228 | 0.229 |
| TTFT p50 (s) | 63.55 | 64.00 | 63.39 | 63.55 |
| TTFT p95 (s) | 81.39 | 83.28 | 81.39 | 80.48 |
| TTFT p99 (s) | 84.55 | 84.74 | 84.55 | 81.67 |
| Latency p50 (s) | 66.49 | 66.68 | 66.49 | 66.46 |
| Latency p95 (s) | 84.48 | 86.19 | 84.48 | 83.87 |
| Latency p99 (s) | 87.31 | 88.86 | 87.31 | 85.92 |
| Per-request decode tok/s, p50 | 46.5 | 46.5 | 46.5 | 46.6 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 210.3 | 210.3 | 210.3 | 210.0 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 69.13 | 69.82 | 85.30 | 100% |
| 128 | 51 | 769 | 128.0 | 62.09 | 64.82 | 87.29 | 100% |
| 256 | 48 | 722 | 256.0 | 62.45 | 68.08 | 88.87 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 63.99 | 66.63 | 87.29 | 100% |
| 500 | 51 | 537 | 144.9 | 61.84 | 64.82 | 88.79 | 100% |
| 1500 | 48 | 1598 | 138.0 | 65.10 | 67.23 | 86.04 | 100% |

## Charts

![Median time to first token by max_tokens](phase5_c16_sequential.ttft_by_max_tokens.svg)

![Request latency, sorted](phase5_c16_sequential.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
