# phase5_c16_static (baseline_mix_c16)

Phase 5, static batching under 16 clients: SLM_SCHEDULER=static, SLM_MAX_SEQS=16, so 16 slots of 4096 tokens (8 GiB of KV cache), and a batch is admitted only when the previous one has emptied (no batching window). Per-sequence KV streams with consecutive seq ids, flash_attn on, Phi-4-mini Q4_K_M with all layers on Metal, the pinned 0.3.35 bindings. Server started fresh for this result. The scenario is baseline_mix with 16 clients instead of 8. Compare with phase5_c16_sequential.md and phase5_c16_continuous.md. Preflight at 06:56: AC power (battery 80%), Low Power Mode off, no other model process, working tree clean, GPU 2 0 3 2 2 2 % busy with no model loaded (six samples, 2 s apart).

- Date: 2026-12-16T06:56:52-05:00
- Server: engine `llama-static`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 96962d7
- Scenario `baseline_mix_c16`: closed loop, concurrency 16, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 43.3 | 43.3 | 43.3 | 40.8 |
| Requests/s | 0.308 | 0.308 | 0.308 | 0.290 |
| TTFT p50 (s) | 22.44 | 22.44 | 22.40 | 24.57 |
| TTFT p95 (s) | 45.21 | 45.21 | 45.21 | 44.01 |
| TTFT p99 (s) | 47.76 | 47.79 | 47.76 | 47.57 |
| Latency p50 (s) | 46.96 | 46.96 | 46.91 | 48.28 |
| Latency p95 (s) | 63.36 | 63.36 | 63.27 | 71.40 |
| Latency p99 (s) | 75.24 | 75.24 | 75.21 | 88.56 |
| Per-request decode tok/s, p50 | 5.6 | 5.6 | 5.6 | 5.7 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 156.0 | 156.0 | 155.8 | 165.3 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 26.51 | 35.53 | 60.75 | 100% |
| 128 | 51 | 769 | 128.0 | 20.53 | 43.17 | 71.57 | 100% |
| 256 | 48 | 722 | 256.0 | 22.41 | 54.71 | 88.56 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 23.59 | 54.24 | 83.27 | 100% |
| 500 | 51 | 537 | 144.9 | 19.58 | 43.66 | 70.23 | 100% |
| 1500 | 48 | 1598 | 138.0 | 24.40 | 42.36 | 82.67 | 100% |

## Charts

![Median time to first token by max_tokens](phase5_c16_static.ttft_by_max_tokens.svg)

![Request latency, sorted](phase5_c16_static.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
