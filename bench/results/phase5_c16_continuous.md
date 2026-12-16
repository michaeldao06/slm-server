# phase5_c16_continuous (baseline_mix_c16)

Phase 5, continuous batching under 16 clients: SLM_SCHEDULER=continuous, SLM_MAX_SEQS=16, so 16 slots of 4096 tokens (8 GiB of KV cache), requests admitted and retired at every decode step, a joiner's prompt prefilled while the others pause. Per-sequence KV streams with consecutive seq ids, flash_attn on, Phi-4-mini Q4_K_M with all layers on Metal, the pinned 0.3.35 bindings. Server started fresh for this result. The scenario is baseline_mix with 16 clients instead of 8. Compare with phase5_c16_sequential.md and phase5_c16_static.md. Preflight at 07:05: AC power (battery 80%), Low Power Mode off, no other model process, working tree clean, GPU 2 3 2 3 2 2 % busy with no model loaded (six samples, 2 s apart).

- Date: 2026-12-16T07:05:53-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 52f651c
- Scenario `baseline_mix_c16`: closed loop, concurrency 16, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 58.4 | 58.4 | 58.4 | 58.5 |
| Requests/s | 0.415 | 0.415 | 0.415 | 0.416 |
| TTFT p50 (s) | 3.13 | 3.06 | 3.13 | 3.16 |
| TTFT p95 (s) | 19.68 | 19.63 | 19.69 | 19.68 |
| TTFT p99 (s) | 25.13 | 25.12 | 25.18 | 25.13 |
| Latency p50 (s) | 32.96 | 33.00 | 32.96 | 32.72 |
| Latency p95 (s) | 79.02 | 79.02 | 79.05 | 78.89 |
| Latency p99 (s) | 79.02 | 79.02 | 79.05 | 78.89 |
| Per-request decode tok/s, p50 | 4.8 | 4.7 | 4.8 | 4.8 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 115.6 | 115.6 | 115.6 | 115.4 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 3.05 | 11.50 | 29.65 | 100% |
| 128 | 51 | 769 | 128.0 | 5.11 | 33.00 | 46.23 | 100% |
| 256 | 48 | 722 | 256.0 | 2.73 | 56.57 | 79.05 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.42 | 27.97 | 79.04 | 100% |
| 500 | 51 | 537 | 144.9 | 2.26 | 35.75 | 79.05 | 100% |
| 1500 | 48 | 1598 | 138.0 | 5.68 | 45.35 | 79.04 | 100% |

## Charts

![Median time to first token by max_tokens](phase5_c16_continuous.ttft_by_max_tokens.svg)

![Request latency, sorted](phase5_c16_continuous.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
