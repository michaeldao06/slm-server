# phase5_c8_continuous (baseline_mix)

Phase 5, continuous batching on the standard workload: SLM_SCHEDULER=continuous, SLM_MAX_SEQS=8, so 8 slots of 4096 tokens, requests admitted and retired at every decode step, a joiner's prompt prefilled while the others pause. Per-sequence KV streams with consecutive seq ids, flash_attn on, Phi-4-mini Q4_K_M with all layers on Metal, the pinned 0.3.35 bindings. Server started fresh for this result. Compare with flash_attn.md (sequential) and phase5_c8_static.md. Preflight at 06:35: AC power (battery 80%), Low Power Mode off, no other model process, working tree clean, GPU 2 2 2 3 2 2 % busy with no model loaded (six samples, 2 s apart).

- Date: 2026-12-16T06:35:27-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Commit: 97fb9fc
- Scenario `baseline_mix`: closed loop, concurrency 8, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 36.7 | 36.7 | 36.7 | 36.7 |
| Requests/s | 0.261 | 0.261 | 0.261 | 0.261 |
| TTFT p50 (s) | 1.68 | 1.68 | 1.69 | 1.68 |
| TTFT p95 (s) | 7.03 | 7.03 | 7.04 | 7.03 |
| TTFT p99 (s) | 11.34 | 11.35 | 11.34 | 11.34 |
| Latency p50 (s) | 28.23 | 28.23 | 28.23 | 28.23 |
| Latency p95 (s) | 61.50 | 61.50 | 61.49 | 61.53 |
| Latency p99 (s) | 65.49 | 65.48 | 65.49 | 65.55 |
| Per-request decode tok/s, p50 | 5.1 | 5.1 | 5.1 | 5.1 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 183.8 | 183.8 | 183.8 | 183.8 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 2.04 | 8.59 | 17.09 | 100% |
| 128 | 51 | 769 | 128.0 | 1.21 | 28.23 | 36.64 | 100% |
| 256 | 48 | 722 | 256.0 | 2.04 | 53.07 | 65.55 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency p99 (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.27 | 22.31 | 54.09 | 100% |
| 500 | 51 | 537 | 144.9 | 1.22 | 31.17 | 65.55 | 100% |
| 1500 | 48 | 1598 | 138.0 | 4.14 | 28.23 | 65.52 | 100% |

## Charts

![Median time to first token by max_tokens](phase5_c8_continuous.ttft_by_max_tokens.svg)

![Request latency, sorted](phase5_c8_continuous.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
