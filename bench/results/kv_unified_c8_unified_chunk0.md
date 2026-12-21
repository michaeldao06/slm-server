# kv_unified_c8_unified_chunk0 (baseline_mix)

Phase 6, kv_unified: SLM_SCHEDULER=continuous SLM_MAX_SEQS=8 SLM_PREFILL_CHUNK=0 SLM_KV_UNIFIED=1, server started fresh for this result. AC power, Low Power Mode off, no pytest, uvicorn or other server process before each run; GPU busy before the server started: 0/10/6%.

- Date: 2026-12-21T15:52:42-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Load generator commit: e3ecc39
- Server code and settings, as the server reports them: e3ecc39, clean tree; settings: engine=llama, model_path=models/phi-4-mini-q4km.gguf, model_id=phi-4-mini-q4km, n_ctx=4096, n_gpu_layers=-1, flash_attn=True, scheduler=continuous, max_seqs=8, prefill_chunk=0, kv_unified=True, verbose=False, host=127.0.0.1, port=8000, mock_token_delay_s=0.02
- Scenario `baseline_mix`: closed loop, concurrency 8, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 36.0 | 36.1 | 35.7 | 36.0 |
| Requests/s | 0.256 | 0.257 | 0.253 | 0.256 |
| Requests measured (n) | 48 | 48 | 48 | 48 |
| TTFT p50 (s) | 1.71 | 1.71 | 1.71 | 1.31 |
| TTFT p95 (s) | 7.12 | 7.12 | 7.12 | 7.14 |
| TTFT max (s) (n < 100: no p99) | 12.85 | 12.85 | 12.85 | 12.87 |
| Latency p50 (s) | 28.61 | 28.61 | 28.58 | 28.77 |
| Latency p95 (s) | 62.50 | 62.50 | 62.82 | 62.49 |
| Latency max (s) (n < 100: no p99) | 66.45 | 66.45 | 66.44 | 66.67 |
| Per-request decode tok/s, p50 | 5.1 | 5.1 | 5.0 | 5.1 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 187.5 | 186.9 | 189.4 | 187.5 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency max (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 2.15 | 8.80 | 17.29 | 100% |
| 128 | 51 | 769 | 128.0 | 1.25 | 28.77 | 37.20 | 100% |
| 256 | 48 | 722 | 256.0 | 2.07 | 54.00 | 66.67 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency max (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.28 | 22.95 | 56.11 | 100% |
| 500 | 51 | 537 | 144.9 | 1.28 | 31.84 | 66.67 | 100% |
| 1500 | 48 | 1598 | 138.0 | 4.23 | 28.61 | 66.67 | 100% |

## Charts

![Median time to first token by max_tokens](kv_unified_c8_unified_chunk0.ttft_by_max_tokens.svg)

![Request latency, sorted](kv_unified_c8_unified_chunk0.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks. A p99 needs at least 100 requests to be anything but the largest value, so a table or chart built from fewer reports the maximum under that name instead. Runs of a scenario replay the same requests, so pooling them adds none: it is the number of distinct requests that is compared with 100.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Before each run the server's `requests_active` was 0. After it, `requests_total` had advanced by exactly the warm-up plus measured requests and `requests_cancelled` had not moved, so this client was the only one the server served.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
