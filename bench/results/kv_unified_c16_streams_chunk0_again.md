# kv_unified_c16_streams_chunk0_again (baseline_mix_c16)

Phase 6, kv_unified: SLM_SCHEDULER=continuous SLM_MAX_SEQS=16 SLM_PREFILL_CHUNK=0 SLM_KV_UNIFIED=0, server started fresh for this result. AC power, Low Power Mode off, no pytest, uvicorn or other server process before each run; GPU busy before the server started: 0/9/10%.

- Date: 2026-12-21T17:49:41-05:00
- Server: engine `llama-continuous`, model `phi-4-mini-q4km`, at http://127.0.0.1:8000
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power
- Load generator commit: 051a065
- Server code and settings, as the server reports them: 051a065, clean tree; settings: engine=llama, model_path=models/phi-4-mini-q4km.gguf, model_id=phi-4-mini-q4km, n_ctx=4096, n_gpu_layers=-1, flash_attn=True, scheduler=continuous, max_seqs=16, prefill_chunk=0, kv_unified=False, verbose=False, host=127.0.0.1, port=8000, mock_token_delay_s=0.02
- Scenario `baseline_mix_c16`: closed loop, concurrency 16, 48 measured requests after 2 warm-up, seed 42, stream=true, temperature 0.7
- Mix: prompt length 50/500/1500 words, max_tokens 32/128/256, every combination equally often (to within one)

## Results (median of 3 runs)

| metric | median of 3 | run 1 | run 2 | run 3 |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 58.1 | 57.9 | 58.1 | 58.1 |
| Requests/s | 0.413 | 0.411 | 0.413 | 0.413 |
| Requests measured (n) | 48 | 48 | 48 | 48 |
| TTFT p50 (s) | 3.26 | 3.07 | 3.39 | 3.26 |
| TTFT p95 (s) | 19.72 | 19.70 | 19.72 | 19.72 |
| TTFT max (s) (n < 100: no p99) | 26.62 | 26.62 | 26.62 | 26.62 |
| Latency p50 (s) | 33.27 | 33.41 | 33.21 | 33.27 |
| Latency p95 (s) | 79.58 | 79.78 | 79.52 | 79.58 |
| Latency max (s) (n < 100: no p99) | 79.58 | 79.78 | 79.53 | 79.58 |
| Per-request decode tok/s, p50 | 4.6 | 4.7 | 4.6 | 4.6 |
| Output tokens | 6752 | 6752 | 6752 | 6752 |
| Wall time (s) | 116.3 | 116.7 | 116.3 | 116.2 |
| Ended with finish_reason "length" | 100% | 100% | 100% | 100% |
| Ended with finish_reason "stop" | 0% | 0% | 0% | 0% |
| Errors | 0 | 0 | 0 | 0 |

## By max_tokens (all 3 runs pooled)

| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency max (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 45 | 735 | 32.0 | 3.07 | 11.58 | 29.80 | 100% |
| 128 | 51 | 769 | 128.0 | 5.16 | 33.40 | 46.53 | 100% |
| 256 | 48 | 722 | 256.0 | 2.27 | 57.11 | 79.78 | 100% |

## By prompt length (all 3 runs pooled)

| prompt words | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency max (s) | "length" |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 | 45 | 64 | 138.7 | 0.40 | 28.20 | 79.78 | 100% |
| 500 | 51 | 537 | 144.9 | 2.29 | 35.93 | 79.78 | 100% |
| 1500 | 48 | 1598 | 138.0 | 5.62 | 45.73 | 79.78 | 100% |

## Charts

![Median time to first token by max_tokens](kv_unified_c16_streams_chunk0_again.ttft_by_max_tokens.svg)

![Request latency, sorted](kv_unified_c16_streams_chunk0_again.latency_sorted.svg)

## Method

- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.
- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.
- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).
- Percentiles use linear interpolation between closest ranks. A p99 needs at least 100 requests to be anything but the largest value, so a table or chart built from fewer reports the maximum under that name instead. Runs of a scenario replay the same requests, so pooling them adds none: it is the number of distinct requests that is compared with 100.
- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.
- Before each run the server's `requests_active` was 0. After it, `requests_total` had advanced by exactly the warm-up plus measured requests and `requests_cancelled` had not moved, so this client was the only one the server served.
- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.
- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.
