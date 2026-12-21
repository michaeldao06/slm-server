# Phase 6: chunked prefill with the shared KV buffer (kv_unified)

**The gate fails.** With the shared KV buffer and chunk 512, against streams with chunk 0 measured the same afternoon:

|  | clause | measured |  |
|---|---:|---:|---:|
| 8 clients (baseline_mix) | 256-token median at least 5% faster | -0.2% | not met |
| 8 clients (baseline_mix) | throughput no more than 2% lower | -0.9% | met |
| 8 clients (baseline_mix) | short p99 no more than 10% worse | +10.9% | not met |
| 16 clients (baseline_mix_c16) | 256-token median at least 5% faster | +5.6% | not met |
| 16 clients (baseline_mix_c16) | throughput no more than 2% lower | -5.8% | not met |
| 16 clients (baseline_mix_c16) | short p99 no more than 10% worse | +24.0% | not met |

The gate was set before measuring (PLAN.md Phase 6, NOTES.md 2026-12-21) and is applied as written. Five of its six clauses are not met; none is close except the short p99 with 8 clients. What happens next is Michael's decision. No default was changed: `SLM_KV_UNIFIED` and `SLM_PREFILL_CHUNK` are both off unless set.

![Throughput, median time to first token, p99 latency of the short requests, median latency of the 256-token requests and the longest pause between two tokens of a request, for streams with chunk 0, the shared buffer with chunk 0, 512 and the chunk that fills a 512-token step, and streams with chunk 0 again, with 8 and with 16 clients](kv_unified.svg)

What the shared buffer does and does not do:

- It does make a step that carries a prompt chunk one pass over the model instead of two. That is confirmed in llama.cpp's source and counted on Phi-4-mini ([kv_unified_step.md](kv_unified_step.md)).
- The one pass is not cheaper at chunk 512. The 7 or 15 running requests' tokens make the step 519 or 527 tokens, a seventeenth block of the Metal matmul kernel, and that costs 105 ms (8 sequences) and 119 ms (16), about what their own pass costs with a stream per sequence (129 and 96 ms). Only when chunk and running tokens together are a whole number of 32-token blocks do the running tokens ride nearly free.
- The shared buffer costs something by itself, before any chunking: 1.3% of throughput with 8 clients and 4.7% with 16 (unified chunk 0 against streams chunk 0), because every token attends over a buffer that holds every request's cells.
- What chunking buys is the same as in Phase 5.5 and does not depend on the layout: no running request waits for a whole prompt. The longest pause between two tokens of a request falls from 12.7 s to 1.2 s with 8 clients and from 26.5 s to 1.4 s with 16.

Two rows are extra and not part of the gate: the shared buffer with chunk 505 (8 clients) and 497 (16 clients), the chunk that makes a step exactly 512 tokens when every other slot is running. They are the configuration the timing test says is the good case. With 8 clients it is the best row of the table (throughput +1.2%, 256-token median -1.8%, short p99 +4.2% against streams chunk 0), and still far from the gate's 5%. With 16 clients it does not make up for the buffer's own cost (throughput -4.0%, 256-token median +4.5%, short p99 +21%).

## Setup

- Workload: `bench/scenarios/baseline_mix.json` (8 clients) and `baseline_mix_c16.json` (16 clients), unchanged: closed loop, 48 measured requests after 2 warm-up, seed 42, streaming, temperature 0.7, prompts of about 63/537/1,600 tokens crossed with max_tokens 32/128/256. Every request in all 30 runs ended with finish_reason "length", so every run produced the same 6,752 output tokens. 0 errors.
- Server: Phi-4-mini Q4_K_M on Metal, `SLM_SCHEDULER=continuous`, `SLM_MAX_SEQS` equal to the number of clients. "streams" is `SLM_KV_UNIFIED=0`, a KV stream of 4,096 cells per sequence, the default and the Phase 5 server. "unified" is `SLM_KV_UNIFIED=1`: one buffer of 4,096 x slots cells, a request still limited to 4,096 tokens, and `n_ubatch` = chunk + slots so that a chunk and the running tokens fit one pass. Server code is commit 08bbf1c in every result; later commits are benchmark code (033ec5b, 77a4d79) and result files. Every server reported a clean tree.
- Each result is 3 runs against a server started fresh for it. Headline numbers are per-metric medians of the 3 runs; the short-request and by-length rows pool the requests of all 3 runs, as in Phases 5 and 5.5. Short requests are those with max_tokens 32.
- The longest pause is from the engine's log, which since 8c372d3 records, each time the engine goes idle, the longest time between two consecutive tokens of one request since it was last idle. A run's 48 measured requests are one such stretch; the table gives each run's and the largest of the three.
- Measured with `bench/kv_unified.py`. Before the server starts and before each run it requires AC power and Low Power Mode off, and waits until no `pytest`, `uvicorn` or `python -m server` process other than its own server has been running for half a minute and three GPU readings are at most 10% busy (all 120 readings: 0 to 10%). During a run it watches for such processes and for the machine leaving AC power: none in any of the 30 runs. Battery 96 to 100%, charging or charged.
- Order, 2026-12-21: 8 clients 15:31 to 16:52, then 16 clients 16:53 to 18:01, each as streams 0, unified 0, unified 512, unified aligned, streams 0 again. The repeat of the baseline is within 0.6% of the first on throughput, short p99, the 256-token median and the pause at both client counts, so drift over a block is well under every difference discussed here.
- Not measured, though PLAN.md's TODO mentions them: the gap between tokens as loadgen sees it, and a scenario with staggered arrivals. Neither is in the brief for this run, and loadgen belongs to another agent.

## Results: 8 clients, the standard scenario

| metric | streams, chunk 0 | unified, chunk 0 | unified, chunk 512 | unified, chunk 505 | streams, chunk 0, repeated |
|---|---:|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 36.5 | 36.0 | 36.1 | 36.9 | 36.6 |
| TTFT p50 (s) | 1.29 | 1.71 | 1.38 | 1.38 | 1.69 |
| TTFT mean (s) | 2.54 | 2.58 | 2.51 | 2.47 | 2.56 |
| TTFT p99 (s) | 11.47 | 11.48 | 12.42 | 11.84 | 11.39 |
| Latency p50 (s) | 28.38 | 28.61 | 28.54 | 26.68 | 28.30 |
| Latency p99 (s) | 65.99 | 66.45 | 66.81 | 65.31 | 65.69 |
| Short requests (max_tokens 32): TTFT p50 (s) | 2.04 | 2.15 | 1.41 | 1.38 | 2.08 |
| Short requests: latency p50 (s) | 8.67 | 8.80 | 8.67 | 8.57 | 8.63 |
| Short requests: latency p99 (s) | 17.29 | 17.28 | 19.17 | 18.02 | 17.18 |
| 128-token requests: latency p50 (s) | 28.43 | 28.77 | 28.87 | 26.85 | 28.33 |
| 256-token requests: TTFT p50 (s) | 1.37 | 2.07 | 1.46 | 1.43 | 1.99 |
| 256-token requests: latency p50 (s) | 53.45 | 54.00 | 53.37 | 52.52 | 53.19 |
| 256-token requests: latency p99 (s) | 66.04 | 66.67 | 67.71 | 66.84 | 65.73 |
| Per-request decode tok/s, p50 | 5.1 | 5.1 | 5.0 | 5.1 | 5.1 |
| Longest pause between two tokens of a request (s) | 12.74 | 12.74 | 1.21 | 1.14 | 12.72 |
| Wall time of a run (s) | 185.1 | 187.5 | 186.8 | 183.0 | 184.3 |
| Errors | 0 | 0 | 0 | 0 | 0 |
| Longest pause, per run (s) | 11.84, 12.74, 12.72 | 12.01, 12.01, 12.74 | 1.20, 1.20, 1.21 | 1.14, 1.13, 1.13 | 11.75, 12.72, 11.88 |
| tok/s per run | 36.53, 36.48, 36.46 | 36.13, 35.65, 36.01 | 36.15, 36.05, 36.14 | 36.93, 36.90, 36.84 | 36.65, 36.64, 36.63 |
| started, commit | 15:31, 77a4d79 | 15:52, e3ecc39 | 16:07, 0d05a60 | 16:27, 87f8cc5 | 16:40, daf9608 |
| result | `kv_unified_c8_streams_chunk0` | `kv_unified_c8_unified_chunk0` | `kv_unified_c8_unified_chunk512` | `kv_unified_c8_unified_chunk505` | `kv_unified_c8_streams_chunk0_again` |

## Results: 16 clients

| metric | streams, chunk 0 | unified, chunk 0 | unified, chunk 512 | unified, chunk 497 | streams, chunk 0, repeated |
|---|---:|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 57.9 | 55.2 | 54.6 | 55.6 | 58.1 |
| TTFT p50 (s) | 3.11 | 3.44 | 3.72 | 3.52 | 3.26 |
| TTFT mean (s) | 5.36 | 5.80 | 5.61 | 5.73 | 5.58 |
| TTFT p99 (s) | 25.25 | 25.78 | 27.90 | 27.35 | 25.24 |
| Latency p50 (s) | 33.25 | 35.07 | 36.20 | 35.35 | 33.27 |
| Latency p99 (s) | 79.69 | 82.79 | 86.80 | 86.14 | 79.58 |
| Short requests (max_tokens 32): TTFT p50 (s) | 3.05 | 3.34 | 2.37 | 2.11 | 3.07 |
| Short requests: latency p50 (s) | 11.68 | 12.50 | 9.10 | 8.95 | 11.58 |
| Short requests: latency p99 (s) | 29.84 | 30.60 | 37.01 | 36.18 | 29.80 |
| 128-token requests: latency p50 (s) | 33.33 | 35.18 | 35.47 | 34.75 | 33.40 |
| 256-token requests: TTFT p50 (s) | 2.35 | 2.80 | 3.86 | 3.51 | 2.27 |
| 256-token requests: latency p50 (s) | 57.14 | 60.96 | 60.31 | 59.69 | 57.11 |
| 256-token requests: latency p99 (s) | 79.77 | 83.04 | 90.01 | 88.71 | 79.78 |
| Per-request decode tok/s, p50 | 4.7 | 4.6 | 4.2 | 4.3 | 4.6 |
| Longest pause between two tokens of a request (s) | 26.53 | 26.88 | 1.36 | 1.30 | 26.51 |
| Wall time of a run (s) | 116.5 | 122.2 | 123.7 | 121.4 | 116.3 |
| Errors | 0 | 0 | 0 | 0 | 0 |
| Longest pause, per run (s) | 25.68, 25.77, 26.53 | 26.88, 26.39, 26.26 | 1.32, 1.33, 1.36 | 1.26, 1.30, 1.29 | 26.51, 25.68, 26.50 |
| tok/s per run | 58.10, 57.94, 57.88 | 55.23, 55.14, 55.39 | 54.74, 54.55, 54.57 | 55.78, 55.62, 55.58 | 57.87, 58.06, 58.09 |
| started, commit | 16:53, 37ddcfb | 17:06, 20212eb | 17:23, 8e6d698 | 17:34, 0950f0d | 17:49, 051a065 |
| result | `kv_unified_c16_streams_chunk0` | `kv_unified_c16_unified_chunk0` | `kv_unified_c16_unified_chunk512` | `kv_unified_c16_unified_chunk497` | `kv_unified_c16_streams_chunk0_again` |

TTFT p50 with 8 clients is 1.29 s in one streams result and 1.69 s in the other. As in Phase 5.5 it depends on the order in which the first wave's requests reach the server, and says nothing about the layout.

## Where the time goes

Engine time over a result's three runs and their warm-ups, from the engines' shutdown logs (`python -m bench.chunked_prefill logs`):

| result | plain steps | tokens out | time (s) | steps with a chunk | tokens out | prompt tokens | time (s) | prompts decoded whole: tokens | time (s) | engine time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kv_unified_c8_streams_chunk0` | 2,988 | 20,298 | 361.7 | 0 | 0 | 0 | 0.0 | 113,325 | 207.5 | 569.2 |
| `kv_unified_c8_unified_chunk0` | 2,986 | 20,298 | 365.5 | 0 | 0 | 0 | 0.0 | 113,325 | 212.3 | 577.8 |
| `kv_unified_c8_unified_chunk512` | 2,723 | 18,228 | 330.3 | 329 | 2,220 | 113,325 | 244.7 | 0 | 0.0 | 575.1 |
| `kv_unified_c8_unified_chunk505` | 2,733 | 18,296 | 330.1 | 321 | 2,152 | 113,325 | 233.2 | 0 | 0.0 | 563.3 |
| `kv_unified_c8_streams_chunk0_again` | 2,986 | 20,298 | 360.7 | 0 | 0 | 0 | 0.0 | 113,325 | 206.2 | 566.9 |
| `kv_unified_c16_streams_chunk0` | 1,728 | 20,298 | 156.6 | 0 | 0 | 0 | 0.0 | 113,325 | 206.8 | 363.4 |
| `kv_unified_c16_unified_chunk0` | 1,728 | 20,298 | 164.9 | 0 | 0 | 0 | 0.0 | 113,325 | 215.8 | 380.7 |
| `kv_unified_c16_unified_chunk512` | 1,481 | 16,833 | 137.2 | 285 | 3,615 | 113,325 | 247.9 | 0 | 0.0 | 385.1 |
| `kv_unified_c16_unified_chunk497` | 1,475 | 16,763 | 138.1 | 292 | 3,685 | 113,325 | 240.5 | 0 | 0.0 | 378.6 |
| `kv_unified_c16_streams_chunk0_again` | 1,728 | 20,298 | 156.6 | 0 | 0 | 0 | 0.0 | 113,325 | 206.5 | 363.1 |

- Streams to unified at chunk 0 costs 1.5% of engine time with 8 clients (577.8 against 569.2 s) and 4.8% with 16 (380.7 against 363.4 s), in both the decode steps and the prompts.
- Chunk 512 on top of that: the prompt tokens that took 212.3 s decoded whole take 244.7 s in chunk steps that also emit 2,220 tokens, which as plain steps would have cost about 35 s. So 32 s more for 35 s less with 8 clients: nothing gained. With 16 clients, 32 s more (247.9 against 215.8) for 28 s less: a loss.
- The aligned chunk: 21 s more for 35 s less with 8 clients (563.3 s in all, the only row under streams' 569.2), and 25 s more for 27 s less with 16.

The timing test puts numbers on the single step ([kv_unified_step.md](kv_unified_step.md), medians of 9, ms):

| sequences | step | streams | shared buffer |
|---:|---|---:|---:|
| 8 | chunk 512 alone | 921.8 | 948.2 |
| 8 | chunk 512 + 7 running tokens (519 tokens) | 1058.8, two passes | 1050.3, one pass |
| 8 | chunk 505 + 7 running tokens (512 tokens) | 1051.1, two passes | 974.4, one pass |
| 16 | chunk 512 alone | 913.5 | 1000.2 |
| 16 | chunk 512 + 15 running tokens (527 tokens) | 1031.2, two passes | 1099.8, one pass |
| 16 | chunk 497 + 15 running tokens (512 tokens) | 1022.9, two passes | 1004.1, one pass |

The passes are counted, not inferred: llama.cpp's graph callback is asked once per graph node per pass, and a mixed step asks twice as often as a one-token decode with a stream per sequence and exactly as often with the shared buffer. With `n_ubatch` left at 512 the shared buffer needs two passes for 512 + n tokens as well, which is why the engine raises it.

Against Phase 5.5's chunk 512 with a stream per sequence (2026-12-19, another day, when the streams baseline was 0.8 to 1.0% faster than today's): 36.4 tok/s, short p99 20.1 s and a 256-token median of 53.3 s with 8 clients, 58.4 tok/s, 36.4 s and 55.7 s with 16. The shared buffer with chunk 512 is level with that with 8 clients (36.1, 19.2, 53.4) and worse with 16 (54.6, 37.0, 60.3).

## Correctness

Greedy replies through servers with the shared buffer at chunk 0 and 512, with 8 and 16 slots, against the same request alone on the Phase 5 server (`bench/kv_unified_check.py`, untimed): alone, 16 of 16 identical with the same logits to four decimals; together, 14 of 16 identical, and the two that differ fork where the reference's top two logits are 0.0006 and 0.011 apart. The control (the wrong question's reference) is never closer than 4.3.

That is the result after a fix. As first built, the shared buffer changed 14 of 16 replies, because llama.cpp chooses Phi-4-mini's long-context RoPE factors when one sequence may exceed the model's original context of 4,096 tokens, and with `kv_unified` it takes the whole buffer for one sequence's context. The engine now loads the model so that the choice is made as with a stream per sequence (08bbf1c; NOTES.md, Phase 6 step 3). All benchmark results here are from the fixed server.

## Files

| result | clients | layout | chunk | started | commit | server memory | tok/s per run |
|---|---:|---|---:|---|---|---:|---|
| `kv_unified_c8_streams_chunk0` | 8 | streams | 0 | 15:31 | 77a4d79 | 6.4 GiB | 36.53, 36.48, 36.46 |
| `kv_unified_c8_unified_chunk0` | 8 | unified | 0 | 15:52 | e3ecc39 | 6.4 GiB | 36.13, 35.65, 36.01 |
| `kv_unified_c8_unified_chunk512` | 8 | unified | 512 | 16:07 | 0d05a60 | 6.4 GiB | 36.15, 36.05, 36.14 |
| `kv_unified_c8_unified_chunk505` | 8 | unified | 505 | 16:27 | 87f8cc5 | 6.4 GiB | 36.93, 36.90, 36.84 |
| `kv_unified_c8_streams_chunk0_again` | 8 | streams | 0 | 16:40 | daf9608 | 6.4 GiB | 36.65, 36.64, 36.63 |
| `kv_unified_c16_streams_chunk0` | 16 | streams | 0 | 16:53 | 37ddcfb | 10.4 GiB | 58.10, 57.94, 57.88 |
| `kv_unified_c16_unified_chunk0` | 16 | unified | 0 | 17:06 | 20212eb | 10.4 GiB | 55.23, 55.14, 55.39 |
| `kv_unified_c16_unified_chunk512` | 16 | unified | 512 | 17:23 | 8e6d698 | 10.4 GiB | 54.74, 54.55, 54.57 |
| `kv_unified_c16_unified_chunk497` | 16 | unified | 497 | 17:34 | 0950f0d | 8.8 GiB | 55.78, 55.62, 55.58 |
| `kv_unified_c16_streams_chunk0_again` | 16 | streams | 0 | 17:49 | 051a065 | 10.4 GiB | 57.87, 58.06, 58.09 |

Each has a `.md`, a `.json` with every request, and a `.server.log` with the runner's log and the engine's log lines. Server memory is the server's resident size after its runs; I did not look into the one 8.8 GiB reading. `kv_unified_step.md` and `.json` are the timing test (18:02 to 18:20, the same afternoon, after the benchmarks); `kv_unified_step_run1.log` is the output of its first run at 13:50, whose report was lost to a bug in the report and whose numbers agree with the second run's except where NOTES.md says.

The tables, the gate and the chart are made by `python -m bench.kv_unified report`.
