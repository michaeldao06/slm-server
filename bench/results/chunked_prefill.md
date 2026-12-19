# Phase 5.5: chunked prefill in the continuous engine

Chunked prefill does not make the long requests faster. With 8 clients a 256-token request takes 53.3 to 53.6 s at the median at every chunk size, against 53.0 s with prompts decoded whole (chunk 0, the Phase 5 behaviour, re-measured tonight). With 16 clients it takes 55.7 s at chunk 512 and 56.1 s at chunk 256 against 56.3 s, and 60.2 s at chunk 128.

It costs throughput (0.2 to 7%, more with smaller chunks) and the short requests' p99 gets worse at every chunk size: 20.1 to 20.9 s against 17.3 s with 8 clients, 36.4 to 45.7 s against 29.6 s with 16.

![Throughput, median time to first token, p99 latency of the short requests and median latency of the 256-token requests, for chunk 0, 128, 256 and 512 and a repeat of chunk 0, with 8 and with 16 clients](chunked_prefill.svg)

What chunking changes is who waits. With chunk 0 every running request stands still while joiners' prompts are decoded: about 12 s at the start of an 8-client run and about 25 s with 16 clients, where the rest of the first wave is admitted in one step behind the first request. With a chunk, running requests get a token in every step, and a step that carries a chunk takes 0.3 s (chunk 128), 0.5 s (256) or 0.8 s (512) on average. The requests still in the queue pay for that: the last request of the first wave gets its first token after 15.6 s instead of 12.7 s (8 clients, chunk 256). The total work is the same plus one extra pass over the model per chunk.

The gate suggested in the brief, "long requests faster than Phase 5 continuous, with TTFT p50 and short p99 within 10% of Phase 5's", is not met at any chunk size: where the long requests are faster at all (16 clients, by 0.3% and 1.2%) the short p99 is 34% and 23% worse. The proposal for what to gate on instead is in NOTES.md; the gate is not closed.

## Setup

- Workload: `bench/scenarios/baseline_mix.json` (8 clients) and `baseline_mix_c16.json` (16 clients), unchanged from Phase 5: closed loop, 48 measured requests after 2 warm-up, seed 42, streaming, temperature 0.7, prompts of about 63/537/1,600 tokens crossed with max_tokens 32/128/256. Every request in every run ended with finish_reason "length", so every run produced the same 6,752 output tokens.
- Server: Phi-4-mini Q4_K_M on Metal, `SLM_SCHEDULER=continuous`, `SLM_MAX_SEQS` equal to the number of clients, `SLM_PREFILL_CHUNK` 0, 128, 256 or 512. Server code is commit 48c6923 in every result; the commits in the table differ only by result files. With chunk 0 a joiner's whole prompt is decoded on admission while the others pause. With a chunk, each step is one `llama_decode` of one token per running request plus up to that many prompt tokens, handed out first come first served, and a request's first token comes from the step that carries the last of its prompt.
- Each result is 3 runs against a server started fresh for it; headline numbers are the per-metric medians of the 3 runs, and the short-request and by-length rows pool the requests of all 3 runs, as in Phase 5. Short requests are those with max_tokens 32.
- Measured with `bench/chunked_prefill.py`, which starts the server and calls loadgen's `run_once`. Before the server starts and before each of the 3 runs it requires AC power (battery 100%, charged), Low Power Mode off, no `pytest`, `uvicorn` or `python -m server` process other than its own server, and three GPU readings of at most 10% busy; it read 0 to 5% each time. It watches for such processes during a run and saw none. 0 errors in all 33 runs.
- Order: 8 clients at chunk 0, 128, 256, 512, then 16 clients the same, then chunk 0 again for each client count as a check on drift over the 90 minutes. `chunked_c8_chunk0_loadgen` is a control measured with the `bench.loadgen` command line instead of the runner (see "How much is noise").

| result | clients | chunk | started | commit | server memory | tok/s per run |
|---|---:|---:|---|---|---:|---|
| `chunked_c8_chunk0` | 8 | 0 | 2026-12-19 01:38 | 09e9e71 | 6.5 GiB | 36.70, 36.78, 36.77 |
| `chunked_c8_chunk128` | 8 | 128 | 01:48 | a39282f | 6.5 GiB | 35.27, 35.27, 35.26 |
| `chunked_c8_chunk256` | 8 | 256 | 01:59 | 7794053 | 6.5 GiB | 35.97, 35.99, 35.97 |
| `chunked_c8_chunk512` | 8 | 512 | 02:10 | 21f5a14 | 6.5 GiB | 36.37, 36.37, 36.36 |
| `chunked_c16_chunk0` | 16 | 0 | 02:21 | 84a3931 | 10.4 GiB | 58.54, 58.44, 58.59 |
| `chunked_c16_chunk128` | 16 | 128 | 02:28 | 300801f | 10.4 GiB | 54.59, 54.56, 54.59 |
| `chunked_c16_chunk256` | 16 | 256 | 02:35 | 9a7cbb0 | 10.4 GiB | 56.89, 57.35, 57.08 |
| `chunked_c16_chunk512` | 16 | 512 | 02:43 | 4b66211 | 10.4 GiB | 58.45, 58.55, 58.44 |
| `chunked_c8_chunk0_again` | 8 | 0 | 02:50 | dda378b | 6.5 GiB | 36.80, 36.85, 36.80 |
| `chunked_c16_chunk0_again` | 16 | 0 | 03:00 | 57dd1ab | 10.5 GiB | 58.62, 58.60, 58.75 |
| `chunked_c8_chunk0_loadgen` | 8 | 0 | 03:10 | 8dc9940 + the chart, untracked | not read | 36.76, 36.79, 36.81 |

## Results: 8 clients, the standard scenario

| metric | chunk 0 | chunk 128 | chunk 256 | chunk 512 | chunk 0, repeated |
|---|---:|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 36.8 | 35.3 | 36.0 | 36.4 | 36.8 |
| TTFT p50 (s) | 1.26 | 3.24 | 1.60 | 1.45 | 1.21 |
| TTFT mean (s) | 2.61 | 3.77 | 2.94 | 2.82 | 2.55 |
| TTFT p99 (s) | 11.36 | 16.13 | 13.99 | 12.66 | 11.31 |
| Latency p50 (s) | 28.21 | 28.40 | 27.28 | 27.22 | 28.17 |
| Latency p99 (s) | 65.53 | 71.91 | 69.62 | 67.65 | 65.36 |
| Short requests: latency p50 (s) | 8.59 | 9.33 | 8.45 | 8.30 | 8.59 |
| Short requests: latency p99 (s) | 17.31 | 20.52 | 20.87 | 20.11 | 17.07 |
| 128-token requests: latency p50 (s) | 28.38 | 29.96 | 28.12 | 28.06 | 28.20 |
| 256-token requests: latency p50 (s) | 53.00 | 53.55 | 53.49 | 53.34 | 52.98 |
| 256-token requests: latency p99 (s) | 65.90 | 75.14 | 71.83 | 69.14 | 65.41 |
| Wall time of a run (s) | 183.6 | 191.4 | 187.7 | 185.7 | 183.5 |
| Errors | 0 | 0 | 0 | 0 | 0 |

## Results: 16 clients

| metric | chunk 0 | chunk 128 | chunk 256 | chunk 512 | chunk 0, repeated |
|---|---:|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 58.5 | 54.6 | 57.1 | 58.4 | 58.6 |
| TTFT p50 (s) | 3.65 | 5.32 | 3.88 | 3.53 | 3.65 |
| TTFT mean (s) | 5.77 | 8.33 | 6.40 | 5.80 | 5.74 |
| TTFT p99 (s) | 25.05 | 35.98 | 30.82 | 27.94 | 25.04 |
| Latency p50 (s) | 32.72 | 38.47 | 36.30 | 34.72 | 32.72 |
| Latency p99 (s) | 78.90 | 87.23 | 83.17 | 83.17 | 78.81 |
| Short requests: latency p50 (s) | 11.46 | 10.99 | 8.70 | 8.15 | 11.46 |
| Short requests: latency p99 (s) | 29.58 | 45.70 | 39.54 | 36.42 | 29.57 |
| 128-token requests: latency p50 (s) | 32.73 | 35.64 | 32.99 | 32.34 | 32.79 |
| 256-token requests: latency p50 (s) | 56.33 | 60.22 | 56.14 | 55.65 | 56.35 |
| 256-token requests: latency p99 (s) | 79.03 | 92.38 | 85.44 | 85.14 | 78.84 |
| Wall time of a run (s) | 115.3 | 123.7 | 118.3 | 115.5 | 115.2 |
| Errors | 0 | 0 | 0 | 0 | 0 |

With 16 clients the median short request is faster with chunks of 256 and 512 (8.7 and 8.2 s against 11.5 s) while the p99 is slower. Both come from the same change: see "Why the short requests' p99 gets worse".

## How much is noise

Throughput and latency repeat closely. The two chunk-0 results of each client count, 70 and 40 minutes apart, agree to 0.2% on throughput, 0.04% on the 256-token median and 0.3% on latency p99; the short p99 with 8 clients differs by 1.4% (17.31 and 17.07 s). The three runs inside a result agree to 0.3% on throughput except `chunked_c16_chunk256` (0.8%). So the differences between chunk sizes in the latency and throughput rows are not noise, including the small ones: 0.6 to 1.0% slower long requests with 8 clients, 1.2% faster at chunk 512 with 16.

**TTFT p50 is the exception, and it should not be compared with Phase 5's file at the 10% level.** The first 8 (or 16) requests of a run start within a millisecond of each other, the engine serves them in the order they reach it, and that order is a race between connection setup and tokenizing that the harness does not control. With 48 requests a run, the order of that first wave moves the median:

| chunk 0, 8 clients | TTFT p50 per run (s) | first served | place of request 1 (1,608 tokens) among the 8 |
|---|---|---|---|
| `phase5_c8_continuous` (2026-12-16) | 1.68, 1.69, 1.68 | request 3 (63 tokens), 3, request 0 (542 tokens) | 6th, 6th, 6th |
| `chunked_c8_chunk0` | 1.27, 1.26, 1.21 | 0, 0, 0 | 2nd, 2nd, 4th |
| `chunked_c8_chunk0_again` | 1.26, 1.21, 1.21 | 0, 0, 0 | 2nd, 3rd, 3rd |
| `chunked_c8_chunk0_loadgen` (control) | 1.21, 1.97, 1.26 | 0, 0, 0 | 3rd, 3rd, 2nd |

In Phase 5's session the long prompt of request 1 was served after every shorter one; tonight it is served second to fourth in all nine chunk-0 runs, and each place ahead of a shorter prompt adds its 2.9 s of prefill to that prompt's wait.

The control answers whether my runner caused the difference from Phase 5: it did not. Measured with the `bench.loadgen` command line as Phase 5 was, the same server gives the same throughput (36.8 tok/s) and latencies (256-token median 52.95 s), tonight's order and not Phase 5's, and a TTFT p50 that ranges from 1.21 to 1.97 s over three runs of one server. What differs between the two sessions, I do not know.

Two figures that do not depend on the order of the first wave, for the requests that start after it (40 of 48 with 8 clients, 32 of 48 with 16; median of the 3 runs):

| TTFT after the first wave (s) | Phase 5 file | chunk 0 | chunk 0, repeated | chunk 128 | chunk 256 | chunk 512 |
|---|---:|---:|---:|---:|---:|---:|
| 8 clients: mean | 1.98 | 1.91 | 1.90 | 2.89 | 2.06 | 1.95 |
| 8 clients: p50 | 1.21 | 1.21 | 1.21 | 1.84 | 1.53 | 1.37 |
| 16 clients: mean | 2.79 | 2.78 | 2.81 | 4.68 | 2.69 | 2.22 |
| 16 clients: p50 | 2.27 | 3.01 | 3.01 | 3.56 | 2.01 | 1.42 |

The mean reproduces Phase 5 to 4% with 8 clients and 1% with 16. The 16-client p50 does not (2.27 against 3.01 s), because with 16 clients requests keep finishing and being replaced in groups of up to 8, so the same race recurs through the run. Of the TTFT figures, I would trust the means and the within-tonight comparison, and read chunk 128 as clearly worse, chunk 256 as about equal after the first wave, and chunk 512 as equal with 8 clients and better with 16.

And for the first wave itself, the time until its last request has a first token (median of 3 runs):

| last first token of the first wave (s) | chunk 0 | chunk 128 | chunk 256 | chunk 512 |
|---|---:|---:|---:|---:|
| 8 clients | 12.7 | 18.3 | 15.6 | 14.1 |
| 16 clients | 26.4 | 38.1 | 32.7 | 29.2 |

## Against Phase 5's recorded numbers

Chunk 0 tonight against the Phase 5 files of 2026-12-16 (`phase5_c8_continuous`, `phase5_c16_continuous`):

| metric | 8 clients: Phase 5 | tonight | 16 clients: Phase 5 | tonight |
|---|---:|---:|---:|---:|
| Aggregate throughput (tok/s) | 36.7 | 36.8 | 58.4 | 58.5 |
| TTFT p50 (s) | 1.68 | 1.26 | 3.13 | 3.65 |
| TTFT mean (s) | 2.48 | 2.61 | 5.44 | 5.77 |
| Short requests: latency p99 (s) | 17.09 | 17.31 | 29.65 | 29.58 |
| 256-token requests: latency p50 (s) | 53.07 | 53.00 | 56.57 | 56.33 |
| Latency p99 (s) | 65.49 | 65.53 | 79.02 | 78.90 |

Everything but TTFT reproduces to within 1.3%, so the chunk-0 path is still Phase 5's and either column serves as the baseline for latency and throughput.

## What the server logs say

Each result keeps its engine's log lines in `<result>.server.log`; `python -m bench.chunked_prefill logs <result>...` totals them. Time inside `llama_decode` and sampling, summed over the 3 runs:

| result | steps without a chunk | time (s) | steps with a chunk | tokens out in them | time (s) | prompts decoded whole (s) | engine time (s) | against chunk 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 clients, chunk 0 | 2,990 | 359.8 | 0 | 0 | 0.0 | 205.5 | 565.3 | |
| chunk 128 | 2,301 | 261.2 | 939 | 5,718 | 328.7 | 0.0 | 589.8 | +4.3% |
| chunk 256 | 2,587 | 302.5 | 529 | 3,411 | 275.4 | 0.0 | 577.8 | +2.2% |
| chunk 512 | 2,734 | 325.0 | 320 | 2,128 | 246.2 | 0.0 | 571.2 | +1.0% |
| 16 clients, chunk 0 | 1,731 | 154.8 | 0 | 0 | 0.0 | 205.4 | 360.2 | |
| chunk 128 | 1,152 | 87.9 | 909 | 10,270 | 298.7 | 0.0 | 386.6 | +7.3% |
| chunk 256 | 1,357 | 114.4 | 491 | 5,919 | 255.0 | 0.0 | 369.4 | +2.6% |
| chunk 512 | 1,485 | 127.8 | 284 | 3,579 | 232.9 | 0.0 | 360.7 | +0.1% |

- The same 113,325 prompt tokens and 20,298 output tokens go through the model in every configuration (3 runs with their warm-up requests). Decoded whole, the prompts take 205.5 s (551 tokens/s).
- Chunking adds engine time in proportion to the number of steps that carry a chunk: 18 to 29 ms per such step in five of the six comparisons, which is about the cost of a one-token step (22 ms). That fits the two passes llama.cpp makes for a mixed step. The exception is chunk 512 with 16 clients, where the extra is 2 ms per step; I have no explanation for that one.
- The throughput loss follows from it: 4.1%, 2.2% and 1.1% with 8 clients, 6.7%, 2.5% and 0.2% with 16.
- A step that carries a full chunk takes 231 to 427 ms at chunk 128, 449 to 616 ms at 256 and 881 to 1,062 ms at 512 on average, depending on how many requests are running. The logs hold means per step kind, not the longest step.
- How long running requests stand still under chunk 0 is read off the admission lines: with 8 clients the step that admits the other 7 requests of the first wave takes about 12 s, with 16 clients the step that admits 15 takes about 25 s, and later in the run a step that admits 5 at once takes about 7 s.

## Why the short requests' p99 gets worse

The p99 of the short requests is set by the first wave in every configuration. Under chunk 0 the first wave's prompts are decoded back to back, then all of its requests generate together at full step rate, so its 32-token requests all end in the same step: 17.3 s with 8 clients, 29.6 s with 16.

With a chunk, requests at the front of the queue start generating while the prompts behind them are still going in, so every chunk step also carries their tokens and the queue moves more slowly: with 16 clients and chunk 256 (first run of each result) the last request of the first wave, a 1,609-token prompt asking for 32 tokens, gets its first token at 32.8 s instead of 26.4 s. Its 32 tokens then take 6.8 s instead of 3.1 s, because the requests that finished ahead of it have been replaced and their prompts are now going in beside it. It ends at 39.6 s; the first wave's 63-token short request ends at 23.6 s instead of 29.6 s.

That is the trade in one request each: under chunk 0 a request waits for the prompts admitted with it, under chunking for the tokens of everyone admitted before it. The median short request gains with 16 clients (8.2 to 8.7 s against 11.5 s at chunk 256 and 512) and the slowest loses.

## Against the predictions

The predictions were written before any code (NOTES.md, "Phase 5.5 (chunked prefill): predictions"); the scorecard is in NOTES.md. In short: right that the long requests would not get faster, that throughput would fall by about 1, 2 and 4% at 512, 256 and 128 with 8 clients, and that the short p99 would get much worse with 16 clients; wrong that the short p99 would hold within 15% with 8 clients (it is 16 to 21% worse, and I had chunk 128 improving it), and too optimistic about chunk 128 with 16 clients on every metric.

## Not measured

- The gap between tokens as a client sees it. loadgen records time to first token and total latency per request, so the benefit chunking is for, no long pause in a running stream, shows here only through the engine logs.
- How fast a disconnect during a prefill frees its slot on Phi-4-mini. The behaviour is covered by tests (`test_disconnect_during_a_chunked_prefill_frees_the_slot_and_the_neighbour_keeps_going`, `test_a_request_cancelled_part_way_through_a_chunked_prefill_frees_its_slot_at_the_next_step`), not timed on the real model.
- Any workload other than this one, where every client starts at the same instant. A workload with staggered arrivals would have no first wave, and the first wave decides the short p99 here.
- A single-pass mixed step (`kv_unified`), which would remove the per-chunk overhead if it works with per-request KV streams.
