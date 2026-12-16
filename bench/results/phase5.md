# Phase 5: sequential, static and continuous batching on one mixed workload

On the standard scenario (`baseline_mix`, 8 clients) continuous batching finishes the short requests in 17.1 s at p99 where static batching takes 36.6 s, at the same throughput to within 1% (36.7 against 37.1 tok/s). Time to first token falls from 31.7 s (sequential) and 14.1 s (static) to 1.7 s at the median. With 16 clients continuous is also 35% faster than static (58.4 against 43.3 tok/s) and still halves the short requests' p99 (29.7 against 60.7 s).

![Aggregate throughput, p99 latency of the short requests and median time to first token, by mode, for 8 and for 16 clients](phase5.money.svg)

The gate of Phase 5 reads "continuous beats static on short-request latency at equal throughput on the standard scenario". Short-request latency: 17.09 against 36.65 s at p99, 8.59 against 21.14 s at p50. Throughput: continuous is 1.0% behind static, and the difference is real, since the three runs of each mode agree to within 0.02 tok/s. Whether 1% counts as equal is for the reader of the gate to decide; where it comes from is in "What the server logs say".

## Setup

- Workload: `bench/scenarios/baseline_mix.json`, unchanged: closed loop, 8 clients, 48 measured requests after 2 warm-up, seed 42, streaming, temperature 0.7, prompts of 50/500/1500 words (about 63/537/1,600 tokens) crossed with max_tokens 32/128/256. `bench/scenarios/baseline_mix_c16.json` is the same file with 16 clients: the same 48 requests in the same order. Every request in every run ended with finish_reason "length", so every run produced the same 6,752 output tokens.
- Server: Phi-4-mini Q4_K_M, all layers on Metal, flash_attn on, 4096 tokens per request in every mode. `SLM_SCHEDULER=sequential` is the engine of Phases 1 to 3. `static` and `continuous` are the Phase 5 engine with `SLM_MAX_SEQS` slots (8 for 8 clients, 16 for 16): one `llama_decode` per step over all running requests, FCFS admission, a joiner's prompt prefilled while the others pause, per-sequence KV streams with the running requests kept on consecutive seq ids. Static admits only into an empty batch and has no batching window; continuous admits and retires at every step.
- Headline numbers are the per-metric medians of a result's 3 runs. The short-request rows and the by-length tables pool the requests of all 3 runs, as the loadgen reports do; short requests are those with max_tokens 32.
- Each result is 3 runs against a server started fresh for it, on AC power (battery 80% throughout), Low Power Mode off, no other model process, GPU 0 to 3% busy before each start.
- The sequential row for 8 clients is the recorded baseline (`flash_attn.md`, 2026-12-15, laptop in normal use). It was not run again. The sequential server's throughput does not depend on the number of clients, and tonight's 16-client run of it gives 32.1 tok/s against the 31.5 recorded, so about 2% of any difference from the 8-client sequential row is the day, not the mode.

| result | mode, clients | started | commit | server memory | tok/s per run |
|---|---|---|---|---:|---|
| `flash_attn` | sequential, 8 | 2026-12-15 19:14 | 3c9b895 + uncommitted changes | | 31.7, 31.5, 31.2 |
| `phase5_c8_static` | static, 8 | 2026-12-16 06:25 | e511004 | 6.5 GiB | 37.1, 37.1, 37.1 |
| `phase5_c8_continuous` | continuous, 8 | 06:35 | 97fb9fc | 6.6 GiB | 36.7, 36.7, 36.7 |
| `phase5_c16_sequential` | sequential, 16 | 06:45 | 5664d78 | 3.1 GiB | 32.1, 32.1, 32.2 |
| `phase5_c16_static` | static, 16 | 06:56 | 96962d7 | 10.4 GiB | 43.3, 43.3, 40.8 |
| `phase5_c16_continuous` | continuous, 16 | 07:05 | 52f651c | 10.4 GiB | 58.4, 58.4, 58.5 |

## Results: 8 clients, the standard scenario

| metric | sequential | static | continuous |
|---|---:|---:|---:|
| Aggregate throughput (tok/s) | 31.5 | 37.1 | 36.7 |
| TTFT p50 (s) | 31.68 | 14.13 | 1.68 |
| TTFT p99 (s) | 42.47 | 31.18 | 11.34 |
| Latency p50 (s) | 34.51 | 27.84 | 28.23 |
| Latency p99 (s) | 46.27 | 47.38 | 65.49 |
| Short requests: TTFT p50 (s) | 30.98 | 15.90 | 2.04 |
| Short requests: latency p50 (s) | 31.68 | 21.14 | 8.59 |
| Short requests: latency p99 (s) | 41.30 | 36.65 | 17.09 |
| Per-request decode tok/s, p50 | 45.6 | 9.2 | 5.1 |
| Mean latency, all requests (s) | 33.71 | 28.96 | 29.87 |
| Wall time of a run (s) | 214.3 | 182.0 | 183.8 |
| Errors | 0 | 0 | 0 |

Latency by requested length, p50 / p99 in seconds, all 3 runs pooled:

| max_tokens | sequential | static | continuous |
|---|---:|---:|---:|
| 32 | 31.68 / 41.30 | 21.14 / 36.65 | 8.59 / 17.09 |
| 128 | 39.61 / 46.01 | 26.68 / 38.69 | 28.23 / 36.64 |
| 256 | 36.38 / 46.84 | 33.24 / 47.39 | 53.07 / 65.55 |

Continuous does not make the work cheaper, it reorders who waits. A 32-token request is done in a quarter of the sequential time; a 256-token request takes half as long again (53 s against 36 s), because it decodes at one token per 141 ms step and stands still during every other request's prefill. Mean latency is about the same in both batched modes (29.9 and 29.0 s).

## Results: 16 clients

| metric | sequential | static | continuous |
|---|---:|---:|---:|
| Aggregate throughput (tok/s) | 32.1 | 43.3 | 58.4 |
| TTFT p50 (s) | 63.55 | 22.44 | 3.13 |
| TTFT p99 (s) | 84.55 | 47.76 | 25.13 |
| Latency p50 (s) | 66.49 | 46.96 | 32.96 |
| Latency p99 (s) | 87.31 | 75.24 | 79.02 |
| Short requests: TTFT p50 (s) | 69.13 | 26.51 | 3.05 |
| Short requests: latency p50 (s) | 69.82 | 35.53 | 11.50 |
| Short requests: latency p99 (s) | 85.30 | 60.75 | 29.65 |
| Per-request decode tok/s, p50 | 46.5 | 5.6 | 4.8 |
| Mean latency, all requests (s) | 60.79 | 47.54 | 35.46 |
| Wall time of a run (s) | 210.3 | 156.0 | 115.6 |
| Errors | 0 | 0 | 0 |

| max_tokens | sequential | static | continuous |
|---|---:|---:|---:|
| 32 | 69.82 / 85.30 | 35.53 / 60.75 | 11.50 / 29.65 |
| 128 | 64.82 / 87.29 | 43.17 / 71.57 | 33.00 / 46.23 |
| 256 | 68.08 / 88.87 | 54.71 / 88.56 | 56.57 / 79.05 |

Continuous is ahead on every row of the first table except latency p99 over all requests (79.0 against 75.2 s), and the long requests are again where it gives ground: their median is 56.6 s against static's 54.7 s.

## What the server logs say

The engine logs every admission and, at shutdown, its decode steps by the number of sequences in the step. Totals over a server's life: 3 runs of 48 requests and 6 warm-up requests, 20,448 output tokens and 113,325 prompt tokens each.

| server | decode steps | sequences per step, mean | decode time (s) | tok/s while decoding | prefill time (s) | prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|
| static, 8 slots | 5,888 | 3.45 | 354.7 | 57.2 | 205.8 | 551 |
| continuous, 8 slots | 2,987 | 6.80 | 359.8 | 56.4 | 205.7 | 551 |
| static, 16 slots | 3,408 | 5.96 | 285.2 | 71.2 | 205.9 | 550 |
| continuous, 16 slots | 1,729 | 11.74 | 154.8 | 131.1 | 205.7 | 551 |

Step time by the number of sequences in the step (the mean includes sampling; from the static servers, and from the 16-slot continuous server for 14 and 16):

| sequences in the step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| step (ms) | 21.3 | 32.0 | 47.1 | 71.8 | 96.1 | 99.1 | 127.3 | 141.5 | 87.2 | 93.0 | 94.4 | 98.1 |
| tok/s | 46.9 | 62.5 | 63.7 | 55.7 | 52.0 | 60.5 | 55.0 | 56.5 | 114.7 | 129.0 | 148.3 | 163.1 |

- **Why throughput is equal at 8 clients.** From 2 to 8 sequences a step yields 52 to 64 tok/s whatever the batch size: these are the matrix-vector kernel (1 to 3 tokens a pass) and the small-batch kernel (4 to 8) measured in Phase 4. Continuous spends 77% of its steps with all 8 slots running, static only 2%, and it buys nothing: half the steps, each twice as long. Prefill is the same 205.7 s in both. The 1% that continuous loses is decode time, 359.8 against 354.7 s: a static batch that drains passes through 2 and 3 sequences (62.5 and 63.7 tok/s), a full batch of 8 gives 56.7 (141.1 ms a step on the continuous server).
- **Why continuous wins at 16.** Above 8 sequences the matrix-matrix kernel takes over and a step of 16 costs less than a step of 8. Continuous has 16 running in 53% of its steps (163 tok/s); static drains out of that regime at once, 82% of its steps have 8 or fewer.
- **Static batches are smaller than the slot count.** With 8 slots the batches of a run are 8, 5, 4, 6, 4, 7, 5, 5 and 4 requests, the same in all three runs. When a batch ends, the clients whose requests ended in its last step have not sent their next request yet, so they miss the next batch and wait for the one after. With 16 slots: 16, 12, 10, 10 in two runs. In the third the opening burst split into a batch of 2 and the rest (2, 15, 12, 11, 8), which is the run that came out at 40.8 tok/s instead of 43.3: without a batching window, static depends on how arrivals fall around an admission.
- **Continuous admits within one step.** The server-side queue wait is 0.13 s at the median (one decode step) and at most 1.3 s; 122 of 150 requests with 8 slots and 111 of 150 with 16 joined a batch that was already running.
- **Prefill is the larger half at 16.** Continuous with 16 slots spends 205.7 s on prefill and 154.8 s on decode. A request costs 1.37 s of prefill in every mode.
- **The opening burst sets continuous's p99.** All clients send their first request at once, and the burst's prompts are prefilled one after another before the first shared step: the last first token comes after 12.7 s with 8 clients and 26.5 s with 16. The short requests of the burst take 17.1 and 29.6 s, which are the p99s above. After the burst, short requests take 8.6 s at the median and 11.5 s at most with 8 clients (7.4 and 13.3 s with 16). Under static the same later requests take 24.4 s at the median and up to 36.65 s (35.5 to 37.1 s and up to 60.75 s with 16).

## Against the predictions

Both were written to `NOTES.md` before the first run.

Michael's, claim by claim:

| claim | measured |
|---|---|
| 8 clients: continuous cuts TTFT p50 from 31.7 s to about 2 to 4 s | 1.68 s, just under the range |
| aggregate throughput barely moves, about 35 tok/s against 31.5 | 36.7 tok/s, 5% above the estimate |
| 8 running sequences cost about 17 ms per sequence per step | 141.1 ms for 8: 17.6 ms |
| about 1.4 s of prefill against 2.5 s of decode per request | 1.37 s and 2.40 s |
| per-request decode falls from about 45 to about 7 tok/s | 45.6 to 5.1: 7.1 tok/s is one token per step, and other requests' prefills take the rest |
| mean latency stays about 30 s | 29.87 s (33.71 s sequential) |
| static is worse than continuous on short-request latency | 36.65 against 17.09 s at p99, 21.14 against 8.59 s at p50 |
| 16 clients: continuous reaches about 55 to 60 tok/s on the matrix-matrix kernel | 58.4 tok/s; a step of 16 takes 98 ms against 141 ms for 8 |
| prefill then caps throughput near 80 tok/s | not tested: no run had more than 16 sequences. Prefill alone caps this workload at 104 tok/s (64.7 s for a run's prompts); 16 sequences always running would give 64, and 80 needs decode at about 340 tok/s, which the Phase 4 sweep saw at 32 sequences |

Claude's, from a paper model of the engine loop (predicted / measured):

| run | tok/s | TTFT p50 (s) | short requests: latency p50 (s) | short requests: latency p99 (s) | per-request decode tok/s, p50 |
|---|---:|---:|---:|---:|---:|
| 8 clients, static | 36 / 37.1 | 15 / 14.13 | 21 / 21.14 | 37 / 36.65 | 10 / 9.2 |
| 8 clients, continuous | 36 / 36.7 | 2.1 / 1.68 | 8.7 / 8.59 | 17 / 17.09 | 5 / 5.1 |
| 16 clients, sequential | 32 / 32.1 | 64 / 63.55 | 67 / 69.82 | 78 / 85.30 | 45 / 46.5 |
| 16 clients, static | 41 / 43.3 | 25 / 22.44 | 33 / 35.53 | 64 / 60.75 | 6 / 5.6 |
| 16 clients, continuous | 56 / 58.4 | 4.1 / 3.13 | 12 / 11.50 | 30 / 29.65 | 5 / 4.8 |

Throughput is 0 to 6% above the model in every run: it charged 1 ms for every sampled token and the logs show about 0.1 ms. TTFT under continuous is 20 to 25% better than modelled. Right: equal throughput at 8 clients (predicted within 2%, measured 1%), continuous a third faster at 16 (35%), the short requests' p99 halved and set by the opening burst, long requests paying (latency p99 65.5 s predicted 66). Wrong: static's first batch is not a single request. The opening burst went in as one batch in five of the six static runs (all three with 8 clients, two of three with 16); in the sixth the first batch was two requests.

## Caveats

- One workload, one machine, a closed loop. Every client sends its next request the moment the last one ends, and all of them start together. That opening burst alone sets continuous's short-request p99 here; arrivals spread over time were not measured.
- Prefill pauses the batch. That is the Phase 5 design ("pause-the-world prefill first"), and it is what long requests pay for: under continuous with 8 clients the 256-token requests take 53 s at the median against 33 s under static. Chunked prefill remains a stretch goal.
- Static mode here is the same engine loop that only admits into an empty batch. A static server with a batching window or a fixed batch size would form fuller batches and could behave differently.
- Replies are sampled at temperature 0.7, and a request in a batch can leave its solo reply at a near-tie (NOTES, Phase 5 step 3), so the modes do not produce the same text. They do produce the same number of tokens.
- 16 slots of 4096 tokens hold 8 GiB of KV cache. With the server loaded, free memory fell from 74 to 78% to 11%, the pressure level went from 1 to 2 (warning), and 47 to 60 MB were swapped out during each 16-slot result. Step and prefill times did not move (a step of 16 takes 98 to 100 ms, prefill 550 tok/s), but other programs on the machine pay for it.
- The 8-client sequential numbers are a day older than the rest and about 2% low for it (see Setup).

## Files

`phase5.money.svg` is written by `python -m bench.compare` from the six result files named in the Setup table; each has its own report (`<name>.md`) and raw data (`<name>.json`).
