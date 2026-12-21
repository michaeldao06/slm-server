# Mixed steps by KV layout: kv_unified_step

Phase 6, step 2: is a decode step that carries a prompt chunk one pass with the shared KV buffer and two with a stream per sequence? Before each timed context the runner required AC power and Low Power Mode off, and waited until no test run and no other model server was running and the GPU read at most 10% busy three times; its log is at the end. The prediction is in NOTES.md (2026-12-21, claim 7). This is the second complete run on this model. The first (13:50, commit 65c61b9) lost its report to a bug in the report; its output is kv_unified_step_run1.log. Since then the engine keeps llama.cpp from the long-context RoPE factors under the shared buffer (08bbf1c), which changes what is computed there and not how much.

- Date: 2026-12-21T18:20:16-05:00
- Model `phi-4-mini-q4km`, flash_attn true, contexts of N x 4096 cells, n_batch 512 + N; n_ubatch 512 with per-sequence streams and 512 + N with the shared buffer, as the server sets them
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power, battery 100% at the start and 100% at the end
- Commit: 523d451
- N - 1 running sequences: the first measured requests of `baseline_mix` (seed 42); the joiner is a prompt of 1609 tokens
- 3 rounds; a round times 8 plain steps and, per chunk size, the joiner's first 3 chunks apart and together; every number is the median over all of them

## A step with a prompt chunk against its parts

| N | layout | chunk | tokens in the step | plain step (ms) | chunk alone (ms) | apart: chunk + plain step (ms) | together (ms) | together - chunk alone (ms) | in plain steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | per-sequence streams | 25 | 32 | 129.2 | 70.7 | 199.9 | 207.9 | +137.3 | 1.06 |
| 8 | per-sequence streams | 32 | 39 | 129.2 | 70.7 | 199.9 | 212.8 | +142.1 | 1.10 |
| 8 | per-sequence streams | 121 | 128 | 129.2 | 229.0 | 358.2 | 366.1 | +136.1 | 1.05 |
| 8 | per-sequence streams | 128 | 135 | 129.2 | 230.0 | 359.2 | 366.6 | +136.5 | 1.06 |
| 8 | per-sequence streams | 505 | 512 | 129.2 | 951.7 | 1080.9 | 1051.1 | +134.1 | 1.04 |
| 8 | per-sequence streams | 512 | 519 | 129.2 | 921.8 | 1051.0 | 1058.8 | +170.4 | 1.32 |
| 8 | shared buffer | 25 | 32 | 129.6 | 87.4 | 217.1 | 112.1 | +24.7 | 0.19 |
| 8 | shared buffer | 32 | 39 | 129.6 | 71.7 | 201.4 | 181.8 | +110.0 | 0.85 |
| 8 | shared buffer | 121 | 128 | 129.6 | 254.9 | 384.5 | 272.7 | +17.4 | 0.13 |
| 8 | shared buffer | 128 | 135 | 129.6 | 235.7 | 365.3 | 339.2 | +103.3 | 0.80 |
| 8 | shared buffer | 505 | 512 | 129.6 | 946.8 | 1076.4 | 974.4 | +17.2 | 0.13 |
| 8 | shared buffer | 512 | 519 | 129.6 | 948.2 | 1077.9 | 1050.3 | +105.3 | 0.81 |
| 16 | per-sequence streams | 17 | 32 | 96.1 | 74.1 | 170.1 | 170.7 | +96.2 | 1.00 |
| 16 | per-sequence streams | 32 | 47 | 96.1 | 71.4 | 167.4 | 170.7 | +99.8 | 1.04 |
| 16 | per-sequence streams | 113 | 128 | 96.1 | 230.8 | 326.9 | 340.2 | +107.3 | 1.12 |
| 16 | per-sequence streams | 128 | 143 | 96.1 | 229.8 | 325.8 | 330.5 | +100.2 | 1.04 |
| 16 | per-sequence streams | 497 | 512 | 96.1 | 916.1 | 1012.2 | 1022.9 | +100.6 | 1.05 |
| 16 | per-sequence streams | 512 | 527 | 96.1 | 913.5 | 1009.5 | 1031.2 | +103.1 | 1.07 |
| 16 | shared buffer | 17 | 32 | 97.2 | 83.9 | 181.1 | 104.1 | +19.9 | 0.21 |
| 16 | shared buffer | 32 | 47 | 97.2 | 73.1 | 170.4 | 187.4 | +115.0 | 1.18 |
| 16 | shared buffer | 113 | 128 | 97.2 | 283.5 | 380.7 | 266.8 | -16.0 | -0.16 |
| 16 | shared buffer | 128 | 143 | 97.2 | 237.2 | 334.4 | 364.2 | +125.5 | 1.29 |
| 16 | shared buffer | 497 | 512 | 97.2 | 1034.2 | 1131.4 | 1004.1 | -60.3 | -0.62 |
| 16 | shared buffer | 512 | 527 | 97.2 | 1000.2 | 1097.4 | 1099.8 | +118.5 | 1.22 |

## Passes per llama_decode(), counted

| N | layout | graph nodes asked for one token | one token | plain step | chunk 25 alone | chunk 25 with the running tokens | chunk 32 alone | chunk 32 with the running tokens | chunk 121 alone | chunk 121 with the running tokens | chunk 128 alone | chunk 128 with the running tokens | chunk 505 alone | chunk 505 with the running tokens | chunk 512 alone | chunk 512 with the running tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | per-sequence streams | 998 | 1.00 | 1.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 |
| 8 | shared buffer | 934 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 8 | shared buffer, n_ubatch 512 | 934 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.00 |

| N | layout | graph nodes asked for one token | one token | plain step | chunk 17 alone | chunk 17 with the running tokens | chunk 32 alone | chunk 32 with the running tokens | chunk 113 alone | chunk 113 with the running tokens | chunk 128 alone | chunk 128 with the running tokens | chunk 497 alone | chunk 497 with the running tokens | chunk 512 alone | chunk 512 with the running tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | per-sequence streams | 998 | 1.00 | 1.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 | 1.00 | 2.00 |
| 16 | shared buffer | 934 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 16 | shared buffer, n_ubatch 512 | 934 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 2.00 |

## A gap in the seq ids, and closing it

| N | layout | sequences left | step with the gap (ms) | step after closing it (ms) | the move() call (ms) | first step after the move (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 8 | per-sequence streams | 6 | 97.3 | 99.9 | 0.37 | 116.1 |
| 8 | shared buffer | 6 | 100.6 | 99.2 | 0.20 | 101.4 |
| 16 | per-sequence streams | 14 | 259.8 | 95.4 | 0.37 | 120.0 |
| 16 | shared buffer | 14 | 95.4 | 95.6 | 0.81 | 100.4 |

## Method

- `together - chunk alone` is taken chunk by chunk (first with first, and so on) and then the median, because a chunk costs more the more of its prompt is already in the context. `in plain steps` divides it by the plain step of the N - 1 running sequences: about 1 means the running tokens cost a pass of their own, well under 1 that they rode on the chunk's pass.
- Passes are counted in a second context of the same shape, created with llama.cpp's `cb_eval`. The graph scheduler asks that callback once per graph node of each pass; the callback only counts. A `llama_decode()` of one token is one pass, so the table gives every count as a multiple of it. A pass whose graph has a few nodes more or fewer than the one-token graph shows as a multiple slightly off a whole number.
- A move is `llama_memory_seq_cp()` to the free id and `llama_memory_seq_rm()` of the old one, as `BatchedLlama.move()` does it. With per-sequence streams the copy of the stream is made inside the next `llama_decode()`.
- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers.

## The runner's log

```text
18:01:20 waiting: GPU [98, 6, 8]% busy
18:02:12 N 8, per-sequence streams: quiet, GPU [7, 8, 0]% busy
18:04:34 N 8, per-sequence streams, chunk 25: alone 70.7 ms, together 207.9 ms, plain step 129.2 ms
18:04:34 N 8, per-sequence streams, chunk 32: alone 70.7 ms, together 212.8 ms, plain step 129.2 ms
18:04:34 N 8, per-sequence streams, chunk 121: alone 229.0 ms, together 366.1 ms, plain step 129.2 ms
18:04:34 N 8, per-sequence streams, chunk 128: alone 230.0 ms, together 366.6 ms, plain step 129.2 ms
18:04:34 N 8, per-sequence streams, chunk 505: alone 951.7 ms, together 1051.1 ms, plain step 129.2 ms
18:04:34 N 8, per-sequence streams, chunk 512: alone 921.8 ms, together 1058.8 ms, plain step 129.2 ms
18:04:53 N 8, per-sequence streams: passes {'unit_asks': 998, 'one token': 1.0, 'plain step': 1.0, 'chunk 25 alone': 1.0, 'chunk 25 with the running tokens': 2.0, 'chunk 32 alone': 1.0, 'chunk 32 with the running tokens': 2.0, 'chunk 121 alone': 1.0, 'chunk 121 with the running tokens': 2.0, 'chunk 128 alone': 1.0, 'chunk 128 with the running tokens': 2.0, 'chunk 505 alone': 1.0, 'chunk 505 with the running tokens': 2.0, 'chunk 512 alone': 1.0, 'chunk 512 with the running tokens': 2.0}
18:04:56 waiting: GPU [100, 8, 6]% busy
18:05:48 N 8, shared buffer: quiet, GPU [7, 6, 4]% busy
18:08:04 N 8, shared buffer, chunk 25: alone 87.4 ms, together 112.1 ms, plain step 129.6 ms
18:08:04 N 8, shared buffer, chunk 32: alone 71.7 ms, together 181.8 ms, plain step 129.6 ms
18:08:04 N 8, shared buffer, chunk 121: alone 254.9 ms, together 272.7 ms, plain step 129.6 ms
18:08:04 N 8, shared buffer, chunk 128: alone 235.7 ms, together 339.2 ms, plain step 129.6 ms
18:08:04 N 8, shared buffer, chunk 505: alone 946.8 ms, together 974.4 ms, plain step 129.6 ms
18:08:04 N 8, shared buffer, chunk 512: alone 948.2 ms, together 1050.3 ms, plain step 129.6 ms
18:08:23 N 8, shared buffer: passes {'unit_asks': 934, 'one token': 1.0, 'plain step': 1.0, 'chunk 25 alone': 1.0, 'chunk 25 with the running tokens': 1.0, 'chunk 32 alone': 1.0, 'chunk 32 with the running tokens': 1.0, 'chunk 121 alone': 1.0, 'chunk 121 with the running tokens': 1.0, 'chunk 128 alone': 1.0, 'chunk 128 with the running tokens': 1.0, 'chunk 505 alone': 1.0, 'chunk 505 with the running tokens': 1.0, 'chunk 512 alone': 1.0, 'chunk 512 with the running tokens': 1.0}
18:08:42 N 8, shared buffer, n_ubatch 512: passes {'unit_asks': 934, 'one token': 1.0, 'plain step': 1.0, 'chunk 25 alone': 1.0, 'chunk 25 with the running tokens': 1.0, 'chunk 32 alone': 1.0, 'chunk 32 with the running tokens': 1.0, 'chunk 121 alone': 1.0, 'chunk 121 with the running tokens': 1.0, 'chunk 128 alone': 1.0, 'chunk 128 with the running tokens': 1.0, 'chunk 505 alone': 1.0, 'chunk 505 with the running tokens': 1.0, 'chunk 512 alone': 1.0, 'chunk 512 with the running tokens': 2.0}
18:09:19 N 16, per-sequence streams: quiet, GPU [6, 9, 7]% busy
18:13:28 N 16, per-sequence streams, chunk 17: alone 74.1 ms, together 170.7 ms, plain step 96.1 ms
18:13:28 N 16, per-sequence streams, chunk 32: alone 71.4 ms, together 170.7 ms, plain step 96.1 ms
18:13:28 N 16, per-sequence streams, chunk 113: alone 230.8 ms, together 340.2 ms, plain step 96.1 ms
18:13:28 N 16, per-sequence streams, chunk 128: alone 229.8 ms, together 330.5 ms, plain step 96.1 ms
18:13:28 N 16, per-sequence streams, chunk 497: alone 916.1 ms, together 1022.9 ms, plain step 96.1 ms
18:13:28 N 16, per-sequence streams, chunk 512: alone 913.5 ms, together 1031.2 ms, plain step 96.1 ms
18:13:59 N 16, per-sequence streams: passes {'unit_asks': 998, 'one token': 1.0, 'plain step': 1.0, 'chunk 17 alone': 1.0, 'chunk 17 with the running tokens': 2.0, 'chunk 32 alone': 1.0, 'chunk 32 with the running tokens': 2.0, 'chunk 113 alone': 1.0, 'chunk 113 with the running tokens': 2.0, 'chunk 128 alone': 1.0, 'chunk 128 with the running tokens': 2.0, 'chunk 497 alone': 1.0, 'chunk 497 with the running tokens': 2.0, 'chunk 512 alone': 1.0, 'chunk 512 with the running tokens': 2.0}
18:14:02 waiting: GPU [99, 0, 4]% busy
18:14:54 N 16, shared buffer: quiet, GPU [9, 0, 4]% busy
18:19:12 N 16, shared buffer, chunk 17: alone 83.9 ms, together 104.1 ms, plain step 97.2 ms
18:19:12 N 16, shared buffer, chunk 32: alone 73.1 ms, together 187.4 ms, plain step 97.2 ms
18:19:12 N 16, shared buffer, chunk 113: alone 283.5 ms, together 266.8 ms, plain step 97.2 ms
18:19:12 N 16, shared buffer, chunk 128: alone 237.2 ms, together 364.2 ms, plain step 97.2 ms
18:19:12 N 16, shared buffer, chunk 497: alone 1034.2 ms, together 1004.1 ms, plain step 97.2 ms
18:19:12 N 16, shared buffer, chunk 512: alone 1000.2 ms, together 1099.8 ms, plain step 97.2 ms
18:19:44 N 16, shared buffer: passes {'unit_asks': 934, 'one token': 1.0, 'plain step': 1.0, 'chunk 17 alone': 1.0, 'chunk 17 with the running tokens': 1.0, 'chunk 32 alone': 1.0, 'chunk 32 with the running tokens': 1.0, 'chunk 113 alone': 1.0, 'chunk 113 with the running tokens': 1.0, 'chunk 128 alone': 1.0, 'chunk 128 with the running tokens': 1.0, 'chunk 497 alone': 1.0, 'chunk 497 with the running tokens': 1.0, 'chunk 512 alone': 1.0, 'chunk 512 with the running tokens': 1.0}
18:20:16 N 16, shared buffer, n_ubatch 512: passes {'unit_asks': 934, 'one token': 1.0, 'plain step': 1.0, 'chunk 17 alone': 1.0, 'chunk 17 with the running tokens': 1.0, 'chunk 32 alone': 1.0, 'chunk 32 with the running tokens': 1.0, 'chunk 113 alone': 1.0, 'chunk 113 with the running tokens': 1.0, 'chunk 128 alone': 1.0, 'chunk 128 with the running tokens': 1.0, 'chunk 497 alone': 1.0, 'chunk 497 with the running tokens': 1.0, 'chunk 512 alone': 1.0, 'chunk 512 with the running tokens': 2.0}
```
