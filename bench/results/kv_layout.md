# KV layout: kv_layout

Phase 5, step 2: what a gap in the running seq ids costs, and what each remedy costs. Preflight at 03:46: AC power (battery 80%, not charging), Low Power Mode off, no thermal warning, GPU 3% busy, no other model process.

- Date: 2026-12-16T04:09:26-05:00
- Model `phi-4-mini-q4km`, flash_attn true, a context of N sequences x 4096 cells in either layout
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power, battery 80% at the start and 80% at the end
- Commit: ad9ef49
- Prompts: the first N measured requests of `baseline_mix` (seed 42), 62-1609 tokens; the joiner is 1606 tokens
- Arrangements: 3 rounds per context; every number is the median over the rounds of the median of 16 decode steps, greedy
- Replay: the first 48 measured requests, once per policy

## Decode step time by arrangement

| N | layout | arrangement | active | passes | step (ms) | rounds (ms) | ms per sequence | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | per-sequence streams | full | 8 | 8 | 140.8 | 140.6-140.9 | 17.6 | 56.8 |
| 8 | per-sequence streams | one hole | 7 | 4 + 3 | 119.0 | 119.0-119.2 | 17.0 | 58.8 |
| 8 | per-sequence streams | a third gone | 5 | 1 + 2 + 2 | 86.0 | 85.9-86.0 | 17.2 | 58.2 |
| 8 | per-sequence streams | compacted | 5 | 5 | 96.1 | 96.0-96.1 | 19.2 | 52.0 |
| 8 | per-sequence streams | with the joiner | 6 | 6 | 98.7 | 98.6-98.9 | 16.5 | 60.8 |
| 8 | per-sequence streams | refilled | 8 | 8 | 142.3 | 142.1-142.8 | 17.8 | 56.2 |
| 8 | shared buffer | full | 8 | 8 | 140.2 | 140.0-140.3 | 17.5 | 57.1 |
| 8 | shared buffer | one hole | 7 | 7 | 129.0 | 128.9-129.0 | 18.4 | 54.3 |
| 8 | shared buffer | a third gone | 5 | 5 | 95.9 | 95.7-95.9 | 19.2 | 52.1 |
| 8 | shared buffer | with the joiner | 6 | 6 | 98.3 | 98.2-98.5 | 16.4 | 61.0 |
| 8 | shared buffer | refilled | 8 | 8 | 142.0 | 141.8-142.1 | 17.8 | 56.3 |
| 16 | per-sequence streams | full | 16 | 16 | 97.4 | 97.3-97.5 | 6.1 | 164.3 |
| 16 | per-sequence streams | one hole | 15 | 7 + 8 | 271.2 | 271.0-271.9 | 18.1 | 55.3 |
| 16 | per-sequence streams | a third gone | 11 | 1 + 2 + 2 + 2 + 2 + 2 | 183.8 | 183.8-184.2 | 16.7 | 59.8 |
| 16 | per-sequence streams | compacted | 11 | 11 | 91.6 | 91.6-91.7 | 8.3 | 120.0 |
| 16 | per-sequence streams | with the joiner | 12 | 12 | 94.2 | 94.1-94.2 | 7.8 | 127.4 |
| 16 | per-sequence streams | refilled | 16 | 16 | 99.8 | 99.8-99.9 | 6.2 | 160.3 |
| 16 | shared buffer | full | 16 | 16 | 97.8 | 97.6-97.8 | 6.1 | 163.6 |
| 16 | shared buffer | one hole | 15 | 15 | 97.5 | 97.3-97.6 | 6.5 | 153.8 |
| 16 | shared buffer | a third gone | 11 | 11 | 93.2 | 93.1-93.4 | 8.5 | 118.1 |
| 16 | shared buffer | with the joiner | 12 | 12 | 95.6 | 95.5-95.8 | 8.0 | 125.5 |
| 16 | shared buffer | refilled | 16 | 16 | 102.4 | 102.3-102.4 | 6.4 | 156.3 |

## Prefill and moves

| N | layout | fill tok/s | joiner tok/s | moves | step with the moves (ms) | ms per move |
|---|---:|---:|---:|---:|---:|---:|
| 8 | per-sequence streams | 557 | 552 | 2 | 119.0 | 11.5 |
| 8 | shared buffer | 556 | 548 |  |  |  |
| 16 | per-sequence streams | 558 | 554 | 4 | 138.6 | 11.7 |
| 16 | shared buffer | 552 | 543 |  |  |  |

## Replay of the standard workload

| N | policy | tok/s | total (s) | prefill (s) | prefill tok/s | decode (s) | decode steps | mean step (ms) | steps in several passes | their mean (ms) | moves | ms per move |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | slot ids | 37.0 | 182.3 | 64.1 | 556 | 118.3 | 965 | 122.5 | 132 | 69.4 | 0 |  |
| 8 | consecutive ids | 37.0 | 182.3 | 64.0 | 557 | 118.3 | 965 | 122.6 | 6 | 93.8 | 30 | 12.2 |
| 8 | shared buffer | 36.6 | 184.5 | 65.5 | 544 | 119.0 | 965 | 123.3 | 0 |  | 0 |  |
| 16 | slot ids | 56.1 | 120.3 | 64.0 | 557 | 56.3 | 545 | 103.3 | 205 | 126.2 | 0 |  |
| 16 | consecutive ids | 59.3 | 113.9 | 64.0 | 557 | 49.9 | 545 | 91.6 | 2 | 177.4 | 30 | 11.8 |
| 16 | shared buffer | 57.0 | 118.4 | 65.9 | 541 | 52.5 | 545 | 96.4 | 0 |  | 0 |  |

Median step time by the number of sequences in the step (counts that make up at least 3% of a replay's steps):

| N | policy | sequences | steps | median step (ms) |
|---|---:|---:|---:|---:|
| 8 | slot ids | 1 | 66 | 20.9 |
| 8 | slot ids | 2 | 62 | 42.6 |
| 8 | slot ids | 5 | 38 | 78.0 |
| 8 | slot ids | 8 | 756 | 140.4 |
| 8 | consecutive ids | 1 | 66 | 21.0 |
| 8 | consecutive ids | 2 | 62 | 31.1 |
| 8 | consecutive ids | 5 | 38 | 94.4 |
| 8 | consecutive ids | 8 | 756 | 140.4 |
| 8 | shared buffer | 1 | 66 | 21.8 |
| 8 | shared buffer | 2 | 62 | 31.9 |
| 8 | shared buffer | 5 | 38 | 94.7 |
| 8 | shared buffer | 8 | 756 | 141.5 |
| 16 | slot ids | 1 | 33 | 21.0 |
| 16 | slot ids | 4 | 62 | 74.0 |
| 16 | slot ids | 5 | 32 | 96.2 |
| 16 | slot ids | 8 | 31 | 146.2 |
| 16 | slot ids | 14 | 32 | 180.1 |
| 16 | slot ids | 15 | 39 | 161.5 |
| 16 | slot ids | 16 | 301 | 96.5 |
| 16 | consecutive ids | 1 | 33 | 20.9 |
| 16 | consecutive ids | 4 | 62 | 69.8 |
| 16 | consecutive ids | 5 | 32 | 94.9 |
| 16 | consecutive ids | 8 | 31 | 139.6 |
| 16 | consecutive ids | 14 | 32 | 92.4 |
| 16 | consecutive ids | 15 | 39 | 94.2 |
| 16 | consecutive ids | 16 | 301 | 96.4 |
| 16 | shared buffer | 1 | 33 | 23.3 |
| 16 | shared buffer | 4 | 62 | 73.9 |
| 16 | shared buffer | 5 | 32 | 99.8 |
| 16 | shared buffer | 8 | 31 | 145.5 |
| 16 | shared buffer | 14 | 32 | 101.7 |
| 16 | shared buffer | 15 | 39 | 102.0 |
| 16 | shared buffer | 16 | 301 | 102.4 |

## Method

- `passes` is how many sequences each pass over the model computes: with per-sequence streams, one pass per run of consecutive seq ids; with the shared buffer, always one.
- `fill tok/s` is prefilling the N prompts one after another into an empty context; `joiner tok/s` is prefilling one long prompt while the other sequences keep their cells.
- A move is `llama_memory_seq_cp()` to the free id, then dropping the old id. Among the arrangements, `ms per move` is the step that carries the copies minus a compacted step, divided by the number of moves. In the replay it is what the steps that carried moves took beyond the median one-pass step of as many sequences without a move, per move.
- Replay `tok/s` is the requests' output tokens over prefill time plus decode step time. The first token of a request comes out of its prefill, so a request of max_tokens M takes part in M - 1 decode steps.
- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers.
