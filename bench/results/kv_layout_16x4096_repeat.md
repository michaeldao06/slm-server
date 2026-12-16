# KV layout: kv_layout_16x4096_repeat

First half of a paired memory control: the replay at 16 sequences x 4096 cells again, to be compared with kv_layout_16x2048_repeat run directly after it. Preflight at 06:01: AC power (battery 80%, not charging), Low Power Mode off, no other model process, GPU 0 to 4% busy with no model loaded.

- Date: 2026-12-16T06:07:57-05:00
- Model `phi-4-mini-q4km`, flash_attn true, a context of N sequences x 4096 cells in either layout
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power, battery 80% at the start and 80% at the end
- Commit: 5f5f3f4
- Prompts: the first N measured requests of `baseline_mix` (seed 42), 62-1609 tokens; the joiner is 1606 tokens
- Arrangements: 0 rounds per context; every number is the median over the rounds of the median of 16 decode steps, greedy
- Replay: the first 48 measured requests, once per policy

## Replay of the standard workload

| N | policy | tok/s | total (s) | prefill (s) | prefill tok/s | decode (s) | decode steps | mean step (ms) | steps in several passes | their mean (ms) | moves | ms per move |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | slot ids | 55.9 | 120.8 | 64.3 | 555 | 56.6 | 545 | 103.8 | 205 | 126.9 | 0 |  |
| 16 | consecutive ids | 59.2 | 114.0 | 64.1 | 556 | 49.9 | 545 | 91.6 | 2 | 177.0 | 30 | 11.3 |
| 16 | shared buffer | 57.0 | 118.5 | 65.9 | 541 | 52.6 | 545 | 96.6 | 0 |  | 0 |  |

Median step time by the number of sequences in the step (counts that make up at least 3% of a replay's steps):

| N | policy | sequences | steps | median step (ms) |
|---|---:|---:|---:|---:|
| 16 | slot ids | 1 | 33 | 21.0 |
| 16 | slot ids | 4 | 62 | 74.1 |
| 16 | slot ids | 5 | 32 | 96.7 |
| 16 | slot ids | 8 | 31 | 147.0 |
| 16 | slot ids | 14 | 32 | 180.8 |
| 16 | slot ids | 15 | 39 | 162.2 |
| 16 | slot ids | 16 | 301 | 97.0 |
| 16 | consecutive ids | 1 | 33 | 20.9 |
| 16 | consecutive ids | 4 | 62 | 69.7 |
| 16 | consecutive ids | 5 | 32 | 94.6 |
| 16 | consecutive ids | 8 | 31 | 139.4 |
| 16 | consecutive ids | 14 | 32 | 92.1 |
| 16 | consecutive ids | 15 | 39 | 94.0 |
| 16 | consecutive ids | 16 | 301 | 96.6 |
| 16 | shared buffer | 1 | 33 | 23.4 |
| 16 | shared buffer | 4 | 62 | 74.0 |
| 16 | shared buffer | 5 | 32 | 99.8 |
| 16 | shared buffer | 8 | 31 | 145.6 |
| 16 | shared buffer | 14 | 32 | 102.5 |
| 16 | shared buffer | 15 | 39 | 103.1 |
| 16 | shared buffer | 16 | 301 | 102.4 |

## Method

- `passes` is how many sequences each pass over the model computes: with per-sequence streams, one pass per run of consecutive seq ids; with the shared buffer, always one.
- `fill tok/s` is prefilling the N prompts one after another into an empty context; `joiner tok/s` is prefilling one long prompt while the other sequences keep their cells.
- A move is `llama_memory_seq_cp()` to the free id, then dropping the old id. Among the arrangements, `ms per move` is the step that carries the copies minus a compacted step, divided by the number of moves. In the replay it is what the steps that carried moves took beyond the median one-pass step of as many sequences without a move, per move.
- Replay `tok/s` is the requests' output tokens over prefill time plus decode step time. The first token of a request comes out of its prefill, so a request of max_tokens M takes part in M - 1 decode steps.
- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers.
