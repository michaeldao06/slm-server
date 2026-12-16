# KV layout: kv_layout_16x2048

Memory control for bench/results/kv_layout.md: the same replay at 16 sequences with SLM_N_CTX=2048, half the KV cache. Preflight at 04:24: AC power (battery 80%, not charging), Low Power Mode off, no other model process. The GPU was not idle: sampled between runs it read 2 to 39% busy, from the display and from WindowServer, VS Code, Chrome and Activity Monitor, none of them part of this run.

- Date: 2026-12-16T04:30:18-05:00
- Model `phi-4-mini-q4km`, flash_attn true, a context of N sequences x 2048 cells in either layout
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power, battery 80% at the start and 80% at the end
- Commit: 466811a
- Prompts: the first N measured requests of `baseline_mix` (seed 42), 62-1609 tokens; the joiner is 1606 tokens
- Arrangements: 0 rounds per context; every number is the median over the rounds of the median of 16 decode steps, greedy
- Replay: the first 48 measured requests, once per policy

## Replay of the standard workload

| N | policy | tok/s | total (s) | prefill (s) | prefill tok/s | decode (s) | decode steps | mean step (ms) | steps in several passes | their mean (ms) | moves | ms per move |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | slot ids | 55.5 | 121.8 | 65.0 | 548 | 56.8 | 545 | 104.2 | 205 | 126.8 | 0 |  |
| 16 | consecutive ids | 58.2 | 116.0 | 65.0 | 548 | 50.9 | 545 | 93.5 | 2 | 183.2 | 30 | 6.0 |
| 16 | shared buffer | 55.4 | 121.9 | 68.3 | 522 | 53.6 | 545 | 98.3 | 0 |  | 0 |  |

Median step time by the number of sequences in the step (counts that make up at least 3% of a replay's steps):

| N | policy | sequences | steps | median step (ms) |
|---|---:|---:|---:|---:|
| 16 | slot ids | 1 | 33 | 21.0 |
| 16 | slot ids | 4 | 62 | 74.2 |
| 16 | slot ids | 5 | 32 | 96.7 |
| 16 | slot ids | 8 | 31 | 146.7 |
| 16 | slot ids | 14 | 32 | 180.7 |
| 16 | slot ids | 15 | 39 | 162.1 |
| 16 | slot ids | 16 | 301 | 97.0 |
| 16 | consecutive ids | 1 | 33 | 21.1 |
| 16 | consecutive ids | 4 | 62 | 70.1 |
| 16 | consecutive ids | 5 | 32 | 95.3 |
| 16 | consecutive ids | 8 | 31 | 140.2 |
| 16 | consecutive ids | 14 | 32 | 93.0 |
| 16 | consecutive ids | 15 | 39 | 94.6 |
| 16 | consecutive ids | 16 | 301 | 98.0 |
| 16 | shared buffer | 1 | 33 | 23.4 |
| 16 | shared buffer | 4 | 62 | 74.2 |
| 16 | shared buffer | 5 | 32 | 99.9 |
| 16 | shared buffer | 8 | 31 | 145.6 |
| 16 | shared buffer | 14 | 32 | 102.1 |
| 16 | shared buffer | 15 | 39 | 102.5 |
| 16 | shared buffer | 16 | 301 | 104.7 |

## Method

- `passes` is how many sequences each pass over the model computes: with per-sequence streams, one pass per run of consecutive seq ids; with the shared buffer, always one.
- `fill tok/s` is prefilling the N prompts one after another into an empty context; `joiner tok/s` is prefilling one long prompt while the other sequences keep their cells.
- A move is `llama_memory_seq_cp()` to the free id, then dropping the old id. Among the arrangements, `ms per move` is the step that carries the copies minus a compacted step, divided by the number of moves. In the replay it is what the steps that carried moves took beyond the median one-pass step of as many sequences without a move, per move.
- Replay `tok/s` is the requests' output tokens over prefill time plus decode step time. The first token of a request comes out of its prefill, so a request of max_tokens M takes part in M - 1 decode steps.
- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers.
