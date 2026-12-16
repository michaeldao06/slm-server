# Batch-size sweep: batch_sweep_boundary

Kernel-boundary check for Phase 4: batch sizes 3, 9 and 33, next to the sizes of the Phase 4 sweep (batch_sweep.md), in the same context shape and with the same prompts. On AC power. The seven Phase 4 sizes are measured again here so that 3, 9 and 33 can be compared with their neighbours within one session and one power source; batch_sweep.md was measured on battery. Predictions for 3, 9 and 33 were recorded in NOTES.md on 2026-12-16 before this run.

- Date: 2026-12-16T03:05:29-05:00
- Model `phi-4-mini-q4km` in one context: n_ctx 16384, 64 sequences of 256 cells, kv_unified false, flash_attn true, at most 512 tokens per llama_decode()
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: AC Power, battery 80% at the start and 80% at the end
- Commit: 833bc43
- Workload: static batches of 1/2/3/4/8/9/16/32/33/64 sequences; every sequence has its own prompt of exactly 64 tokens and generates 128 tokens, greedy sampling
- 3 runs per batch size, round-robin, after one untimed 8-token run of each

## Results (median of 3 runs)

| batch size | aggregate tok/s | lowest run | highest run | speedup | of linear | tok/s per sequence | step time (ms) | of which sampling (ms) | prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47.7 | 47.6 | 47.8 | 1.00x | 100% | 47.7 | 20.9 | 0.08 | 530 |
| 2 | 65.4 | 65.3 | 65.4 | 1.37x | 69% | 32.7 | 30.6 | 0.15 | 560 |
| 3 | 67.3 | 67.3 | 67.3 | 1.41x | 47% | 22.4 | 44.6 | 0.23 | 568 |
| 4 | 58.3 | 58.3 | 58.3 | 1.22x | 31% | 14.6 | 68.5 | 0.30 | 567 |
| 8 | 59.6 | 59.6 | 59.6 | 1.25x | 16% | 7.4 | 134.1 | 0.60 | 576 |
| 9 | 112.8 | 112.7 | 112.8 | 2.37x | 26% | 12.5 | 79.8 | 0.67 | 572 |
| 16 | 191.3 | 191.3 | 191.5 | 4.01x | 25% | 12.0 | 83.7 | 1.20 | 576 |
| 32 | 345.2 | 345.1 | 345.4 | 7.24x | 23% | 10.8 | 92.8 | 2.41 | 576 |
| 33 | 217.1 | 217.0 | 217.2 | 4.56x | 14% | 6.6 | 152.2 | 2.50 | 575 |
| 64 | 379.5 | 379.0 | 379.6 | 7.96x | 12% | 5.9 | 168.9 | 4.83 | 576 |

![Decode throughput by batch size](batch_sweep_boundary.throughput.svg)

## Runs

| round | batch size | aggregate tok/s | step time, median (ms) | step time, p95 (ms) | prefill (s) | fixed shape held |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 47.8 | 20.9 | 21.3 | 0.12 | True |
| 1 | 2 | 65.4 | 30.6 | 30.7 | 0.23 | True |
| 1 | 3 | 67.3 | 44.5 | 45.0 | 0.34 | True |
| 1 | 4 | 58.3 | 68.5 | 69.3 | 0.45 | True |
| 1 | 8 | 59.6 | 134.1 | 135.3 | 0.89 | True |
| 1 | 9 | 112.7 | 79.9 | 80.6 | 1.01 | True |
| 1 | 16 | 191.5 | 83.7 | 84.6 | 1.78 | True |
| 1 | 32 | 345.4 | 92.8 | 94.7 | 3.59 | True |
| 1 | 33 | 217.2 | 152.1 | 154.1 | 3.67 | True |
| 1 | 64 | 379.6 | 168.9 | 172.8 | 7.11 | True |
| 2 | 1 | 47.7 | 20.9 | 21.7 | 0.12 | True |
| 2 | 2 | 65.4 | 30.6 | 30.9 | 0.23 | True |
| 2 | 3 | 67.3 | 44.6 | 45.3 | 0.34 | True |
| 2 | 4 | 58.3 | 68.5 | 69.2 | 0.45 | True |
| 2 | 8 | 59.6 | 134.2 | 135.5 | 0.89 | True |
| 2 | 9 | 112.8 | 79.8 | 80.5 | 1.01 | True |
| 2 | 16 | 191.3 | 83.7 | 84.9 | 1.78 | True |
| 2 | 32 | 345.2 | 92.8 | 94.9 | 3.56 | True |
| 2 | 33 | 217.0 | 152.2 | 154.2 | 3.68 | True |
| 2 | 64 | 379.0 | 169.3 | 173.1 | 7.11 | True |
| 3 | 1 | 47.6 | 21.0 | 21.6 | 0.12 | True |
| 3 | 2 | 65.3 | 30.6 | 31.0 | 0.23 | True |
| 3 | 3 | 67.3 | 44.6 | 45.2 | 0.34 | True |
| 3 | 4 | 58.3 | 68.5 | 69.4 | 0.45 | True |
| 3 | 8 | 59.6 | 134.1 | 135.1 | 0.89 | True |
| 3 | 9 | 112.8 | 79.8 | 80.6 | 1.01 | True |
| 3 | 16 | 191.3 | 83.7 | 84.8 | 1.78 | True |
| 3 | 32 | 345.1 | 92.9 | 94.7 | 3.55 | True |
| 3 | 33 | 217.1 | 152.2 | 153.9 | 3.67 | True |
| 3 | 64 | 379.5 | 168.9 | 172.6 | 7.11 | True |

## Method

- The first step of a batch evaluates all its prompts and yields each sequence's first token. It is reported as prefill and is not part of the decode numbers.
- Every later step is one `llama_decode()` of one token per sequence, then an argmax over each sequence's logits. Step time is both together; the clock stops after the GPU has finished, because fetching the logits waits for it.
- Aggregate decode tok/s is the number of tokens those steps produced divided by their total time. Tok/s per sequence is that divided by the batch size: what one client would see.
- Speedup is relative to the smallest batch size. `of linear` is the speedup as a share of what scaling in proportion to batch size would give.
- The dashed line in the chart is that proportional scaling.
- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers, not server numbers.
