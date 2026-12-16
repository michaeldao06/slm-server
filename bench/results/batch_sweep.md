# Batch-size sweep: batch_sweep

Phase 4 batch-size sweep, extended to 32 and 64 sequences to find the plateau. Run on battery at Michael's decision: the charger was not connected and Low Power Mode was off. Why that is acceptable: the Phase 3 check on this laptop found no difference between power sources, single-stream decode at a median of 43.7 tok/s plugged in against 44.5 tok/s on battery (NOTES.md, 2026-12-15, "Plugged in vs. battery"). Both predictions were recorded in NOTES.md before this run, and the same 64 prompts were first compared batched against alone at every batch size (NOTES.md, 2026-12-16).

- Date: 2026-12-16T02:09:58-05:00
- Model `phi-4-mini-q4km` in one context: n_ctx 16384, 64 sequences of 256 cells, kv_unified false, flash_attn true, at most 512 tokens per llama_decode()
- Machine: macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.14.8, power: Battery Power, battery 80% at the start and 75% at the end
- Commit: 49bfbb1 + uncommitted changes
- Workload: static batches of 1/2/4/8/16/32/64 sequences; every sequence has its own prompt of exactly 64 tokens and generates 128 tokens, greedy sampling
- 3 runs per batch size, round-robin, after one untimed 8-token run of each

## Results (median of 3 runs)

| batch size | aggregate tok/s | lowest run | highest run | speedup | of linear | tok/s per sequence | step time (ms) | of which sampling (ms) | prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48.0 | 47.8 | 48.1 | 1.00x | 100% | 48.0 | 20.8 | 0.08 | 531 |
| 2 | 65.4 | 65.3 | 65.5 | 1.36x | 68% | 32.7 | 30.6 | 0.15 | 560 |
| 4 | 58.4 | 58.3 | 58.5 | 1.22x | 30% | 14.6 | 68.5 | 0.30 | 569 |
| 8 | 59.7 | 59.7 | 59.7 | 1.24x | 16% | 7.5 | 134.1 | 0.60 | 578 |
| 16 | 191.6 | 191.6 | 191.6 | 3.99x | 25% | 12.0 | 83.7 | 1.19 | 577 |
| 32 | 345.5 | 345.5 | 345.7 | 7.20x | 22% | 10.8 | 92.2 | 2.40 | 578 |
| 64 | 380.0 | 379.9 | 380.1 | 7.92x | 12% | 5.9 | 167.4 | 4.82 | 578 |

![Decode throughput by batch size](batch_sweep.throughput.svg)

## Runs

| round | batch size | aggregate tok/s | step time, median (ms) | step time, p95 (ms) | prefill (s) | fixed shape held |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 48.0 | 20.8 | 20.9 | 0.12 | True |
| 1 | 2 | 65.3 | 30.6 | 30.7 | 0.23 | True |
| 1 | 4 | 58.4 | 68.5 | 68.8 | 0.45 | True |
| 1 | 8 | 59.7 | 134.1 | 134.6 | 0.89 | True |
| 1 | 16 | 191.6 | 83.7 | 84.4 | 1.77 | True |
| 1 | 32 | 345.7 | 92.2 | 94.5 | 3.55 | True |
| 1 | 64 | 380.1 | 167.3 | 172.4 | 7.09 | True |
| 2 | 1 | 48.1 | 20.8 | 20.9 | 0.12 | True |
| 2 | 2 | 65.4 | 30.6 | 30.7 | 0.23 | True |
| 2 | 4 | 58.5 | 68.3 | 68.6 | 0.45 | True |
| 2 | 8 | 59.7 | 134.0 | 134.6 | 0.89 | True |
| 2 | 16 | 191.6 | 83.7 | 84.8 | 1.77 | True |
| 2 | 32 | 345.5 | 92.2 | 94.5 | 3.55 | True |
| 2 | 64 | 379.9 | 167.6 | 172.3 | 7.09 | True |
| 3 | 1 | 47.8 | 20.9 | 21.0 | 0.12 | True |
| 3 | 2 | 65.5 | 30.6 | 30.9 | 0.23 | True |
| 3 | 4 | 58.3 | 68.6 | 68.8 | 0.45 | True |
| 3 | 8 | 59.7 | 134.1 | 134.6 | 0.89 | True |
| 3 | 16 | 191.6 | 83.4 | 84.5 | 1.77 | True |
| 3 | 32 | 345.5 | 92.4 | 94.8 | 3.55 | True |
| 3 | 64 | 380.0 | 167.4 | 172.4 | 7.09 | True |

## Method

- The first step of a batch evaluates all its prompts and yields each sequence's first token. It is reported as prefill and is not part of the decode numbers.
- Every later step is one `llama_decode()` of one token per sequence, then an argmax over each sequence's logits. Step time is both together; the clock stops after the GPU has finished, because fetching the logits waits for it.
- Aggregate decode tok/s is the number of tokens those steps produced divided by their total time. Tok/s per sequence is that divided by the batch size: what one client would see.
- Speedup is relative to the smallest batch size. `of linear` is the speedup as a share of what scaling in proportion to batch size would give.
- The dashed line in the chart is that proportional scaling.
- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers, not server numbers.

## Addendum, 2026-12-16: batch sizes 3, 9 and 33

Everything above is the Phase 4 run, on battery, unchanged. These three sizes sit at the points where the Metal backend changes how it does the weight matmuls: 3 is the last size on the matrix-vector kernel, 9 the first on the matrix-matrix kernel, and 33 the first that needs a second block of 32 columns. They were measured in a second run, `batch_sweep_boundary.md`: the same context shape and the same prompts, on AC power, median of 3 runs, with the seven sizes above measured again beside them.

| batch size | aggregate tok/s | step time (ms) | its neighbour in the same run | predicted before the run (NOTES.md) |
|---|---:|---:|---|---:|
| 3 | 67.3 | 44.6 | 4: 58.3 tok/s, 68.5 ms | ≈ 75 |
| 9 | 112.8 | 79.8 | 8: 59.6 tok/s, 134.1 ms | ≈ 110 |
| 33 | 217.1 | 152.2 | 32: 345.2 tok/s, 92.8 ms | ≈ 220 |

- Nine sequences take 40% less time per step than eight and give 1.89 times the throughput.
- Thirty-three take 64% more time per step than thirty-two and give 0.63 times the throughput.
- Three are faster than four or eight, but 10% short of the estimate.
- AC against battery: the seven repeated sizes are within 0.7% of the table above. The largest difference is at batch size 1, 47.7 against 48.0 tok/s.
