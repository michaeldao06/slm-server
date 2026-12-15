# NOTES

Convention: predictions get written BEFORE running the experiment, and never edited afterward. Measured numbers go next to them, however embarrassing. This file is the honest record the README gets built from.

## 2026-09-21 — Phase 0: bandwidth ceiling prediction

Theory: decode is memory-bandwidth-bound, so `ceiling ≈ bandwidth / model bytes`.
Hardware: M3 Pro, ~150 GB/s unified memory bandwidth (Apple spec).

| model | file size | ceiling (150/size) | predicted measured | measured TTFT | measured decode tok/s |
|---|---|---|---|---|---|
| Phi-4-mini Q4_K_M | 2.49 GB | ~60 tok/s | 35–50 tok/s | 291 ms | 34.5 |
| Qwen3-0.6B Q8_0 | 0.81 GB | ~185 tok/s | 90–150 tok/s | | |

Why measured should land under the ceiling: KV-cache reads add memory traffic on top of the weights, attention math isn't free, the Python wrapper adds per-token overhead, and macOS doesn't hand one process the full spec bandwidth.

Findings (Phi-4-mini Q4_K_M): measured 34.5 tok/s is 57% of the ~60 tok/s ceiling, landing 0.5 under the predicted 35–50 band. llama.cpp's internal counter reported 34.9 tok/s, corroborating the Python measurement within ~1% (the gap is wrapper overhead). The same run showed prefill at 119.9 tok/s vs decode at 34.9, a 3.4x asymmetry. KV cache = 512 MiB for a 4096-token context, i.e. ~128 KB per token.

Open questions:

- [x] Did all layers actually offload to Metal? Yes: `offloaded 33/33 layers to GPU`
- [ ] Plugged in vs. battery — does decode tok/s change?
- [ ] How far under the ceiling did we land, and does the gap look like overhead or like a wrong assumption?
- [ ] flash_attn showed as disabled in the context config — does flash_attn=True in the Llama() constructor move decode tok/s? Test in Phase 3 harness.

## 2026-12-15 — Environment change: Python 3.9.6 -> 3.14.8

The Phase 0 venv was Apple's CLT Python 3.9.6; PLAN.md locks 3.12+. Rebuilt `.venv` on Python 3.14.8 (miniconda interpreter), llama-cpp-python pinned to 0.3.35 and rebuilt from source with Metal (Apple clang 21.0.0, macOS 26.6.2). Old venv kept untracked as `.venv-py39` for the comparison below.

Re-check: `phase0_hello.py` on Phi-4-mini Q4_K_M, n_ctx 4096, 33/33 layers on Metal, flash_attn disabled. On battery, low power mode off. Runs in the order executed:

| run | venv | TTFT | decode tok/s (script) | decode tok/s (llama.cpp counter) |
|---|---|---|---|---|
| 1 | new 3.14 | 255 ms | 44.2 | 44.8 |
| 2 | old 3.9 | 124 ms | 43.7 | 44.3 |
| 3 | new 3.14 | 126 ms | 44.5 | 45.0 |
| 4 | old 3.9 | 124 ms | 44.7 | 45.1 |
| 5 | new 3.14 | 124 ms | 44.7 | 45.2 |

Findings: decode did NOT land near the 34.5 tok/s recorded on 2026-09-21; it is ~44.5 tok/s today, about 29% higher. The Python/rebuild change is not the cause: the untouched 3.9 venv measures the same ~44 tok/s in back-to-back runs, so old and new environments are equivalent within run-to-run noise (~1 tok/s). The September-to-December gap is unexplained. The power state, thermal state, and background load of the September run were not recorded, and macOS has been updated since; none of these was tested. Run 1's higher TTFT (255 ms vs ~125 ms) is the first run after the rebuild, with the model file cold in the page cache; prefill on the 34-token prompt was 134 tok/s in run 1 and ~275 tok/s in runs 2-5.

Consequence for Phase 3: baseline numbers are comparable to today's ~44.5 tok/s single-stream figure, not to the September 34.5.

Open questions:

- [ ] Why was the 2026-09-21 run 34.5 tok/s when the same venv measures ~44 today? Candidates, all untested: power/thermal state, background load, macOS version.
