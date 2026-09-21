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
