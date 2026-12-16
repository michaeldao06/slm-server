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

## 2026-12-15 — Phase 3 predictions (written before any Phase 3 measurement)

Written by Claude before running the experiments, per the convention at the top of this file.

1. **Plugged in vs. battery** (`phase0_hello.py`, Phi-4-mini). Battery today: 43.7–44.7 tok/s decode. Prediction: plugged in lands in the same band, within 1 tok/s. Low power mode was off on battery, and I know of no GPU throttling on battery in that state.

2. **Prefill tok/s by prompt length.** Priors already seen today, so this is not a blind prediction: ~275 tok/s on a 34-token prompt (warm), and a 3,230-token prompt whose prefill finished within 6.1 s (at least ~530 tok/s). Prediction: throughput rises with length while per-call overhead amortizes and the 512-token batches fill, then flattens or dips as attention over a longer KV cache costs more.

   | prompt tokens | predicted prefill tok/s |
   |---|---|
   | ~50 | 250–350 |
   | ~500 | 450–600 |
   | ~1500 | 480–600 |
   | ~3000 | 430–560 |

3. **Sequential baseline** (`baseline_mix`: 48 requests, concurrency 8, prompts ~50/500/1500 words, max_tokens 32/128/256). If every request reaches max_tokens that is ~6,650 output tokens. Decode at ~42 tok/s (a little under single-stream because most prompts leave a long KV cache to attend over) is ~160 s; prefill of ~36k prompt tokens at ~500 tok/s is ~70 s. Prediction: aggregate throughput 26–31 tok/s; p50 TTFT 28–36 s, because in a closed loop at concurrency 8 each request waits behind 7 others at ~4.8 s each; p50 latency a few seconds above p50 TTFT. Short requests (max_tokens 32) should show nearly the same TTFT as long ones: FCFS behind one lock gives them no advantage.

4. **flash_attn=True.** Prediction: aggregate throughput changes by less than 5% in either direction; if anything moves it is prefill and long-context decode, slightly up.

## 2026-12-15 — Plugged in vs. battery (answers the 2026-09-21 open question)

`phase0_hello.py` on Phi-4-mini Q4_K_M, same environment as the entry above (Python 3.14.8, llama-cpp-python 0.3.35, n_ctx 4096, flash_attn disabled), now on AC power with the battery charging at 88%, low power mode off. Six back-to-back runs:

| run | TTFT | decode tok/s (script) | decode tok/s (llama.cpp counter) |
|---|---|---|---|
| 1 | 126 ms | 42.1 | 42.8 |
| 2 | 126 ms | 44.4 | 44.9 |
| 3 | 126 ms | 40.6 | 41.4 |
| 4 | — | 43.5 | 44.4 |
| 5 | — | 43.9 | 44.4 |
| 6 | — | 44.0 | 44.6 |

(TTFT was not captured for runs 4–6.)

Answer: plugging in does not make decode faster. Median plugged in is 43.7 tok/s against 44.5 on battery earlier today (five runs, 43.7–44.7). Prediction 1 said plugged in would land in the battery band within 1 tok/s: four of six runs did, two came in below it (40.6 and 42.1).

The two slow runs are not explained. A `top` sample taken between runs 3 and 4 showed other work on the machine (WindowServer ~48% CPU, plus Spotify and VS Code helpers), and WindowServer shares the GPU, but whether that caused the dips was not tested. What this does show is that run-to-run noise on an in-use laptop (about 4 tok/s here) is larger than any power-source effect, so Phase 3 numbers need medians, not single runs.

## 2026-12-15 — Prefill tok/s by prompt length

`python -m bench.prefill`, Phi-4-mini Q4_K_M, n_ctx 4096, flash_attn disabled, n_batch 512 (llama-cpp-python default), AC power. In-process, no HTTP. Each sample is a fresh prompt whose first content token differs from the previous prompt's, so the KV-cache prefix reused between samples is one token (the chat template's `<|user|>`). Prefill tok/s = prompt tokens / time to first token, which includes tokenizing the prompt and sampling one token. Five samples per length, lengths interleaved.

| target | prompt tokens | time to first token, median (ms) | prefill tok/s, median | min–max | predicted |
|---|---|---|---|---|---|
| ~50 | 51–53 | 131 | 403 | 388–418 | 250–350 |
| ~500 | 492–514 | 944 | 531 | 505–547 | 450–600 |
| ~1500 | 1473–1506 | 2866 | 520 | 501–527 | 480–600 |
| ~3000 | 2966–3008 | 6106 | 489 | 469–491 | 430–560 |

Findings: three of four predictions held; the ~50-token one was too low (403 measured against 250–350). The predicted shape held: throughput peaks around 500 tokens and falls about 8% by 3,000. Prefill is 11–12x faster per token than decode (~44 tok/s), and a 3,000-token prompt still costs 6.1 s before the first output token. That is the head-of-line cost a long prompt imposes on everyone queued behind it in the sequential server.

The 34-token Phase 0 prompt measured ~275 tok/s by llama.cpp's own counter, well under the 403 here at ~52 tokens. The two are not the same measurement (different prompt length, and Phase 0's number excludes sampling while this one includes it), so the gap is noted, not explained.

## 2026-12-15 — Phase 3: sequential baseline, and flash_attn on vs. off

Scenario `baseline_mix` (48 requests, closed loop at concurrency 8, 2 warm-up, seed 42, prompts ~50/500/1500 words, max_tokens 32/128/256, streaming, temperature 0.7) against the sequential server: one global engine lock, Phi-4-mini Q4_K_M, n_ctx 4096, AC power, laptop in normal use. Median of 3 runs each. Full reports: `bench/results/baseline.md` and `bench/results/flash_attn.md`. The flash_attn runs came immediately after the baseline runs, with a server restart in between.

| metric | flash_attn off (baseline) | flash_attn on | change | predicted (off) |
|---|---|---|---|---|
| aggregate throughput (tok/s) | 28.9 | 31.5 | +9.2% | 26–31 |
| TTFT p50 (s) | 34.6 | 31.7 | -8.5% | 28–36 |
| TTFT p99 (s) | 46.3 | 42.5 | -8.2% | |
| latency p50 (s) | 37.6 | 34.5 | -8.2% | a few s above TTFT p50 |
| latency p99 (s) | 50.6 | 46.3 | -8.5% | |
| per-request decode tok/s, p50 | 41.5 | 45.6 | +10.0% | ~42 |
| requests ending at max_tokens | 100% | 100% | | |
| errors | 0 | 0 | | |

Per-run aggregate throughput: off 28.8 / 28.9 / 29.8, on 31.7 / 31.5 / 31.2.

Per-request decode tok/s (p50, all runs pooled) by prompt length:

| prompt | flash_attn off | flash_attn on | change |
|---|---|---|---|
| ~50 words (~64 tokens) | 44.2 | 46.7 | +5.7% |
| ~500 words (~537 tokens) | 41.9 | 45.7 | +9.1% |
| ~1500 words (~1598 tokens) | 38.8 | 43.9 | +13.1% |

Findings, baseline: predictions 3 held. Throughput (28.9 tok/s) and p50 TTFT (34.6 s) both landed inside their bands. Sequential serving delivers about 65% of the single-stream decode rate as aggregate throughput, the rest going to prefill, and a request's time to first token is dominated by the seven requests ahead of it. Short requests got no advantage, as predicted: p50 TTFT was 33.5 s for max_tokens 32, 39.3 s for 128, and 33.2 s for 256. Why the 128 bucket sits ~6 s above the other two was not investigated. Decode slows as the context grows: 44.2 tok/s behind a ~64-token prompt, 38.8 behind ~1,600 tokens.

Findings, flash_attn: prediction 4 was wrong. I predicted under 5% either way; throughput rose 9.2%, and every flash_attn run beat every baseline run. This answers the 2026-09-21 open question: yes, flash_attn=True moves decode tok/s on this setup, by about 10% at the median, and the gain grows with context length (+5.7% behind short prompts, +13.1% behind ~1,600-token prompts). That pattern fits flash attention cutting the cost of attending over a long KV cache, though that mechanism was not isolated here.

Caveats: one session, three runs per setting, baseline first and flash_attn second rather than interleaved, on a laptop in normal use. The 2.6 tok/s gap is about two and a half times the spread between baseline runs (28.8–29.8), so it is unlikely to be noise, but drift between the two blocks was not controlled. Prefill was not measured separately with flash_attn on. Output quality with flash_attn on was not compared.

`flash_attn` stays off by default in `server/config.py`, and `baseline.md` is the flash_attn-off number, so it stays comparable to Phase 0.

Open questions:

- [ ] Does the flash_attn gain hold with the two settings interleaved run by run?
- [ ] Does flash_attn change prefill tok/s (`python -m bench.prefill` with `SLM_FLASH_ATTN=1`)?
- [ ] Why is p50 TTFT for the max_tokens=128 bucket ~6 s higher than for 32 and 256 in both settings?

## 2026-12-15 — Decision: flash_attn on by default

Decided after reviewing the Phase 3 comparison: `flash_attn` now defaults to on in `server/config.py` (`SLM_FLASH_ATTN=0` turns it off). This supersedes the "stays off by default" paragraph of the entry above.

From here on, the sequential baseline that Phase 5 is compared against is the flash_attn-on run in `bench/results/flash_attn.md`: 31.5 tok/s aggregate, TTFT p50 31.7 s. The flash_attn-off numbers in `bench/results/baseline.md` (28.9 tok/s, TTFT p50 34.6 s) stay as the historical record.

Phase 0 and both single-stream re-checks above were measured with flash_attn off, so they are not directly comparable to runs made with the new default. The flash_attn open questions in the entry above (interleaved runs, effect on prefill) are still open.
