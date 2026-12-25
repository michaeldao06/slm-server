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

## 2026-12-15 — Phase 4: does a sequence generate the same tokens in a batch as alone?

Measured before the batch-size sweep, and before any throughput number for the batched path exists. `python -m bench.batch_check` on Phi-4-mini Q4_K_M: one context of n_ctx 4096 split into 16 sequences of 256 cells (llama.cpp's default per-sequence KV streams, `kv_unified` off), flash_attn on, greedy sampling. 16 prompts of 10–22 tokens, up to 200 new tokens each; long answers alternate with short ones, so the sequences of a batch finish at different steps. Alone, the prompts produce 1,736 tokens: 10 end on their own after 7–172 tokens, 6 run to the limit. Each prompt is then generated again in static batches of 2, 4, 8 and 16 and followed against its solo run step by step. "Shift" is the largest |batched − solo| over the solo run's top 8 logits at a step, taken over every step up to a sequence's fork.

| batch size | identical to solo | forked | first fork | shift, median | shift, p99 | shift, max |
|---|---|---|---|---|---|---|
| 2 | 16 of 16 | 0 | | 0.0017 | 0.0231 | 0.0585 |
| 4 | 16 of 16 | 0 | | 0.0067 | 0.0773 | 0.2617 |
| 8 | 15 of 16 | 1 | token 24 | 0.0081 | 0.0870 | 0.2617 |
| 16 | 15 of 16 | 1 | token 24 | 0.0091 | 0.0878 | 0.2541 |

The fork is the same one at 8 and 16: the suspension-bridge prompt at token index 24 of 172. There the solo run's top two tokens were 0.0109 logits apart, the batched logits had moved by 0.03, and the batch picked the solo runner-up. Solo goes on " are anchored at both ends", the batch " run from one tower to". Both continue as normal text.

Verdict: floating-point drift, not a seq id or KV mix-up.

- Control: the same comparison made against the wrong prompt's solo run gives a shift of 28.6 at the median and never under 3.66 (449 steps). The batched runs never pass 0.27. A sequence reading another sequence's cells, or logits handed to the wrong sequence, would show at the control's scale from the first step.
- No batched output follows another prompt's solo output.
- The solo runs' top token leads the runner-up by 1.83 logits at the median and by under 0.034 in 1% of steps, so a shift of a few hundredths can only flip a rare near-tie. 62 of the 64 batched sequences match their solo run to the token.
- Generating the prompts alone a second time reproduces the first run bit for bit (shift 0.0), so the shift comes from the batch shape and not from run-to-run noise.

Where the shift comes from was not isolated. Two observations fit kernel selection by batch shape. In this llama.cpp build the Metal backend picks its matmul kernel by the number of tokens in a pass (`ggml-metal-ops.cpp`): for K-quant weights, the matrix-vector kernel for 1–3 tokens, a small-batch kernel for 4–8, the matrix-matrix kernel above 8. And the shift follows that: at batch size 2 its median over the first 25 steps is 0.0000 and 9 of the 16 sequences have a largest shift of 0.000, while at 4 and 16 the median is about 0.03 over the first 25 steps, when most of the batch is still running, and 0.005–0.013 after that, when mostly the long answers are left.

Related checks, same day:

- One sequence at a time, the batched path reproduces the sequential `LlamaEngine` on all 16 prompts: same text, same prompt and completion token counts, same finish reasons. So the solo runs above stand for the existing engine.
- On the test model (Qwen3-0.6B Q8_0, same context shape, 60 tokens) the same check finds one fork at batch sizes 2 and 4 (margin 0.0004, runner-up picked) and none at 8 and 16, with shifts up to 0.04. The tests in `tests/test_batching.py` compare batched and solo tokens exactly at batch sizes 2–4; that holds on this machine for those prompts and is not something llama.cpp guarantees.
- The sweep's inputs: 16 prompts of exactly 64 tokens that share only the chat template's first token; at batch sizes 1 and 16 every one of them generates the full 128 tokens.

Not measured: anything about speed. With per-sequence KV streams llama.cpp computes sequences in one pass only if their seq ids are consecutive (`split_equal` in `llama-batch.cpp`), so in this check, where the long answers sit in every other slot, the survivors are computed one by one once the short answers end. What that costs is a Phase 5 question.

Open questions:

- [ ] Same check with `--kv-unified` on Phi-4-mini (run on the test model only, inside the test suite, where a batch of 4 matched solo exactly).
- [ ] Which operation produces the shift at batch sizes 4 and up: the small-batch and matrix-matrix kernels, as the pattern suggests, or something else?

## 2026-12-16 — Phase 4 predictions: decode throughput by batch size (written before the sweep)

Recorded before `bench/batch_sweep.py` has been run on a real model in any form. Workload: Phi-4-mini Q4_K_M, static batches of 1, 2, 4, 8, 16, 32 and 64 sequences (extended past 16 at Michael's request, to find the plateau), 64-token prompts, 128 new tokens each, greedy, flash_attn on. Predicted: aggregate decode tok/s, median of 3 runs.

**Michael's prediction**, in his words:

> From the bandwidth + per-token compute model, step ≈ 22 ms + (B−1)×1.5 ms: batch 1 ≈ 45, 2 ≈ 85, 4 ≈ 150, 8 ≈ 245, 16 ≈ 360, 32 ≈ 470, 64 ≈ 550 tok/s. Near-linear to 4, bending by 8, still rising at 16, flattening toward ~650 tok/s (the model's ceiling: one token per 1.5 ms of compute).

**Claude's prediction**, copied verbatim from the scratch file it was written to on 2026-12-15, before Michael's was given:

```text
Claude's prediction for the Phase 4 batch-size sweep.
Written 2026-12-15, before the sweep and before the user's prediction was given.
Not shown to the user until they have given theirs.

Workload: Phi-4-mini Q4_K_M, static batches, 64-token prompts, 128 new tokens,
flash_attn on, per-sequence KV streams, aggregate decode tok/s.

Not blind. Priors I have:
- Single-stream decode behind short prompts was ~46 tok/s in Phase 3 (flash_attn on).
- Prefill was 403 tok/s at ~52 tokens and ~530 tok/s at ~500 tokens (flash_attn off).
- From the Metal backend source: for K-quant weights the matmul kernel is the
  matrix-vector one for 1-3 tokens per pass, a small-batch kernel (4 columns per
  pass over the weights) for 4-8, and the matrix-matrix kernel above 8.
- No throughput number for the batched path. The correctness check's wall time
  says nothing: its batches degenerate to one-by-one passes after the short
  answers end.

| batch size | predicted aggregate tok/s | band | speedup |
|---|---|---|---|
| 1 | 46 | 44-48 | 1.0x |
| 2 | 55 | 46-65 | 1.0-1.4x |
| 4 | 140 | 110-165 | 2.4-3.6x |
| 8 | 160 | 125-200 | 2.7-4.3x |
| 16 | 250 | 190-300 | 4.1-6.5x |

Shape: not a smooth curve. Little gain from 1 to 2 (same matrix-vector kernel,
the weights are walked once per column). A jump at 4 (small-batch kernel, one
pass over the weights for four columns). A shelf from 4 to 8 (8 columns are two
groups of four). Another jump at 16 (matrix-matrix kernel).

Plateau: not reached by 16. The ceiling should be about the prefill rate,
~500 tok/s, and would need batch sizes of 32 and up to show. If that is right,
the chart will not show a plateau and the phase gate needs a larger batch size.

What would prove me wrong: 2 scaling near 2x; 8 clearly above 4 in proportion
(more than 1.6x of it); 16 below 8.
```

It was written when the sweep stopped at batch size 16, so it has no numbers for 32 and 64; all it says about them is the ceiling of about 500 tok/s. Nothing was added to it after Michael's numbers were seen.

## 2026-12-16 — Phase 4: batched vs. alone on the sweep's own prompts, up to 64 sequences

Run before the sweep, untimed, on battery. `python -m bench.batch_check --sweep-prompts 64 --batch-sizes 2 4 8 16 32 64 --max-new 128` on Phi-4-mini Q4_K_M: the 64 prompts the sweep uses (exactly 64 tokens each: different random words, then the same instruction to write a long story), in the sweep's context (n_ctx 16384 as 64 sequences of 256 cells, per-sequence KV streams, flash_attn on), greedy. Alone, all 64 run to the 128-token limit, 8,192 tokens. Each is then generated again in static batches of every size and followed against its solo run as on 12-15; the first batch at size B is exactly the sweep's run at B.

| batch size | identical to solo | forked | earliest fork | ran to the limit | shift, median | shift, p99 | shift, max |
|---|---|---|---|---|---|---|---|
| 2 | 64 of 64 | 0 | | 64 of 64 | 0.0000 | 0.0000 | 0.0000 |
| 4 | 43 of 64 | 21 | token 1 | 64 of 64 | 0.0306 | 0.0979 | 0.2201 |
| 8 | 43 of 64 | 21 | token 1 | 64 of 64 | 0.0306 | 0.0979 | 0.2201 |
| 16 | 40 of 64 | 24 | token 1 | 64 of 64 | 0.0319 | 0.1007 | 0.2491 |
| 32 | 40 of 64 | 24 | token 1 | 64 of 64 | 0.0319 | 0.1007 | 0.2491 |
| 64 | 40 of 64 | 24 | token 1 | 64 of 64 | 0.0319 | 0.1007 | 0.2491 |

Verdict: floating-point drift at every size up to 64, no seq id or KV mix-up.

- All 114 forks are near-ties. The solo run's top two tokens were 0.002–0.032 logits apart, the batched logits had moved by 0.012–0.066 there, and the batch picked the solo runner-up every time. For scale, the solo margin is 1.29 at the median and under 0.019 in 1% of the 8,192 steps.
- At each fork the batched logits were also measured against every other prompt's solo run at that step. The nearest other prompt is 0.76–19.6 away, at least 27 times farther than the sequence's own solo run. A sequence computing another sequence's context would be the other way round.
- Before their forks the batched logits never pass 0.25 from solo. The control (each solo run against the previous prompt's) is 21.1 at the median and never under 0.50 over 8,064 steps. These prompts resemble each other far more than the 12-15 questions did (control never under 3.66 there), which is why the comparison per fork is the stronger evidence here.
- Every sequence still generates 128 tokens at every size, so the sweep's runs keep their fixed shape.

A third of the sequences fork (21 of 64 at sizes 4 and 8, 24 of 64 from 16 up), against 1 in 16 on 12-15. These are stories, where two continuations are often almost equally likely, and every sequence passes 128 such steps. Forks come between token 1 and token 125; the median fork is at token 53 at sizes 4 and 8 and at token 51 from 16 up. Two prompts fork at their second token: " a quaint village nestled between" alone, " the heart of a bustling" in a batch, at margins of 0.006 and 0.002. So with this model, greedy decoding in a batch of 4 or more reproduces the solo text of a long generation only up to its first near-tie. Anything that compares outputs across batch sizes has to allow for that.

Three results, not six. Batch size 2 matches solo to four decimals at every step. 4 and 8 have the same 21 forks and the same shifts as each other; 16, 32 and 64 the same 24 forks and shifts as each other (20 forks are common to both groups, 1 is only in the first, 4 only in the second). Those are the three kernel classes the Metal backend picks from for K-quant weights (1–3 tokens in a pass, 4–8, more than 8; 12-15 entry). The logits depend on the kernel class of a pass and not on the batch size within a class. That is the 12-15 open question answered as far as this evidence goes; no kernel was swapped out to test it directly. Not explained: on 12-15 batch size 2 showed shifts of up to 0.06, here none. The prompts there had different lengths, and llama.cpp splits a batch of unequal prompts into passes of equal length per sequence, so prefill ran in passes of other sizes than alone. That is a guess, not a test.

A correction to the check, made between two runs of it. The first run (same command) exited 1: it labelled 10 of these forks, prompts 8 and 13 at the five sizes from 4 up, "BUG? follows another prompt". The rule was on tokens: a batched output that shares more leading tokens with another prompt's solo output than its own fork position. These prompts share stock openings (many solo outputs begin "In the heart of a bustling ..."), and those two sequences flip at their second token into exactly that opening. On logits they look like every other fork: 0.02–0.04 from their own solo run at the fork and under 0.01 before it, against 1.62 and 0.76 from the nearest other prompt. The token rule was replaced with the comparison in the second bullet (`verdict` in `bench/batch_check.py`). Its tests give the check a simulated seq id swap, which it reports, and simulated flips at near-ties, which it passes. The second run is the table above. Forks, margins and shifts are the same in both runs; only the verdicts differ.

Limits:

- After a fork a sequence has another history than its solo run and is not compared further. The 40–43 unforked sequences per size are checked for all 128 steps, the 21–24 forked ones up to their fork.
- Every batch stays full here. Gaps between the seq ids still running were covered on 12-15, at up to 16 sequences.
- `--kv-unified` is still unchecked on Phi-4-mini.

## 2026-12-16 — Phase 4: throughput by batch size, measured, against both predictions

`python -m bench.batch_sweep --batch-sizes 1 2 4 8 16 32 64 --out batch_sweep`; the full table, the per-run records and the chart are in `bench/results/batch_sweep.md`. Phi-4-mini Q4_K_M, one context of 64 sequences of 256 cells, per-sequence KV streams, flash_attn on. Every sequence has a 64-token prompt and generates 128 tokens, greedy; only the decode steps are timed; median of 3 round-robin runs. All 21 runs kept the fixed shape, and the three runs of a size differ by at most 0.5%. 64 sequences fit (this llama.cpp allows 256), so no size was dropped.

Power: on battery, at Michael's decision, because the charger was not connected. Battery 80% when the sweep started and 75% when it ended, Low Power Mode off, no thermal or performance warning before or after. Why that is acceptable: the Phase 3 check on this laptop found no difference between power sources, single-stream decode at a median of 43.7 tok/s plugged in against 44.5 on battery (entry of 2026-12-15). The limit of that argument: the check was single-stream, and nothing yet compares large batches across power sources.

| batch size | measured tok/s | step (ms) | speedup | Michael | Claude (band) |
|---|---|---|---|---|---|
| 1 | 48.0 | 20.8 | 1.00x | ≈ 45 | 46 (44–48) |
| 2 | 65.4 | 30.6 | 1.36x | ≈ 85 | 55 (46–65) |
| 4 | 58.4 | 68.5 | 1.22x | ≈ 150 | 140 (110–165) |
| 8 | 59.7 | 134.1 | 1.24x | ≈ 245 | 160 (125–200) |
| 16 | 191.6 | 83.7 | 3.99x | ≈ 360 | 250 (190–300) |
| 32 | 345.5 | 92.2 | 7.20x | ≈ 470 | none |
| 64 | 380.0 | 167.4 | 7.92x | ≈ 550 | none |

Where it bent: at once. Two sequences give 1.36x, and four or eight together are slower than two (58 and 60 tok/s against 65). There is no near-linear region. Then it jumps, to 192 at 16 and 346 at 32; 16 to 32 is the only doubling that nearly doubles (1.80x). Where it flattened: from 32 to 64, at 380 tok/s, 10% more for twice the sequences.

Why: the Metal backend picks its kernel for the weight matmuls by the number of tokens in the pass. The step times are measured; the rules are read from this llama.cpp's `ggml-metal-ops.cpp` and `ggml-metal.metal`; that the rules cause the times is inference, supported by the correctness check above finding the same three groups of batch sizes in the logits. With 1–3 tokens it is the matrix-vector kernel: 20.8 ms for one sequence, 9.8 ms more for the second. With 4–8 it is a "small-batch" kernel that costs 17 ms per sequence with nothing shared (68.5 ms for 4, 134.1 ms for 8), which per token is slower than the matrix-vector kernel at two. Above 8 it is the matrix-matrix kernel, which works in blocks of 32 token columns and does a whole block's work for a partly filled one: 83.7 ms at 16 and 92.2 ms at 32, one block either way, and 167.4 ms at 64, which needs two. That second block is the flattening. If each further block costs what the second did (75 ms per 32 sequences), multiples of 32 top out near 425 tok/s; that is an extrapolation from two points. Picking the next tokens on the CPU is 4.8 ms of the 167 ms at 64, so it is not what flattens the curve.

Against the predictions:

- Michael's model (step ≈ 22 ms + 1.5 ms per added sequence) is right at 1 (≈ 45 against 48.0) and too high everywhere else: by 30% at 2, 2.6x at 4, 4.1x at 8, 1.9x at 16, 36% at 32 and 45% at 64. The curve does not bend smoothly, and at 64 it is flattening at 380, not still climbing toward ~650. Within a block the step does have the model's form, a fixed cost plus a little per sequence, but with other constants: about 75 ms fixed and 0.5 ms per sequence (from two points, 16 and 32).
- Claude's is inside its band at 1 (48.0 against 44–48, the top edge) and at 16 (191.6 against 190–300, the bottom edge; its point estimate of 250 is 30% high), just above its band at 2 (65.4 against 46–65), and wrong by 2.4x and 2.7x at 4 and 8, where it predicted a jump and throughput drops. Right: little gain from 1 to 2, a shelf from 4 to 8, a jump at 16, no plateau by 16. Wrong: what the small-batch kernel buys (it took four columns in one pass over the weights to cost about what one column does; they cost 3.3 times as much) and the ceiling (~500, where the curve flattens at 380). None of its three "what would prove me wrong" conditions occurred and it was still off by more than 2x at two sizes, so that list was too narrow.
- Both are far too high at 4 and 8. Neither expected that adding sequences could lower aggregate throughput.

Phase 4's gate asks for a chart that "shows the near-linear region and the plateau". The committed chart shows the flattening from 32 to 64 and no near-linear region, because on this backend there is none. Whether that closes the gate is Michael's call.

Claude's predictions from this reading, recorded before any of them is measured. Phase 5 will decode however many sequences happen to be active, so the sizes between the powers of two matter:

- Batch 3 ≈ 75 tok/s (matrix-vector kernel, 20.8 + 2 × 9.8 ms), above both 4 and 8.
- Batch 9 ≈ 110 tok/s (one block of the matrix-matrix kernel), almost twice batch 8.
- Batch 33 ≈ 220 tok/s (two blocks), well below batch 32.

Open questions:

- [ ] The three predictions above.
- [ ] With 4–8 sequences active, is it faster to decode them in passes of at most 3, or to pad the pass to 9 tokens so that the matrix-matrix kernel runs, than to decode them together?
- [ ] The same sweep on AC power, as a second result file, to check the large batches.
- [ ] Unified KV (`--kv-unified`) was not swept.

## 2026-12-16 — Side quest: recall after compaction (pointer)

The chat client (`examples/chat.py`) and its compaction experiment were built in a parallel session on branch `chat-client`, merged into main today. The write-up is `examples/compaction/RESULTS.md`, run 2026-12-15 against `phi-4-mini-q4km`. The numbers are that session's and were not re-run here.

- Recall of a planted name and lucky number after compaction: 0/3 with the narrative summary, 6/6 with the summary in the "Facts about the user" framing.
- In every run the summary itself contained both facts, so each miss is the model not using a fact it was given.
- Small samples (three to six runs per variant, one model, one script). The caveats and limits are listed in that file.

## 2026-12-16 — Decision: Phase 4 gate closed as amended

Michael, after reviewing Phase 4: "gate closed as amended: the sweep found no near-linear region on this backend, and that finding replaces the gate's assumption." PLAN.md's gate text ("shows the near-linear region and the plateau") is unchanged; the amendment is recorded here and in README's Phase 4 entry.

## 2026-12-16 — Kernel-boundary check: batch sizes 3, 9 and 33, on AC

`python -m bench.batch_sweep --batch-sizes 1 2 3 4 8 9 16 32 33 64 --out batch_sweep_boundary`, at commit 833bc43. On AC power (battery 80% before and after, "AC attached; not charging"), Low Power Mode off, no thermal warning, nothing else on the GPU. Same context shape as the Phase 4 sweep (64 sequences of 256 cells) and the same prompts; median of 3 round-robin runs. All 30 runs kept the fixed shape and the three runs of a size differ by at most 0.5%. The seven Phase 4 sizes were measured again so that each new size has its neighbours in the same run. Full tables: `bench/results/batch_sweep_boundary.md`, with a short addendum at the end of `batch_sweep.md`.

| batch size | tok/s | step (ms) | Claude's prediction (entry of the Phase 4 sweep) |
|---|---|---|---|
| 2 | 65.4 | 30.6 | |
| 3 | 67.3 | 44.6 | ≈ 75 |
| 4 | 58.3 | 68.5 | |
| 8 | 59.6 | 134.1 | |
| 9 | 112.8 | 79.8 | ≈ 110 |
| 16 | 191.3 | 83.7 | |
| 32 | 345.2 | 92.8 | |
| 33 | 217.1 | 152.2 | ≈ 220 |
| 64 | 379.5 | 168.9 | |

Is 9 much cheaper per step than 8? Yes. 79.8 ms against 134.1 ms: 40% less time for one more sequence, and 1.89 times the throughput. So the kernel explanation holds at that boundary. It holds at 32/33 as well, where one more sequence adds 59 ms, a second block of 32 columns. The block model fitted to the battery run's 16, 32 and 64 (17.0 ms + 58.2 ms per block + 0.53 ms per sequence) gives 80.0 ms at 9 and 150.9 ms at 33; measured 79.8 and 152.2.

Against the three predictions:

- 9: 112.8 against ≈ 110 (+3%). "Almost twice batch 8" was right.
- 33: 217.1 against ≈ 220 (−1%). "Well below batch 32" was right: 0.63 times its throughput.
- 3: 67.3 against ≈ 75 (−10%). It is above both 4 and 8, as predicted, but the estimate assumed that every further sequence on the matrix-vector kernel costs what the second did, 9.8 ms. The third costs 14.0 ms. So that kernel is not linear in the number of sequences either, and 3 is only 3% better than 2.

AC against battery: the seven repeated sizes are within 0.7% of the battery run (largest difference at batch size 1, 47.7 against 48.0 tok/s). The large batches do not depend on the power source any more than single-stream decode did.

What Phase 5 inherits: step time is not monotonic in the number of running sequences. It is 44.6 ms with 3, 68.5 with 4, 134.1 with 8, then 79.8 with 9 and 83.7 with 16. A server with 4 to 8 running sequences sits in the worst band, at 17 ms per sequence per step. With 9 to 32 it pays 80 to 93 ms for all of them.

The sweep was run twice, and the first run is not committed. Its report says `833bc43 + uncommitted changes`, because I (Claude) edited `server/scheduler.py` while it was running. The sweep process had imported its modules before that edit, so the edit was not part of what ran, but the report could not show that. I set the edit aside and ran the sweep again from a clean tree, 11 minutes later; that run is the committed one. The medians of the two runs differ by at most 0.12% at any batch size.

The open questions of the Phase 4 entry, answered or carried over:

- The three predictions: answered above.
- The same sweep on AC power: answered above.
- [ ] With 4–8 sequences active, is it faster to split them into passes of at most 3, or to pad the pass to 9 tokens, than to decode them together? Not measured. From this table, if passes simply add up, 8 sequences as 3 + 3 + 2 would take about 120 ms against 134.1 ms together, and a ninth token in the pass would take it to about 80 ms. Padding needs a spare sequence to carry a dummy token; it is an idea for the stretch list, not part of Phase 5 as specified.
- [ ] Unified KV (`--kv-unified`) was not swept. Phase 5 has to decide the KV layout, so it gets measured there.

## 2026-12-16 — Phase 5, step 1: the continuous batching engine

`SLM_SCHEDULER=static|continuous` now starts a second kind of engine (`BatchedEngine` in `server/engine.py`). One engine thread owns the llama context. Every turn of its loop it asks `Scheduler.step()` what to do and does it:

- retired: the slot's KV cells are dropped;
- admitted: the whole prompt is prefilled at once, in `llama_decode()` calls of up to 512 tokens, while every running sequence waits (pause-the-world), and the request's first token comes from the last logits;
- advanced: one `llama_decode()` with one token per running sequence, then one token sampled per sequence by that request's own sampler chain (its temperature, top_p and seed).

An end-of-turn token or a stop sequence goes to `scheduler.finish()`, a client disconnect to `scheduler.cancel()`, and `max_tokens` the scheduler counts itself. `static` is the same loop with one more rule in the scheduler: nothing is admitted while any slot is held. `sequential` is the Phase 1 engine, untouched.

Choices the instructions left open. All are for review:

1. The default is still `sequential`, so every baseline command in README reproduces as before. The batched modes are opt-in.
2. Static mode has no batching window. "Admit only when the batch is empty" means a batch is whatever is waiting at the moment the last batch has emptied. In a closed loop the first request to arrive therefore runs as a batch of one, and a client whose request finishes early waits for the whole batch before its next request is admitted. The server logs every admission with the number of requests admitted, running and waiting, so the benchmark can report the batch sizes that really formed.
3. A request cancelled while it is running gets no further decode from the step in which the engine hears of it. A request cancelled during its own prefill stops at the next `llama_decode()`, so after at most 512 prompt tokens (about 0.9 s). That is the Phase 2 decision: prefill cancellation waits for chunked prefill.
4. A batch that llama.cpp refuses fails the requests in that `llama_decode()` and no others.
5. The per-request limit is still `SLM_N_CTX`: the context is created with `SLM_N_CTX x SLM_MAX_SEQS` cells.

A seed reproduces a reply only in the same company. On the tiny model, greedy replies from the batched engine equal the sequential engine's with 1, 2 and 4 slots, static and continuous. Sampled replies (temperature 0.8, top_p 0.9, fixed seeds) equal the sequential engine's with 1 and 2 slots. With 4 slots one reply in four left the sequential one at about its tenth token ("from 1 to" against "from one to twenty"), in static and in continuous alike. My (Claude's) reading: four tokens in a pass use another matmul kernel, the logits move in the last digits, and a random draw that lands next to a boundary between two tokens then picks the neighbour. This is the Phase 4 near-tie drift showing up in sampling. The sampler chain itself is the sequential engine's: a test feeds both chains the same made-up logits and compares the candidates each keeps.

Memory with 16 sequences of 4096 tokens (one stream per sequence, 65,536 cells), measured on Phi-4-mini before choosing the limit:

| | |
|---|---|
| Peak resident memory of the process | 10.4 GiB (physical footprint 8.3 GB) |
| Free memory, system-wide | 73% before, 10% at the lowest, 82% after exit |
| Swap in use | 2.6 GB before, 5.1 GB during: about 2.4 GB of other applications went to swap |
| Prefill, 12,592 tokens | 22.3 s, 565 tok/s |
| Decode step, 16 sequences with 787-token prompts | 95.0 ms at the median (94.3 to 96.2) |

So it loads and runs at normal speed (the Phase 3 prefill table has 530 to 577 tok/s), but only by pushing other applications into swap. Whether that counts as "memory allows" is decided in step 2 together with the KV layout, with a control run at 16 x 2048.

Tests: a mutation check broke the new engine, API and scheduler code in 45 ways. The suite caught 41. One of the other four is equivalent (temperature 0 sent through the sampling chain is greedy in llama.cpp too). The remaining three were real gaps and each now has a test: a running request cancelled during another request's prefill was still decoded once more, and nothing pinned the chain's top_k or its min_p. Seven of the 45 are caught by a test that hangs, not one that fails: a request that never ends has no timeout in these tests.

## 2026-12-16 — Phase 5, step 2: prediction for the KV layout measurement (before measuring)

The question: with one KV stream per sequence, a gap in the running seq ids splits a decode step into several passes. Either keep the ids consecutive by moving a running sequence into each gap, or put all sequences in one shared buffer (`kv_unified`), where gaps do not matter. `python -m bench.kv_layout` measures both: fixed arrangements of 8 and of 16 sequences with baseline_mix prompts, and a replay of baseline_mix's 48 requests as continuous batching would run them with as many clients as sequences, under three policies ("slot ids" is what step 1 does: no moves, gaps for one step after each retirement).

Claude's prediction, written before any of it was run. The basis is the kernel table of the boundary check, plus one number from the step 1 memory check: 16 sequences cost 83.7 ms a step with 64-token prompts and 95.0 ms with 787-token prompts, so attention costs about 0.015 ms per cell a sequence really attends to (half that for 8 sequences).

Arrangements, per-sequence streams:

| | 8 sequences | 16 sequences |
|---|---|---|
| full | ≈ 140 ms | ≈ 96 ms |
| one gap in the middle | ≈ 118 ms as 4 + 3: no worse than one pass of 7 | ≈ 255 ms as 7 + 8: both halves fall into the 4–8 band |
| every third sequence gone | ≈ 86 ms as 1 + 2 + 2 | ≈ 180 ms as 1 + 2 + 2 + 2 + 2 + 2 |
| the same after moving onto consecutive ids | ≈ 89 ms | ≈ 88 ms |
| one move | ≈ 60 ms, within a factor of two: a stream of 4096 cells is 512 MiB and llama.cpp copies all of it | |

Arrangements, shared buffer: within 5% of the streams when full, and one pass whatever is missing, so ≈ 95 ms with one gap and ≈ 90 ms with a third gone at 16. I read the Metal attention kernel before predicting this: for fewer than 20 tokens it uses the vector kernel, which skips every block of 32 cells that is entirely masked for a token, so cells of other sequences cost little as long as they sit in blocks of their own. Prefill of a joiner 3 to 8% slower than with streams at 16, because the mask of 512 tokens against about 15,000 cells is built on the CPU.

Replay, engine tok/s over the 48 requests:

| | slot ids | consecutive ids | shared buffer |
|---|---|---|---|
| 8 sequences | ≈ 37 | ≈ 36.5 | ≈ 35.5 |
| 16 sequences | ≈ 59 | ≈ 61 | ≈ 56 |

Why I expect the shared buffer to lose the replay although it should tie the arrangements: while requests generate, each step appends one cell per running sequence, side by side. A block of 32 cells in that region holds two cells of each of 16 sequences, so no token can skip it. A sequence that has generated g tokens then attends to about 15 g cells of other sequences as well: roughly 1,500 extra cells on average at 16, about +22 ms a step. The arrangements, 16 steps long, do not show this; that is why the replay exists. With 8 sequences the effect is about +5 ms. Gaps cost slot ids about 160 ms per retirement at 16 and nothing at 8. Moves cost consecutive ids about 60 ms per retirement at either size.

The rule for the choice, fixed now: the lower replay time at 16 and at 8 decides between consecutive ids and the shared buffer. If they are within 3% of each other at both sizes, take the shared buffer, because it needs no moves and the slot stays the seq id. The shared buffer is only eligible if `python -m bench.batch_check --kv-unified` finds nothing on Phi-4-mini that float drift does not explain. "Slot ids" stays only if it is within 3% of the better one at both sizes and static batching, where gaps last for the rest of a batch, is not hurt: the "every third sequence gone" arrangement at 16 answers that.

## 2026-12-16 — Phase 5, step 2: prediction for the memory control at 16 x 2048 (before measuring)

The layout measurement is done (`bench/results/kv_layout.md`; its entry follows once this control is in). It ran 16 sequences of 4096 cells, 8 GiB of KV cache on an 18 GB machine. To see whether that memory costs speed, the replay is repeated with `SLM_N_CTX=2048`, half the KV cache; baseline_mix needs at most 1,865 tokens per request, so the same 48 requests fit.

Claude's prediction: no difference. The three replay totals come out within 1% of the 4096 run (120.3 s slot ids, 113.9 s consecutive ids, 118.4 s shared buffer), because that run already showed the signs of a machine that is not short of memory: prefill at 557 tok/s with 16 sequences as with 8, no step with 16 sequences slower than 99.6 ms against a median of 96.4, and swap in use lower after the run than before. A move should cost about half of the 11.8 ms measured, since a stream is half as large. If the totals differ by more than 2%, memory does not "allow" 16 x 4096 and the limit at 16 sequences becomes 2048.

Conditions to note with it: since about 04:20 the GPU is not idle between my own runs. Sampled over two minutes with no model process running, it reads 2 to 39% busy; the display is on, and WindowServer, VS Code, Chrome and Activity Monitor are the busiest processes. None of them is mine and I have left them alone. The three checks of the benchmark rule pass (AC power, no other model process, prediction recorded). The preflights before 04:20 read 2 to 4%.

## 2026-12-16 — Phase 5, step 2: the 16 x 2048 control came out slower; prediction for a repeat at 4096 (before measuring)

The control (`bench/results/kv_layout_16x2048.md`, 04:24 to 04:30) against the 4096 run of 03:47 to 04:09 (`bench/results/kv_layout.md`):

| policy | 16 x 4096 (s) | 16 x 2048 (s) | difference |
|---|---:|---:|---:|
| slot ids | 120.3 | 121.8 | +1.2% |
| consecutive ids | 113.9 | 116.0 | +1.8% |
| shared buffer | 118.4 | 121.9 | +3.0% |

My prediction (within 1%) was wrong for all three, and in the direction a memory shortage cannot explain: half the cache was slower. The rule I wrote down ("if the totals differ by more than 2% ... the limit becomes 2048") had no direction; read literally it fires for the shared buffer. I do not follow its letter: a smaller cache that is slower cannot show that the larger one is short of memory. The likelier cause is the GPU activity noted before the run: everything is slower by a similar amount, prefill included (548 against 557 tok/s, per stream) and steps of 16 sequences (98.0 against 96.4 ms, consecutive ids), while a move costs half (6.0 against 11.8 ms), as it should for a stream half as large. That is an attribution, not a measurement: the two runs were 40 minutes apart.

One more run separates the two: the 4096 replay again, now, under the conditions of the control. Claude's prediction: the repeat lands within 1.5% of the 2048 control on each policy (about 116 s for consecutive ids), which is 1 to 3% slower than its own first run. The rule, with a direction this time: if the 4096 repeat is more than 2% slower than the 2048 control on consecutive ids, the policy the engine uses, the limit at 16 sequences becomes 2048; otherwise it stays 4096.

Conditions at 04:32: AC power, no other model process, GPU 2 to 20% busy with no model loaded (WindowServer and this session's own terminal are the busiest processes), and the trackpad or keyboard was touched at about 04:21 and 04:29 (`pmset -g assertions`), so the laptop may not be unattended.

## 2026-12-16 — Phase 5, step 2: seq-id fragmentation measured; running sequences keep consecutive ids

Measured with `bench/kv_layout.py` (`bench/results/kv_layout.md`, AC power, 03:47 to 04:09). Median ms per decode step:

| arrangement | 8 seq, streams | 8 seq, shared | 16 seq, streams | 16 seq, shared |
|---|---:|---:|---:|---:|
| full | 140.8 | 140.2 | 97.4 | 97.8 |
| one hole | 119.0 | 129.0 | 271.2 | 97.5 |
| a third gone | 86.0 | 95.9 | 183.8 | 93.2 |
| a third gone, compacted | 96.1 | | 91.6 | |

Replay of baseline_mix's 48 requests, total seconds: at 8 sequences 182.3 (slot ids), 182.3 (consecutive ids), 184.5 (shared buffer); at 16 sequences 120.3, 113.9, 118.4. A move of one sequence costs about 12 ms (30 moves per replay).

The cost of fragmentation: none at 8 sequences (a gap splits a pass of 4 to 8 tokens, the expensive band, into cheaper ones), and at 16 a single gap makes a step 2.8 times as long. With continuous admission gaps are refilled quickly, so over the replay it is 5.6% of the total at 16; gaps that persist, as in static mode, pay the full 2 to 2.8 times.

The choice, by the rule written down before measuring: **consecutive ids**. At 16 the shared buffer is 3.95% slower than consecutive ids, outside the 3% band; at 8 the two are within 1.2%. Because the shared buffer was not chosen, `python -m bench.batch_check --kv-unified` was not run: kv_unified stays unverified on Phi-4-mini, an open item for Phase 6.

Against my prediction: step times were right to within a few percent, except the compacted step at 8 (89 predicted, 96.1 measured). A move was predicted at about 60 ms and costs 12; the shared buffer's extra cost at 16 was predicted at about +22 ms per step and is about +6. Replay tok/s predicted 37 / 36.5 / 35.5 at 8 (measured 37.0 / 37.0 / 36.6) and 59 / 61 / 56 at 16 (56.1 / 59.3 / 57.0).

The engine: running requests hold seq ids 0..n-1, a new request takes the next id, and a retirement moves the request with the highest id into the gap. It differs from the replayed policy in one respect: the replay let a joiner fill a gap first, the engine always compacts and puts the joiner on top. A step that fails half-way now fails every request holding a slot and empties the context. 207 tests pass. Mutation check: 13 of 14 seq-id mutants caught (the survivor is equivalent) and 6 of 6 for the failure handling.

Not done: the repeat of the 4096 replay announced in the previous entry. Its prediction stands unmeasured, so the 4096 limit at 16 sequences rests on the first run alone (prefill as fast as at 8 sequences, no step of 16 above 99.6 ms against a median of 96.4, swap not growing) and on the 2048 control being slower, not faster. The work stopped here on a usage limit, before steps 3 to 5.

## 2026-12-16 — Phase 5, step 2: the memory control again, as a pair (before measuring)

06:00: work resumed. The GPU is quiet again (3 to 4% busy over six samples with no model loaded, as in the preflights before 04:20; no keyboard or trackpad activity), so the 4096 repeat announced two entries up can no longer run "under the conditions of the control". A repeat at 4096 alone would now only show that the first run reproduces; it could not exclude that a quiet 2048 run is faster still. So both sizes run back to back now, 4096 first, then 2048, each from a clean tree (`kv_layout_16x4096_repeat`, `kv_layout_16x2048_repeat`).

Claude's prediction: the 4096 repeat reproduces its first run within 1% (113.9 s for consecutive ids, so 112.8 to 115.0 s), and the 2048 run lands within 1% of the 4096 repeat on each policy: the cache size makes no difference, and the control's +1.2 to +3.0% was the state of the machine at 04:24. The rule keeps its direction and is applied to this pair: if 4096 is more than 2% slower than 2048 on consecutive ids, the limit at 16 sequences becomes 2048; otherwise it stays 4096.

## 2026-12-16 — Phase 5, step 2: paired memory control; the 4096-token limit stays at 16 sequences

Both halves ran back to back on a quiet machine (GPU 0 to 4% busy with no model loaded), 06:02 to 06:14: `bench/results/kv_layout_16x4096_repeat.md`, then `bench/results/kv_layout_16x2048_repeat.md`. Replay totals in seconds:

| policy | 16 x 4096, first run (03:47) | 16 x 4096, repeat | 16 x 2048, repeat | 4096 against 2048 | 16 x 2048 at 04:24 |
|---|---:|---:|---:|---:|---:|
| slot ids | 120.3 | 120.8 | 120.7 | +0.1% | 121.8 |
| consecutive ids | 113.9 | 114.0 | 114.2 | -0.2% | 116.0 |
| shared buffer | 118.4 | 118.5 | 119.0 | -0.4% | 121.9 |

Against the prediction: the 4096 repeat reproduces its first run within 0.4% (predicted within 1%), and the two sizes are within 0.4% of each other (predicted within 1%). Prefill runs at 555 to 556 tok/s and a step of 16 sequences takes 96.6 to 96.9 ms at either size; only the move differs, 11.3 ms against 5.9, because it copies a stream of twice the size.

By the rule: 4096 is not slower than 2048 on consecutive ids (it is 0.2% faster), so **the per-request limit stays 4096 tokens at 16 sequences**. Memory allows it in the sense that halving the 8 GiB of KV cache buys no speed. What it does cost is other programs' memory: the first time 16 x 4096 was loaded tonight, swap in use went from 2.6 to 5.1 GB (step 1), and it has stayed between 3.0 and 3.7 GB since.

Two things this pair also shows. The 04:24 control (last column) was slower because of the machine, not the cache: the same configuration is 0.9 to 2.4% faster now. So a difference under about 3% between two runs made at different times tonight is not evidence of anything. And the margin behind the layout decision held twice more: the shared buffer is 3.9% and 4.2% slower than consecutive ids in the two repeats (3.95% in the first run).

## 2026-12-16 — Phase 5, step 3: greedy replies through the continuous server against solo runs, on Phi-4-mini

`python -m bench.continuous_check` at commit 554fd7e, 06:16 to 06:20, then `--scheduler static --max-seqs 8 --skip-sequential`. Untimed; nothing else was running. The server runs in the check's own process and is asked over HTTP: the 16 questions of `bench.batch_check`, greedy, up to 200 new tokens, first one at a time (alone on the server), then together as streams, one every 0.25 s. Every logits row the engine samples from is compared with the same step of the request's solo run, as in Phase 4, with the same control.

| server | identical to solo | forked | shift: median | p99 | max | admitted into a running batch | moves to another seq id |
|---|---:|---:|---:|---:|---:|---:|---:|
| continuous, 4 slots | 13 of 16 | 3 | 0.0332 | 0.1325 | 0.2617 | 15 of 16, up to 8 waiting | 9, of 8 requests |
| continuous, 8 slots | 13 of 16 | 3 | 0.0340 | 0.1364 | 0.2617 | 15 of 16, up to 5 waiting | 12, of 9 requests |
| continuous, 16 slots | 13 of 16 | 3 | 0.0368 | 0.1390 | 0.2671 | 15 of 16, up to 14 running | 14, of 9 requests |
| static, 8 slots | 14 of 16 | 2 | 0.0270 | 0.1182 | 0.2617 | none: batches of 1, 8 and 7 | 7, of 7 requests |

The solo pass is the one of Phase 4 to the token: 1,736 tokens, 10 questions end on their own after 7 to 172 tokens, 6 run to the limit; the top logit leads the runner-up by 1.83 at the median and by under 0.034 in 1% of the 1,746 steps. The control is unchanged too: measured against the wrong question's solo run, the shift is 28.56 at the median and never under 3.66 (449 steps).

Every fork is a near-tie, and the same three in all three continuous runs:

| question | at token | solo margin | shift at the fork | largest shift before it | against another question's solo run |
|---|---:|---:|---:|---:|---:|
| 4 | 83 of 200 | 0.0042 | 0.022 to 0.023 | 0.16 to 0.18 | 9.0 |
| 10 | 151 of 200 | 0.0057 | 0.044 to 0.045 | 0.12 | 14.0 |
| 12 | 24 of 172 | 0.0109 | 0.029 to 0.036 | 0.09 | 5.6 |

Each time the request picked the solo runner-up and went on as normal text. Question 12 at token 24 is the suspension-bridge fork of Phase 4. Questions 4 and 10 are tighter ties that the static batches of Phase 4 did not flip; the static server flips question 4 as well, and not 10. No reply differs from its solo run without the logits showing the fork first (the check stops if one does).

The shift is larger at the median than in Phase 4's batches (0.033 to 0.037 against 0.008 to 0.009 at 8 and 16) with the same maximum (0.26 to 0.27 in both). My reading, not isolated: in Phase 4 every batch drained to one, two or three sequences, which the matrix-vector kernel computes exactly as it does a solo run, so many steps had no shift at all; here arrivals keep four or more requests running for most steps.

The sequential engine gives the same 16 replies as the batched engine does alone, at 4, 8 and 16 slots: 16 of 16 identical each time. So a request alone on the continuous server is the sequential server, and in company it is that up to flips at near-ties: 9 forks in the 48 requests of the three continuous runs, none earlier than token 24.

What this run adds beyond Phase 4: requests joining a running batch (15 of 16), waiting for a slot, and being moved to another seq id while they run (9 to 14 moves per run). The logits of a moved request stay at drift scale, so the copy of a KV stream is exact on this model as it is on the tiny one.

Tests: 209 pass. The mock-engine tests through the API are in `tests/test_batched_engine.py`: admission and retirement step by step, with requests ending by max_tokens and by a stop sequence, continuous against static (`test_continuous_admits_into_a_freed_slot_and_static_waits_for_the_batch`); cancellation by a client that disconnects while generating and while queued, streaming or not; and the same replies as the sequential mock engine at 1, 2 and 16 slots.

## 2026-12-16 — Phase 5 predictions: sequential, static and continuous on baseline_mix (written before the benchmarks)

**Michael's prediction**, verbatim:

> At concurrency 8 (baseline_mix), continuous batching cuts TTFT p50 from 31.7 s to ~2-4 s, but aggregate throughput barely moves (~35 tok/s vs 31.5): 8 running sequences sit in the 4-8-token kernel band (~17 ms per sequence per step), and the workload is prefill-heavy (~1.4 s of prefill vs ~2.5 s of decode per request). Per-request decode falls from ~45 to ~7 tok/s, so mean latency stays ~30 s. Static is worse than continuous on short-request latency. At concurrency 16, continuous reaches ~55-60 tok/s because 16 sequences use the matrix-matrix kernel; prefill then caps throughput near ~80 tok/s.

**Claude's prediction**, added on my own account. It comes from a paper model of the engine loop, not from a feeling: the 48 requests of baseline_mix with their token counts, prefill at 557 tok/s, the step times by number of running sequences measured in `bench/results/kv_layout.md` (consecutive ids), 1 ms on top for every sampled token, a closed loop of 8 or 16 clients, and static admitting only into an empty batch. On the one case already measured it gives 31.9 tok/s, TTFT p50 31.8 s and short-request latency p50 32.6 / p99 40.9 s for the sequential server with 8 clients, against the recorded 31.5, 31.68, 31.68 and 41.30.

| run | tok/s | TTFT p50 (s) | short requests: latency p50 (s) | short requests: latency p99 (s) | per-request decode tok/s, p50 |
|---|---:|---:|---:|---:|---:|
| 8 clients, static | 36 | 15 | 21 | 37 | 10 |
| 8 clients, continuous | 36 | 2.1 | 8.7 | 17 | 5 |
| 16 clients, sequential | 32 | 64 | 67 | 78 | 45 |
| 16 clients, static | 41 | 25 | 33 | 64 | 6 |
| 16 clients, continuous | 56 | 4.1 | 12 | 30 | 5 |

What I expect beyond Michael's numbers, which the model agrees with nearly everywhere:

- At 8 clients static and continuous have the same throughput, within about 2%. A full batch of 8 sits in the expensive 4-to-8 band, and a static batch that drains passes through the cheap 1-to-3 band, so keeping the batch full buys nothing on this backend. The gate's "at equal throughput" should hold without any tuning. At 16 clients it does not: continuous is about a third faster than static.
- Continuous halves the short requests' p99 latency against static at both concurrencies (17 against 37 s, 30 against 64 s), and what sets its p99 is the opening burst, not the steady state: all clients arrive at once and their prompts are prefilled one after another before the first shared step, 12.6 s for the first 8 prompts and 26.2 s for the first 16.
- Long requests pay for it. With every joiner's prefill pausing the batch, latency p99 over all requests is about 66 s with continuous at 8 clients, against 46 s sequential.
- Per-request decode comes out nearer 5 tok/s than 7.
- Static's first batch is a single request (there is no batching window), the second one is everyone else.

## 2026-12-16 — Phase 5: sequential, static and continuous on baseline_mix, measured, against both predictions

Five results of three runs each, 06:25 to 07:12, each against a freshly started server: AC power (battery 80% throughout), Low Power Mode off, no other model process, GPU 0 to 3% busy before each start, clean tree. Full tables, the server-log analysis and the chart are in `bench/results/phase5.md`; the sequential row for 8 clients is the recorded `flash_attn` baseline of 2026-12-15.

| clients | mode | tok/s | TTFT p50 (s) | short requests: latency p50 (s) | short requests: latency p99 (s) | latency p99, all (s) | per-request decode tok/s, p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | sequential | 31.5 | 31.68 | 31.68 | 41.30 | 46.27 | 45.6 |
| 8 | static | 37.1 | 14.13 | 21.14 | 36.65 | 47.38 | 9.2 |
| 8 | continuous | 36.7 | 1.68 | 8.59 | 17.09 | 65.49 | 5.1 |
| 16 | sequential | 32.1 | 63.55 | 69.82 | 85.30 | 87.31 | 46.5 |
| 16 | static | 43.3 | 22.44 | 35.53 | 60.75 | 75.24 | 5.6 |
| 16 | continuous | 58.4 | 3.13 | 11.50 | 29.65 | 79.02 | 4.8 |

**The gate.** "Continuous beats static on short-request latency at equal throughput on the standard scenario": 17.09 against 36.65 s at p99 and 8.59 against 21.14 s at p50, at 36.7 against 37.1 tok/s. Continuous is 1.0% behind on throughput, and that is a real difference (each mode's three runs agree to within 0.02 tok/s). I have not declared the gate closed: whether 1% is "equal" is Michael's call.

**Against Michael's prediction.** Right on nearly every count. TTFT p50 with 8 clients came out at 1.68 s, just under his 2 to 4 s. Throughput 36.7 tok/s against his 35. A step of 8 sequences costs 17.6 ms per sequence (his 17), a request costs 1.37 s of prefill and 2.40 s of decode (his 1.4 and 2.5), mean latency is 29.9 s (his 30; sequential 33.7), static is worse than continuous on short-request latency, and 16 clients give 58.4 tok/s (his 55 to 60). One number is off: per-request decode fell to 5.1 tok/s, not 7. One token per 141 ms step is 7.1 tok/s; the pauses for other requests' prefills take it to 5.1. The last claim, that prefill caps throughput near 80 tok/s, was not tested, since no run had more than 16 sequences. What the logs give is the arithmetic around it: prefill alone caps this workload at 104 tok/s (64.7 s for the prompts of one run), 16 sequences always running would give 64, and 80 needs decode at about 340 tok/s, which is what Phase 4's sweep measured at 32 sequences.

**Against mine** (predicted / measured):

| run | tok/s | TTFT p50 (s) | short p50 (s) | short p99 (s) | decode tok/s, p50 |
|---|---:|---:|---:|---:|---:|
| 8 clients, static | 36 / 37.1 | 15 / 14.13 | 21 / 21.14 | 37 / 36.65 | 10 / 9.2 |
| 8 clients, continuous | 36 / 36.7 | 2.1 / 1.68 | 8.7 / 8.59 | 17 / 17.09 | 5 / 5.1 |
| 16 clients, sequential | 32 / 32.1 | 64 / 63.55 | 67 / 69.82 | 78 / 85.30 | 45 / 46.5 |
| 16 clients, static | 41 / 43.3 | 25 / 22.44 | 33 / 35.53 | 64 / 60.75 | 6 / 5.6 |
| 16 clients, continuous | 56 / 58.4 | 4.1 / 3.13 | 12 / 11.50 | 30 / 29.65 | 5 / 4.8 |

The paper model was within 6% on throughput and on the short requests' p99 in the four batched runs. It was too slow everywhere because it charged 1 ms for each sampled token; the server's step times, which include sampling, sit about 1 ms above the replay's for a whole step of 8, so the cost is nearer 0.1 ms a token. It was 20 to 25% too pessimistic on TTFT under continuous. And it had static's first batch wrong: I expected a single request, with everyone else in the second batch. The burst went in as one batch in five of the six static runs, because the engine thread tokenizes each prompt as it takes it from its inbox and the other requests arrive meanwhile.

**What the measurement showed that neither prediction said.**

- Static batches are not full. With 8 slots a run's batches are 8, 5, 4, 6, 4, 7, 5, 5, 4: the clients whose requests end in a batch's last step have not sent their next one when the next batch is admitted, so the population splits and the mean step carries 3.45 sequences. On this backend that costs static nothing, because 2 or 3 sequences a step yield more tokens per second (62 to 64) than 8 (57). It is why static is 1% ahead at 8 clients.
- Static depends on arrival timing. With 16 clients two runs formed batches of 16, 12, 10, 10 and gave 43.3 tok/s; in the third the burst split 2 + 14 and the run gave 40.8. Continuous repeats to about 0.1 tok/s.
- Continuous's short-request p99 is the opening burst and nothing else: 17.1 s with 8 clients, 29.6 s with 16, the time to prefill the burst's prompts one after another plus 32 steps. After the burst a short request takes 8.6 s at the median and at most 11.5 s with 8 clients. So the p99 in the chart is a property of a closed loop that starts all clients at once, and the steady-state gap to static (median 24.4 s) is wider than the chart shows.
- Long requests pay. Latency p99 over all requests rises from 46 s (sequential) to 65 s under continuous with 8 clients, and the 256-token requests' median from 36 to 53 s. This is pause-the-world prefill: prefill is 205.7 s of the 565.5 s the 8-slot continuous server spent in the model, and every second of it stops every running request.
- Memory at 16 slots: the server holds 10.4 GiB, free memory falls to 11%, the pressure level goes to 2 (warning), and 47 to 60 MB were swapped out per result. Step and prefill times did not move (a step of 16 takes 98 to 100 ms, prefill 550 tok/s), so the 4096-token limit stands, with that cost to whatever else is running.

**Not done, for the stretch list rather than this phase.** Padding a step of 4 to 8 sequences to 9 tokens would move it to the matrix-matrix kernel (a step of 10 takes 87 ms where a step of 8 takes 141). By arithmetic that is about a third more throughput at 8 clients; it is untested. Splitting such a step into passes of at most 3 is the other way out of the band. Neither is implemented. When several requests retire in the same step, the engine can move a request that is itself about to retire: a wasted stream copy of about 12 ms, at most one per retirement, under 0.3% of a run. Static has no batching window. Prefill is not chunked.

**Choices I made without asking, for review.**

- `SLM_SCHEDULER` still defaults to `sequential`. Continuous is ready to be the default; I left the switch to Michael because it changes what `python -m server` does and its memory use (4 GiB of KV cache at the default 8 slots).
- The sequential baseline for 8 clients was not re-run tonight; the comparison uses the recorded one, as instructed. Tonight's 16-client sequential run puts the same engine at 32.1 tok/s, 2% above the recorded 31.5.
- Extra runs beyond the brief: three memory-control replays (`kv_layout_16x2048`, `kv_layout_16x4096_repeat`, `kv_layout_16x2048_repeat`) and the static-mode pass of the correctness check.
- Engine changes after step 1: seq-id compaction (step 2's decision), and a step that fails half-way now fails every request holding a slot and empties the context.
- New bench code: `bench/kv_layout.py`, `bench/continuous_check.py`, `bench/compare.py`, and `comparison_chart_svg` in `bench/stats.py`.
- I added my own prediction next to Michael's before the benchmarks.

## 2026-12-16 — Fix: token pieces longer than 32 bytes were dropped from served text

Finding 1 of `docs/code-review-2026-12-16.md`. `Llama.detokenize` in llama-cpp-python 0.3.35 reads each piece into a 32-byte buffer. For a longer piece llama.cpp returns the negative of the size it needs, and the result is empty: the sequential engine counted the token in `completion_tokens` and served no text for it. The batched engines were not affected. Both now use `_token_piece` in `server/engine.py`, which retries with the size asked for; `tests/test_engine.py` walks the vocabulary through the sequential engine.

In Phi-4-mini's vocabulary (vocab-only load) 266 of 200,064 pieces are longer than 32 bytes, the longest 128, and `llm.detokenize` returned `b""` for all of them. How often the model emits them was not measured.

- 58 are whitespace only, e.g. 35 spaces (id 3523) and 128 spaces (id 72056).
- 103 are rules and other runs of one or two characters, e.g. 64 `-` (id 7535), 72 `*` (id 12217), 64 `=` (id 17686).
- 105 are other text, mostly non-Latin, e.g. ` საქართველოს` (id 43652, 34 bytes), `ありがとうございました` (id 113862, 33 bytes), ` государственного` (id 179078, 33 bytes), and one ASCII piece, `("--------------------------------` (id 160255).

## 2026-12-16 — Decision: Phase 5 gate closed

Gate closed (Michael, 2026-12-16): continuous's 1.0% lower throughput than static (36.7 vs 37.1 tok/s) is accepted as equal, given short-request p99 of 17.09 vs 36.65 s.

## 2026-12-19 — Phase 5.5 (chunked prefill): predictions, written before any engine code or measurement

Unattended overnight run on Michael's brief (00:15): chunked prefill in the continuous engine, `SLM_PREFILL_CHUNK` prompt tokens of joiners per step next to one token of every running request, benchmarked at chunk 0, 128, 256 and 512 on baseline_mix with 8 and 16 clients. Michael gave no prediction of his own. The gate he suggests is "long requests faster than Phase 5 continuous, with TTFT p50 and short p99 within 10% of Phase 5's".

**Claude's prediction**, on my own account. In one sentence: chunking will not make the long requests faster on this engine, because the work is the same and llama.cpp does not batch it together; it moves waiting from running requests to joining ones.

Why, before the numbers. I read llama.cpp's batch splitting at the pinned version (`llama-batch.cpp`, `split_equal`, which `llama_kv_cache::init_batch` uses whenever sequences have KV streams of their own). A `llama_decode()` holding one token for each of n running sequences and C prompt tokens of a joiner is computed as two passes over the model: one with a single token from each of the n + 1 sequences, then one with the joiner's other C - 1 tokens. So a mixed step costs a decode step plus a prefill pass, the same GPU work Phase 5 does one after the other. A 256-token request needs 255 decode steps either way, and every prompt that arrives during its life is still prefilled on the same GPU during its life. In a closed loop the sum of all latencies is clients x wall time, so with the work unchanged the mean latency is unchanged, and what a running request gains by not standing still it pays back in slower steps.

The numbers come from a replay of the engine loop on paper (not from the model): the 48 requests with their real token counts and Phase 5's opening-burst order, a closed loop, a request admitted at the first step after it arrives, the decode step times by tokens in the pass from `bench/results/phase5.md` (9, 11, 13 and 15 interpolated), and a prompt pass of T tokens behind ctx tokens costing 11 + 1.71 T + 0.000107 T (ctx + T/2) ms (the first two terms from the Phase 4 sweep's prefill column, the third set so that baseline_mix's prompts come out at Phase 5's 551 tok/s). Mixed steps are split into passes the way `split_equal` splits them. Check on what is already measured: at chunk 0 the replay gives 36.8 tok/s, TTFT p50 1.66 s, short p99 17.12 s and a 256-token median of 52.97 s with 8 clients (measured 36.7, 1.68, 17.09, 53.07), and 58.7, 3.03, 29.56 and 56.22 with 16 (measured 58.4, 3.13, 29.65, 56.57). It only matched TTFT after I made requests sent at the same moment arrive shortest prompt first, which is what every Phase 5 run shows (the API tokenizes before it queues).

| clients | chunk | tok/s | TTFT p50 (s) | short requests: latency p99 (s) | 256-token requests: latency p50 (s) |
|---|---|---:|---:|---:|---:|
| 8 | 0, re-measured | 36.7 | 1.7 | 17.1 | 53.0 |
| 8 | 128 | 35.4 | 2.0 | 15.5 | 53.7 |
| 8 | 256 | 36.1 | 1.5 | 19.8 | 53.1 |
| 8 | 512 | 36.4 | 1.4 | 19.6 | 53.2 |
| 16 | 0, re-measured | 58.5 | 3.1 | 29.6 | 56.4 |
| 16 | 128 | 55.9 | 4.6 | 43.9 | 58.2 |
| 16 | 256 | 57.9 | 3.0 | 38.6 | 55.2 |
| 16 | 512 | 59.1 | 3.1 | 35.8 | 54.2 |

What I am claiming, so that the scorecard can say right or wrong:

1. Chunk 0 reproduces Phase 5 within 2% on throughput at both client counts (it is the same code path).
2. The 256-token requests' median stays within 4% of chunk 0 at every chunk size and both client counts. The suggested gate's first clause therefore fails, or passes by a margin too small to mean anything: no chunk size makes them 10% faster.
3. Throughput is never more than 1% above chunk 0 and falls as the chunk shrinks: about 1% lower at 512, 2% at 256, 4 to 5% at 128. Smaller chunks mean more passes, each with its fixed cost, and more steps in which a slot holds a request that is not decoding yet.
4. Short-request p99 gets worse with 16 clients at every chunk size, by 20 to 50%, worst at 128. It is set by the opening burst: the burst's prompts are now prefilled with a decode pass riding on every chunk, so the last two short requests of the burst (1,600-token prompts) get their first token at 29 to 37 s instead of 23.6 and 26.5 s. With 8 clients it lands within about 15% either side of 17.1 s, and which side depends on one request (see the caveat).
5. TTFT p50 is within 15% of chunk 0 at 256 and 512 and clearly worse at 128 (about +20% with 8 clients, +50% with 16). Mean TTFT, a steadier number, rises at every chunk size: with 8 clients from 2.5 s to 2.6 (512), 2.8 (256) and 3.8 s (128); with 16 from 5.3 s to 5.4, 6.0 and 8.0 s.
6. Latency p99 over all requests rises (65 s to 67 to 71 s with 8 clients, 79 s to 81 to 85 s with 16): the last long request of the burst gets its first token later.

How sure. Throughput and the 256-token median: fairly, because they follow from work being conserved; if the step with two passes costs 15 ms more than its parts, or a prompt pass has a fixed cost of 36 ms rather than 11, throughput at 128 drops to 34.5 (8 clients) and 54 (16) and nothing else changes sign. TTFT p50 and short p99 with 8 clients: not very. With 48 requests the p99 of 15 short requests is the slowest one, and TTFT p50 sits in a gap of the distribution (Phase 5: 24 requests at or under 1.35 s, 24 at or over 2.02 s), so one request changing places moves either by 0.5 s or more. The direction at 16 clients I do trust.

What would prove the model wrong: the 256-token median more than 4% below chunk 0 at any chunk size (the two passes would have to cost less together than apart), or throughput above chunk 0 by more than 1%.

What would make chunking pay, untested and not part of tonight's brief: one pass for decode and prompt tokens together. With the shared KV buffer (`kv_unified`) llama.cpp uses `split_simple`, which takes the tokens of a `llama_decode()` in order into one pass. The 7 decode tokens of a mixed step with 8 clients would then ride on a 256-token pass instead of costing a 141 ms pass of their own. Phase 5 chose per-sequence streams on a measurement that had no mixed steps in it, and `kv_unified` is still unverified on Phi-4-mini.

Calls made without asking, which the prediction depends on:

- The chunk is a budget per step for all joiners together, given out first come, first served: the oldest joiner takes what it needs, the next gets what is left.
- A request is admitted only in a step that still has budget for at least one of its prompt tokens. Otherwise it would hold a slot, a KV reservation and a seq id while getting nothing, and an unfed seq id between fed ones splits the decode pass (2.8 times the step time at 16, `bench/results/kv_layout.md`). So every request that holds a slot is in every step's `llama_decode()`, and "admitted" still means "its prefill has started".
- Chunks apply even when nothing is running yet (the opening burst), so that cancellation always takes effect within one step.
- `static` ignores `SLM_PREFILL_CHUNK`: the brief says static stays unchanged.
- A step must be one `llama_decode()`, and chunk 512 plus 16 running tokens exceeds the context's `n_batch` of 512. With a chunk the context is created with `n_batch` = chunk + `SLM_MAX_SEQS` (`n_ubatch` stays 512); with chunk 0 nothing about the context changes.
- The paper model stays in my scratch directory, as Phase 5's did; this entry describes it.

## 2026-12-19 — Phase 5.5, step 2: chunked prefill in the continuous engine

Work is on the branch `chunked-prefill`, cut from `main` at 86ac2b2. `main` itself is untouched (see the calls below).

`SLM_PREFILL_CHUNK` (default 256) is a budget of prompt tokens per decode step. The scheduler plans it (`server/scheduler.py`, `Scheduler(prefill_chunk=N)`), and the engine does what the plan says:

- A step's budget goes first to the request whose prompt is part-way in, then to the head of the queue, which is admitted only if at least one token of budget is left for it. So at most one request is part-way through its prompt at any time, the others wait in the queue (still counted in `/metrics` `queue_depth`), and admission stays first come, first served.
- `StepResult.prefilled` lists (request, slot, prompt tokens) for the step. The engine builds one feed from it and from `advanced`: the next slice of each listed prompt, and one token for every other running request. That is one `llama_decode()` per step, with every seq id in it, so the single tokens still form one pass.
- A request is in `advanced` only from the step that carries the last of its prompt, and its first token is sampled from that step's logits.
- Cancellation needs nothing new: the engine reads its inbox before every step, so a request cancelled during its prefill is retired by the next step, which also gives its slot and what is left of the chunk to the next request in the queue.
- `SLM_PREFILL_CHUNK=0` takes the Phase 5 path, unchanged: `prefilled` stays empty and each admitted prompt is decoded whole by `_prefill()`. `static` always takes that path, and `sequential` is another engine altogether.

Calls made without asking, beyond those listed with the prediction:

1. Branch, not `main`. The brief says to commit at each step and not to merge. The default it asks for (256) changes what `SLM_SCHEDULER=continuous` does, and my prediction is that it does not help, so I did not want it on `main` before Michael has seen the numbers. My first commit of the night (the prediction) was made on `main` by mistake; I moved it to the branch and put `main` back to 86ac2b2. Nothing was pushed.
2. A step that llama.cpp refuses now fails every request holding a slot, not only the joiner, because they share the `llama_decode()`. With chunk 0 a refused prompt still fails only its own request.
3. Logits are still requested for the last token of every chunk, though only the last chunk's are used. It costs one output row per step and keeps `BatchedLlama.decode()` as it was.
4. The engine's shutdown log gained a line per kind of mixed step ("steps with a prompt chunk and N tokens out"), with their count, mean time and prompt tokens, so that the benchmark can separate them from plain decode steps.
5. With chunk 512 and 16 slots the context gets `n_batch` 528. At 128 and 256 it stays 512, so those contexts are Phase 5's.
6. README: one paragraph for the new variable. No changelog paragraph yet; the gate is open.

Review finding 8 (`docs/code-review-2026-12-16.md`): `generate_static()` now clears the current batch's slots in a `finally`. Only an exception leaves a batch behind, and its sequences that had already finished were not in the `decode()` that failed, so nothing else cleared them. `tests/test_batching.py` runs a batch into a refused `llama_decode()` and then runs the same prompts again on the same model.

Tests: 290 pass (210 before). New: the scheduler's chunk plan step by step, with leftover budget, cancellation part-way and the KV budget, and its invariants on the scripted workload at chunks of 1, 7, 16 and 1000; the engine against that plan tick by tick on the toy model (which changes every later token if a prompt slice is out of order or in the wrong slot), alone against in company at chunks of 1, 4 and 100; cancellation part-way through a prefill, by hand and through the API with a client that disconnects; a refused step and a bug in a step with a request part-way in; the mock API against the sequential engine at chunks of 2, 4 and 256; the chunk 0 path through `build_engine`; the environment variable; and on the tiny model, greedy replies at chunks of 4 and 256 against the sequential engine, and a 513-token `llama_decode()`.

Mutation check: 27 breakages of the new code, 26 caught. The survivor was a condition that could not be false (a request listed in `prefilled` is never one that has ended, since the inbox is read before the step is planned), so I removed the condition.

One existing test needed a decision. `test_seeded_sampling_matches_the_sequential_engine` failed at 2 slots once 256 became the default: the reply to "Count from one to twenty in words" came out as "from 1 to" instead of "from one to twenty", the same reply and the same token that Phase 5 saw leave at 4 slots. I checked that it is drift and not bookkeeping before touching the test. On the tiny model, alone on the engine: with the prompt in one chunk the logits are bit-identical to chunk 0; with chunks of 4 or 7 they move by at most 0.026 over the top 8 logits of every step, and all greedy replies are identical at 1, 2 and 4 slots. So the prompt's KV entries are the same up to the kernel that computed them, and a sampled draw next to a boundary can still tip. The test now prefills whole (chunk 0), which is what it was written to compare, and a new greedy test covers the chunked path. Consequence for users: with a chunk, a fixed seed reproduces a reply in fewer situations than before, since even a request alone on the server has its prompt computed in other passes than the sequential engine uses once the prompt is longer than the chunk.

## 2026-12-19 — Phase 5.5, step 3: correctness of chunked prefill on Phi-4-mini

`bench/chunked_check.py` (new; it reuses `bench/continuous_check.py` and `bench/batch_check.py` without changing them). Untimed, 01:00 to 01:20, AC power.

    python -m bench.chunked_check --chunks 16 128 256 512 --max-seqs 8 16 --max-new 200

Phase 5's check could not exercise chunks: its 16 questions are 10 to 21 prompt tokens. Here the same questions stand behind preambles of 0, 450 and 1,400 filler words in turn, so the prompts are 10 to 21, 491 to 507 and 1,493 to 1,516 tokens. Greedy, up to 200 new tokens. Chunk 16 is not a setting anyone would run; it is there because it puts 639 chunk steps into a pass where 512 puts 26.

- Reference: every question alone on a continuous server with `SLM_PREFILL_CHUNK=0`. 1,795 tokens, 9 replies end on their own, 7 run to the limit. The top logit leads the runner-up by 1.82 at the median and by under 0.028 in 1% of the 1,804 steps.
- Control, as in Phase 5: measured against the wrong question's reference run, the shift is 28.80 at the median and never under 4.32 (443 steps).
- Per chunk size and slot count, two passes against a server with that chunk: every question alone (only the chunking differs from the reference), then all 16 as streams 0.25 s apart (14 or 15 of 16 admitted into a running batch, up to 14 running, up to 12 waiting, every chunk step but one beside requests that were generating, 2 to 11 moves to another seq id).

| chunk | slots | pass | identical | forked | shift: median | p99 | max |
|---|---|---|---|---:|---:|---:|---:|
| 16 | 8 | alone | 16 of 16 | 0 | 0.0049 | 0.0406 | 0.5185 |
| 16 | 8 | together | 15 of 16 | 1 | 0.0231 | 0.1418 | 1.3442 |
| 16 | 16 | alone | 16 of 16 | 0 | 0.0049 | 0.0406 | 0.5185 |
| 16 | 16 | together | 15 of 16 | 1 | 0.0229 | 0.1464 | 1.3442 |
| 128 | 8 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 128 | 8 | together | 13 of 16 | 3 | 0.0353 | 0.1435 | 1.0592 |
| 128 | 16 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 128 | 16 | together | 13 of 16 | 3 | 0.0387 | 0.1470 | 1.2264 |
| 256 | 8 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 256 | 8 | together | 14 of 16 | 2 | 0.0349 | 0.1454 | 0.5990 |
| 256 | 16 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 256 | 16 | together | 13 of 16 | 3 | 0.0389 | 0.1509 | 1.3702 |
| 512 | 8 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 512 | 8 | together | 14 of 16 | 2 | 0.0349 | 0.1469 | 1.1099 |
| 512 | 16 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 512 | 16 | together | 14 of 16 | 2 | 0.0380 | 0.1408 | 0.2945 |

What it shows:

- **Chunking alone changes nothing at 128, 256 and 512**: a request alone on a chunked server gets logits bit-identical to its prompt decoded whole, at every step of all 16 replies, including the 1,500-token prompts that take 3 to 12 chunks. At 16 the logits move (0.005 at the median) and all 16 replies are still identical.
- **Flips only at near-ties.** Over the 16 server passes there are 17 forks, and they are 3 places: question 12 at token 24 (reference margin 0.0109), question 0 at token 41 (0.0109) and question 10 at token 57 (0.0006), against a median margin of 1.82. Each picked the reference's runner-up, with a shift of 0.03 to 0.05 at the fork and at most 0.16 before it; against another question's reference run the same rows are 5.6 to 10.5 away. All 17 get the verdict "float drift".
- **The forks come from company, not from chunks.** No "alone" pass forks. A chunk-0 server sent the same staggered requests forks questions 10 and 12 at the same tokens (scratch run, 8 slots), which is the Phase 5 behaviour on these prompts.
- **The sequential engine** gives all 16 reference replies to the character.
- **One step carries every shift above 0.3.** The maxima in the table (0.5 to 1.37) are larger than Phase 5's 0.27, so I looked before calling them drift. They are all the same step: question 11, token 40 of 102, where the reference's top logit leads by 12.3. At that step a chunk-0 server in company moves 0.19 (its third-largest shift), chunk 16 alone 0.52, chunk 256 in company 0.60, chunk 16 in company 1.34. Leaving that step out, no pass exceeds 0.24. Question 11's reply is identical in every pass. A wrong prompt slice or a wrong seq id would show at the control's scale from the first step on, not at one step in the middle of one reply. Why this step is that sensitive, I did not isolate.

Not covered: sampled replies (temperature above 0) through the chunked server on Phi-4-mini, which Phase 5 did not compare either; the tiny-model test pins that comparison to chunk 0 for the reason given in step 2.

### A failure on the way that is not about chunks: two processes on the GPU

The first run of the check died at chunk 16 with 16 slots: `llama_decode returned -3` (llama.cpp's "compute failed") for a request alone on the server, HTTP 500. The same configuration then passed twice. It reproduces when my own `pytest` run (the tiny model on Metal) overlaps a 16-slot Phi-4-mini server: on the second try the failing step was a plain one-token decode on the chunk-0 reference server, so the Phase 5 path fails the same way. One suite run that overlapped the first check also had 2 failures (I ran it through `tail -1` and did not capture which tests); the suite passed 290 of 290 in the nine runs since, including runs under GPU load from an 8-slot server and under 16 CPU-bound processes.

- This is a finding about the server, not about tonight's change: with 16 slots (10.4 GiB) on this 18 GiB machine, another Metal process can make a decode step fail, and a failed step fails every request in it. I did not look for the cause (memory or command-buffer contention) and did not see it with 8 slots.
- For the benchmarks it means the brief's rule matters for more than timing: a `pytest` from a worktree during a 16-client run could produce errors, not only noise. The runner checks before the server starts and before each of the three runs, keeps watching during a run, and a result with errors or with such a process seen is measured again under a new name.

## Phase 5.5, step 4: a control before the write-up (prediction, written 03:10 before measuring it)

The ten results are in (0 errors, each committed by the driver). Before writing them up, one thing does not reproduce Phase 5: at chunk 0 every latency matches Phase 5's file to 0.5% and throughput to 0.3%, but TTFT p50 is 1.26 s against 1.68 s at 8 clients and 3.65 s against 3.13 s at 16.

What I see in the per-request records: the first 8 (or 16) requests start within a millisecond of each other, the engine admits them in the order they reach it, and each waits for the prefills ahead of it. In Phase 5's file that order is shortest prompt first (63 tokens, then the four ~540s, then the three ~1,600s). In all six chunk-0 runs tonight requests 0 and 1 (542 and 1,608 tokens) go first, then the rest by size. With 48 requests a run, the order of that first wave moves the median.

Two candidate causes, which the data so far cannot separate: my runner (`bench/chunked_prefill.py` calls loadgen's `run_once` from its own process: no connection limit, a pause before each run, a watcher thread), or something about tonight's session or code that shifts a millisecond-level race between connection setup and tokenizing.

Control: the same server settings as `chunked_c8_chunk0`, measured with Phase 5's harness, `python -m bench.loadgen bench/scenarios/baseline_mix.json --runs 3`, into `chunked_c8_chunk0_loadgen`.

My prediction (Claude's): throughput 36.7 to 36.9 tok/s and the 256-token median 52.9 to 53.1 s either way. On the order I am not confident: 60% that the CLI shows Phase 5's shortest-first order again (TTFT p50 near 1.68 s), which would make the runner the cause; 40% that it shows tonight's order (near 1.25 s).

### Outcome of the control (03:10 to 03:20)

`chunked_c8_chunk0_loadgen`: 36.8 tok/s, 256-token median 52.95 s, 0 errors, as predicted. On the order my 60% guess was wrong: the loadgen command line shows tonight's order, not Phase 5's, so the runner is not the cause. TTFT p50 of its three runs: 1.21, 1.97 and 1.26 s from one server.

A correction to what I wrote above before measuring: "requests 0 and 1 go first in all six chunk-0 runs" is true of four of the six. What holds in all nine chunk-0 runs tonight is narrower: request 0 is served first and the 1,608-token request 1 second to fourth, where Phase 5's three runs served request 1 sixth, after every shorter prompt. I do not know what differs between the two sessions.

Calls: the control is an eleventh result the brief did not ask for; it cost 10 minutes and removes the question whether a harness I wrote moved the numbers. Its preconditions were checked once, before the server started, not between runs. Its metadata says "8dc9940 + uncommitted changes" because the chart file was in the tree, untracked. I had typed the time of the preflight into its note as 03:21 from a guess; I corrected that to 03:10 in the `.md` and `.json` before committing, which is the only hand edit of a result file tonight.

## Phase 5.5, step 4: benchmarks of chunked prefill

Results and chart: `bench/results/chunked_prefill.md`. Ten results by the driver between 01:38 and 03:07, each 3 runs on a fresh server, each committed before the next; 0 errors, no re-measurement needed, no foreign process seen, AC power throughout.

| clients | chunk | tok/s | TTFT p50 (s) | short p99 (s) | 256-token p50 (s) |
|---|---|---:|---:|---:|---:|
| 8 | 0 | 36.8 | 1.26 | 17.31 | 53.00 |
| 8 | 128 | 35.3 | 3.24 | 20.52 | 53.55 |
| 8 | 256 | 36.0 | 1.60 | 20.87 | 53.49 |
| 8 | 512 | 36.4 | 1.45 | 20.11 | 53.34 |
| 8 | 0 again | 36.8 | 1.21 | 17.07 | 52.98 |
| 16 | 0 | 58.5 | 3.65 | 29.58 | 56.33 |
| 16 | 128 | 54.6 | 5.32 | 45.70 | 60.22 |
| 16 | 256 | 57.1 | 3.88 | 39.54 | 56.14 |
| 16 | 512 | 58.4 | 3.53 | 36.42 | 55.65 |
| 16 | 0 again | 58.6 | 3.65 | 29.57 | 56.35 |

What it says, in the order it matters:

- **The long requests are not faster.** Within 1% of chunk 0 with 8 clients (slower), 0.3% and 1.2% faster at chunk 256 and 512 with 16 clients, 7% slower at chunk 128. The 53 s of a 256-token request is 256 steps plus everyone else's prefill during its lifetime, and chunking does the same prefill in the same lifetime.
- **The short p99 is worse at every chunk size**, 16 to 21% with 8 clients and 23 to 54% with 16. It is set by the first wave: the request at the back of the queue now waits for the tokens of those ahead of it as well as their prompts.
- **Running requests no longer stand still**: about 12 s (8 clients) and 25 s (16 clients) in one step under chunk 0, against steps of 0.3, 0.5 and 0.8 s on average at 128, 256 and 512. This is from the engine logs; loadgen does not record gaps between tokens.
- **The cost is one extra pass per chunk step**, 18 to 29 ms, so throughput falls 1, 2 and 4% with 8 clients and 0.2, 2.5 and 7% with 16.
- **Chunk 512 measures better than 256 in every column** at both client counts. What 256 buys over 512 is a shorter step (0.5 against 0.8 s on average, about 0.6 against 1.0 s for a full chunk), which is the bound on a pause and on cancellation.
- **TTFT p50 on this scenario depends on the order of the first wave** and ranged from 1.21 to 1.97 s between runs of one chunk-0 server. Phase 5's 1.68 s is inside that range. This also touches the Phase 5 write-up, which quotes "1.7 s at the median"; I did not edit it.

Calls made in this step:

- The runner calls loadgen's `run_once`, `report_markdown` and `stats.median_summary` instead of its command line, so that it can check the preconditions before each of the three runs. No file of the other agent was edited. The control above shows the two harnesses agree.
- Preconditions before the server starts and before every run: AC power, Low Power Mode off, three GPU readings of at most 10% (an idle desktop read 0 to 5%), and no `pytest`, `uvicorn` or `python -m server` process anywhere other than the runner's own server. The brief says "from other folders"; I did not try to tell folders apart, any such process blocks a run. None was seen at any check: before each run, and every 5 s during the runner's runs.
- A closing repeat of chunk 0 for each client count, not in the brief, to bound drift: 0.2% on throughput, 0.04% on the 256-token median.
- The engine's log lines of every result are in `bench/results/<name>.server.log`. The full server output is only in the scratchpad and will not survive a reboot.
- The chart shows the repeat rows too, and differences under 1% with one decimal, since "+0%" hid what the repeats are there to show.
- The results page reports TTFT p50 as loadgen computes it and adds two figures that do not depend on the first wave's order. I did not change how any existing figure is computed.
- Rule from the last phase kept: nothing in the repository was edited and no test was run while a timed run was going.

## Phase 5.5: prediction scorecard

Predicted (01d66e0, before any code) against measured. Chunk 0 rows are the re-measurement.

| clients | chunk | tok/s: predicted | measured | TTFT p50 (s): predicted | measured | short p99 (s): predicted | measured | 256-token p50 (s): predicted | measured |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0 | 36.7 | 36.8 | 1.7 | 1.26 | 17.1 | 17.31 | 53.0 | 53.00 |
| 8 | 128 | 35.4 | 35.3 | 2.0 | 3.24 | 15.5 | 20.52 | 53.7 | 53.55 |
| 8 | 256 | 36.1 | 36.0 | 1.5 | 1.60 | 19.8 | 20.87 | 53.1 | 53.49 |
| 8 | 512 | 36.4 | 36.4 | 1.4 | 1.45 | 19.6 | 20.11 | 53.2 | 53.34 |
| 16 | 0 | 58.5 | 58.5 | 3.1 | 3.65 | 29.6 | 29.58 | 56.4 | 56.33 |
| 16 | 128 | 55.9 | 54.6 | 4.6 | 5.32 | 43.9 | 45.70 | 58.2 | 60.22 |
| 16 | 256 | 57.9 | 57.1 | 3.0 | 3.88 | 38.6 | 39.54 | 55.2 | 56.14 |
| 16 | 512 | 59.1 | 58.4 | 3.1 | 3.53 | 35.8 | 36.42 | 54.2 | 55.65 |

The six claims:

1. *Chunk 0 reproduces Phase 5 within 2% on throughput.* Right: 36.8 against 36.7 and 58.5 against 58.4. I did not expect TTFT p50 to move, and it did, by 25% and 17%, for the reason in the control.
2. *The 256-token median stays within 4% of chunk 0 at every chunk size, so the gate's first clause fails or passes trivially.* Right in five of six: +1.0, +0.9, +0.6% with 8 clients, -0.3 and -1.2% at 256 and 512 with 16. Wrong at chunk 128 with 16 clients: +6.9%.
3. *Throughput never more than 1% above chunk 0; about 1% lower at 512, 2% at 256, 4 to 5% at 128.* Right with 8 clients (-1.1, -2.2, -4.1%). With 16 clients -0.2, -2.5 and -6.7%, and my table had 512 above chunk 0 (59.1), which it is not.
4. *Short p99 worse with 16 clients by 20 to 50%, worst at 128; within about 15% either side of 17.1 s with 8 clients.* Right with 16 clients in direction and order (+23, +34, +54%). Wrong with 8: +16 to +21% at every chunk size, and my table had chunk 128 improving it to 15.5 s where it measured 20.5 s.
5. *TTFT p50 within 15% of chunk 0 at 256 and 512, worse at 128 (+20% with 8 clients, +50% with 16); mean TTFT 2.5 to 2.6/2.8/3.8 s and 5.3 to 5.4/6.0/8.0 s.* Mixed. With 16 clients right (+6%, -3%, +46%). With 8 clients +27% at 256 and +15% at 512, which is less than the chunk-0 median moves between runs of one server (1.21 to 1.97 s), and +157% at 128, which is not. The means came out as 2.61 to 2.82/2.94/3.77 s and 5.77 to 5.80/6.40/8.33 s: the increases are close to predicted, the baselines are not.
6. *Latency p99 over all requests rises: 65 to 67-71 s, 79 to 81-85 s.* Right in direction: 67.7, 69.6 and 71.9 s; 83.2, 83.2 and 87.2 s, with chunk 128 beyond the range both times.

What I got wrong and why:

- The short p99 with 8 clients. My model let the first wave's short requests finish earlier under chunking. It missed that the one at the back of the queue waits longer for its turn, because every step ahead of it now also carries tokens, and then generates beside the prompts of the requests that replaced the early finishers.
- Chunk 128 with 16 clients, on every metric. 909 chunk steps at 29 ms extra each is 7% of the engine's time; I had assumed about 4%.
- The TTFT p50 baseline. I took Phase 5's 1.68 s and 3.13 s as properties of chunk 0. They are properties of chunk 0 and of one order of the first wave.

## Phase 5.5, step 5: a proposed gate (not closed; Michael decides)

The gate suggested in the brief: "long requests faster than Phase 5 continuous, with TTFT p50 and short p99 within 10% of Phase 5's". Against tonight's chunk 0:

| clients | chunk | long requests faster? | TTFT p50 within 10%? | short p99 within 10%? |
|---|---|---|---|---|
| 8 | 128 | no, +1.0% | no, +157% | no, +19% |
| 8 | 256 | no, +0.9% | no, +27% | no, +21% |
| 8 | 512 | no, +0.6% | no, +15% | no, +16% |
| 16 | 128 | no, +6.9% | no, +46% | no, +54% |
| 16 | 256 | yes, -0.3% | yes, +6% | no, +34% |
| 16 | 512 | yes, -1.2% | yes, -3% | no, +23% |

Against Phase 5's file instead, four TTFT cells flip: with 8 clients chunk 256 and 512 pass (-5% and -14% against 1.68 s), with 16 clients they fail (+24% and +13% against 3.13 s). That is the order of the first wave again. The other two columns and the verdict do not change.

**As suggested, the gate is not met at any chunk size**, and no chunk size can meet its first clause by more than a percent: chunking moves prefill work between steps, it does not remove any. If this is the gate, Phase 5.5 fails it and `SLM_PREFILL_CHUNK` should default to 0.

What I would propose instead, since the change does deliver the other half of the brief's "why" (a prefill can be cancelled, and nobody pauses for a whole prompt):

1. A disconnect during a prefill frees its slot within one step. Met, by tests; not timed on Phi-4-mini.
2. No running request waits longer than one chunk step between tokens: at most 1.5 s at the default chunk, where chunk 0 pauses for 12 s (8 clients) and 25 s (16 clients). Supported by the engine logs (full-chunk steps average 0.45 to 0.62 s at chunk 256) but **not measured as stated**: it needs the longest gap between tokens per request, which loadgen does not record and which I could not add tonight.
3. The cost stays bounded against a same-day chunk 0: throughput within 3%, the 256-token median within 2%, mean TTFT of the requests after the first wave within 10%. Chunk 256 meets it (-2.2 and -2.5%; +0.9 and -0.3%; +8 and -3%), chunk 512 meets it (-1.1 and -0.2%; +0.6 and -1.2%; +2 and -20%), chunk 128 does not.
4. The short p99 on this scenario gets 16 to 34% worse at chunk 256 and 512, and the gate has to say so and accept it or not. This is the decision I cannot make for Michael: whether a pause bounded at about a second is worth the slowest short request of a simultaneous start finishing 3 to 10 s later.

Two things that bear on that decision:

- The default. The brief asked for 256 and that is what the code has. On every column loadgen measures, 512 is better than 256 at both client counts; 256 only has the shorter step. If clause 4 is accepted I would look at 512 as the default; if the suggested gate stands, 0.
- The scenario. Its short p99 is the first wave of a closed loop in which every client starts in the same millisecond. A scenario with staggered arrivals has no such wave and might rank the chunk sizes differently. I did not write or run one: it is a new measurement that needs its own prediction, and it is not in the brief.

Left for a later phase, none of it started: recording the gap between tokens in loadgen; the staggered scenario; a single-pass mixed step (`kv_unified`) to remove the per-chunk overhead; and why another Metal process beside a 16-slot server makes `llama_decode` return -3 (step 3 above).

State at the end (03:45): full suite 290 passed at af9b26c, run after the last timed run. Everything is on branch `chunked-prefill`; `main` is still 86ac2b2, nothing pushed or merged, the worktrees untouched.

## 2026-12-19 — Decision: Phase 5.5 gate failed

Gate failed (Michael, 2026-12-19). The gate as written before the work, long requests faster than Phase 5 continuous with TTFT p50 and short p99 within 10%, is not met at any chunk size, and it is not replaced after the fact by the proposal in step 5. The code stays; `SLM_PREFILL_CHUNK` defaults to 0, so the server behaves as in Phase 5 unless chunking is turned on. Making chunking pay is a TODO in Phase 6 of PLAN.md: one pass per mixed step with the shared KV buffer (`kv_unified`, verified on Phi-4-mini first), measured with the longest gap between tokens per request and with staggered arrivals as well as the closed loop.

## 2026-12-21 — Phase 6, kv_unified: predictions, written before any code or measurement

Unattended run on Michael's brief: the Phase 6 TODO of PLAN.md, "does chunked prefill pay with the shared KV buffer". Work is on branch `kv-unified`, cut from `main` at 49fd19f as the brief says. Michael gave no prediction of his own. The gate is his, set before measuring and not mine to change: unified chunk 512 against same-day streams chunk 0, with 8 and with 16 clients: 256-token median at least 5% faster, throughput no more than 2% lower, short p99 no more than 10% worse.

**Claude's prediction**, on my own account. In one sentence: the gate fails; the shared buffer does make a mixed step one pass, but the pass is rounded up to a further block of 32 tokens for the riders, and with 16 clients the shared buffer's own cost eats what is left.

What I read before predicting, in llama.cpp at the pinned version (llama-cpp-python 0.3.35, source fetched again from PyPI): `llama_kv_cache::init_batch` calls `split_simple(n_ubatch)` when there is one stream and `split_equal(n_ubatch, true, 0)` otherwise. `split_simple` takes the tokens of a `llama_decode()` in batch order, up to `n_ubatch` a pass, whatever sequences they belong to. So with the shared buffer a step of n decode tokens and C prompt tokens is one pass if n + C fits `n_ubatch`, and the context has to be created with `n_ubatch` = chunk + slots for that (528 at chunk 512 with 16 slots; today it is 512, which would cut the step into a pass of 512 and a pass of up to 16, the second one in the expensive 4-to-8 band half the time). That is a reading, not a measurement; step 2 times it.

Three costs I expect, each from numbers already in this file:

1. The riders are not free. The matrix-matrix kernel works in blocks of 32 token columns (Phase 4: 33 sequences cost 59 ms more than 32). A step of 512 prompt tokens and 7 or 15 decode tokens is 17 blocks where the chunk alone is 16, so the riders cost about 58 ms a step where their own pass cost 141 ms (8 running) or 98 ms (16 running). The saving per chunk step is about 80 ms with 8 clients and 40 ms with 16, not a whole decode step.
2. The shared buffer costs something in every step: in the Phase 5 replay it was 1.2% slower than consecutive ids over the workload with 8 sequences and 3.9 to 4.2% with 16 (a 16-sequence step at 102.4 ms against 96.5, prefill at 541 tok/s against 557).
3. In a pass of 20 tokens or more the Metal attention kernel skips masked cells per group of 8 queries, not per query, so each rider attends over the cells of 8 sequences. I put that at under 1 ms per rider.

The numbers come from a replay of the engine loop on paper (no model loaded): the real `Scheduler` planning the 48 requests with their token counts, a closed loop, the first wave in each of the three orders the chunk-0 runs of 2026-12-19 showed, plain step times by number of sequences from that night's engine logs, Phase 5.5's cost for a prompt pass, and the three costs above. Check on what is already measured, streams, model against 12-19: chunk 0 with 8 clients 36.8 / 17.08 / 52.95 against 36.8 tok/s / 17.31 s short p99 / 53.00 s 256-token median; chunk 512 36.4 / 20.00 / 53.26 against 36.4 / 20.11 / 53.34; with 16 clients chunk 0 58.7 / 29.54 / 56.27 against 58.5 / 29.58 / 56.33 and chunk 512 58.8 / 36.00 / 54.96 against 58.4 / 36.42 / 55.65. TTFT p50 it does not reproduce (2.07 s against 1.26 s at chunk 0 with 8 clients): that number hangs on the order of the first wave, as Phase 5.5 found, and I give it without confidence.

| clients | layout, chunk | tok/s | TTFT p50 (s) | short p99 (s) | 256-token p50 (s) | longest pause between two tokens of a request (s) |
|---|---|---:|---:|---:|---:|---:|
| 8 | streams 0, same-day baseline | 36.8 | 1.2 to 2.0 | 17.3 | 53.0 | 11.8 |
| 8 | unified 0 | 36.3 | 1.2 to 2.0 | 17.7 | 53.7 | 12.1 |
| 8 | unified 512 | 37.5 | 1.3 | 19.5 | 51.4 | 1.1 |
| 16 | streams 0, same-day baseline | 58.5 | 3.6 | 29.6 | 56.3 | 25.5 |
| 16 | unified 0 | 55.9 | 3.8 | 30.5 | 59.3 | 26.2 |
| 16 | unified 512 | 57.5 | 3.5 | 36.2 | 56.5 | 1.1 |

The unified rows are the model's ratio to its own streams row applied to the 12-19 measurement, so that the model's small misses on streams do not carry over. The pause is the model's longest step; I add 5% for what a step does not include (reading the inbox, tokenizing arrivals).

What I am claiming, for the scorecard:

1. Streams chunk 0 reproduces 2026-12-19 within 2% on throughput, short p99 and the 256-token median at both client counts.
2. Unified chunk 0 is slower than streams chunk 0 on every latency and on throughput: 1 to 2% with 8 clients, 4 to 5% with 16.
3. Unified chunk 512, 8 clients: 256-token median 3% faster than streams chunk 0 (2 to 4%), throughput 2% higher (1 to 3%), short p99 13% worse (9 to 16%).
4. Unified chunk 512, 16 clients: 256-token median within 1.5% of streams chunk 0 either way, throughput 1 to 3% lower, short p99 22% worse (18 to 26%).
5. The longest pause falls from about 12 s and 26 s to about 1.1 s (1.0 to 1.3 s) with chunk 512.
6. The gate fails: the 256-token clause at both client counts, the short p99 clause at 16 clients for certain and at 8 clients probably, and the throughput clause is close to its limit with 16 clients.
7. The timing test shows one pass under unified and two under streams, and shows the block: a mixed step of 512 + n tokens costs 40 to 70 ms more than the chunk alone, where under streams it costs a decode step more (about 140 ms with 8 sequences, 100 ms with 16).

How sure. The direction of every claim: fairly. Claim 4's throughput against the 2% limit: a coin toss. If the block rounding does not apply to a pass this large (the model's "no rounding" variant), unified chunk 512 comes out at 38.4 tok/s and a 50.2 s median with 8 clients (5.3% faster: the gate's first clause would pass there) and 59.2 tok/s and 54.6 s with 16 (3% faster: still a fail). So the verdict I predict does not hang on the block, but the 8-client half of it does.

What would prove the model wrong: unified chunk 512 with 16 clients more than 3% faster than streams chunk 0 on the 256-token median, or unified chunk 0 not slower than streams chunk 0 with 16 clients.

A chunk of 512 minus the slots (504 and 496) would keep the pass at 16 blocks. The model gives it 38.0 tok/s and 50.8 s with 8 clients (4.2% faster) and 58.7 tok/s and 55.1 s with 16 (2% faster). It is not the gate's configuration; whether to measure it as an extra row is decided after the timing test.

Calls made without asking, which the prediction depends on:

- The gate's "chunk 512" keeps the meaning `SLM_PREFILL_CHUNK` has: 512 prompt tokens a step, with the decode tokens on top. Under unified the context gets `n_batch` = `n_ubatch` = chunk + slots so that this is one pass; under streams nothing about the context changes.
- "Longest pause between tokens" is the longest time between two consecutive tokens of one request as the engine sends them, over a run's measured requests. The engine does not record that yet (Phase 5.5 read it off the admission lines); step 2 adds it to the engine's log. loadgen is another agent's file and is not touched.
- The paper model stays in my scratch directory, as before; this entry describes it.
- The llama.cpp source is not in the repository. I downloaded the 0.3.35 sdist from PyPI into the scratch directory and only read it.

## 2026-12-21 — Phase 6, step 2: the switch, llama.cpp's source, and the timing test

**Built** (8c372d3): `SLM_KV_UNIFIED`, default off. With `SLM_SCHEDULER=continuous` it gives the context llama.cpp's `kv_unified`: one KV buffer of `n_ctx` x `max_seqs` cells instead of a stream of `n_ctx` cells per sequence. The engine still refuses a request over `n_ctx` tokens (4096), which llama.cpp no longer does by itself: under unified its own per-sequence limit is the whole buffer (`n_ctx_seq = n_ctx`, llama-context.cpp:290). Tests: the switch is read from the environment and only the continuous engine uses it; greedy replies on the tiny model match the sequential engine at chunk 0, 4 and 256 with 1, 2 and 4 slots; a request is still limited to `n_ctx`; a chunk plus the running tokens over 512 tokens is one `llama_decode()`. Suite: 396 passed at 8c372d3, 406 at e803c67.

**The source** (llama.cpp as vendored in llama-cpp-python 0.3.35, the installed version; read, not built):

- llama-kv-cache.cpp:709, in `init_batch`: `n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true, 0)`. One stream is the unified buffer.
- `split_simple` (llama-batch.cpp:476) takes the tokens of the `llama_decode()` in the order given, up to `n_ubatch` a pass, whatever sequence each belongs to. So decode tokens and a prompt chunk share a pass, provided they fit in `n_ubatch` together.
- `split_equal` (llama-batch.cpp:510), used with a stream per sequence, makes passes in which every sequence has the same number of tokens. A chunk of 512 for one sequence and one token for each of 7 others cannot be one such pass: Phase 5.5's two passes.
- Consequence for the engine: with `n_ubatch` left at 512, a chunk of 512 plus the riders is 519 tokens and would be split into 512 + 7, two passes again. Under unified the engine therefore sets `n_ubatch` = `n_batch` = chunk + slots. Under streams `n_ubatch` stays 512, as before.

**The timing test**, `bench/kv_unified_step.py` (65c61b9; tests in tests/test_kv_unified_bench.py). N sequences with baseline_mix's prompts: N-1 are running, the last joins with the 1,600-token prompt. For each chunk size the joiner's first three chunks are decoded twice, each alone followed by a decode step of the others ("apart"), then each in one `llama_decode()` with one token of every other ("together"). The chunk sizes come in pairs: K-N+1, which makes the whole step K tokens, and K, which makes it K+N-1. Passes are counted, not inferred from the timing: llama.cpp asks the `cb_eval` callback once per graph node per pass, so asks for a `llama_decode()` divided by asks for a one-token decode is its number of passes. The script sets the callback by wrapping `llama_context_default_params` for the contexts it creates; the server is not touched.

Status of the result. The first run on Phi-4-mini (13:50 to 14:05, AC, clean tree at 65c61b9, GPU 0 to 10% busy before each context) measured everything and then crashed while writing its report: the passes table assumed the same chunk sizes for every N. Its output is kept as bench/results/kv_unified_step_run1.log; the per-round times and the move measurement were lost. The bug is fixed in e803c67 (and the script now saves the numbers before rendering anything). The second run stopped at 14:22 without measuring: the laptop was on battery (`pmset`: "Now drawing from 'Battery Power'", 100%). It waits for AC; see the end of this entry.

Passes per `llama_decode()`, counted, from the first run (identical for N = 8 and 16, and for every chunk size except as noted):

| layout | one token | decode step | chunk alone | chunk with the running tokens |
|---|---:|---:|---:|---:|
| a stream per sequence | 1 | 1 | 1 | **2** |
| shared buffer, `n_ubatch` = chunk + slots (what the engine sets) | 1 | 1 | 1 | **1** |
| shared buffer, `n_ubatch` 512 | 1 | 1 | 1 | 1, and 2 for chunk 512, where the step is over 512 tokens |

Times from the first run, ms, each a median of 9 (3 rounds of 3 chunks). "extra" is together minus alone, from the two medians:

| N | chunk | step tokens | streams: alone | together | extra | shared: alone | together | extra |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 25 | 32 | 71.7 | 207.7 | +136 | 87.0 | 112.5 | +26 |
| 8 | 32 | 39 | 70.7 | 209.8 | +139 | 71.7 | 182.6 | +111 |
| 8 | 121 | 128 | 230.9 | 369.9 | +139 | 255.5 | 271.8 | +16 |
| 8 | 128 | 135 | 230.6 | 369.6 | +139 | 235.6 | 340.4 | +105 |
| 8 | 505 | 512 | 922.5 | 1058.4 | +136 | 960.7 | 974.3 | +14 |
| 8 | 512 | 519 | 917.8 | 1059.2 | +141 | 940.9 | 1044.7 | +104 |
| 16 | 17 | 32 | 74.5 | 171.7 | +97 | 85.2 | 106.7 | +22 |
| 16 | 32 | 47 | 71.2 | 169.3 | +98 | 75.0 | 186.8 | +112 |
| 16 | 113 | 128 | 230.9 | 328.0 | +97 | 282.6 | 269.3 | -13 |
| 16 | 128 | 143 | 230.7 | 330.9 | +100 | 240.0 | 362.6 | +123 |
| 16 | 497 | 512 | 922.4 | 1024.4 | +102 | 982.2 | 975.7 | -7 |
| 16 | 512 | 527 | 923.0 | 1027.4 | +104 | 952.1 | 1076.2 | +124 |

A decode step of the running sequences alone: 130.3 ms (7 sequences) and 97.0 ms (15) under streams, 129.7 and 98.6 under the shared buffer.

What the table says:

1. Streams: together = alone + one decode step, at every size (extra 136 to 141 ms against a step of 130; 97 to 104 against 97). Two passes, as counted. Nothing is saved by sending them in one call.
2. Shared buffer, step a whole number of 32-token blocks (the K-N+1 rows): the riders are nearly free. A step of 512 tokens (chunk 505 + 7, or 497 + 15) costs 974 and 976 ms, against 1058 and 1024 for the same work under streams: 84 ms saved per chunk step with 8 sequences, 49 ms with 16.
3. Shared buffer, riders spilling into a further block (the K rows; chunk 512 is the gate's configuration): the riders cost 104 to 124 ms, about what their own pass costs under streams (130 and 97). Chunk 512 with the running tokens: 1045 ms against 1059 under streams with 8 sequences (-1.4%), 1076 against 1027 with 16 (+4.7%). One pass, counted, and no faster.
4. Under the shared buffer a chunk alone is slower than under streams: 940.9 against 917.8 ms (+2.5%) at N 8, 952.1 against 923.0 (+3.2%) at N 16. That is cost 2 of the prediction.
5. Not predicted: under the shared buffer a pass whose size is not a multiple of 32 costs more than the next multiple of 32, although it has fewer tokens: 25 alone 87.0 against 32 alone 71.7; 121 against 128, 255.5 against 235.6; 505 against 512, 960.7 against 940.9; with N 16, 85.2 against 75.0, 282.6 against 240.0, 982.2 against 952.1. Streams show nothing of the kind (within 5 ms).

Claim 7 of the prediction, scored. One pass under unified and two under streams: right, counted. "A mixed step of 512 + n tokens costs 40 to 70 ms more than the chunk alone": wrong. It costs 104 ms (N 8) and 124 ms (N 16) more. "Under streams a decode step more, about 140 and 100 ms": right (141 and 104). I had one further block of the matmul kernel for the riders, 58 ms from Phase 4. The measurement is about twice that.

Why twice, my reading and not verified: point 5. The Metal attention kernel for 20 queries or more skips masked KV blocks per group of 8 queries (`kernel_flash_attn_ext_blk`, `OP_FLASH_ATTN_EXT_NQPSG` 8), and llama.cpp's mask has exactly as many rows as the pass has tokens (llama-graph.cpp:40). When the token count is not a multiple of 8, the last group's scan reads rows past the end of the mask, and unless those happen to be all -inf the group skips nothing and attends over the whole buffer. With a stream per sequence the whole buffer is that sequence's own cells, which its last tokens attend over anyway; with the shared buffer it is every sequence's cells. So a ragged pass pays 15 to 40 ms under unified, and a step of 512 + 7 pays that on top of its seventeenth block. I did not instrument the kernel; what is measured is point 5, not its cause.

What this means for the benchmarks, written after the timing test and before any benchmark. This is not a second prediction: the table of 2026-12-21 above stands and is what the scorecard scores. The model behind it gave the riders 58 ms in a chunk-512 step; the timing test says 104 and 124. So I now expect unified chunk 512 to do worse than the table says on throughput and on the 256-token median, at both client counts, and the gate to fail more clearly than predicted.

**Call: two extra rows.** The prediction entry left open whether to measure the chunk that keeps the step at 16 blocks. The timing test says that is where the shared buffer saves anything, so I measure it as an extra row per client count: unified chunk 505 with 8 clients and 497 with 16 (512 minus the other slots, the sizes the timing test timed; the prediction entry said 504 and 496, written before I had counted that the joiner takes a slot itself). The model's numbers there, for 504/496: 38.0 tok/s and 50.8 s with 8 clients, 58.7 tok/s and 55.1 s with 16. These rows are not the gate's configuration and do not enter the gate.

**Seq-id compaction.** Nothing removed. The brief asks to measure before removing; the measurement is in the script (a gap in the seq ids, then the move that closes it, the way the engine does it) but its Phi-4-mini numbers went with the first run's report. From the dry run on the tiny model (not a result, nothing saved): under streams a step with a gap in the ids 14.1 ms against 7.7 ms closed, and the step with the move 18.8 ms; under the shared buffer 8.4 ms with the gap and 8.4 ms closed, and the move call 0.08 ms. If Phi-4-mini says the same, compaction is unnecessary under unified and also free, and I would leave it in: one code path, and nothing to gain by a second. The source agrees: with one stream `seq_cp` relabels cells and copies nothing.

**Calls made in this step, without asking:**

- `SLM_KV_UNIFIED` is honoured by the continuous engine only. The static engine ignores it (its steps never mix), and the sequential engine has one sequence.
- Under unified `n_ubatch` = `n_batch` = chunk + slots, see above. Memory for the larger pass was not measured separately; the server's memory after the runs is in each benchmark's log.
- The engine logs, each time it goes idle, the longest time between two consecutive tokens of one request since it was last idle ("idle after 48 requests: longest pause between two tokens of a request 11873 ms"). A benchmark run is one such stretch, its warm-up another. This costs one `perf_counter()` per token on every layout and changes no behaviour.
- The dry run of the timing script on the tiny model was seen before the Phi-4-mini run and after the prediction was committed. It showed the pass counts (2 and 1) and that a step of exactly 512 tokens costs less under unified than one of 519.
- bench/chunked_prefill.py: `chart_svg` takes the metric columns as an argument so that Phase 6's chart can add the pause. The Phase 5.5 chart from the old and the new code is the same string for the same input (checked). New benchmark code is in new files: bench/kv_unified_step.py, bench/kv_unified.py, bench/kv_unified_check.py.
- PLAN.md's TODO also asks for the gap between tokens in loadgen and for a run with staggered arrivals. Neither is in the brief, and loadgen is another agent's file. Not done.

## 2026-12-21 — Phase 6, step 3: correctness, and a llama.cpp behaviour that had to be fixed first

`bench/kv_unified_check.py` (e803c67): bench.chunked_check with the layout as one more thing varied. 16 questions behind preambles of 0, 450 and 1,400 words (prompts of 10 to 1,516 tokens), 200 new tokens, greedy, through the HTTP API. The reference is each request alone on the Phase 5 server (a stream per sequence, prompt decoded whole), which gives the sequential engine's replies (16 of 16, checked again at the end of each run). Servers with `SLM_KV_UNIFIED=1` at chunk 0 and 512, with 8 and 16 slots, get the requests alone and then together, one every 0.25 s. Every logits row is compared with the same step of the reference, with Phase 5's control: the same comparison against the wrong question's reference (median 28.8, never under 4.32). Untimed.

**First run, as built in 8c372d3: failed.** In all four configurations, alone as well as together, 14 of 16 replies differed from solo, from the first token in four of them, with shifts of 2.1 at the median and up to 10.8 over the reference's top logits. Not near-ties (margins up to 1.0) and not a mix-up either: the replies read well, the "alone" numbers were the same to four decimals whatever the chunk and the slots, and the tiny model showed nothing (shift 0.0000).

**Cause**, in llama.cpp, found by reading and then confirmed by a probe. Phi-4-mini's file carries two sets of RoPE factors (`rope_factors_long`, `rope_factors_short`) and `phi3.rope.scaling.original_context_length = 4096`. `llama_model::get_rope_factors` (llama-model.cpp:2072) returns the long set when `cparams.n_ctx_seq > hparams.n_ctx_orig_yarn`. With a stream per sequence `n_ctx_seq` is 4096: short set. With `kv_unified`, `n_ctx_seq = n_ctx` (llama-context.cpp:290), the whole buffer, 32,768 or 65,536 cells: long set. So the shared buffer silently switched the model to its long-context mode for requests of at most 4,096 tokens. That is another function, not a wrong one, which is why the replies read well. The tiny model (qwen3) has one set of factors.

**Fix** (08bbf1c), in `BatchedLlama.load()`, under unified only: read the model's original context length from its metadata; if one request's limit is within it and the buffer is past it, load the model again with that metadata value overridden to the buffer size (llama.cpp's `kv_overrides`), so the comparison above comes out as it does with a stream per sequence; and give the context the file's own value as `yarn_orig_ctx`, which is the only other place the value is used (llama-context.cpp:135), so nothing else changes. If a request's own limit is past the original context (`SLM_N_CTX` over 4096 for this model), nothing is overridden: llama.cpp picks the long set under both layouts. Cost: the model is loaded twice at start. Probe on Phi-4-mini, 8 x 4096, a 19-token prompt, logits against a stream per sequence: with the fix max |diff| 0.0000 on seq 0 and 0.0125 on seq 3; with the fix disabled 2.59. Tests: the override is applied in exactly that case and in none of four others, and the tiny model computes what it did. Suite 411 passed.

**Second run, at 08bbf1c: passes.**

| chunk | slots | pass | identical to solo | forks | shift: median | p99 | max |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 8 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 0 | 8 | together | 14 of 16 | 2 | 0.0352 | 0.1435 | 0.9333 |
| 0 | 16 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 0 | 16 | together | 14 of 16 | 2 | 0.0382 | 0.1458 | 0.8746 |
| 512 | 8 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 512 | 8 | together | 14 of 16 | 2 | 0.0350 | 0.1395 | 0.4013 |
| 512 | 16 | alone | 16 of 16 | 0 | 0.0000 | 0.0000 | 0.0000 |
| 512 | 16 | together | 14 of 16 | 2 | 0.0382 | 0.1441 | 1.1150 |

- Alone, the shared buffer gives the reference's logits exactly, with and without chunks of 512 (26 steps carried a chunk).
- Together, the same two requests fork in all four configurations, both where the reference's top two logits are nearly tied: question 10 at token 57 (margin 0.0006, shift at the fork 0.03 to 0.05) and question 12 at token 24 (margin 0.011, shift 0.02 to 0.03). Both took the reference's runner-up; against the wrong question's reference the same rows are 10.5 and 5.6 away. Verdict float drift for all eight, none unexplained.
- The largest shift is one step in every together pass, question 11 at token 40 (0.40 to 1.12); the largest anywhere else is 0.24 to 0.34. It did not fork. I did not chase it: it is one step, far under the control's 4.32, and Phase 5's check has a column for exactly this.
- The together passes did what they are for: 15 of 16 admissions into a running batch, up to 8 (or 16) running and up to 10 waiting, 10 to 13 moves to another seq id, and with chunk 512 every chunk step (21 to 23) carried the running requests' tokens too.

The second run was in progress when Michael paused the session at 14:45 and the laptop slept until about 15:08; it finished at 15:12. Nothing in it is timed and its numbers do not depend on the clock, except that the 0.25 s between arrivals of one together pass was stretched by the sleep. Not repeated.

What the first timing run (step 2) means in the light of this: it ran before the fix, so its shared-buffer contexts computed with the long factors. The factors are a tensor of the same size either way, so the amount of work is the same; the timing test is run again below at the fixed commit, which settles it.

**Calls:** fixing this at all. The brief asks for flips only at near-ties, and a benchmark of a server that answers differently would compare different work (replies end at different lengths). The alternative, reporting "unified is not usable with this model" and stopping, would have left the Phase 6 question unanswered for a cause with a ten-line remedy. The fix touches only the unified path, which is off by default.

## 2026-12-21 — Phase 6, step 2 again: the timing test at the fixed commit, and seq-id compaction

Second complete run of `bench/kv_unified_step.py`, 18:02 to 18:20, AC, clean tree, after the benchmarks: [bench/results/kv_unified_step.md](bench/results/kv_unified_step.md). The engine now pins the RoPE factors (step 3), which the first run did not have.

- Passes, counted: as in the first run. Two for a chunk with the running tokens under streams, one under the shared buffer, and two under the shared buffer with `n_ubatch` 512 when the step is over 512 tokens. Every count is a whole number to two decimals.
- Times: the first run's table stands. The gate's step, chunk 512 with the running tokens: 1050 ms (N 8) and 1100 ms (N 16) under the shared buffer against 1059 and 1031 under streams. The aligned step of 512 tokens: 974 and 1004 against 1051 and 1023. Riders that spill into a seventeenth block cost 105 and 119 ms more than the chunk alone (first run 104 and 124); my prediction said 40 to 70.
- Where the two runs differ: the shared buffer with 16 sequences is about 5% slower in the second run for a chunk of 497 or 512 alone (1034 and 1000 ms against 982 and 952) and 2 to 3% slower together (1004 and 1100 against 976 and 1076). Streams and N 8 agree within 1%, apart from one median (streams, N 8, chunk 505 alone: 952 against 923). I do not know why N 16 unified moved; the benchmark's own engine logs (chunk steps with 13 and 14 riders at 1087 to 1090 ms) agree with the second run.
- Point 5 of the first entry (a pass that is not a multiple of 32 tokens costs more under the shared buffer) holds in the second run for the small chunks (25 against 32: 87.4 against 71.7 ms; 121 against 128: 254.9 against 235.7; N 16: 83.9 against 73.1, 283.5 against 237.2) and for 497 against 512 with N 16 (1034 against 1000), but not for 505 against 512 with N 8 (946.8 against 948.2). So it is real but not uniform, and my explanation for it remains a reading of the source, not a measurement.

**Seq-id compaction, measured** (the script's third table; a gap is one unused seq id between running ones, closed the way the engine does it):

| N | layout | step with the gap (ms) | step after closing it (ms) | the move() call (ms) | first step after the move (ms) |
|---:|---|---:|---:|---:|---:|
| 8 | streams | 97.3 | 99.9 | 0.37 | 116.1 |
| 8 | shared buffer | 100.6 | 99.2 | 0.20 | 101.4 |
| 16 | streams | 259.8 | 95.4 | 0.37 | 120.0 |
| 16 | shared buffer | 95.4 | 95.6 | 0.81 | 100.4 |

With a stream per sequence a gap can cost a great deal (260 ms a step against 95 with 14 sequences left; with 6 left it cost nothing in this measurement, 97 against 100 ms) and closing it costs 16 to 25 ms once, in the step that copies the stream. With the shared buffer a gap costs nothing and a move under 1 ms plus 2 to 5 ms in the next step. So compaction is unnecessary under unified, as the brief guessed. **Call: nothing is removed.** It costs at most a few ms per retirement there, the streams path needs it, and a second code path for the layout that is off by default would be more to test for no measurable gain. If unified ever becomes the default, skipping the move is a three-line change with this table as its justification.

## 2026-12-21 — Phase 6, step 4 and 5: benchmarks, scorecard, and the gate: failed

Report: [bench/results/kv_unified.md](bench/results/kv_unified.md), with the chart. Ten results of 3 runs each, a fresh server per result, 15:31 to 18:01 on AC (battery 96 to 100%), no test run or other server during any of the 30 runs, GPU 0 to 10% busy before each. Server code 08bbf1c throughout. Every run: 48 requests, all "length", 6,752 output tokens, 0 errors.

| clients | layout, chunk | tok/s | TTFT p50 (s) | short p99 (s) | 256-token p50 (s) | longest pause (s) |
|---|---|---:|---:|---:|---:|---:|
| 8 | streams 0 | 36.5 | 1.29 | 17.29 | 53.45 | 12.74 |
| 8 | unified 0 | 36.0 | 1.71 | 17.28 | 54.00 | 12.74 |
| 8 | unified 512 | 36.1 | 1.38 | 19.17 | 53.37 | 1.21 |
| 8 | unified 505 (extra) | 36.9 | 1.38 | 18.02 | 52.52 | 1.14 |
| 8 | streams 0, repeated | 36.6 | 1.69 | 17.18 | 53.19 | 12.72 |
| 16 | streams 0 | 57.9 | 3.11 | 29.84 | 57.14 | 26.53 |
| 16 | unified 0 | 55.2 | 3.44 | 30.60 | 60.96 | 26.88 |
| 16 | unified 512 | 54.6 | 3.72 | 37.01 | 60.31 | 1.36 |
| 16 | unified 497 (extra) | 55.6 | 3.52 | 36.18 | 59.69 | 1.30 |
| 16 | streams 0, repeated | 58.1 | 3.26 | 29.80 | 57.11 | 26.51 |

**The gate: failed.** As set before measuring, unified chunk 512 against same-day streams chunk 0:

| clients | clause | measured | |
|---|---|---:|---|
| 8 | 256-token median at least 5% faster | 0.2% faster | not met |
| 8 | throughput no more than 2% lower | 0.9% lower | met |
| 8 | short p99 no more than 10% worse | 10.9% worse | not met |
| 16 | 256-token median at least 5% faster | 5.6% slower | not met |
| 16 | throughput no more than 2% lower | 5.8% lower | not met |
| 16 | short p99 no more than 10% worse | 24.0% worse | not met |

Against the repeated baseline instead of the first the same five clauses fail (8 clients: +0.3%, -1.4%, +11.6%; 16 clients: +5.6%, -6.0%, +24.2%). I did not change the gate, the defaults, or anything about how the gate's configuration is run. What happens next is Michael's decision.

**Scorecard for Claude's prediction** (the entry of 2026-12-21 above, unchanged since it was written):

| clients | layout, chunk | | tok/s | TTFT p50 (s) | short p99 (s) | 256-token p50 (s) | longest pause (s) |
|---|---|---|---:|---:|---:|---:|---:|
| 8 | streams 0 | predicted | 36.8 | 1.2 to 2.0 | 17.3 | 53.0 | 11.8 |
| | | measured | 36.5 | 1.29 | 17.29 | 53.45 | 12.74 |
| 8 | unified 0 | predicted | 36.3 | 1.2 to 2.0 | 17.7 | 53.7 | 12.1 |
| | | measured | 36.0 | 1.71 | 17.28 | 54.00 | 12.74 |
| 8 | unified 512 | predicted | 37.5 | 1.3 | 19.5 | 51.4 | 1.1 |
| | | measured | 36.1 | 1.38 | 19.17 | 53.37 | 1.21 |
| 16 | streams 0 | predicted | 58.5 | 3.6 | 29.6 | 56.3 | 25.5 |
| | | measured | 57.9 | 3.11 | 29.84 | 57.14 | 26.53 |
| 16 | unified 0 | predicted | 55.9 | 3.8 | 30.5 | 59.3 | 26.2 |
| | | measured | 55.2 | 3.44 | 30.60 | 60.96 | 26.88 |
| 16 | unified 512 | predicted | 57.5 | 3.5 | 36.2 | 56.5 | 1.1 |
| | | measured | 54.6 | 3.72 | 37.01 | 60.31 | 1.36 |

| # | claim | measured | |
|---|---|---|---|
| 1 | streams chunk 0 reproduces 2026-12-19 within 2% on throughput, short p99, 256-token median | 8 clients -0.8%, -0.1%, +0.8%; 16 clients -1.0%, +0.9%, +1.4% | right |
| 2 | unified chunk 0 slower than streams chunk 0 on every latency and on throughput, 1 to 2% with 8 clients, 4 to 5% with 16 | 8: throughput -1.3%, 256-median +1.0%, short p99 unchanged. 16: throughput -4.7%, short p99 +2.6%, 256-median +6.7% | direction right; throughput right; the latencies are not one size |
| 3 | unified 512, 8 clients: 256-median 3% faster (2 to 4), throughput +2% (1 to 3), short p99 +13% (9 to 16) | 0.2% faster, -0.9%, +10.9% | wrong, wrong, right |
| 4 | unified 512, 16 clients: 256-median within 1.5% either way, throughput 1 to 3% lower, short p99 +22% (18 to 26) | 5.6% slower, 5.8% lower, +24.0% | wrong, wrong, right |
| 5 | longest pause from about 12 and 26 s to about 1.1 s (1.0 to 1.3) | 12.7 to 1.21 s; 26.5 to 1.36 s | right with 8, just outside with 16 |
| 6 | the gate fails: the 256-token clause at both, short p99 at 16 for certain and at 8 probably, throughput close to its limit at 16 | all of that, and throughput at 16 fails outright | right, and understated |
| 7 | one pass under unified, two under streams; a mixed step of 512 + n costs 40 to 70 ms more than the chunk alone | counted: 1 and 2; 105 and 119 ms | first half right, second wrong |

What I got wrong and why. Everything that depended on the price of the riders in a chunk-512 step. I took it from Phase 4 as one further block of the matmul kernel, 58 ms; it is 105 to 124 ms, about the price of the riders' own pass, so the one pass saves nothing. The paper model was sound otherwise (it reproduces streams, and unified chunk 0's throughput within 1.3%); its one new input was wrong. The step-2 entry said so before the benchmarks ran, and said in which direction the table would miss. The second miss is smaller: with 16 clients the shared buffer hurts the long requests more (+6.7%) than its average cost (4.7%), which the model spread evenly.

The extra rows against the model (which said 38.0 tok/s and 50.8 s with 8 clients, 58.7 tok/s and 55.1 s with 16, for 504/496): 36.9 and 52.5 s, 55.6 and 59.7 s. The model is too kind there as well, by 3% with 8 clients and 6 to 8% with 16; the aligned step is as cheap as the timing test says (974 and 1004 ms), so the miss is in what the model assumed about how often a step is aligned and what the shared buffer costs around it. I did not rerun the model to find out which.

**What the measurements say beyond the gate**, for whoever decides:

- The idea in PLAN.md's TODO is half right. The shared buffer does put a chunk and the running tokens in one pass. On this backend that pass is priced in blocks of 32 tokens and the riders start a new one, so chunk 512 gains nothing. A chunk budget that counts the whole step (512 minus the running requests) is where the gain is: +2.5% throughput and -2.7% on the 256-token median against unified chunk 0 with 8 clients, +0.7% and -2.1% with 16. That budget lives in server/scheduler.py, which is another agent's file; I emulated it for a full house with a fixed chunk of 505 or 497 and did not touch the scheduler.
- The shared buffer's own cost is the larger term with 16 clients: 4.7% of throughput before any chunking. No chunk size can pay that back; the best row with 16 clients is still 4% under streams.
- With 8 clients the best configuration measured, unified with the aligned chunk, beats streams chunk 0 by 1.2% on throughput and 1.8% on the 256-token median, with short p99 4.2% worse and the longest pause 11 times shorter. That is a small real gain, a third of what the gate asks.
- The pause is the one thing chunking delivers at every setting, under either layout: 12.7 to 1.2 s and 26.5 to 1.4 s here, as in Phase 5.5.
- Not asked and not done: staggered arrivals; the pause as the client sees it; a scheduler budget in step tokens; the prefix cache's use for the shared buffer.

**Calls made in steps 4 and 5, without asking:**

- Two extra rows per client count beside the three the brief names: the aligned chunk, decided after the timing test (step 2), and a repeat of the streams baseline at the end of each block as a check on drift, as Phase 5.5 had. Neither enters the gate.
- The gate is evaluated against the first streams result of each block, the one measured immediately before the unified rows; the repeat is reported beside it.
- The runner (`bench/kv_unified.py`) is a new file that reuses bench.chunked_prefill's checks. I made its quiet check stricter than Phase 5.5's after watching another agent's mutation-test loop start a pytest every few seconds: nothing else running for 30 s, not just at one look; and a run during which such a process appears, or the laptop leaves AC, is named in its log and exits 1. None did.
- The laptop left AC twice during the afternoon (14:22 to about 14:35, and 15:28 for under a minute) and slept from about 14:45 to 15:08 while Michael moved it. Each time the runner refused before measuring anything, so no timed run overlaps battery or sleep; the only work that spanned the sleep was the untimed correctness check. All timed work was started again once AC was back.
- Two timed runs were lost to my own bugs before they produced results, and are not results: the first timing-test run's report (step 2; its output is kept as a log), and nothing of the benchmarks, because a smoke test on the tiny model caught that loadgen's report now needs the server's identity before any real run. Both scripts now write their numbers before rendering.
- PLAN.md gets one line under the TODO pointing here. README gets the `SLM_KV_UNIFIED` paragraph and a Phase 6 paragraph. GUIDE.md untouched.

State at the end: see the last commit on `kv-unified`; nothing pushed or merged; `main` untouched; server/scheduler.py, bench/loadgen.py, bench/stats.py, bench/compare.py and bench/batch_sweep.py not edited.

## 2026-12-21 — Decision: chunked prefill is closed

Gate failed (Michael, 2026-12-21), as set before measuring, and it is not replaced. No further work on chunked prefill: the best configuration measured gains 1.2% throughput with 8 clients and loses 4.0% with 16. The code stays, `SLM_PREFILL_CHUNK` and `SLM_KV_UNIFIED` stay off by default. What chunking does deliver, a longest pause of 1.2 to 1.4 s instead of 12.7 to 26.5 s, is there for whoever turns it on. Phase 6 goes on with the prefix cache.

## 2026-12-24 — Phase 6: the prefix cache, the KV budget and the bounded queue in the continuous engine

Branch `prefix-cache`, unattended. The bookkeeping (`server/kv.py`, `server/prefix_cache.py`, `server/scheduler.py`) existed and was tested as pure logic; this is the engine's side of it. The design, the llama.cpp checks and the engine as built are in `docs/phase6-design.md` ("To verify on llama.cpp", "As built: the engine's side"). Nothing was timed: no benchmark ran, and whether the cache makes anything faster is not claimed here.

**Step 1, the assumptions.** Items 1, 3, 4 and 6 of the design's list, on the tiny model with `n_gpu_layers=0`: all true, the design stands. The useful by-product is a yardstick. On that model a logits row moves by 0.23 to 0.39 whenever the batch shape or the cell layout changes with nothing shared, another continuation is 9.4 away, and with the same calls and layout rows are equal to the last bit. My first version of the probe compared shared cells with a prompt decoded whole and "failed" at 0.25; every check was then rewritten against a control that makes the same `llama_decode()` calls without the operation, and every one is exact. Item 6: `llama_max_parallel_sequences()` is 256. Since step 1 allowed it, `SLM_KV_UNIFIED` is supported with the cache and not refused.

**What was built** (steps 2 to 5):

- Settings `SLM_PREFIX_CACHE` (off), `SLM_PREFIX_CACHE_ENTRIES` (4), `SLM_KV_BUDGET_MB` (none), `SLM_MAX_WAITING` (0 = unbounded), and `check_config()`, which `build_engine()` calls first.
- `BatchedLlama.share()` and `trim()`, `kv_bytes_per_token`; `BatchedEngine` applies the scheduler's cache operations to the context before each step's decode, in both KV layouts.
- `QueueFull` is HTTP 503 with `Retry-After: 1`, type `server_error`, code `server_overloaded`. `usage.prompt_tokens_details.cached_tokens` is reported when the engine has a cache.
- `BatchedEngine.stats()`: `{"running", "max_seqs", "waiting", "rejected", "kv"}`, read on the event loop from counters the loop owns and a copy of `KVBudget.stats()` the engine thread leaves after every step.

**Calls made without asking:**

1. **One seq id is always free.** The context gets `max_seqs + SLM_PREFIX_CACHE_ENTRIES + 1` seq ids and the cache is told one fewer. Running requests must hold ids 0..n-1 at every decode and kept requests stay where they are, so entries have to be moved out of the way, and with streams a move needs an empty stream to copy into. With streams that is one more stream of `SLM_N_CTX` cells than the setting's name suggests: 4 slots and 4 entries at 4096 are 9 streams, 4.5 GiB on Phi-4-mini. With the shared buffer the spare id costs nothing and the buffer is `n_ctx x (max_seqs + entries)` cells. `SLM_PREFIX_CACHE_ENTRIES` is still exactly "extra seq ids for retained prefixes"; an idle slot's id can hold an entry as well, so an idle server can keep `max_seqs + entries` prefixes.
2. **The queue bound is enforced in `engine.start()`, on the event loop**, not by the scheduler on the engine thread, so that a streamed request is refused with a 503 before any of its response is sent. For that `engine.start()` moved from the response generator into the request handler in `server/api.py`. That is slightly more than "the QueueFull handling" I was given in that file, and the smallest change that gives a streamed request a status code. The scheduler's own bound is set to the same number as a backstop and cannot be reached.
3. **`SLM_MAX_WAITING` below `SLM_MAX_SEQS` is refused at startup** (0 stays unbounded). Requests that arrive between two engine steps all count as waiting until the next step admits them, so a smaller bound would make an idle server refuse part of a burst it has slots for.
4. Refused as well: the cache with any scheduler but `continuous`; fewer than 1 entry with the cache on; more than 256 seq ids; a budget or a queue bound with the sequential engine; a budget <= 0. Static batching takes the budget and the queue bound and not the cache.
5. A budget smaller than one request's `SLM_N_CTX` lowers the request limit to the budget: such a request gets the usual 400 (`context_length_exceeded`) and does not wait for room that cannot come.
6. `usage.prompt_tokens_details` is absent, not zero, when the cache is off, so that responses without the cache are byte for byte what they were. For that `usage_of()` in `server/api.py` got two lines; the `Usage` class leaves the key out when it is None.
7. `Retry-After` is the constant 1 second. The server has no estimate of when a slot frees that is better than that.
8. The block size is 32 tokens, a constructor argument and not a setting. `server/kv.py` still reads `SLM_KV_BUDGET_MB` itself when no budget is passed; the engine always passes one or relies on that, and I left it.
9. The request object is still the cache's id for a sequence (the design calls a small id better). The cache keeps at most `max_seqs + entries` finished requests alive that way; their prompts are the only thing of size.
10. The mock model's tokens now depend on the words (a CRC of each), with the same counts as before, so that the mock engine has prefixes to hit. Its replies are unchanged.
11. README.md and PLAN.md are not on my list of files and other agents are editing them; I did not touch them. The settings are described here and in the design doc.
12. For the tests the worktree needs the models: `models` here is a symlink to `../slm-server/models`, listed in the main repository's `.git/info/exclude` as Michael asked, and not committed.

**Bugs the tests found in my own wiring**, each before it was committed:

- Closing up the running ids, a request was taken out of the table before the id it was going to was emptied, so an entry in its way could be moved to the id the request still held. Found by the seq-id eviction test.
- A request cancelled while a joiner's prompt is decoded never gets the token the step had planned for it. If that token completed a block, the cache counted a block that was one cell short, and the entry was kept. Now reported as lost. Found by thinking about what `lost` has to cover, then pinned by a test.
- A first version gave newcomers the lowest free id, which left a gap among the running ids in the admission step's decode. Rewritten so that the requests that go on are closed up first.

**Tests** (step 6), `tests/test_prefix_engine.py`, 81 tests, about a minute of the suite's two:

- A toy model whose next token is a hash of every cell its sequence holds; `share`, `trim` and `move` assert that the cells exist and the target is empty; every decode asserts consecutive ids from 0 and one free id. Hand-stepped: a hit from an entry, a hit from a running request, the next turn of a conversation taking the entry's place, misses, two requests with one prompt in one step, eviction for a seq id, eviction for the budget, waiting for the budget, a client gone during a cached prefill (whole and chunked, and before any decode), a refused batch (the request's cells, an entry it had taken over, a whole step), a step that fails half-way, a full queue, `stats()`.
- Seeded random workloads: 60 seeds x 150 steps for each of streams/unified x whole/chunked prefill, with shared system prompts, continued conversations, repeats, cancellations, refused batches, failing steps, small budgets and a bounded queue. Every reply equals the request's reply alone, and after every step the engine's table, the cache's books and the context agree. Per configuration about 900 to 1,800 hits, 350 refused batches, 130 to 170 failed steps, 1,300 cancellations.
- Mutants: 27 hand-written wrong versions of the wiring (a `lost` not reported, a trim skipped, the source looked up before it moved, the free id given to the cache, keys from the wrong token, and so on), run against the file in a scratch copy. All 27 are caught.
- Through the API on the mock: the 503 with `Retry-After` for streamed and unstreamed requests, `cached_tokens` in usage and its absence without the cache, the budget as a 400, a disconnect during a cached prefill, `stats()` read while the engine thread runs.
- On the tiny model on the CPU: `share` and `trim` against matched controls in both layouts (largest difference under 0.01, in fact 0), a cell with two seq ids counted once, and the on-vs-off check below.

The full suite before the work: 613 passed. After step 6: 694 passed.

**Cache on against cache off** (step 7), `bench/prefix_cache_check.py`. Conversations of two user turns, some behind a shared system prompt, each giving three requests (first turn, second turn, the second turn again). The reference is every request alone on a server without the cache. A server with the cache gets them one at a time and then staggered, and every logits row is compared with the reference's; a request is suspect if it forks anywhere but at a near-tie or drifts by 1.0. A third server has block keys that ignore the tokens, which hands requests the cells of other prompts, and the check fails unless it flags that.

On the tiny model (CPU, 2 slots, 2 entries, 5 conversations, prompts of 21 to 358 tokens, 24 new tokens):

| layout | pass | from the cache | identical | forked | largest shift | margins at the forks | suspect |
|---|---|---|---|---|---|---|---|
| streams | alone | 10 of 15 | 14 | 1 | 0.48 | 0.14 | 0 |
| streams | together | 12 of 15 | 14 | 1 | 0.62 | 0.14 | 0 |
| unified | alone | 10 of 15 | 12 | 3 | 0.59 | 0.11 to 0.14 | 0 |
| unified | together | 12 of 15 | 12 | 3 | 0.74 | 0.09 to 0.14 | 0 |

The reference's top logit leads its runner-up by 4.65 at the median and the wrong request's reference is 16.5 away at the median, so shifts of 0.5 to 0.7 are the yardstick's drift and every fork picked the reference's runner-up. The control: 10 of 15 requests suspect with streams, 12 of 15 with the shared buffer.

On Phi-4-mini (Metal, `python -m bench.prefix_cache_check --max-seqs 4 --entries 2 --n-ctx 2048`, and the same with `--kv-unified`; 4 slots, 2 entries, 7 seq ids; 8 conversations, 3 behind each system prompt of 300 and 700 words and 2 without one; prompts of 16 to 893 tokens, up to 120 new tokens; 16 reference runs, 948 logits rows; 24 requests per pass):

| layout | pass | from the cache | prompt tokens not decoded | share/move/trim | identical | forked | shift: median | p99 | max | suspect |
|---|---|---|---|---|---|---|---|---|---|---|
| streams | alone | 16 of 24 | 8,448 of 11,407 | 10/27/30 | 24 | 0 | 0.0000 | 0.0150 | 0.0341 | 0 |
| streams | together | 18 of 24 | 9,312 of 11,407 | 13/46/28 | 21 | 3 | 0.0286 | 0.1383 | 0.2629 | 0 |
| unified | alone | 16 of 24 | 8,448 of 11,407 | 10/27/30 | 23 | 1 | 0.0048 | 0.0380 | 0.1245 | 0 |
| unified | together | 18 of 24 | 9,312 of 11,407 | 13/46/27 | 21 | 3 | 0.0303 | 0.1293 | 0.2348 | 0 |

For scale, from the reference itself: the top logit leads its runner-up by 1.88 at the median and by under 0.035 in 1% of the steps; a request measured against the reference of the request before it is 24.5 away at the median and never under 3.66. The largest shift with the cache is 0.26, the same size as Phase 5's batched-against-solo drift on this model (0.27).

Every fork is at one of two steps of the reference, where the top two logits are 0.0024 and 0.0031 apart, and every one picked the reference's runner-up: token 13 of the second turn about the capital of France ("capital, just like how y" against "most famous city in Fran") and token 29 of a second turn about coffee. Two of the three forks in each together pass are requests that got nothing from the cache (0 cached tokens): they forked beside other requests, as in Phase 5. The streams alone pass, where the only difference from the reference is the cache, has no fork at all and a median shift of 0.0000: a stream copy changes nothing, and only a prompt split at the hit moves a row.

The control, on both: with block keys that ignore the tokens, 20 of 24 requests are suspect, 18 fork, and the largest shift before a fork is 15.8. So the check sees a request that starts from another prompt's cells, and saw none.

What this does not show: anything about time (nothing was timed), prompts beyond 893 tokens, more than 4 slots or 2 entries (the brief's memory limit for this run), a prefill chunk on Phi-4-mini (the tiny model ran with `--chunk 64` and a 160 MiB budget: 0 suspect, forks at margins of 0.09 to 0.22), or sampling at a temperature.

**The GPU lock.** Phi-4-mini was loaded twice, once per layout, each time under `/tmp/slm-gpu.lock`. The first time my command line saved the exit code in a shell variable named `status`, which zsh does not allow, so the line stopped before its `rmdir` and the lock outlived the check by about two minutes (02:18:30 to 02:21). I confirmed it was mine (created in the same second as the check's output file, no Python process running) and removed it. Nobody was waiting as far as I can tell. The second run released it itself.

**Cold review** (step 8). A subagent that had seen none of the work was given the files and one question, whether a request can ever be computed from wrong or stale cells, and not my view of the answer. It built a fake `llama_cpp` module under the real `BatchedLlama` (lazy stream copies, cells that remember the tokens they were computed from, a check at every decode) and ran about 2,600 workloads with refused batches, exceptions inside `_place()`, and cancellations and arrivals in the middle of a decode. It found no wrong cell and no disagreement between the context and the books. It did find, and I did:

1. Three situations with a stream copy still queued that step 1 had not measured on llama.cpp (target cleared and reused before the copy runs; a copy chained from the target with no decode in between; a refused `llama_decode()` while a copy waits). Now measured on the tiny model: all exact against controls.
2. An empty prompt, which only a direct `engine.start([])` can produce, failed the whole step and every running request. Now refused at submit.
3. Gaps in my tests: the toy copies at once, never runs `BatchedLlama`'s own bookkeeping, cancels only between steps and never decodes a prompt in parts. Its harness is now `tests/test_prefix_fuzz.py` (190 runs, about 10 s).

The details are under "Cold review of the engine" in the design doc. The review loaded no model; what llama.cpp does rests on the tiny-model tests and the Phi-4-mini check above.

**State at the end.** The full suite: 704 passed (613 before the work), nothing skipped. It now takes two and a half to four minutes on this laptop against one before, depending on what else is running: about 80 s of that is the tiny model on the CPU (the on-vs-off check in both layouts, and the share, trim and queued-copy checks), which starves badly when another agent runs a CPU model at the same time; one of my runs hung for ten minutes that way and I stopped it and ran it again. Commits `d4c45a3` to the last one on `prefix-cache`, one or two per step; nothing pushed or merged; no server and no model process left running; `/tmp/slm-gpu.lock` released. Not edited: GenParams, LlamaEngine, the set_sampler functions, README.md, PLAN.md.

## 2026-12-24 — GPU night: predictions

Written before any timed run with the prefix cache. The gate was set the same day, also before measuring, and is in `docs/gpu-night.md`.

Michael's, for `shared_prompt_c1` (1 client): median TTFT about 2 s without the cache and about 0.2 s with it, so about 10% (gate: at most 25%). Worked out as prompt tokens over about 530 tok/s: 1,150 tokens, against 150 when the shared 1,000 are cached. The formula and the token counts came from Claude; the two estimates are his.

Claude's:

- `shared_prompt_c1`: 13 to 16%, since short prompts prefill at nearer 400 tok/s than 530.
- `shared_prompt_c8`: 2.1x the throughput (gate: at least 1.5x). Per request, 2 s of prefill plus 1.4 s of decode becomes 0.2 plus 1.4: 80 tokens on average at about 17.6 ms each in a full batch. Reading gets ten times cheaper and writing does not change.
- `baseline_mix`: about 1% lower throughput (gate: at most 2%). Nothing hits, and keeping and moving finished requests costs a few 12 ms stream copies per request.
- `overload`: passes.

## 2026-12-24 — GPU night: results, scorecard, and a new default

Measured 06:57 to 08:35 on f63c1b6, display asleep. Tables, chart and raw data: `bench/results/prefix_cache.md`. The queue's first pass at 05:04 skipped both shared-prompt jobs because Spotlight's `spotlightknowledged` held a full core for most of two hours; a loop that ran the queue again (Claude's, run by Michael) got them in the second. Seven runs, three of them before 06:57, were disturbed by a macOS process, kept as `.disturbed.json` and measured again.

**The gate.** PLAN.md has asked since September for "a committed chart [that] shows warm-prefix TTFT at a fraction of cold TTFT, and the overload test passes with the tiny budget". The version with numbers, set before measuring, is in `docs/gpu-night.md`. Every clause of it passed: 19.8% (at most 25%), 1.949x (at least 1.5x), 1.007x (at least 0.98x), 0.998x (at most 1.10x), and an overload with 77 replies, 307 clean 503s and nothing else. Replies were checked on Phi-4-mini before the night (above). The chart is `bench/results/prefix_cache.svg`.

**Scorecard.**

| who | prediction | measured | |
|---|---|---|---|
| Michael | about 2 s without the cache | 2.01 s | right |
| Michael | about 0.2 s with it, 10% | 0.40 s, 19.8% | too low; right for the short questions |
| Claude | 13 to 16% | 19.8% | too low |
| Claude | 2.1x with 8 clients | 1.95x | 8% too high |
| Claude | baseline_mix about 1% slower | 0.7% faster | wrong direction, small either way |
| Claude | overload passes | it did | right |

Why 0.40 s: the scenario has questions of about 50 and about 200 words. The short ones leave 87 tokens to read and start after 0.24 s, the long ones leave 247 and start after 0.53 s, and the median of the two groups falls between them. Both predictions took one size, 150 tokens.

Not asked by the gate: when nothing is shared, median TTFT is 1.31 s with the cache against 1.25 s, 5% later. With a shared opening the longest pause of a running request falls from 14.0 to 2.3 s, because a joiner's prompt is mostly not read.

**The default** (Michael, 2026-12-24, on Claude's recommendation): `continuous`, with the prefix cache. `SLM_PREFIX_CACHE` left unset is on under `continuous` and off under the other two, which have none, so `SLM_SCHEDULER=sequential` still works alone. The runners and checkers written for the old default (`bench/kv_unified.py`, `bench/chunked_prefill.py`, `quant_sweep`, `continuous_check`, `chunked_check`, `kv_unified_check`) now turn the cache off themselves; without that the three checkers would have been refused at startup when they reach the sequential engine.

## 2026-12-24 — Decision: Phase 6 gate closed

Gate closed (Michael, 2026-12-24): every clause passed as set before measuring, and the chart PLAN.md asks for is committed. The one cost it did not ask about, 0.06 s on the first token when nothing is shared, is accepted.

## 2026-12-24 — Who wrote four commits that do not say so

`5b0cae5` (the new default), `fe9d6e7` (the results write-up), `76fceef` (the test fix) and `88e72fd` (the gate closed) were written by Claude in the project chat and applied by Michael. They carry no `Co-Authored-By` line. The decisions recorded in them are Michael's, as the entries above say. (Recorded at Michael's request, 2026-12-24.)

## 2026-12-24 — Fixes after code review 3

On branch `review-3-fixes`, by Claude, for `docs/code-review-2026-12-24.md`. Findings 1 to 6 each have a test that failed first, and a commit of their own.

1. **The vocabulary is scanned for control tokens once, while the model loads.** The first 15 requests at once spend 2 ms tokenizing on the tiny model; the review measured 8.6 s.
2. **Every call is checked against the function's parameters before the client gets it** (`matches()` in `server/json_schema.py`). The grammar only holds a call that begins with the marker. Two consequences. A call the model gets wrong under `"auto"` now ends as `"stop"` with little or no text, which `docs/client-guide.md` says. And words after the marker may no longer begin with `[` or `{`, also behind spaces.
3. **Compile time grows with the schema, not with 2^depth**, and all schemas of a request share a limit of 1,000,000 steps, at most about 0.3 s here. Past it: a 400, `invalid_schema`. A `oneOf` of about 600 constants is the largest that passes; an `enum` has no such trouble.
4. **The queue bound counts free slots**, with a KV budget too, as asked. The Phase 6 design had rejected that, because with a budget a free slot does not mean room; the price is a queue up to 8 longer while the budget holds requests back. A static batch that is running has no free slots. `SLM_MAX_WAITING` below `SLM_MAX_SEQS` is allowed again, since the reason to refuse it is gone.
5. **An argument may mention the close marker.**
6. **With tools and a `response_format`, only the marker makes a reply a call.** For those requests the engines pass the marker tokens on as text.

Findings 7 to 12, each checked again, all hold. The write-ups are corrected (8, 9, 11) and so are three defects in `bench/gpu_night.py` (10). The gate and the recorded results are as they were. Left as they are:

- **The quiet check still judges each process alone** (7, `bench/quiet.py`): eight at 24% of a core pass, and so do processes that are replaced every five seconds. `docs/gpu-night.md` says so now.
- **"Only at near-ties" has not been checked again** on the measured configuration or on this code (9).
- **Still untested** (12): `bench/prefix_cache_chart.py`, the printing and exit status of `prefix_cache_check` and `tool_check`, and the `ollama`, `llama_server` and `quant_sweep` jobs, which have never run.
- **The review's nits**, except that `/metrics` no longer reports more running requests than slots.

Found on the way and not fixed: the first request with tools reads the tool format from the model file, and requests that arrive together each read it. On Phi-4-mini 1, 8 and 15 at once take 0.27, 0.94 and 2.08 s. Requests without tools do not wait for it.

The server's code changed, so the four jobs of the night count as not measured for it, and a new summary shows its gate as not decided. The night's results stay where they are.

Full suite: 1293 passed, none skipped (1181 before the work). On Phi-4-mini, untimed: `bench.tool_check` at temperature 0 gives 30/30 and 28/30, as recorded before the changes, and with tools and a `response_format` the model's `[{"name": "get_weather", "score": 8}, ...]` arrives as JSON.

## 2026-12-24 — GPU night: predictions, for one overload run after the fixes

Written and committed before the run. The command is `python -m bench.gpu_night --only overload`, once: six bursts of 64 requests from 32 clients, each against a server of its own, cache off and on.

**The bar** (proposed by Claude in the project chat, given to the agent by Michael, set before measuring): every 503 arrives within 1 second. It is read from `latency_s` of the requests with the outcome `rejected`, all six bursts together. On the night 115 of 307 missed it.

Claude's prediction: it is met, with the slowest 503 at about 0.1 s and none over 0.3 s. Each burst completes 16 and refuses 48, since an idle server now takes 8 for its slots and 8 for the queue before it refuses, and the clients that were refused use up the rest of the 64 before a slot comes free. On the night the bursts completed 9 to 16. The gate's own clause (each request completes or gets a clean 503, the server survives) passes.

## 2026-12-24 — The overload run after the fixes: not measured yet

Started once by Claude at 19:57 and stopped at 20:16 at Michael's request, before any measurement: the Mac was in use, with Steam, VS Code and WindowServer each at 25 to 53% of a core. Michael will run it later. The prediction and the bar above (every 503 within 1 second) stand as written.

## 2026-12-24 — The overload run after the fixes: the bar is met

Run by Michael at 22:46 to 22:55 on 26942fc, six bursts, each against a server of its own. The slowest 503 took 0.05 s with the cache off and 0.06 s with it on (the bar: 1 s; on the night: 11.8 s). 96 requests completed and 288 got a clean 503, none ended any other way, and the server survived every burst.

Claude's prediction held: about 0.1 s and none over 0.3 s, with 16 of 64 completed per burst on average (77 of 384 on the night, 96 now).

This also settles the cause. The slow refusals went away with the change that scans the vocabulary once, at load. The change to the queue bound came in the same run, but it decides which requests are refused, not how long a refusal takes.

Memory: with the cache on 18 to 20% of the Mac's memory was free, against 34 to 36% without, and macOS reported pressure "warn" after one of the six bursts, with VS Code still open. Nothing was swapped out.
