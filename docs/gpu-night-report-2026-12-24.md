# GPU night runner: report, 2026-12-24

`bench/gpu_night.py` is built and tested on the mock engine. No model was loaded, nothing was timed, nothing was downloaded. Not pushed, not merged.

```bash
caffeinate -is .venv/bin/python -m bench.gpu_night
```

How to prepare and read it: [gpu-night.md](gpu-night.md). Estimated at 3 hours, 1 h 20 min without the quantization sweep and the other servers.

## Before you run it

1. **Merge `prefix-cache` first, finished.** Jobs a to c are skipped until `server/config.py` has the settings. At its step 2 (`5862dda`) the setting exists but the cache does not yet; running then would give a false gate failure. The `cached tokens` column shows whether the cache was at work.
2. **Write the predictions** in NOTES.md under `GPU night: predictions`. I did not: they are yours, and NOTES.md is not mine to edit here.
3. **Quit what was busy on this Mac tonight:** Steam (a full core), Skydive (`~/.codex/skydive`, 28 to 42% of a core), and the other Claude sessions. Any one of them would skip every job.
4. **Stop `caffeinate -dimsu`** (pid 2216, started from one of your shells). It keeps the display on, and WindowServer then measured 25 to 58% of a core against a limit of 25%. I left it running, it is not mine.
5. Run `--list` in the checkout that has `models/`.

Swap in use was 11 GB at 01:45 with everything open. It is logged, not checked.

## Tests and checks

| what | result |
|---|---|
| full suite | 648 passed, 44 skipped: all need model files, which this worktree does not have |
| new tests (`tests/test_gpu_night.py`, `tests/test_quiet.py`) | 79, in the suite above: resume, skip reasons, a failing job, the gate arithmetic, end to end on the mock engine |
| quiet checks against this Mac | caught Steam, Skydive, another session's Python process; refused to measure |
| dress rehearsal, port 8005, this branch | killed mid-run, resumed, finished jobs a to d |
| rehearsal against a scratch copy of `prefix-cache`, uncommitted work included, mock engine | settings accepted and reported; cached tokens recorded; overload got 279 real 503s, 0 unclean, server survived |

That last rehearsal is of work in progress. Check `--list` again after the merge.

**Not verified:** anything with a real model. Ollama and llama.cpp's server are not installed, so job e has only run against fake scripts: the server flags, the Ollama settings and the Modelfile template have never met the real programs. The time estimates for the shared-prompt jobs and job e rest on no measurement of those.

## Calls I made

| question | call |
|---|---|
| "significant CPU", "large memory footprint" | 25% of one core over 5 s; Python with 500 MiB or more |
| WindowServer during a run | not counted, the run's own GPU work may drive it. It still counts before a run |
| a run that gets disturbed | set aside and repeated, three attempts, then the job is skipped |
| job e | two jobs, `ollama` and `llama_server`, each beside this server back to back, on `baseline_mix` at 8 clients |
| overload | cache off and on, `SLM_MAX_WAITING=8` (the other branch refuses less than the slot count), 64 requests from 32 clients |
| a burst that is never refused | `not measured`, not `pass` |
| quantization sweep | 1 client, 1 slot |
| predictions | required before anything is measured, as the other benchmarks here expect |
| exit status | a failed gate does not change it |

## What a cold review found

A second agent reviewed the code before this report. Fixed, each with a test:

- Code edited or merged while the queue ran would have been filed under the old fingerprint.
- The fingerprint missed llama-cpp-python, the summaries and the other servers' programs.
- A crashed monitor thread left a run counted as undisturbed.
- A terminal that went away ended the whole queue.
- A server answering errors after the burst read as `not measured` instead of `fail`.

Left as they are:

- GPU use by other programs is checked before a run, not during it.
- Without `caffeinate`, the Mac can sleep in the middle of the queue. The command above includes it.

## Changes

New: `bench/gpu_night.py`, `bench/quiet.py`, their two test files and these two documents. One edit to existing code: `bench/loadgen.py` now records `cached_tokens` for each request (2 lines). No other branch touches these files.
