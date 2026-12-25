# GPU night: every waiting benchmark in one command

From the repository root, on a checkout that has `models/`:

```bash
caffeinate -is .venv/bin/python -m bench.gpu_night
```

Run it again to resume: finished results are kept and only the missing ones are measured.

```bash
.venv/bin/python -m bench.gpu_night --list               # the queue, what is done, what would be skipped and why
.venv/bin/python -m bench.gpu_night --only baseline_mix  # one job
```

## Before you start

1. **The server must have the new settings.** Jobs `shared_prompt_c1`, `shared_prompt_c8`, `baseline_mix` and `overload` need `prefix_cache`, `kv_budget_mb` and `max_waiting` in `server/config.py`, under those names, so that `/metrics` reports them. Until that code is in your checkout they are skipped. `--list` shows it.
2. **Write your predictions** in NOTES.md under a new heading that contains `GPU night: predictions`, and commit them. Without one that is newer than a job's last results nothing is measured. Resuming needs no new one.
3. **Commit** everything under `server/`, `bench/*.py` and `bench/scenarios/`. With changes there nothing is measured.
4. **Plug in**, Low Power Mode off, lid open.
5. **Quit what is busy**: browsers, Steam, chat and screen-recording apps, other Claude sessions, anything running tests or servers. Then leave the Mac alone and let the display sleep (WindowServer alone uses half a core while the screen is in use). Stop any `caffeinate -d` you have running: it keeps the display on.

The command stops at once, with the reason, on 2 or 3. It checks the rest before every measurement, waits up to 30 minutes, and then skips that job:

| not quiet | limit |
|---|---|
| battery power, or Low Power Mode on | at all |
| GPU utilization | over 10% |
| any one process but the runner's own and its server | 25% of one core or more, over 5 s |
| any other Python process | 500 MiB of memory footprint or more, compressed and swapped pages included |
| `pytest`, `uvicorn`, `python -m server`, `llama-server`, `llama-cli`, an Ollama model runner | at all, even idle |

Each process is judged alone. Many small ones are not noticed, however much they use together: eight at 24% of a core each pass, and so does a build that keeps starting new ones. Look for that yourself.

It has to stay quiet for 30 s before a server is started and for 10 s more before the load is sent. If something disturbs a timed run (another process over the CPU limit for 10 s, a test or server, loss of AC power, or a large Python process still there when it ends), the run is kept as `.disturbed.json` and made again, three attempts in all. WindowServer is not counted during a run, since the run's own GPU work may be what keeps it busy. Memory pressure and swap are logged before and after every run.

## How long it takes

About **3 hours** for the whole queue, about **1 h 20 min** without the quantization sweep and the two other servers. A machine that never gets quiet adds up to 30 minutes per job before each is skipped.

| job | measurements | estimate |
|---|---:|---:|
| `shared_prompt_c1` | 6 | 22 min |
| `shared_prompt_c8` | 6 | 20 min |
| `baseline_mix` | 6 | 26 min |
| `overload` | 6 | 15 min |
| `quant_sweep` | 9 | 50 min |
| `ollama` | 6 | 26 min |
| `llama_server` | 6 | 26 min |

What this rests on:

- `baseline_mix` with 8 clients, continuous batching: 183 to 185 s a run (`bench/results/kv_unified_c8_streams_chunk0.json`, `phase5_c8_continuous.json`).
- `quant_sweep`, one client: the same requests took 214 s one at a time at Q4 (`flash_attn.json`); Q6 and Q8 are assumed slower in proportion to their size.
- `shared_prompt_*`: not measured before. Computed from prompts of about 1,100 tokens, prefill at about 560 tok/s and single-stream decode at about 44 tok/s (NOTES.md). The runs with the cache on are a guess.
- Ollama and llama.cpp's server: never run here; assumed as fast as this server.
- About 70 s per measurement for the quiet checks, the model load and the warm-up requests.

## What each job answers

Every configuration is measured three times, alternating, each time on a server started for that measurement. Numbers are medians of the three.

| job | compares | question |
|---|---|---|
| `shared_prompt_c1` | prefix cache off and on, 1 client, `shared_system_prompt` | How much of the time to first token does the cache save when every request starts the same way? |
| `shared_prompt_c8` | the same, 8 clients | How much throughput does it add? |
| `baseline_mix` | off and on, 8 clients, `baseline_mix` | What does the cache cost when prompts share nothing? |
| `overload` | a burst of 64 requests from 32 clients, `SLM_KV_BUDGET_MB=1024`, `SLM_MAX_WAITING=8`, cache off and on | Does every request complete or get a clean 503, and does the server survive? |
| `quant_sweep` | Q4, Q6, Q8 of Phi-4-mini, 1 client | How does tok/s fall as the model grows? The last column, decode tok/s x model GB, is constant if memory bandwidth is the limit. |
| `ollama` | this server and Ollama, 8 clients, `baseline_mix` | How do they compare on the same weights and load? |
| `llama_server` | this server and llama.cpp's `llama-server`, the same | How much does this server add or lose over llama.cpp's own? |

All of this server's runs use the continuous scheduler with 8 slots (1 slot and no prefix cache in `quant_sweep`). Since 2026-12-24 the prefix cache is on by default, so the `ollama` and `llama_server` jobs measure this server with it. `SLM_*` variables set in your shell are removed, so every setting not named above is the server's default, `SLM_PREFIX_CACHE_ENTRIES` and `SLM_KV_UNIFIED` included. Each result records the whole config the server reported.

### The gate

Set before measuring, in the code, and printed at the end as `pass`, `fail` or `not measured`:

| clause | from |
|---|---|
| 1 client: median TTFT with the cache at most 25% of without | `shared_prompt_c1` |
| 8 clients, shared prompt: throughput at least 1.5x | `shared_prompt_c8` |
| `baseline_mix`: throughput no more than 2% lower | `baseline_mix` |
| `baseline_mix`: slowest short request no more than 10% worse | `baseline_mix` |
| overload: every request completes or gets a clean 503, and the server survives | `overload` |
| reply correctness | not checked here; it is checked separately |

- "Slowest short request" is the longest latency among a run's `max_tokens=32` requests.
- A clean 503 is HTTP 503 with `error.code` = `server_overloaded`. An error inside a stream that has already answered 200 is not one.
- "Survives" means the process is still up and a request sent after the burst completes.
- The overload clause is `not measured` if a burst was never refused, since overload was then not reached.
- The overload clause does not look at how long a refusal took. The table's `slowest 503 (s)` column does.
- The gate fails if any clause fails, and is `not decided` if none failed but one was not measured.

## Downloads and installs

Only `quant_sweep`, `ollama` and `llama_server` need them. About 10 GB of disk in all. All commands from the repository root.

### `quant_sweep`: two model files (7.2 GB)

Q4 is already there from `download_models.sh`. Download to a `.part` name so that a half-fetched file is not taken for a model.

```bash
REPO_URL=https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/main

# 3.16 GB
curl -fL -o models/phi-4-mini-q6k.gguf.part $REPO_URL/microsoft_Phi-4-mini-instruct-Q6_K.gguf \
  && mv models/phi-4-mini-q6k.gguf.part models/phi-4-mini-q6k.gguf

# 4.08 GB
curl -fL -o models/phi-4-mini-q8.gguf.part $REPO_URL/microsoft_Phi-4-mini-instruct-Q8_0.gguf \
  && mv models/phi-4-mini-q8.gguf.part models/phi-4-mini-q8.gguf
```

### `ollama` and `llama_server`: two programs and one import

```bash
brew install ollama llama.cpp
```

Then give Ollama the same weights (copies 2.5 GB into `~/.ollama`, downloads nothing):

```bash
ollama serve > /tmp/ollama-import.log 2>&1 &
OLLAMA_PID=$!
sleep 3
cat > /tmp/slm-night.Modelfile <<EOF
FROM $PWD/models/phi-4-mini-q4km.gguf
TEMPLATE """{{- range .Messages }}<|{{ .Role }}|>{{ .Content }}<|end|>{{ end }}<|assistant|>"""
PARAMETER stop <|end|>
EOF
ollama create slm-night-phi4-mini -f /tmp/slm-night.Modelfile
kill $OLLAMA_PID
```

The template is the one in the GGUF, rewritten by hand in Ollama's syntax. Neither program has been run by this code yet. In the summary, check that the `prompt tokens` column agrees between `slm` and the other server; if it does not, the two were not given the same prompts. `ollama rm slm-night-phi4-mini` removes the copy.

The jobs start their own servers on port 8005:

```bash
OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_KEEP_ALIVE=-1 OLLAMA_FLASH_ATTENTION=1 ollama serve
llama-server -m models/phi-4-mini-q4km.gguf --host 127.0.0.1 --port 8005 -c 32768 -np 8 -ngl 99
```

## What it writes

In `bench/results/gpu_night/`:

| file | what |
|---|---|
| `summary-<time>.md` | written at the end of each run of the command: what each job did, its table, the gate |
| `runs.log` | the runner's progress lines: waits, skips, memory before and after |
| `<job>/<fingerprint>/<variant>-r<n>.json` | one finished measurement: every request, settings, server commit, memory |
| `<job>/<fingerprint>/<variant>-r<n>.<time>.log` | the server's output in that attempt |
| `….failed.json`, `….disturbed.json` | attempts that do not count, with the reason, and the measurement if it got that far |

A result is reused only while these are unchanged: the server's code, llama-cpp-python's version, `bench/loadgen.py`, `bench/stats.py`, the scenario, the job's settings and the model files (told apart by path, size and modification time, so touching or copying one counts). For `overload`, `ollama` and `llama_server` also `bench/gpu_night.py`, and for the last two the program installed. Otherwise the job starts over in a new `<fingerprint>` folder. The four jobs of 2026-12-24 were measured before the server's default changed, so running the whole queue now would measure them again: use `--only` for the jobs that are left. A job finished on a later night mixes two sessions, which the `started` column of its table shows: when the attempts began, from the names of their logs. (In the two summaries of 2026-12-24 that column shows when they ended.)

Do not merge, switch branches or edit code in this checkout while the queue runs: it notices, and skips what is left.

The `cached tokens` column is how many prompt tokens per request the server says it took from its cache. 0 or `n/a` with the cache on means the cache was not at work, whatever the gate says about it.

Ctrl-C (or `kill`) stops the server and keeps what is finished. The exit status is 0 when every job was done or skipped, 1 when one failed, 3 when nothing was measured because of 2 or 3 above, and 130 when interrupted. A failed gate does not change it.
