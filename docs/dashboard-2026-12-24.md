# Phase 7 dashboard, 2026-12-24

Branch `dashboard`, from 2e1d051. Mock engine only, port 8004: no model was
loaded and the real engine was never run under `demo.sh`. `server/engine.py`,
`config.py`, `schemas.py` and `bench/` are unchanged. Nothing was pushed or
merged.

Full suite: 584 passed, 44 skipped (every skip is a missing model file).

## What there is

| Commit | Change |
|---|---|
| 7ec5e31 | `/metrics` gains `running`, `max_seqs`, `batch_occupancy`, `waiting`, `rejected`, `kv`, `kv_usage`, `cache_hit_rate`. Existing keys are unchanged. |
| 0fd35d4 | `GET /dashboard`, serving `dashboard/index.html`. |
| eaff611 | `demo.sh`. |
| ae4b4df | Page fixes from looking at it in a browser. |
| f423af8 | Tests: `test_metrics.py`, `test_dashboard.py`, `test_demo.py`. |
| 7e32001 | A first chart on the page, "Wait for the first word", added after the rest was reviewed. |

```bash
SLM_ENGINE=mock ./demo.sh       # continuous; s switches, q or Ctrl-C stops
./demo.sh sequential            # the real model, one request at a time
```

`demo.sh` uses `$PYTHON`, else `.venv/bin/python`, else `python3`. In this
worktree: `PYTHON=../slm-server/.venv/bin/python`.

## Before showing it with the real model

The mock makes the modes look far more different than they are. On it, writing
speed goes from about 40 to 280 tokens a second, because a mock step costs the
same for 1 request or 8. Phase 5 measured 31.5 against 36.7 tok/s with 8 clients
on Phi-4-mini. On the real model expect the speed chart to move little. The
difference will be in the first chart, Wait for the first word, and in the
Requests chart (1 being answered against 8).

On the mock the first chart read about 11 s one at a time and 0.5 to 0.8 s with
several at once; the server log's `ttft_ms` agrees (10.6 to 12.1 s, and a median
of 0.55 s). Phase 5 on Phi-4-mini, on its own scenario, measured medians of 31.7
and 1.7 s with 8 clients, and 63.6 and 3.1 s with 16. The demo runs 12.

Expect to give each mode about a minute on the real model. One at a time, the
wait climbs until the line is full. Several at once starts high, because every
request arrives together: in Phase 5 the last first word of that burst took
12.7 s with 8 clients and 26.5 s with 16.

## Choices worth checking

- **The first chart** is `ttft_ms_last`: the wait of the request that most
  recently started answering, read once a second. It is one request, not an
  average, so a spike is one slow request. When nothing is running it keeps the
  last value, and the card says so. A median over recent requests would be
  steadier and would need a new `/metrics` key.
- **Running and waiting on the page** come from `requests_active` and
  `queue_depth`, which every mode has, not from `engine.stats()`. The sequential
  engine has no `stats()`, and those two numbers are the comparison.
- **`kv_usage`** is `used_tokens / capacity_tokens`: what running requests have
  reserved. Cells held only by the prefix cache are not in it; the page shows
  them on a second line.
- **`cache_hit_rate`** is hits / (hits + misses) since the server started, by
  request, not by token.
- **Window:** 3 minutes. At 5 the first minute of a run was a sliver.
- **Restarts** are marked on the charts with the mode's name, so switching modes
  leaves both on one timeline, as long as the browser tab stays open.
- **`tests/test_api.py`** is not on the list of files for this task. Its
  `test_metrics_after_requests` compares the exact set of keys, so I added the
  eight new names to it and changed nothing else.
- **No table view** under the charts.

## For the merge

- Memory and reuse say "This server mode does not report it" until
  `engine.stats()` exists. I checked the filled-in page against a stand-in
  `stats()` with the real `KVBudget.stats()` and a made-up `cache` entry.
- `/metrics` calls `stats()` on the event-loop thread while the engine thread
  runs, so it has to be safe to call from there. If it raises, `/metrics`
  returns 500, which would also stop `bench/loadgen.py`.
- `README.md` and the status line in `PLAN.md` were not mine to edit. Suggested
  changelog paragraph:

  > **Phase 7 — dashboard.** `GET /dashboard` is one static page that polls
  > `/metrics` once a second and charts the wait for the first word, writing
  > speed, requests being answered and waiting, KV memory in use and the prefix
  > cache's hit rate over the last 3 minutes. `./demo.sh` starts the server, opens the page and runs a load
  > against it; `s` switches between sequential and continuous batching.

## How it was checked

- In a browser at 720 and 360 px wide, light and dark: live data, server gone
  and back, mode switch, hover and arrow-key readout.
- The first chart, at 1000 and 360 px: a mode switch, hover, and the card with
  no request yet and with none running.
- `demo.sh` in a pseudo-terminal: `s`, `q`, Ctrl-C (also during startup and
  mid-switch), SIGTERM, SIGHUP, its server stopping under it, and a taken port.
  After each, its server and load were gone.
- That found two bugs in my first version, both fixed: Ctrl-C left the terminal
  with echo off, and about half the time left the script spinning at full CPU
  (bash 3.2, a trap exiting during `read -t`).
- Not checked: Linux, the real model, and `kill -9` of `demo.sh`, which no
  script can trap and which would leave the server running.

## Something I got wrong while testing

My first terminal test script picked a process to SIGKILL by searching every
process for `-m server`. At about 01:26:40 it killed something that was not the
demo's server, whose log shows it running until 01:27:01. Most likely it was the
shell running my own command, whose text contained that string, which fits the
command ending with no output. I cannot prove it. `slm-cache`, `slm-night` and
`slm-tools` all wrote files or committed after that time; if one of them lost a
command around 01:26:40, this is why. The permission check blocked a second run
of the script, and its replacement signals only processes the test started.

My runs also shared the machine with those sessions from about 01:05 to 01:50
(mock servers, a browser, the test suite twice). Treat any timing taken then as
disturbed. When I finished, `slm-night` had a server of its own running, which I
left alone; nothing of mine was left.
