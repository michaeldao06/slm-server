# Review fixes, 2026-12-19

Branch `review-fixes`, from 86ac2b2. Findings are numbered as in
[code-review-2026-12-16.md](code-review-2026-12-16.md). Mock engine only: no
model was loaded, no benchmark run, and no server is left running. Nothing was
pushed or merged.

Tests: 189 passed, 21 skipped before; 247 passed, 21 skipped after. The 21
skips are the tiny-model tests (`models/qwen3-0.6b-q8.gguf` is not in this
worktree) and are unchanged.

## What changed

| Commit | Finding | Change | Tests added (suite after) |
|---|---|---|---|
| 5f9dc3c | step 0 | README: Results section with the money chart and three lines, "Work in progress;" removed, groundwork paragraph's last sentence reworded; PLAN.md: "Session 1 agenda" replaced by a status line | none (docs only; suite 189) |
| dffdd23 | 14 | `serve()` releases the engine lock if `Generation()` raises | 2 (191) |
| 939af46 | 6 | `Metrics.record_delta()` prunes the window as it appends | 2 (193) |
| b3eaf3d | 9 | `ValueError` and Jinja `TemplateError` from `count_tokens` give 400, `param=messages` | 8 (201) |
| f9fdad7 | 7, first bullet | tests only, see below | 3 (204) |
| 3285c5d | 5, server side | `/metrics` gains `server` | 11 (215) |
| da87266 | 13 | unsupported parameters give 400 | 32 (247) |

Each test below was run against the code before its fix and failed there,
except where stated.

- **14.** The two tests (streaming and not) make `Generation()` raise once and
  then require a second request to finish within 2 s. Before the fix the
  second request hangs on the stranded lock.
- **6.** A fake clock records 1,000 deltas over 100 s with no `/metrics` poll.
  Before the fix the deque held 1,000 entries; now it holds one window (about
  100). A second test, which passed before and after, pins the `tok_s_10s` rate.
- **9.** Stub engines raise `ValueError`, `TemplateError` and `UndefinedError`
  (streaming and not), and one test uses llama-cpp-python's own
  `Jinja2ChatFormatter` with a template that calls `raise_exception`, so the
  exception type is the library's and not an assumption. A `RuntimeError` from
  `count_tokens` is still a 500. The 400 message carries the template's own
  reason. The `RuntimeError` test passed before the fix and pins that other
  errors stay 500. Other `ValueError`s from `count_tokens` are also 400 now; on the
  paths I read (`LlamaEngine`, `BatchedLlama.tokenize`) the only `ValueError`
  source is the template, and a failed `llama_tokenize` is a `RuntimeError`.
  The rejection is logged at warning level.
- **7, first bullet.** No defect: an engine that raises mid-generation already
  gives a 500 in the error shape (non-streaming) or ends the stream with an
  error chunk (streaming), and releases the lock in both, so this commit is
  `test:`, not `fix:`. The tests are not vacuous: with the release callback
  mutated to skip the release, all three fail on the timeout. They cover
  the sequential engine, which is the one with a lock. The batched engine's
  failure handling has engine-level tests in `test_batched_engine.py` and I
  added none at the API level for it.
- **5, server side.** See the next section. Before the implementation the
  tests failed at import and on the `/metrics` key set.
- **13.** 16 rejection cases (each streaming and not), 13 default-value cases
  that must still return 200 (they passed before the fix and still do), and 3
  wrong-type cases. Rejected requests are not counted in `requests_total`.

## For the load generator: the `/metrics` shape

`GET /metrics` keeps its existing keys and gains exactly:

```json
{"server": {"commit": "3285c5d", "dirty": false, "config": {"engine": "mock", "n_ctx": 4096, "...": "..."}}}
```

- `commit` is `git rev-parse --short HEAD`, the same format `bench/loadgen.py`
  records now, run against the `server/` directory.
- `dirty` is true when `git status --porcelain -- server/` is not empty.
  Untracked files under `server/` count; changes elsewhere (`bench/`, README,
  results) do not. Both values are read once, when the app is created: they
  describe the code that was loaded, not the tree as it is later.
- If git is missing or `server/` is not in a repository, `commit` is
  `"unknown"` and `dirty` is `true`, since a result cannot then be tied to a
  commit. A reader that treats `dirty: true` as "do not trust the commit" gets
  the right answer in both cases.
- `config` is `dataclasses.asdict()` of the `Config` object `create_app()` was
  given, so fields added to `Config` appear without a change here (a test adds
  a field in a subclass and checks it). It includes every field, among them
  `model_path`, `host` and `port`. It is the `Config`, not what the engine
  derived from it: with the mock engine `config.model_id` is the model file's
  stem (`phi-4-mini-q4km` by default, filled in by `Config.__post_init__`)
  while the top-level `model` key says `mock`.
- It is the server's report only. Nothing in `bench/` reads it, and I did not
  touch `bench/`.

## Not done

- **7, bullets 2-5** (real-socket disconnect, the sequential real engine,
  timing assumptions, untested modules): not in the brief.
- **5, harness side** (recording the server block, the idle check, the
  `requests_total` check): the other agent's.
- **13, the rest of the unsupported parameters.** Only the listed ones are
  rejected. Still silently ignored: `tool_choice`, `functions`,
  `function_call`, `parallel_tool_calls`, `logprobs`, `top_logprobs`, and any
  other parameter the schema does not declare. `logprobs: true` is the one most
  like the listed ones, since honoring it would add output.
- **Accepted as defaults in 13:** `tools: []`, `logit_bias: {}` and
  `response_format: {"type": "text"}`, as well as `null` and zero penalties.
  An empty tools list is a 400 on OpenAI's API; here it is accepted because
  honoring it changes nothing. Say if you want it refused.
- Findings 1-4, 8, 10-12 and the nits: not in the brief.

## Files owned by the other agent

None of the fixes needed `server/engine.py`, `server/scheduler.py` or
`server/config.py`, and I did not edit them. `server/metrics.py` now imports
`Config` from `server/config.py` (for `asdict` and the type hint), so a rename
of that class would touch it.

## Other things I noticed

- PLAN.md lists chunked prefill under "Stretch goals (only after Phase 9
  ships)" and Phase 6 as the next numbered phase. The status line says
  "Chunked prefill is next", as asked, so PLAN.md now disagrees with itself.
- The README's "Phase 5" paragraph still says "Chunked prefill stays on the
  stretch list."
- `tokens_generated_total` does not count the tokens of a request that failed
  mid-generation (the review's nit about deltas versus tokens is the same
  area); I left it.
