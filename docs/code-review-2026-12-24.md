# Code review 3: slm-server at 88e72fd

Scope: everything that changed between 2e1d051 and 88e72fd in `server/`,
`bench/*.py`, `dashboard/`, `demo.sh` and `tests/` (38 files, 8,813 lines
added), and the claims about it in `README.md`, `NOTES.md` and
`bench/results/prefix_cache.md`. That is the tool-calls, dashboard and
gpu-night merges, the engine's side of Phase 6 (prefix cache, KV budget,
bounded queue) and the new default, continuous batching with the prefix cache
on. Reviewed 2026-12-24, cold, on `main`. Nothing was committed.

## How this was done, and what that limits

- **Read, then run.** I read every changed file under `server/` in full, with
  `server/scheduler.py`, `server/prefix_cache.py` and `server/kv.py` as
  context, and `bench/gpu_night.py`, `bench/quiet.py`,
  `bench/prefix_cache_check.py`, `bench/prefix_cache_chart.py`, `demo.sh`, the
  dashboard's script and the NOTES.md entries of the range. Of
  `bench/tool_check.py` and the tests I read the parts a finding touches.
  Executed: the test suite without the Phi-4-mini tests (1,149 passed, 32
  deselected, 3 min 19 s), scratch scripts against the mock engine in
  process, the mock server on port 8101, the tiny model's vocabulary, and
  scripts that recompute `prefix_cache.md` from the raw JSON and server logs.
- **No Phi-4-mini, no benchmark.** Nothing here was measured on the real
  model. Where a finding is about the real model I used the committed runs and
  say so. The timings below are scratch measurements on a machine that was in
  use, repeated until stable; they show sizes, not benchmark results.
- **llama.cpp's C++ was not available.** Taken as the tiny-model tests show
  it: that queued stream copies are applied in order, and what the grammar
  sampler does with a lazy trigger.
- **Every finding was checked twice, by different readers.** Four subagents
  worked independently of my own pass, each with a scope and no hypotheses:
  an engine hunt (prefix cache, seq ids, budget, 503 path), a constraints hunt
  (grammars, tools, control tokens), a harness hunt (`bench/`, dashboard,
  demo) and a recompute of the report from the raw files. I then re-ran every
  claim of theirs that I kept with a script of my own, and two of them ran
  into finding 1 without being told of it. A finding or nit is kept only if
  two sides have it. Who did what is stated per finding, and what was done to
  disprove it. What only one side saw is under "Leads not confirmed".
- **Calls made without asking.**
  1. "Do not load Phi-4-mini" was read as that model only. The tiny model
     (`qwen3-0.6b-q8.gguf`) was used: by the test suite, as the suite does, and
     once by a scratch script that loads its vocabulary without weights. The
     32 deselected tests are `tests/test_engine.py` and the Phi-4-mini
     parameters of `tests/test_prompt.py`. So control-token handling was
     exercised on Qwen's vocabulary only.
  2. `server/scheduler.py`, `server/prefix_cache.py` and `server/kv.py` did
     not change in the range. They landed in 7bb3348 to 0b93e7a, after the
     last review's commit and before this range, so they are in neither
     review's diff. I read them as context and the engine hunt was told they
     were in scope. Nothing above a nit was found there.
  3. The mock server ran on port 8101 once, for the bursts of finding 4, and
     was stopped. Three more starts, for a nit, were refused by
     `check_config()` before they bound the port. In-process use of the app
     with the mock engine was treated as covered by "pytest and the mock
     engine".
  4. Tests ran with `-p no:cacheprovider` and Python with `-B`, so nothing but
     this file was written to the repository. Scratch scripts are in
     `/tmp/slm-review/` (`main/` is mine, the rest the subagents').
  5. The ignored file `GUIDE.md` changed at 17:26 while the review ran. That
     was another session; this review did not write or read it.
  6. Severities are my call. Finding 2 is "medium" because the client guide
     promises what the code does not do, although no committed reply shows it
     happening.

## Verdict

No defect found in the prefix cache, the seq id moves, the KV budget or the
cancel and failure paths of the engine. They hold up under reading, under the
repository's own tests, and under 2,400 more randomized runs by the engine
hunt (below, "What is solid").

The Phase 6 numbers reproduce to the printed digit, by two independent
scripts, and every clause of the gate passes for any pairing of single runs.
The decision does not change.

The defects are at the edges. The first requests after a start each scan the
whole vocabulary, and several at once take seconds: in all six committed
overload bursts the "clean 503" of the first wave took 11.4 to 11.8 s
(finding 1). The client guide's guarantee about tool-call arguments holds for
forced calls only (finding 2). A schema can keep the thread pool busy for as
long as its author likes (finding 3). The rest is smaller: what the queue
bound counts, two parser edge cases, a hole in the quiet check, and four
places where a claim says a little more than its evidence.

| # | Severity | Where | Finding | Confirmed by |
|---|---|---|---|---|
| 1 | Medium | `server/prompt.py:36-47`, `server/api.py:377` | The first burst after a start stalls for seconds: every concurrent first request scans the vocabulary, unlocked. 11.4 to 11.8 s in the committed overload runs | Found by me in the data and, on their own, by the harness and data hunts; reproduced by all three |
| 2 | Medium | `server/tools.py:147-150,285,328-337,393-405`, `docs/client-guide.md:117` | With `tool_choice: "auto"` a call's arguments are never held to `parameters`, against the guide's guarantee | Found by the constraints hunt; reproduced by me |
| 3 | Medium if others can reach the port, low on 127.0.0.1 | `server/json_schema.py:315-332,404-413`, `server/api.py:361` | Schema compile time is unbounded and runs in the shared thread pool: 365 bytes take 2 s, each level doubles it | Found by the constraints hunt; reproduced by me |
| 4 | Low | `server/engine.py:1237-1239`, `README.md:51` | `SLM_MAX_WAITING` counts arrivals since the engine's last step, so an idle server refuses requests it has slots for | Found by the engine hunt; reproduced by me on the mock server, and visible in the overload logs |
| 5 | Low | `server/tools.py:383-387` | A string argument that mentions the close marker loses its call and leaks the rest as text, also when the call was forced | Found by the constraints hunt; reproduced by me |
| 6 | Low | `server/tools.py:144-145,328-337` | `response_format` with tools: a JSON reply that begins like a call list comes back empty with `"stop"` | Found by the constraints hunt; reproduced by me |
| 7 | Low (harness) | `bench/quiet.py:124-131,200-204` | CPU use is judged per process, and during a run only for a process seen twice: a parallel build passes as quiet | Found by the harness hunt; reproduced by me with fake process tables |
| 8 | Low (claims) | `bench/results/prefix_cache.md:22,28,32`, `README.md:103`, `bench/gpu_night.py:442-458,615-631` | What two gate clauses show: the overload bursts met the queue bound, not the budget; the 19.8% is the midpoint of 12.8% and 24.7% | Computed by me and by the data hunt |
| 9 | Low (evidence) | `bench/results/prefix_cache.md:33`, `README.md:103`, `bench/prefix_cache_check.py:36` | "Differ only at near-ties" was checked on an earlier engine and a smaller configuration, and left no file | By reading and `git`: me, the harness hunt and the data hunt |
| 10 | Low (harness) | `bench/gpu_night.py:499-513,549-552,675,736` | A finished measurement is dropped if a check fails after it; "started" is the end time; the prediction check can no longer fail | Read by me and the harness hunt; the second computed by me and the data hunt |
| 11 | Low (docs) | `README.md:47,49`, `server/config.py:23-25`, `docs/phase6-design.md:269` | Three statements the new default made untrue | Found by the engine hunt; checked by me against the code, a test and the raw data |
| 12 | Low | `tests/` | No test for what findings 1, 2 and 5 are about; one test pins finding 2 as expected; the chart script and three jobs of the night are untried | Checked by me and the harness hunt |

---

## Findings

### 1. The first burst after a start stalls for seconds (medium)

`chat_tokens()` breaks up message text that spells a control token. For that,
`_spelling()` (`server/prompt.py:36-47`) builds one pattern from every control
token of the vocabulary. It builds it on the first request and not at load,
and without a lock, so every request that arrives before the first has
finished runs the whole scan itself: one `llama_vocab_get_attr` call per token
through ctypes, which gives up the GIL at every call. One scan takes 0.03 s.
Several at once hand the GIL back and forth at every call. Both engines get
there for every chat request: `server/api.py:377` calls `count_tokens`
(`server/engine.py:228` or `:637`) on asyncio's default thread pool, 15
threads on this machine, before `engine.start()` (`server/api.py:386`) can
refuse anything.

On the tiny model's real vocabulary (151,936 tokens, loaded without weights),
three repetitions each:

| first requests at once | until all are tokenized | scans |
|---:|---:|---:|
| 1 | 0.03 s | 1 |
| 2 | 0.15 s | 2 |
| 4 | 0.59 s | 4 |
| 8 | 4.2 to 4.5 s | 8 |
| 12 | 6.7 to 7.4 s | 12 |
| 32 | 8.5 to 9.3 s | 15, the pool's size |
| any number, once one has finished | 0.001 to 0.003 s | 0 |

- **It is in the committed data.** The overload job sends 32 requests at once
  to a server that has served nothing; it has no warm-up
  (`bench/gpu_night.py:442-458`). In all six bursts the refusals of the first
  wave came back after 11.42 to 11.78 s: 22, 16, 23, 16, 16 and 22 of them,
  115 of the 307. The other 192 took 0.007 to 0.027 s. The engine logged its
  first step 11.36 to 11.52 s after the handlers received the burst
  (`cache_off-r1`: received 07:25:56.8, "step 1" at 07:26:08.2), and the
  first requests it admitted show `queued_ms` of about 11,390 on an idle
  server.
- **Impact.** Once per server start. Whoever sends 8 or more requests at once
  to a fresh server waits 4 to 12 s for the first token, or for a 503 that
  carries `Retry-After: 1`. `./demo.sh` does that: 12 clients at once at the
  start and again after every `s` (`demo.sh:27,124,158-163`), and
  `docs/dashboard-2026-12-24.md:44-46` explains the high start by Phase 5's
  first wave alone. The timed jobs of the GPU night are not affected: each
  begins with warm-up requests, whose first `queued_ms` is 50 to 82 ms alone
  and 179 to 194 ms for two at once. The overload clause does not look at
  latency (finding 8).
- **Reproduce.**

      .venv/bin/python -B - 2>/dev/null <<'EOF'
      import threading, time
      from concurrent.futures import ThreadPoolExecutor
      import llama_cpp
      from llama_cpp.llama_chat_format import Jinja2ChatFormatter
      from server import prompt
      llama_cpp.llama_backend_init()
      params = llama_cpp.llama_model_default_params()
      params.vocab_only = True
      model = llama_cpp.llama_model_load_from_file(b"models/qwen3-0.6b-q8.gguf", params)
      vocab = llama_cpp.llama_model_get_vocab(model)
      template = llama_cpp.llama_model_chat_template(model, None).decode()
      for n in (1, 8, 15):
          fmt = Jinja2ChatFormatter(template=template, eos_token="<|im_end|>", bos_token="")
          gate = threading.Barrier(n)
          def one(_):
              gate.wait()
              prompt.chat_tokens(llama_cpp, vocab, fmt, [{"role": "user", "content": "hi"}])
          t = time.perf_counter()
          with ThreadPoolExecutor(n) as pool:
              list(pool.map(one, range(n)))
          print(f"{n:2d} first requests at once: {time.perf_counter() - t:.2f} s")
      EOF

  prints 0.03, 4.19 and 8.58 s here. With a lock around the scan the same
  script gives 0.03 s and one scan for 8, 12 and 32.
- **Tried to disprove.** A cold Metal context would also make a first step
  slow, but the timed jobs' servers were as cold and their first request
  waited 50 to 82 ms, and the reproduction has no weights and no GPU work.
  The size fits too: the data hunt's stand-in with 200,064 ctypes calls per
  thread, Phi-4-mini's vocabulary size, took 11.3 s with 15 threads. Not
  done: the stall timed directly on Phi-4-mini.
- **Fix.** Build the pattern in `load()` of both engines, or take a lock in
  `_spelling()`. A warm-up request in the overload job would hide it, so
  record the refusals' latency there instead.

### 2. With `tool_choice: "auto"`, arguments are never held to the schema (medium)

`docs/client-guide.md:117`: "What the server guarantees: a call names one of
your functions, and its arguments are a JSON object that matches the
function's `parameters`." `docs/tool-calls-2026-12-24.md:44`: "From there only
a valid call to an offered function, or plain words, can follow."

In `auto`, the default, three things undo that:

- The grammar is lazy and starts at the `<|tool_call|>` token
  (`server/tools.py:147`). The parser also takes a list written without the
  marker: any `[{"name":"<a tool>"` in the reply starts a call (`:285`,
  `:328-337`), since marker tokens come out as no text. Such a list never
  passed through the grammar.
- After the marker, the grammar's second alternative (`:150`) allows any text
  whose first character is not `[`. It is there on purpose, for a model that
  opens a call and then answers in words. But a space or a newline first
  also leaves the rest unconstrained, and the parser finds the list all the
  same.
- `_valid()` (`:393-405`) checks the name and that `arguments` is an object.
  Nothing compares the arguments with `parameters`.

Mock engine scripted to give the reply; one tool with `"strict": true`,
`city` required and no other property allowed:

| the model writes | the client gets |
|---|---|
| `[{"name": "get_weather", "arguments": {"town": 5, "unit": "kelvin"}}]` | a tool call with exactly those arguments, `finish_reason: "tool_calls"` |
| `To call it you would write [{"name": "get_weather", "arguments": {}}] and wait.` | a call with `{}`, and the content "To call it you would write  and wait." |

- **Impact.** The guide's own loop (`docs/client-guide.md:103`) runs
  `get_weather(**json.loads(call.function.arguments))`: a `TypeError`, or
  junk passed on. `"strict": true` reads as "enforced". Forced calls
  (`"required"` or a named function) are constrained from the first token and
  are not affected. `tests/test_tools.py:175` pins the second row's kind as
  the expected result: a `get_weather` call with `{}` although `city` is
  required (`:34`).
- **How often.** Unknown on Phi-4-mini; not run. In the seven committed
  `tool_check_*.json` files (390 replies, 368 calls, `auto`, tools without
  `strict`) no call breaks its tool's schema by my check of types, enums,
  required names and ranges. So it is rare on those prompts. It is still not
  a guarantee.
- **Reproduce.**

      .venv/bin/python -B - <<'EOF'
      import asyncio, httpx
      from server.api import create_app
      from server.config import Config
      from server.engine import MockEngine

      class Scripted(MockEngine):
          def _pieces(self):
              yield from '[{"name": "get_weather", "arguments": {"town": 5}}]'

      tool = {"type": "function", "function": {"name": "get_weather", "strict": True, "parameters": {
          "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": False}}}

      async def main():
          app = create_app(Config(engine="mock"), Scripted())
          async with app.router.lifespan_context(app), httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
              r = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "weather?"}], "tools": [tool]})
              print(r.json()["choices"][0])
      asyncio.run(main())
      EOF

  The constraints hunt also fed llama.cpp's grammar the marker, a space and
  free text on the Qwen vocabulary and saw it accepted; I read that route in
  the printed root rule and did not run it.
- **Tried to disprove.** The docs might restrict the promise: README does
  ("JSON output and forced calls are enforced", `README.md:107`), the client
  guide's sentence does not. The committed replies might show it never
  matters: none breaks a schema, which bounds how often, not whether.
- **Fix.** Check a call's arguments against the compiled rule in `_valid()`
  and drop and log what fails, as other broken calls are. Or say in the guide
  that only forced calls are guaranteed. Either way, keep whitespace followed
  by `[` out of the escape alternative.

### 3. Schema compile time is unbounded, in the shared thread pool (medium / low)

Medium if anyone else can reach the port, low on the default 127.0.0.1
(`server/config.py:42`). Two shapes:

- **Exponential, for tools without `strict`** (the default). In lenient mode
  `_visit()` retries a schema that fails (`server/json_schema.py:315-332`),
  and `_oneof()` compiles every option before its overlap check raises
  (`:404-413`). A `oneOf` whose options overlap, nested d deep, costs 2^d:

  | depth | bytes | lenient compile |
  |---:|---:|---:|
  | 14 | 297 | 0.13 s |
  | 16 | 331 | 0.53 s |
  | 18 | 365 | 2.1 s |
  | 21 (constraints hunt) | 416 | 17.6 s |

  With `"strict": true` the same schema is a `SchemaError` in under 0.1 ms.
- **Quadratic, in any mode.** The overlap check compares every pair of
  options (`:407-409`): a `oneOf` of 1,500 constants takes 1.4 s, of 3,000
  (59 KB) 5.6 s.

Both run before the size limit is looked at (`server/tools.py:160-162`), in
`asyncio.to_thread(plan, ...)` (`server/api.py:361`). That pool also tokenizes
every request (`:377`), its work cannot be cancelled, and `SLM_MAX_WAITING`
does not count it.

- **Concrete.** 15 requests with the depth-17 schema, 504 bytes each: a plain
  request sent right after them waited 13.8 s against 0.001 s on an idle
  server. `/healthz` still answered in 0.06 s.
- **Reproduce.**

      .venv/bin/python -B -c "
      import time
      from server.json_schema import Compiler
      s = {'type': 'string'}
      for depth in range(1, 19):
          s = {'oneOf': [s, {}]}
          if depth >= 14:
              t = time.perf_counter()
              Compiler().compile({'type': 'object', 'properties': {'x': s}}, True)
              print(depth, round(time.perf_counter() - t, 2), 's')"

- **Tried to disprove.** An honest schema is not shaped like this, so it
  takes hostile or generated input. And the server binds to localhost. Kept
  because the request is tiny, needs no model time and stalls everyone else.
- **Fix.** Check that options are disjoint before compiling them, remember
  what a subschema compiled to, and count work against a limit that raises
  `SchemaError`.

### 4. `SLM_MAX_WAITING` refuses requests an idle server has slots for (low)

`start()` refuses when `len(self._waiting) >= max_waiting`
(`server/engine.py:1237-1239`). A request counts as waiting from `start()`
until the engine thread's next step has admitted it, whether or not a slot is
free. So the bound is on arrivals per engine step, not on the queue behind
full slots.

Mock server on port 8101 with `SLM_MAX_SEQS=8 SLM_MAX_WAITING=8`, idle before
each burst:

| requests at once | answered | 503 |
|---:|---:|---:|
| 8 | 8 | 0 |
| 9 | 9 | 0 |
| 12 | 9 | 3 |
| 16, four times | 9 | 7 |

`README.md:51` says the setting "limits the queue: past it a request gets
HTTP 503". Eight slots and a queue of 8 read as 16.

- **A step can be long.** With the default `SLM_PREFILL_CHUNK=0` one step
  lasts as long as a joiner's whole prompt. The engine hunt had 10 requests
  arrive during one request's 4,000-token prefill: 8 queued and 2 got a 503
  with 7 slots free. On Phi-4-mini such a prefill takes seconds (the night's
  1,150-token prompts took 2.0 s to a first token), longer than
  `Retry-After: 1`.
- **In the committed data.** Every overload burst's first step admitted 1 or
  2 requests. In three of the six bursts all 54 or 55 refusals fall between
  the log lines of step 1 and step 2, which are 0.3, 1.0 and 3.1 s apart: the
  server took the 1 or 2 requests of that step and the 8 behind them, 9 or
  10 of 64, while 6 or 7 slots stood empty.
- **Known in part.** `docs/phase6-design.md:152` says a burst larger than
  `max_waiting` into an idle server is partly rejected even if slots are
  free, and why free slots are not counted. `check_config()`
  (`server/engine.py:326-331`) covers a burst of up to `max_seqs`. README
  says neither, the client guide describes only the unbounded default
  (`docs/client-guide.md:30`), and I found the prefill-long window nowhere.
- **Tried to disprove.** It is the design as documented, so not a bug in the
  code's own terms. Kept because README reads otherwise and the gate's own
  data shows the effect.
- **Fix.** Say in README what the number bounds. Or, when no budget is set,
  refuse only past `max_waiting` plus the free slots: the design doc's
  objection is about the budget case.

### 5. An argument that mentions the close marker loses its call (low)

`_call()` treats the close marker's text anywhere in the unparsed remainder
as the end of a broken call (`server/tools.py:383-387`). While a call is
still arriving, its JSON is incomplete, so a string argument that contains
`<|/tool_call|>` gets there.

The model writes, under `auto` or `required` alike:

    [{"name": "f", "arguments": {"q": "what does <|/tool_call|> mean?"}}]

The client gets no call, the content ` mean?"}}]` and `finish_reason: "stop"`.
With the open marker's text or ordinary words in the string it gets the call.

- **Impact.** Rare: the model has to pass the marker's text on, as it would
  for a question about chat templates. But the forced case then answers
  `"stop"` with a JSON fragment where the grammar had guaranteed a call, and
  `docs/tool-calls-2026-12-24.md:46` says broken calls are "not leaked as
  text".
- **Reproduce.** The script of finding 2 with that reply, with and without
  `"tool_choice": "required"`.
- **Tried to disprove.** The real marker is a control token and comes out as
  no text, so only the spelled-out text can do this. That is the case above.
- **Fix.** Look for the marker only outside JSON strings, or give up on a
  call only when the reply ends.

### 6. `response_format` with tools: a JSON reply that starts like a call list is swallowed (low)

With both set and no forced call, the root rule is "calls or the JSON reply"
(`server/tools.py:144-145`). The parser still starts a call at
`[{"name":"<a tool>"` (`:328-337`). A reply that the schema allows and that
begins that way is dropped as an invalid call.

- **Concrete.** Schema: an array of `{name, score}` objects. Tool
  `get_weather`. Reply `[{"name": "get_weather", "score": 1}]`. Response:
  content `""`, `finish_reason: "stop"`, and "dropped an invalid tool call"
  in the log. `docs/client-guide.md:165` says a reply that ends with `"stop"`
  always parses and matches the schema.
- **Tried to disprove.** It needs a schema whose values can open with a
  tool's name under a `name` key. Narrow; kept as the second way a documented
  guarantee does not hold.
- **Fix.** When the reply rule matched, do not offer the text to the call
  parser.

### 7. The quiet check judges each process alone (low, harness)

`busy()` compares each process with `CPU_BUSY_PERCENT` = 25% of a core
(`bench/quiet.py:124-131`) and never adds processes up. During a run,
`watching()` notes a process only when it was over the limit in two looks in
a row, 5 s apart (`:200-204`).

With fake process tables:

| beside the measurement | verdict |
|---|---|
| one process at 25% | not quiet |
| 8 processes at 24% each, 192% in all | quiet |
| 11 at 24% each | quiet |
| a 60 s run beside 8 processes at 100% each, each replaced after 4.9 s | no disturbance noted |

- **Impact.** A parallel build, a test run split over workers or an indexer
  with helpers passes the precondition and the watch. The committed numbers
  are not in doubt: the three runs of each setting agree within 0.41%, which
  a busy machine would not allow. The hole is in the instrument the next
  night relies on.
- **Tried to disprove.** `docs/gpu-night.md:30` states the rule as "any
  process ... 25% of one core or more, over 5 s", so the code does what the
  doc says. The doc has the same hole.
- **Fix.** Also compare the sum over all foreign processes with a limit, in
  both places.

### 8. What two gate clauses show (low, claims)

Both clauses pass as worded. The write-ups say a little more.

- **Overload.** `prefix_cache.md:22` and `README.md:103` speak of a burst
  "against a 1 GiB KV budget" and "past a 1 GiB budget". Every one of the 307
  refusals came from the queue bound of 8; nothing else returns a 503. The
  budget visibly held a request back once in the six server logs
  (`cache_on-r3`, step 2: "admitted 5, 7 running, 3 waiting"). The refusals
  are over within the engine's first step or two, because a refused client
  sends its next request at once. And 115 of the "clean" 503s took over 11 s
  (finding 1): `overload_clause()` counts outcomes and ignores latency
  (`bench/gpu_night.py:615-631`), though `overload()` records it (`:453`).
  README's "a burst" was six bursts of 64.
- **The 19.8%.** `prefix_cache.md:18` says the 0.40 s is the middle of two
  groups. So is the ratio:

  | questions | TTFT off | TTFT on | on / off | any pairing of runs |
  |---|---:|---:|---:|---:|
  | about 50 words | 1.87 s | 0.24 s | 12.8% | 12.6 to 13.2% |
  | about 200 words | 2.15 s | 0.53 s | 24.7% | 24.1 to 24.8% |

  The median of all 48 falls between the slowest short question (0.28 s) and
  the fastest long one (0.51 s). The long questions alone pass the 25% limit
  by 0.35 points, and 5 of the 48 requests are above it, the highest at
  26.1%.
- **The 0.06 s.** `prefix_cache.md:20` gives the cost with nothing shared as
  0.06 s (5%) "on the median wait". That is the difference of the medians of
  run medians. Per request, with the cache on minus off, the median is
  +0.028 s and 45 of 48 start later; pooled over 144 requests the median
  moves by 0.030 s (2.4%). The report's figure is the largest of the three.
- **Tried to disprove.** Each clause is met by its own wording, at every
  pairing of runs. Nothing here changes a verdict.
- **Fix.** Say "a queue of 8" where the budget is named. For the next gate,
  judge by question length, and give the overload clause a latency limit for
  a refusal.

### 9. "Differ only at near-ties" rests on an earlier engine and a smaller configuration (low, evidence)

`prefix_cache.md:33` has the row "replies differ from those without the cache
only at near-ties ... pass" in the table headed "The gate, set before
measuring", and `README.md:103` repeats the claim. The gate has no such
clause: `docs/gpu-night.md:85` says "not checked here". The check behind it
(`NOTES.md:1164-1179`) is real and careful. Three limits:

- **The commit.** It ran at 5ed01b2 (02:24). The tool-calls merge came an
  hour later (b41c758, 03:24): `git diff 5ed01b2 f63c1b6 -- server/` is 1,585
  added lines in 8 files, and in `server/engine.py` it replaces
  `BatchedLlama.tokenize`, adds a grammar sampler to `set_sampler` and
  changes the admission loop. NOTES.md records no run on f63c1b6, the commit
  that was measured, or on 88e72fd.
- **The configuration.** 4 slots, 2 entries, `n_ctx` 2048, greedy, prompts up
  to 893 tokens. The night and the default are 8 slots, 4 entries, 4096; the
  night's requests used temperature 0.7 and prompts of 1,046 to 1,213 tokens.
  `NOTES.md:1179` lists most of this itself.
- **No artifact.** "Nothing is timed and nothing is written to disk"
  (`bench/prefix_cache_check.py:36`), as with `chunked_check` in the last
  review. The margins of 0.0024 and 0.0031 that make the forks near-ties
  exist only in NOTES.md. The check's own pass rule is looser than that
  sentence: `verdict()` in `bench/batch_check.py:147-152` accepts any fork
  with a shift under 1.0 that picks one of the reference's top logits.

- **What still covers it.** The same check on the tiny model, both layouts,
  runs in the test suite and passed at 88e72fd. The engine changes above do
  not touch `share`, `move` or `trim`.
- **Tried to disprove.** Looked for a later run in NOTES.md, the docs and
  the results folder: none.
- **Fix.** Run the check on the measured configuration at the commit that
  ships, and save its output under `bench/results/`.

### 10. `bench/gpu_night.py`: three small things (low, harness)

- **A finished measurement is thrown away if a check fails after it.**
  `load()` raises when the server's counters disagree or any request failed
  (`:470-476`), after `run_once` has returned. `run_job()` then writes a
  `.failed.json` that holds the job, the variant and the reason
  (`:549-552`), not the run. One failed request in 48 costs the other 47
  records, which are what would say why. The last review's finding 11 was
  this, in the chunked runner. By reading.
- **The summary's "started" column is the end time.** `measure()` builds
  `meta` after the run (`:502-503`) and `job_table()` prints `meta.date`
  under "started" (`:675,691,701`). For the 18 timed results it is 2.3 to
  4.4 minutes after the attempt began.
- **The prediction check can no longer fail.** `refusal()` asks that the
  text "GPU night: predictions" be somewhere in NOTES.md (`:736`). It has
  been since f63c1b6, so the next night starts without a new prediction. By
  reading.
- **Tried to disprove.** Looked for a place that keeps the run when
  `measure()` raises: `record` gets it only when `measure()` returns.
  Looked for a date or a commit in the prediction check: there is none.

### 11. Three statements the new default made untrue (low, docs)

- `README.md:47` and `server/config.py:23-25`: `SLM_KV_UNIFIED` gives one
  buffer of `SLM_N_CTX` x `SLM_MAX_SEQS` cells, "The memory is the same".
  With the cache on, now the default, `build_engine()` allocates
  `n_ctx x (max_seqs + entries)`: 49,152 cells with the defaults, 6.0 GiB by
  README's own 128 KiB per token, not 4. `tests/test_prefix_engine.py:961`
  asserts the larger size.
- `README.md:49`: `SLM_PREFIX_CACHE_ENTRIES` "is how many finished requests
  can be kept". Idle slots keep entries too (`NOTES.md:1122` says so). After
  each of the nine cache-on runs the server reported 12 entries with the
  setting at 4.
- `docs/phase6-design.md:269` lists `SLM_PREFIX_CACHE` as "(off)".
- **Tried to disprove.** Looked for the shared buffer's size with the cache
  elsewhere in README: `:49` gives the cost of an entry only "Without
  `SLM_KV_UNIFIED`". The 6.5 GiB of the default itself is stated correctly
  (`:49`, `:105`).

### 12. Test gaps (low)

- **Nothing tokenizes from two threads on a fresh format**, which is all
  finding 1 needs. The overload job is the only cold burst anywhere, and it
  does not look at time.
- **No test holds an `auto` call's arguments against its schema**, and
  `tests/test_tools.py:175` expects the opposite (finding 2). No test has a
  marker's text inside an argument (finding 5).
- **`bench/prefix_cache_chart.py` has no test**; `prefix_cache_check.run()`
  and `tool_check.main()`, the parts that print, decide the exit status and
  write, are not reached by any.
- **The `ollama`, `llama_server` and `quant_sweep` jobs have never run**:
  skipped on the night for a missing program or model file. Their command
  lines (`bench/gpu_night.py:315-326`) and `run_external()` are untried.
- **Tried to disprove.** Searched `tests/` for a threaded tokenize, a
  marker inside an argument and the three script names: `check()` and
  `tool_check.run()` are tested, the rest is as above.

### Nits

- `/metrics` can report more running requests than slots for one engine
  step: `running` is `len(_live) - len(_waiting)`
  (`server/engine.py:1255`), and a queued client that hangs up leaves
  `_waiting` at once and `_live` at the next step. Two slots, six queued
  clients gone: `running 8, batch_occupancy 4.0`, back to 2 after a tick.
  The dashboard computes its own figure and is not affected.
- `./demo.sh` passes the shell's `SLM_*` settings to both modes
  (`demo.sh:74`). With `SLM_MAX_WAITING`, `SLM_KV_BUDGET_MB` or
  `SLM_PREFIX_CACHE=1` set, the sequential server exits at start
  (reproduced on the mock), so pressing `s` ends the demo with "the server
  did not start (SLM_ENGINE=mock runs without a model)".
- Two client inputs end in a 500 instead of a 400: a past assistant call
  whose `arguments` are 100,000 nested brackets (`RecursionError` is not a
  `ValueError`, `server/tools.py:247-250`), and a schema key that is a lone
  surrogate under an unsupported keyword.
- A tool without `strict` whose required property has a `$ref` the server
  cannot follow gets a 400, where every other unenforceable keyword is
  loosened and the same `$ref` in an optional property is a 200. The message
  names `/$ref`, not the property's path.
- `stop()` in `bench/gpu_night.py:296-304` skips its SIGKILL if a second
  Ctrl-C lands during the 60 s wait. If `ps` or `ioreg` print nothing,
  `bench/quiet.py:52-61` and `gpu_percent()` read that as no processes and
  an idle GPU.
- `bench/tool_check.py:437-450` writes its files after the last prompt, and
  the JSON records no commit, date or server config. The other runners write
  as they go.
- `NOTES.md:1208` says the queue's first pass was at 05:04. `runs.log`
  begins with a pass at 04:21:23, which left the first of the seven
  disturbed runs.
- `prefix_cache.md:20`, "What it costs when nothing is shared", leaves out
  memory. README has it (6.5 against 4 GiB). In the result files, free
  memory before a run was 28 to 29% with the cache and 42 to 44% without.
- A value of spaces in `SLM_KV_BUDGET_MB` passes `Config.from_env()` as
  unset and then fails in `float()` at load (`server/kv.py:111-112`, which
  reads the environment a second time). Engine hunt; pre-existing.

---

## Checked and found supported

- **Every cell of the table in `prefix_cache.md`** (6 rows, 5 columns)
  reproduces to the printed digit from the per-request records, by my script
  and by the data hunt's, neither using `bench/` code. Throughput from
  request timestamps agrees with the stored value to 0.001%.
- **The gate.** 19.82% (at most 25%), 1.9486x (at least 1.5x), +0.71% (at
  least -2%), -0.16% (at most +10%), and 77 completed, 307 refused, 0 other
  of 384. Each timed clause passes for any pairing of one run without and
  one with the cache: 19.76 to 19.84%, 1.9479 to 1.9491x, 1.0068 to 1.0073x,
  0.9978 to 0.9992x. The data hunt got the same four from the server logs
  alone, and with the seven set-aside runs kept in place of their repeats.
- **"The three agree within 0.5%, except median TTFT, within 4%"**: largest
  spread 0.41%; TTFT 3.39% and 2.82% in two settings, under 0.7% elsewhere.
- **Setup.** 18 timed runs: 48 requests each, 0 errors, every request ended
  with "length", the same prompt and output tokens per request on both
  sides, `disturbed` and `problems` empty, AC power, GPU readings 0, no
  pages swapped out, server and harness at f63c1b6 with a clean tree, and
  the only setting that differs between the sides is the cache. Runs
  alternate off, on.
- **"960 prompt tokens of each request came from the cache"**: on all 288
  requests of the six shared-prompt runs with the cache; 0 on all of
  `baseline_mix`; no figure without the cache.
- **"87 tokens left ... 0.24 s" and "247 ... 0.53 s"**: 86 to 91 and 242 to
  253 tokens; 0.235 to 0.246 s and 0.518 to 0.533 s over the three runs.
- **The names fit the samples.** "Slowest short request" is one request of
  24 or 15, and the report calls it that and prints no p99.
- **The gate and the predictions came first.** The limits in
  `bench/gpu_night.py:81-84` and the clauses in `docs/gpu-night.md` are in
  3213e89 (01:54) and unchanged since; the predictions are in f63c1b6
  (03:24). The night's first timed run, later set aside as disturbed, began
  at 04:25 and the first that counts at 06:57. Since then the gate's text
  has not changed and `NOTES.md` only gained lines.
- **NOTES.md's scorecard** matches the data line by line, including the
  predictions it marks as wrong. Seven `.disturbed.json` files exist, three
  of them from before 06:57.
- **The chart.** `bench.prefix_cache_chart.chart()` returns the committed
  SVG byte for byte (computed in memory by me, the harness hunt and the data
  hunt).
- **Tool-call scores.** 30 of 30 and 28 of 30 at temperature 0, 88 of 90 and
  81 of 90 at temperature 1, recounted from every `tool_check_*.json`.
- **The default's memory in README**: 13 streams and 6.5 GiB follow from
  `build_engine()`'s arithmetic. The allocation itself was not measured.
- **The 503.** Status, `Retry-After: 1`, code `server_overloaded`, and for a
  streamed request before any byte of the stream: by the suite's tests, the
  engine hunt's 1,200 in-process requests and my bursts on port 8101. The
  `rejected` counter equals the number of 503s.

## Not checked

- **Anything on Phi-4-mini**: the stall of finding 1 timed directly; how
  often `auto` yields a call that breaks its schema; the near-tie check
  (finding 9); the tool-check scores measured again; `tests/test_engine.py`
  and the Phi-4-mini half of `tests/test_prompt.py`. That text in a message
  "can no longer become one of the model's control tokens" (`README.md:107`)
  was checked on Qwen's vocabulary only: the suite's tests, and 1,500 random
  conversations by the constraints hunt.
- **Anything that needs llama.cpp's source**: the order of queued stream
  copies, what a failed decode does to a copy that is still queued, and the
  grammar sampler.
- **The real KV allocation.** Sizes are arithmetic on 128 KiB per token.
- **Numbers without a result file**: "With the grammar off, the same prompts
  score 27/30 and 79/90" and the forced-call scores, 21 of 23 and 16 of 18
  (`docs/tool-calls-2026-12-24.md:24,28`).
- **The three jobs that did not run** (finding 12), and anything about
  Ollama or llama-server.
- **The dashboard in a browser** and `demo.sh`'s keys by hand. The harness
  hunt ran the page's script in node (no NaN, 182 samples kept after 20,000
  polls, polls cannot overlap) and `tests/test_demo.py` passes; I read the
  script and ran neither myself beyond the suite.
- **A real client hanging up on the batched engine over a socket.** Cancels
  were made in process.
- **Speed of the grammar.** The tool-calls doc says it was not benchmarked.
  Nor was it here.

## Leads not confirmed, so not findings

- **`tick()` calls `scheduler.step()` outside its `try`**
  (`server/engine.py:1269`), and `_run()` has no handler of its own. An
  exception there would end the engine thread; every request would hang and
  `/healthz` would still say ok. The engine hunt and I both read it that
  way. Neither found an input that makes `step()` raise, and none did in
  624,000 fuzzed ticks.
- **A fatal decode error with stream copies still queued.** A decode also
  performs the queued copies of sequences outside its feed (moved entries),
  and on failure only the feed's ids are cleared. If Metal could fail with
  such a copy half done, an entry would be trusted with wrong cells.
  NOTES.md records that decodes have failed on this machine under GPU
  contention. Engine hunt only; needs the C++.
- **Why throughput is 0.7% higher with the cache on when nothing is
  shared.** It is not noise: the lowest run with the cache is above the
  highest without. The data hunt's split of the engine logs puts it in the
  decode steps (137.5 against 140.0 ms for a step of 8). Cause unknown.
- **How fine the correctness check's control is.** Its broken cache hands
  out another prompt's cells wholesale and moves logits by 15.8. Whether a
  single stale or missing cell would move them past the limit of 1.0 was
  not tried.
- **From the constraints hunt, on Qwen and the CPU only**: a grammar step
  cost 1.5 to 2 ms from the shortlist and 11 to 14 ms over the whole
  vocabulary, against the doc's "about 0.1 ms" from "a rough look"; the
  first constrained request builds its vocabulary table on the engine
  thread (about 56 ms); the sequential engine's constraint samplers live
  until a cyclic collection.
- **From the harness hunt**: `wait_until_ready()` could accept another
  server that takes port 8005 between the check and the start; the
  dashboard marks a restart by `uptime_s` falling or the engine's name
  changing, and could miss one that does neither between two polls.

## Status of the last review's findings

| # | Finding | Now |
|---|---|---|
| 1 | `chunked_prefill run` loses every result | Fixed before this range (56e2f64), with a test |
| 2 | The runner skips the only-client check | Fixed (56e2f64) |
| 3 | "p99" is the slowest of 15 | Prose fixed in README and PLAN (e7426bc). Labels in `bench/chunked_prefill.py:222-239`, `bench/compare.py:37-42` and `chunked_prefill.md` unchanged. The new report names the figure correctly |
| 4 | Two differences called "not noise" | Open: `chunked_prefill.md:75` and `NOTES.md:823` unchanged |
| 5 | README's headline TTFT | Fixed: "(1.2 to 2.0 s across later re-runs)" |
| 6 | `requests_active == 0` is not "idle" on the sequential engine | Open: `server/api.py:277-278` as before. Not re-run |
| 7 | A wasted stream copy when two requests retire together | Gone with the prefix cache on (`clear 0, clear 2, move 1 -> 0`); still there with it off. Re-run |
| 8 | Test gaps | The chunked runner has tests; `chunked_check` and the batched engine's failure through the API still have none. The model files are present here, so nothing skips |

## What is solid

- **The seq id discipline.** Running requests hold ids 0 to n-1 at every
  decode, kept requests stay where they are, and one id is always free
  because the cache is told one fewer than the context has. `spare()`,
  `vacate` and `close_up` in `_place()` keep that under every order of
  retire, admit, share, move and trim that I traced, and a source is looked
  up after it has moved.
- **Cancellation and failure.** A request cancelled during another's
  prefill, a refused decode, a `set_sampler` that raises and a step that
  fails half-way each leave the cache's books equal to what the context
  holds, or empty. Cells that were planned and never decoded are reported
  lost before anything is admitted on top of them. Every future resolves.
- **The engine hunt's randomized check.** The repository's fuzz harness (the
  real `BatchedLlama` over a fake llama.cpp memory whose cells remember
  their token history), extended with failing samplers, cancels between
  placement and prefill, unbounded queues, chunk 1, up to 5 slots and 4
  entries and budgets of 40 to 150 tokens: 2,400 runs, 624,000 ticks,
  550,881 requests, 64,468 cache hits, every reply equal to the request
  alone. Making the scheduler ignore `lost` fails within 50 ticks. A second
  320 runs with the cache off also pass. Its limit is the shared fake
  memory.
- **The budget and the queue.** Entries cannot starve a waiting request,
  `used` returns to 0, cancelled waiters free their place at once, and the
  scheduler's own bound is never reached behind the engine's.
- **The schema compiler on honest input.** 4,000 random schemas and 23,900
  texts agreed with the reference matcher in `tests/grammars.py`
  (constraints hunt), no route from a tool name or schema text into the
  grammar's syntax was found, and an unbuildable grammar is a 400 before any
  stream starts.
- **The night's method.** One result per file, a fingerprint over code,
  scenario and model, a refusal to run from a dirty tree, the server's
  reported config checked against what was asked, sides alternated,
  disturbed runs kept under another name and repeated, limits fixed in code
  before the first run.
- **The write-up's candour.** It marks its own wrong predictions, reports
  the TTFT cost the gate did not ask about, names its smallest sample for
  what it is and lists the limits of its correctness check. Findings 8 and
  9 are what is left after that.
