"""Async load generator for the server's chat completions endpoint.

    python -m bench.loadgen bench/scenarios/smoke.json
    python -m bench.loadgen bench/scenarios/baseline_mix.json --runs 3 --out baseline --note "..."

A scenario sets one of two ways to offer load:
- `concurrency` (closed loop, the default): that many workers each send a
  request, wait for it to finish, then send the next, until `num_requests`
  are done. The load adapts to the server: a faster server is sent more.
- `arrival_rate` (open loop): requests per second. The requests arrive at
  seeded Poisson times whatever the server is doing, with no cap on how many
  are in flight, so two servers see the same arrivals and a slow one builds a
  queue. Every run replays the same arrival times.
By default every run also sends the same requests in the same order, so what
one request waits behind is the same each time. With `vary_order`
(--vary-order) each run after the first shuffles the order with a seed of its
own; the requests, and in an open loop the arrival times, stay as they were.
`warmup_requests` run first, one at a time in an open loop, and are not
measured.

Two optional settings, in the scenario or on the command line:
- `duration_s` (--duration): a run sends requests for this long after the
  ramp-up instead of sending `num_requests`. The first `num_requests` are the
  ones a fixed-count run sends; more follow, the mix balanced in every further
  block of that many. Requests in flight at the end are finished.
- `ramp_up_s` (--ramp-up): requests sent in this first stretch of a run are
  left out of its numbers.

Results are written to bench/results/<out>.md, .json and chart
SVGs; existing result files are never overwritten.

Prompts are built to keep the numbers honest:
- Every request opens with a different word. llama-cpp-python reuses the KV
  cache for any prefix a prompt shares with the previous one, which would
  flatter TTFT; with distinct openers the shared prefix is only the chat
  template's leading token.
- Every prompt asks for a long answer, so requests run to max_tokens. The
  share that actually did is reported (finish_reason "length" vs "stop").
- The exception to the first point is a scenario with `system_prompt_words`:
  every request then starts with the same system message of that many words,
  followed by the usual distinct user message. Consecutive requests share a
  prefix as long as that system message, on purpose: it is the workload for
  measuring prefix reuse.
"""

import argparse
import asyncio
import itertools
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import httpx

from . import stats

RESULTS_DIR = Path(__file__).parent / "results"
REPO_ROOT = Path(__file__).resolve().parent.parent
# The dirty check looks at the code a result depends on. Results are committed
# together with the code that produced them, so counting bench/results/ or the
# docs would make every result "dirty".
DIRTY_PATHSPEC = ("server/", ":(glob)bench/*.py")
UNKNOWN = "unknown"

# Common words whose first token is distinct for each (checked against the
# Phi-4-mini tokenizer), so two prompts with different openers diverge at once.
WORDS = (
    "apple river mountain window garden silver thunder candle bridge forest "
    "ocean pencil market island winter blanket village engine lantern "
    "harbor meadow planet rocket saddle temple umbrella valley whisper yellow "
    "zebra anchor basket desert eagle feather glacier hammer iron jungle "
    "kettle ladder magnet needle orange pepper quilt ribbon shadow ticket uncle "
    "violin wagon yogurt zipper bottle circle dragon elbow flower guitar honey "
    "insect lemon mirror napkin onion rabbit salmon table "
    "urban velvet walnut button camera dinner eleven finger golden hunter jersey "
    "kernel legend marble noodle parrot radio stable tunnel useful "
    "wizard border castle empire fabric gentle impact joyful "
    "kidney liquid modern narrow object public random secret timber update vacuum "
    "wealth barrel cotton double effort famous gravel helmet indoor knight "
    "lizard muscle nature office pirate rescue signal voyage wonder beacon "
    "cherry donkey hazard injury locket mantle nephew orchid "
    "pebble rafter sphere tablet upward vendor weasel zenith"
).split()

SYSTEM_PREAMBLE = "You are a storyteller. Answer every request in the user's message."

INSTRUCTION = (
    "Using the words above as loose inspiration, write a very long and detailed story. "
    "Keep writing for at least 1000 words. Do not summarize, do not ask questions, "
    "and do not stop early."
)


@dataclass(frozen=True, kw_only=True)
class Scenario:
    name: str
    num_requests: int
    warmup_requests: int
    seed: int
    prompt_words: list[int]
    max_tokens: list[int]
    concurrency: int | None = None  # closed loop: clients
    arrival_rate: float | None = None  # open loop: requests per second
    system_prompt_words: int = 0  # > 0: every request starts with the same system message of this many words
    stream: bool = True
    temperature: float = 0.7
    description: str = ""
    duration_s: float | None = None  # fixed-duration mode: seconds of sending after the ramp-up
    ramp_up_s: float = 0.0  # requests sent this early in a run are not measured
    vary_order: bool = False  # every run after the first sends the requests in an order of its own

    def __post_init__(self) -> None:
        if (self.concurrency is None) == (self.arrival_rate is None):
            raise ValueError("a scenario sets concurrency (closed loop) or arrival_rate (open loop): exactly one of the two")
        if self.arrival_rate is not None and self.arrival_rate <= 0:
            raise ValueError(f"arrival_rate is requests per second and must be positive, not {self.arrival_rate}")
        shortest = len(SYSTEM_PREAMBLE.split())
        if self.system_prompt_words and self.system_prompt_words < shortest:
            raise ValueError(f"system_prompt_words is 0 (no system message) or at least {shortest}, not {self.system_prompt_words}")
        if self.duration_s is not None and (self.duration_s <= 0 or self.num_requests < 1):
            raise ValueError(f"a fixed duration needs duration_s above 0 and num_requests of at least 1, not {self.duration_s} and {self.num_requests}")
        if self.ramp_up_s < 0:
            raise ValueError(f"ramp_up_s cannot be negative, not {self.ramp_up_s}")

    @property
    def windowed(self) -> bool:
        """Whether a run is measured over a window of it, not over all of it."""
        return self.duration_s is not None or self.ramp_up_s > 0

    @property
    def cutoff_s(self) -> float:
        """Seconds into a run from which no further request is sent."""
        return math.inf if self.duration_s is None else self.ramp_up_s + self.duration_s

    @classmethod
    def load(cls, path: Path) -> "Scenario":
        return cls(**json.loads(path.read_text()))


@dataclass(frozen=True)
class PlannedRequest:
    index: int  # negative for warm-up requests
    prompt_words: int
    max_tokens: int
    seed: int
    prompt: str
    arrival_s: float | None = None  # open loop: seconds after the run starts at which it is sent
    system: str | None = None  # the system message that precedes `prompt`, the same for every request of a scenario


def make_prompt(rng: random.Random, opener: str, n_words: int) -> str:
    """About n_words words in total: random filler that starts with `opener`,
    then the fixed instruction."""
    n_filler = max(1, n_words - len(INSTRUCTION.split()))
    return " ".join([opener] + rng.choices(WORDS, k=n_filler - 1)) + "\n\n" + INSTRUCTION


def make_system_prompt(seed: int, n_words: int) -> str:
    """A system message of exactly n_words words: a fixed sentence, then words drawn
    from a stream of their own, so that adding it to a scenario leaves the user
    prompts as they were."""
    rng = random.Random(f"system:{seed}")
    return " ".join([SYSTEM_PREAMBLE] + rng.choices(WORDS, k=n_words - len(SYSTEM_PREAMBLE.split())))


def _mix(rng: random.Random, scenario: Scenario, n: int) -> list[tuple[int, int]]:
    """n (prompt_words, max_tokens) pairs in seeded random order, with every
    combination used equally often (to within one)."""
    combos = list(itertools.product(scenario.prompt_words, scenario.max_tokens))
    rng.shuffle(combos)
    picks = [combos[i % len(combos)] for i in range(n)]
    rng.shuffle(picks)
    return picks


def _arrivals(scenario: Scenario) -> Iterator[float]:
    """Arrival times of a Poisson process of `scenario.arrival_rate` per second,
    without end. Seeded apart from the prompts, so the requests are the ones a
    closed loop would send."""
    rng = random.Random(f"arrivals:{scenario.seed}")
    t = 0.0
    while True:
        t += rng.expovariate(scenario.arrival_rate)
        yield t


def arrival_times(scenario: Scenario, n: int) -> list[float]:
    """Seconds after the start of a run at which the first n requests arrive."""
    return list(itertools.islice(_arrivals(scenario), n))


def _blocks(scenario: Scenario) -> Iterator[list[PlannedRequest]]:
    """First the warm-up requests and num_requests measured ones together, then
    further measured requests in blocks of num_requests, without end."""
    rng = random.Random(scenario.seed)
    openers = rng.sample(WORDS, len(WORDS))
    system = make_system_prompt(scenario.seed, scenario.system_prompt_words) if scenario.system_prompt_words else None
    mix = _mix(rng, scenario, scenario.warmup_requests) + _mix(rng, scenario, scenario.num_requests)
    i = 0
    while True:
        block = []
        for words, max_tokens in mix:
            block.append(
                PlannedRequest(
                    index=i - scenario.warmup_requests,
                    prompt_words=words,
                    max_tokens=max_tokens,
                    seed=scenario.seed + i,
                    prompt=make_prompt(rng, openers[i % len(openers)], words),
                    system=system,
                )
            )
            i += 1
        yield block
        mix = _mix(rng, scenario, scenario.num_requests)


def measured_requests(scenario: Scenario, run: int = 0) -> Iterator[PlannedRequest]:
    """What run number `run` (from 0) sends after its warm-up, in the order it
    sends it: num_requests requests, or in fixed-duration mode as many as are
    asked for. In an open loop each carries its arrival time."""
    blocks = _blocks(scenario)
    first = next(blocks)[scenario.warmup_requests :]
    every = itertools.chain([first], blocks) if scenario.duration_s is not None else [first]
    if scenario.vary_order and run:  # shuffled within a block, so that the mix stays balanced
        every = (random.Random(f"order:{scenario.seed}:{run}:{n}").sample(b, len(b)) for n, b in enumerate(every))
    requests = (r for block in every for r in block)
    if scenario.arrival_rate is None:
        yield from requests
    else:
        for r, t in zip(requests, _arrivals(scenario)):
            yield replace(r, arrival_s=t)


def plan(scenario: Scenario) -> tuple[list[PlannedRequest], list[PlannedRequest]]:
    """(warm-up requests, the first num_requests measured requests), fully
    determined by the scenario. In an open loop the measured ones carry their
    arrival times."""
    warmup = next(_blocks(scenario))[: scenario.warmup_requests]
    return warmup, list(measured_requests(replace(scenario, duration_s=None)))


async def send(
    client: httpx.AsyncClient,
    model: str,
    scenario: Scenario,
    req: PlannedRequest,
    t_run: float,
    window: tuple[float, float] | None = None,
) -> dict:
    """One request. Timings are relative to when it was sent; TTFT is the
    first content delta, which includes any time spent queued on the server.
    With a `window` (seconds into the run) the record also says which share of
    the request's output arrived inside it."""
    messages = [{"role": "user", "content": req.prompt}]
    if req.system:
        messages.insert(0, {"role": "system", "content": req.system})
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": req.max_tokens,
        "temperature": scenario.temperature,
        "seed": req.seed,
        "stream": scenario.stream,
    }
    record = {
        "index": req.index,
        "prompt_words": req.prompt_words,
        "max_tokens": req.max_tokens,
        "started_s": None,
        "scheduled_s": req.arrival_s,
        "ttft_s": None,
        "latency_s": None,
        "max_gap_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cached_tokens": None,  # of the prompt, as the server reports it (OpenAI's prompt_tokens_details)
        "decode_tok_s": None,
        "finish_reason": None,
        "error": None,
    }
    usage = None
    deltas: list[float] = []  # when each content delta arrived
    t0 = time.perf_counter()
    record["started_s"] = t0 - t_run
    try:
        if scenario.stream:
            body["stream_options"] = {"include_usage": True}
            async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {(await resp.aread()).decode()[:300]}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[len("data: ") :])
                    if "error" in chunk:
                        raise RuntimeError(chunk["error"]["message"])
                    usage = chunk.get("usage") or usage
                    for choice in chunk["choices"]:
                        if choice["delta"].get("content"):
                            deltas.append(time.perf_counter())
                        record["finish_reason"] = choice["finish_reason"] or record["finish_reason"]
        else:
            resp = await client.post("/v1/chat/completions", json=body)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            usage = data["usage"]
            record["finish_reason"] = data["choices"][0]["finish_reason"]
        if usage is None:
            raise RuntimeError("response ended without a usage object")
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    t_done = time.perf_counter()
    record["latency_s"] = t_done - t0
    record["max_gap_s"] = max((b - a for a, b in zip(deltas, deltas[1:])), default=None)
    if window is not None:
        # Without deltas there is no saying when the output came: it counts if the request finished inside.
        arrived = [t - t_run for t in deltas or [t_done]]
        record["window_share"] = sum(window[0] <= t < window[1] for t in arrived) / len(arrived)
    record["prompt_tokens"] = usage["prompt_tokens"]
    record["completion_tokens"] = usage["completion_tokens"]
    record["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if deltas:
        record["ttft_s"] = deltas[0] - t0
        if usage["completion_tokens"] > 1 and deltas[-1] > deltas[0]:
            record["decode_tok_s"] = (usage["completion_tokens"] - 1) / (deltas[-1] - deltas[0])
    return record


async def closed_loop(
    client,
    model: str,
    scenario: Scenario,
    requests: Iterable[PlannedRequest],
    workers: int | None = None,
    cutoff_s: float = math.inf,
    window: tuple[float, float] | None = None,
) -> tuple[list[dict], float]:
    """Run the requests with `workers` (default: the scenario's concurrency) workers, sending none
    after `cutoff_s`. Returns (records in request order, wall seconds)."""
    pending = iter(requests)
    records = []
    t_run = time.perf_counter()

    async def worker() -> None:
        while time.perf_counter() - t_run < cutoff_s and (req := next(pending, None)) is not None:
            records.append(await send(client, model, scenario, req, t_run, window))

    await asyncio.gather(*(worker() for _ in range(workers or scenario.concurrency)))
    wall_s = time.perf_counter() - t_run
    return sorted(records, key=lambda r: r["index"]), wall_s


async def open_loop(
    client, model: str, scenario: Scenario, requests: list[PlannedRequest], window: tuple[float, float] | None = None
) -> tuple[list[dict], float]:
    """Send each request at its arrival time, whether or not earlier ones have
    finished. Returns (records in request order, wall seconds until the last one is done)."""
    t_run = time.perf_counter()

    async def arrive(req: PlannedRequest) -> dict:
        await asyncio.sleep(max(0.0, req.arrival_s - (time.perf_counter() - t_run)))
        return await send(client, model, scenario, req, t_run, window)

    records = await asyncio.gather(*(arrive(req) for req in requests))
    wall_s = time.perf_counter() - t_run
    return sorted(records, key=lambda r: r["index"]), wall_s


class ServerNotIdle(RuntimeError):
    """The server was serving something when a run was about to start."""


COUNTERS = ("requests_total", "requests_active", "requests_cancelled")


async def read_counters(client: httpx.AsyncClient) -> dict:
    resp = await client.get("/metrics")
    resp.raise_for_status()
    metrics = resp.json()
    return {name: metrics[name] for name in COUNTERS}


def exclusivity_problems(before: dict, after: dict, sent: int) -> list[str]:
    """Why the server's own counters say this client was not its only user
    over a run in which it sent `sent` requests. Empty when they agree."""
    problems = []
    counted = after["requests_total"] - before["requests_total"]
    if counted != sent:
        problems.append(f"the server counted {counted} requests during the run but this client sent {sent}")
    cancelled = after["requests_cancelled"] - before["requests_cancelled"]
    if cancelled:
        problems.append(f"the server counted {cancelled} cancelled requests during the run; this client cancels none")
    return problems


async def run_once(client: httpx.AsyncClient, model: str, scenario: Scenario, run: int = 0) -> dict:
    """One run: warm-up, then the measured requests. Raises ServerNotIdle
    before sending anything if the server is busy. The run's `problems` list
    is non-empty if the server's counters show it also served someone else.
    Requests sent during a ramp-up window are under `discarded`, not `requests`."""
    before = await read_counters(client)
    if before["requests_active"] != 0:
        raise ServerNotIdle(f"the server has {before['requests_active']} requests in flight before the run starts")
    warmup, _ = plan(scenario)
    if warmup:
        warm_records, _ = await closed_loop(client, model, scenario, warmup, workers=None if scenario.concurrency else 1)
        failed = [r["error"] for r in warm_records if r["error"]]
        if failed:
            raise RuntimeError(f"warm-up request failed: {failed[0]}")
    requests, cutoff = measured_requests(scenario, run), scenario.cutoff_s
    window = (scenario.ramp_up_s, cutoff) if scenario.windowed else None
    if scenario.arrival_rate is None:
        records, wall_s = await closed_loop(client, model, scenario, requests, cutoff_s=cutoff, window=window)
    else:
        requests = list(itertools.takewhile(lambda r: r.arrival_s < cutoff, requests))
        records, wall_s = await open_loop(client, model, scenario, requests, window)
    after = await read_counters(client)
    result = {
        "server_counters": {"before": before, "after": after},
        "problems": exclusivity_problems(before, after, len(warmup) + len(records)),
    }
    if window is None:
        return {"summary": stats.summarize(records, wall_s), "requests": records, **result}
    # An open loop goes by the schedule, so that every run leaves out the same requests.
    sent = "started_s" if scenario.arrival_rate is None else "scheduled_s"
    discarded = [r for r in records if r[sent] < scenario.ramp_up_s]
    measured = [r for r in records if r[sent] >= scenario.ramp_up_s]
    if not measured:
        raise RuntimeError(f"no request was sent after the {scenario.ramp_up_s:g} s ramp-up window: nothing was measured")
    window_s = scenario.duration_s if scenario.duration_s is not None else wall_s - scenario.ramp_up_s
    summary = stats.summarize_window(measured, discarded, scenario.ramp_up_s, window_s)
    return {"summary": summary, "requests": measured, "discarded": discarded, **result}


def _command(*args: str) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def environment() -> dict:
    power = _command("pmset", "-g", "batt").splitlines()
    commit = _command("git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD")
    dirty = bool(_command("git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", *DIRTY_PATHSPEC)) if commit else None
    return {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "power": power[0].replace("Now drawing from ", "").strip("'") if power else "unknown",
        "commit": commit + (" + uncommitted changes in server/ or bench/*.py" if dirty else "") if commit else UNKNOWN,
        "dirty": dirty,
    }


def server_identity(metrics: dict) -> dict:
    """The server's own commit, dirty flag and effective config from its
    /metrics, with "unknown" for whatever it does not report."""
    reported = metrics.get("server")
    reported = reported if isinstance(reported, dict) else {}
    return {key: reported.get(key, UNKNOWN) for key in ("commit", "dirty", "config")}


def describe_server(server: dict) -> str:
    commit = server["commit"] if server["commit"] != UNKNOWN else "unknown commit"
    state = {True: ", uncommitted changes", False: ", clean tree"}.get(server["dirty"], ", dirty flag unknown")
    config = server["config"]
    settings = ", ".join(f"{k}={v}" for k, v in config.items()) if isinstance(config, dict) else str(config)
    return f"{commit}{state}; settings: {settings}"


def offered_load(sc: Scenario) -> str:
    """How the scenario's load is offered, as one phrase for the report."""
    if sc.arrival_rate is None:
        return f"closed loop, concurrency {sc.concurrency}"
    if sc.duration_s is None:
        last = plan(sc)[1][-1].arrival_s
        realised = f"the seeded arrivals of this plan average {sc.num_requests / last:.3g} requests/s, the last at {last:.1f} s"
    else:
        sent = sum(1 for _ in itertools.takewhile(lambda t: t < sc.cutoff_s, _arrivals(sc)))
        realised = f"the seeded arrivals of this plan average {sent / sc.cutoff_s:.3g} requests/s over the {sc.cutoff_s:g} s of sending"
    return f"open loop, Poisson arrivals at {sc.arrival_rate:g} requests/s ({realised})"


def measured_extent(sc: Scenario) -> str:
    """How much of each run is measured, as one phrase for the report."""
    warmup = f"after {sc.warmup_requests} warm-up"
    if sc.duration_s is not None:
        return f"fixed duration, {sc.duration_s:g} s measured after a {sc.ramp_up_s:g} s ramp-up, {warmup}"
    if sc.ramp_up_s:
        return f"{sc.num_requests} requests {warmup}, those sent in the first {sc.ramp_up_s:g} s not measured"
    return f"{sc.num_requests} measured requests {warmup}"


def _window_method(sc: Scenario) -> str:
    end = (
        f"ends at {sc.cutoff_s:g} s. No request is sent after that, so the last ones run while the load drains"
        if sc.duration_s is not None
        else "ends when the last response is complete"
    )
    return (
        f"- The measured window of a run starts {sc.ramp_up_s:g} s into it and {end}. "
        "Requests sent before the window are in no latency, TTFT or gap number; those sent inside it are measured to completion, "
        "and need not hold every combination of the mix equally often. "
        "Throughput is the output inside the window over its length: each request's `usage.completion_tokens`, "
        "in proportion to how many of its content deltas arrived inside, whenever it was sent "
        "(a request that was not streamed counts whole if it finished inside). Requests/s counts the requests that finished inside. "
        "Warm-up requests are excluded."
    )


def report_markdown(title: str, meta: dict, scenario: Scenario, runs: list[dict], charts: dict[str, str]) -> str:
    pooled = [r for run in runs for r in run["requests"]]
    summaries = [run["summary"] for run in runs]
    sc = scenario
    lines = [
        f"# {title}",
        "",
        *([meta["note"], ""] if meta["note"] else []),
        f"- Date: {meta['date']}",
        f"- Server: engine `{meta['engine']}`, model `{meta['model']}`, at {meta['base_url']}",
        f"- Machine: {meta['platform']}, Python {meta['python']}, power: {meta['power']}",
        f"- Load generator commit: {meta['commit']}",
        f"- Server code and settings, as the server reports them: {describe_server(meta['server'])}",
        f"- Scenario `{sc.name}`: {offered_load(sc)}, {measured_extent(sc)}, "
        f"seed {sc.seed}, stream={str(sc.stream).lower()}, temperature {sc.temperature}",
        f"- Mix: {'user ' if sc.system_prompt_words else ''}prompt length {'/'.join(map(str, sc.prompt_words))} words, "
        f"max_tokens {'/'.join(map(str, sc.max_tokens))}, every combination equally often (to within one"
        + (f", in every block of {sc.num_requests} requests)" if sc.duration_s is not None else ")"),
        *(
            [f"- Shared prefix: every request starts with the same {sc.system_prompt_words}-word system message, then its own user message"]
            if sc.system_prompt_words
            else []
        ),
        "",
        "## Results" + (f" (median of {len(runs)} runs)" if len(runs) > 1 else ""),
        "",
        stats.markdown_table(*stats.headline_rows(summaries)),
        "",
        "## By max_tokens" + (f" (all {len(runs)} runs pooled)" if len(runs) > 1 else ""),
        "",
        stats.markdown_table(*stats.breakdown_rows(pooled, "max_tokens", "max_tokens")),
        "",
        "## By prompt length" + (f" (all {len(runs)} runs pooled)" if len(runs) > 1 else ""),
        "",
        stats.markdown_table(*stats.breakdown_rows(pooled, "prompt_words", "user prompt words" if sc.system_prompt_words else "prompt words")),
        "",
    ]
    if charts:
        lines += ["## Charts", ""]
        for name, alt in charts.items():
            lines += [f"![{alt}]({name})", ""]
    lines += [
        "## Method",
        "",
        *(
            [
                f"- Run 1 sends the requests in the scenario's order; each later run sends the same requests in an order shuffled with a seed of its own (seed {sc.seed} and the run's number)"
                + (f", within each block of {sc.num_requests}" if sc.duration_s is not None else "")
                + ". The by-bucket tables pool the runs, so they average over these orders."
            ]
            if sc.vary_order
            else []
        ),
        "- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.",
        *(
            [_window_method(sc)]
            if sc.windowed
            else ["- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded."]
        ),
        "- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).",
        "- A request's longest token gap is the longest time between two consecutive content deltas as the client received them. The wait for the first delta is not a gap (that is TTFT), and a request with fewer than two deltas, or one that was not streamed, has none. "
        "The tables give its median and its largest value; in a median column of the results table the largest is the median of the runs' largest.",
        "- Percentiles use linear interpolation between closest ranks. A p99 needs at least 100 requests to be anything but the largest value, so a table or chart built from fewer reports the maximum under that name instead. "
        + (
            "Runs of a scenario replay the same plan, so pooling them adds only what one run sent beyond the others: "
            if sc.duration_s is not None
            else "Runs of a scenario replay the same requests, so pooling them adds none: "
        )
        + "it is the number of distinct requests that is compared with 100.",
        *(
            [
                "- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. "
                + (
                    "The ramp-up window is there to leave them out; that it is long enough for the queue to settle was not checked."
                    if sc.ramp_up_s
                    else "They are included, which pulls the low end of the TTFT and latency distributions down."
                ),
            ]
            if sc.arrival_rate is None
            else [
                "- Requests are sent at their scheduled arrival times whatever the server is doing, with no limit on how many are in flight, so the offered load does not adapt to the server and the same arrivals can be replayed against another one. "
                "Every run replays the same arrival times. Warm-up requests are sent one at a time before the arrivals start.",
                *(
                    []
                    if sc.windowed
                    else ["- The first arrival is one inter-arrival gap after the run starts and the run ends when the last response is complete, so the wall time is longer than the arrivals alone and throughput is measured over all of it. Nothing is discarded from the start of a run."]
                ),
                "- \"Client arrival lag\" is how much later than scheduled the client sent a request; it should be a few milliseconds, and a large value means the load generator, not the server, shaped the arrivals.",
            ]
        ),
        "- Before each run the server's `requests_active` was 0. After it, `requests_total` had advanced by exactly the warm-up plus measured "
        + ("and discarded " if sc.windowed else "")
        + "requests and `requests_cancelled` had not moved, so this client was the only one the server served.",
        *(
            [
                f"- Every request starts with the same {sc.system_prompt_words}-word system message, so consecutive requests share a prefix of that length plus the chat template's opening tokens. "
                "Only the user message differs, and it opens with a different word each time. An engine that reuses a KV prefix (llama-cpp-python's single-sequence path does, between consecutive prompts) does so here; one that clears its slots does not. "
                "Compare servers on this workload only with that in view.",
            ]
            if sc.system_prompt_words
            else [
                "- Every prompt opens with a different word, so llama-cpp-python's prefix reuse between consecutive requests is limited to the chat template's leading token.",
            ]
        ),
        "- Every prompt asks for a story of at least 1000 words; the finish_reason rows show how many requests actually ran to max_tokens.",
        "",
    ]
    return "\n".join(lines)


def build_charts(out: str, runs: list[dict]) -> dict[str, tuple[str, str]]:
    """{filename: (alt text, svg)} for a streaming run."""
    pooled = [r for run in runs for r in run["requests"] if r["error"] is None]
    scope = f"{len(pooled)} requests" + (f" pooled from {len(runs)} runs" if len(runs) > 1 else "")
    charts = {}
    by_limit = [(f"max_tokens {b['max_tokens']}", b["ttft_s_p50"]) for b in stats.breakdown(pooled, "max_tokens")]
    if by_limit and all(value is not None for _, value in by_limit):
        charts[f"{out}.ttft_by_max_tokens.svg"] = (
            "Median time to first token by max_tokens",
            stats.bar_chart_svg("Median time to first token, by requested output length", f"Seconds; {scope}", by_limit, "{:.1f} s"),
        )
    latencies = [r["latency_s"] for r in pooled]
    if len(latencies) > 1:
        # The top mark is the maximum unless there are enough different requests for a p99 to exist.
        marks = (50, 99) if stats.distinct_requests(pooled) >= stats.MIN_REQUESTS_FOR_P99 else (50, 100)
        charts[f"{out}.latency_sorted.svg"] = (
            "Request latency, sorted",
            stats.sorted_curve_svg("Request latency, every measured request in sorted order", f"Seconds; {scope}", latencies, "s", marks),
        )
    return charts


def write_json(path: Path, data: dict) -> None:
    """Replace `path` in one step, so an interrupted write cannot leave half a file."""
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(scratch, path)


async def main_async(args: argparse.Namespace) -> int:
    scenario = Scenario.load(args.scenario)
    overrides = {"duration_s": args.duration, "ramp_up_s": args.ramp_up, "vary_order": args.vary_order or None}
    scenario = replace(scenario, **{key: value for key, value in overrides.items() if value is not None})
    out = args.out or f"{scenario.name}-{datetime.now():%Y%m%d-%H%M%S}"
    targets = [RESULTS_DIR / f"{out}.md", RESULTS_DIR / f"{out}.json"]
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        print(f"refusing to overwrite {', '.join(existing)}: results are append-only", file=sys.stderr)
        return 2

    # An open loop must not be capped by the client: a connection limit would queue requests unseen.
    limits = httpx.Limits(max_connections=None if scenario.arrival_rate else scenario.concurrency + 2)
    timeout = httpx.Timeout(None, connect=10.0)
    async with httpx.AsyncClient(base_url=args.base_url, limits=limits, timeout=timeout) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
        metrics = (await client.get("/metrics")).json()
        server = server_identity(metrics)
        if UNKNOWN in server.values():
            print(
                "warning: the server's /metrics does not report its commit, dirty flag and config in full; "
                "they are recorded as unknown, so this result cannot show which server code or settings produced it",
                file=sys.stderr,
            )
        meta = {
            **environment(),
            "base_url": args.base_url,
            "model": model,
            "engine": metrics["engine"],
            "server": server,
            "note": args.note,
        }
        # The raw records go to disk as each run finishes, so a failure in a later run keeps the earlier ones.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        raw = {"meta": meta, "scenario": asdict(scenario), "status": "running", "runs": []}
        runs = raw["runs"]
        write_json(targets[1], raw)
        try:
            for i in range(args.runs):
                print(f"run {i + 1}/{args.runs}: {measured_extent(scenario)}, {offered_load(scenario)} ...", flush=True)
                runs.append(await run_once(client, model, scenario, i))
                write_json(targets[1], raw)
                if runs[-1]["problems"]:
                    raise RuntimeError(f"run {i + 1} was not the server's only traffic: {'; '.join(runs[-1]['problems'])}")
                s = runs[-1]["summary"]
                ramp = f", {s['ramp_up_errors']} in ramp-up" if s.get("ramp_up_errors") else ""
                print(f"  {s['throughput_tok_s']:.1f} tok/s over {s['wall_s']:.1f} s, {s['errors']} errors{ramp}", flush=True)
        except Exception as exc:
            raw["status"] = f"failed: {type(exc).__name__}: {exc}"
            write_json(targets[1], raw)
            print(f"{exc}\n{len(runs)} of {args.runs} runs finished; their raw records are in {targets[1]}", file=sys.stderr)
            return 1
        except BaseException:
            raw["status"] = "interrupted"
            write_json(targets[1], raw)
            raise

    pooled = [r for run in runs for r in run["requests"]]
    summaries = [run["summary"] for run in runs]
    print()
    print(stats.text_table(*stats.headline_rows(summaries)))
    print()
    print(stats.text_table(*stats.breakdown_rows(pooled, "max_tokens", "max_tokens")))
    print()

    raw["status"] = "complete"
    if len(runs) > 1:
        raw["median"] = stats.median_summary(summaries)
    raw["max_gap_by_bucket"] = stats.gap_buckets(pooled)
    write_json(targets[1], raw)
    charts = build_charts(out, runs)
    for name, (_, svg) in charts.items():
        (RESULTS_DIR / name).write_text(svg)
    title = f"{out} ({scenario.name})" if args.out else out
    targets[0].write_text(report_markdown(title, meta, scenario, runs, {n: alt for n, (alt, _) in charts.items()}))
    print(f"wrote {targets[0]} and {targets[1]}")
    return 1 if any(s["errors"] or s.get("ramp_up_errors") for s in summaries) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Load generator for slm-server: closed loop (concurrency) or open loop (arrival_rate).")
    ap.add_argument("scenario", type=Path, help="scenario JSON, e.g. bench/scenarios/smoke.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--runs", type=int, default=1, help="repeat the scenario and report per-metric medians")
    ap.add_argument("--out", help="result name under bench/results/ (default: <scenario>-<timestamp>)")
    ap.add_argument("--note", default="", help="free text recorded in the results, e.g. server settings")
    ap.add_argument("--duration", type=float, help="fixed-duration mode: seconds of sending after the ramp-up (duration_s)")
    ap.add_argument("--ramp-up", type=float, help="seconds at the start of each run that are not measured (ramp_up_s)")
    ap.add_argument("--vary-order", action="store_true", help="shuffle the request order of every run after the first (vary_order)")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
