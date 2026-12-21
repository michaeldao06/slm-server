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
`warmup_requests` run first, one at a time in an open loop, and are not
measured. Results are written to bench/results/<out>.md, .json and chart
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
import os
import platform
import random
import subprocess
import sys
import time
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

    def __post_init__(self) -> None:
        if (self.concurrency is None) == (self.arrival_rate is None):
            raise ValueError("a scenario sets concurrency (closed loop) or arrival_rate (open loop): exactly one of the two")
        if self.arrival_rate is not None and self.arrival_rate <= 0:
            raise ValueError(f"arrival_rate is requests per second and must be positive, not {self.arrival_rate}")
        shortest = len(SYSTEM_PREAMBLE.split())
        if self.system_prompt_words and self.system_prompt_words < shortest:
            raise ValueError(f"system_prompt_words is 0 (no system message) or at least {shortest}, not {self.system_prompt_words}")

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


def arrival_times(scenario: Scenario, n: int) -> list[float]:
    """Seconds after the start of a run at which n requests arrive, as a
    Poisson process of `scenario.arrival_rate` per second. Seeded apart from
    the prompts, so the requests are the ones a closed loop would send."""
    rng = random.Random(f"arrivals:{scenario.seed}")
    t, times = 0.0, []
    for _ in range(n):
        t += rng.expovariate(scenario.arrival_rate)
        times.append(t)
    return times


def plan(scenario: Scenario) -> tuple[list[PlannedRequest], list[PlannedRequest]]:
    """(warm-up requests, measured requests), fully determined by the scenario.
    In an open loop the measured requests carry their arrival times."""
    rng = random.Random(scenario.seed)
    openers = rng.sample(WORDS, len(WORDS))
    mix = _mix(rng, scenario, scenario.warmup_requests) + _mix(rng, scenario, scenario.num_requests)
    requests = [
        PlannedRequest(
            index=i - scenario.warmup_requests,
            prompt_words=words,
            max_tokens=max_tokens,
            seed=scenario.seed + i,
            prompt=make_prompt(rng, openers[i % len(openers)], words),
        )
        for i, (words, max_tokens) in enumerate(mix)
    ]
    if scenario.system_prompt_words:
        system = make_system_prompt(scenario.seed, scenario.system_prompt_words)
        requests = [replace(r, system=system) for r in requests]
    warmup, measured = requests[: scenario.warmup_requests], requests[scenario.warmup_requests :]
    if scenario.arrival_rate is not None:
        measured = [replace(r, arrival_s=t) for r, t in zip(measured, arrival_times(scenario, len(measured)))]
    return warmup, measured


async def send(client: httpx.AsyncClient, model: str, scenario: Scenario, req: PlannedRequest, t_run: float) -> dict:
    """One request. Timings are relative to when it was sent; TTFT is the
    first content delta, which includes any time spent queued on the server."""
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
        "decode_tok_s": None,
        "finish_reason": None,
        "error": None,
    }
    usage = None
    t_first = t_last = max_gap = None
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
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            else:
                                max_gap = max(max_gap or 0.0, now - t_last)
                            t_last = now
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

    record["latency_s"] = time.perf_counter() - t0
    record["max_gap_s"] = max_gap
    record["prompt_tokens"] = usage["prompt_tokens"]
    record["completion_tokens"] = usage["completion_tokens"]
    if t_first is not None:
        record["ttft_s"] = t_first - t0
        if usage["completion_tokens"] > 1 and t_last > t_first:
            record["decode_tok_s"] = (usage["completion_tokens"] - 1) / (t_last - t_first)
    return record


async def closed_loop(
    client, model: str, scenario: Scenario, requests: list[PlannedRequest], workers: int | None = None
) -> tuple[list[dict], float]:
    """Run the requests with `workers` (default: the scenario's concurrency) workers. Returns (records in request order, wall seconds)."""
    pending = iter(requests)
    records = []
    t_run = time.perf_counter()

    async def worker() -> None:
        for req in pending:
            records.append(await send(client, model, scenario, req, t_run))

    await asyncio.gather(*(worker() for _ in range(min(workers or scenario.concurrency, len(requests)))))
    wall_s = time.perf_counter() - t_run
    return sorted(records, key=lambda r: r["index"]), wall_s


async def open_loop(client, model: str, scenario: Scenario, requests: list[PlannedRequest]) -> tuple[list[dict], float]:
    """Send each request at its arrival time, whether or not earlier ones have
    finished. Returns (records in request order, wall seconds until the last one is done)."""
    t_run = time.perf_counter()

    async def arrive(req: PlannedRequest) -> dict:
        await asyncio.sleep(max(0.0, req.arrival_s - (time.perf_counter() - t_run)))
        return await send(client, model, scenario, req, t_run)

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


async def run_once(client: httpx.AsyncClient, model: str, scenario: Scenario) -> dict:
    """One run: warm-up, then the measured requests. Raises ServerNotIdle
    before sending anything if the server is busy. The run's `problems` list
    is non-empty if the server's counters show it also served someone else."""
    before = await read_counters(client)
    if before["requests_active"] != 0:
        raise ServerNotIdle(f"the server has {before['requests_active']} requests in flight before the run starts")
    warmup, measured = plan(scenario)
    if warmup:
        warm_records, _ = await closed_loop(client, model, scenario, warmup, workers=None if scenario.concurrency else 1)
        failed = [r["error"] for r in warm_records if r["error"]]
        if failed:
            raise RuntimeError(f"warm-up request failed: {failed[0]}")
    drive = closed_loop if scenario.arrival_rate is None else open_loop
    records, wall_s = await drive(client, model, scenario, measured)
    after = await read_counters(client)
    return {
        "summary": stats.summarize(records, wall_s),
        "requests": records,
        "server_counters": {"before": before, "after": after},
        "problems": exclusivity_problems(before, after, len(warmup) + len(measured)),
    }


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
    last = plan(sc)[1][-1].arrival_s
    return (
        f"open loop, Poisson arrivals at {sc.arrival_rate:g} requests/s "
        f"(the seeded arrivals of this plan average {sc.num_requests / last:.3g} requests/s, the last at {last:.1f} s)"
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
        f"- Scenario `{sc.name}`: {offered_load(sc)}, {sc.num_requests} measured requests "
        f"after {sc.warmup_requests} warm-up, seed {sc.seed}, stream={str(sc.stream).lower()}, temperature {sc.temperature}",
        f"- Mix: {'user ' if sc.system_prompt_words else ''}prompt length {'/'.join(map(str, sc.prompt_words))} words, "
        f"max_tokens {'/'.join(map(str, sc.max_tokens))}, every combination equally often (to within one)",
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
        "- TTFT is measured at the client from sending the request to the first content delta, so it includes time spent queued behind other requests.",
        "- Throughput is the sum of `usage.completion_tokens` over the measured requests divided by the wall time of the measured window. Warm-up requests are excluded.",
        "- Per-request decode tok/s is (completion_tokens - 1) / (last delta - first delta).",
        "- A request's longest token gap is the longest time between two consecutive content deltas as the client received them. The wait for the first delta is not a gap (that is TTFT), and a request with fewer than two deltas, or one that was not streamed, has none. "
        "The tables give its median and its largest value; in a median column of the results table the largest is the median of the runs' largest.",
        "- Percentiles use linear interpolation between closest ranks. A p99 needs at least 100 requests to be anything but the largest value, so a table or chart built from fewer reports the maximum under that name instead. "
        "Runs of a scenario replay the same requests, so pooling them adds none: it is the number of distinct requests that is compared with 100.",
        *(
            [
                "- Each run starts against an idle server, so its first `concurrency` requests see a shorter queue than the rest. They are included, which pulls the low end of the TTFT and latency distributions down.",
            ]
            if sc.arrival_rate is None
            else [
                "- Requests are sent at their scheduled arrival times whatever the server is doing, with no limit on how many are in flight, so the offered load does not adapt to the server and the same arrivals can be replayed against another one. "
                "Every run replays the same arrival times. Warm-up requests are sent one at a time before the arrivals start.",
                "- The first arrival is one inter-arrival gap after the run starts and the run ends when the last response is complete, so the wall time is longer than the arrivals alone and throughput is measured over all of it. Nothing is discarded from the start of a run.",
                "- \"Client arrival lag\" is how much later than scheduled the client sent a request; it should be a few milliseconds, and a large value means the load generator, not the server, shaped the arrivals.",
            ]
        ),
        "- Before each run the server's `requests_active` was 0. After it, `requests_total` had advanced by exactly the warm-up plus measured requests and `requests_cancelled` had not moved, so this client was the only one the server served.",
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
                print(f"run {i + 1}/{args.runs}: {scenario.num_requests} requests, {offered_load(scenario)} ...", flush=True)
                runs.append(await run_once(client, model, scenario))
                write_json(targets[1], raw)
                if runs[-1]["problems"]:
                    raise RuntimeError(f"run {i + 1} was not the server's only traffic: {'; '.join(runs[-1]['problems'])}")
                s = runs[-1]["summary"]
                print(f"  {s['throughput_tok_s']:.1f} tok/s over {s['wall_s']:.1f} s, {s['errors']} errors", flush=True)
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
    return 1 if any(s["errors"] for s in summaries) else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Load generator for slm-server: closed loop (concurrency) or open loop (arrival_rate).")
    ap.add_argument("scenario", type=Path, help="scenario JSON, e.g. bench/scenarios/smoke.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--runs", type=int, default=1, help="repeat the scenario and report per-metric medians")
    ap.add_argument("--out", help="result name under bench/results/ (default: <scenario>-<timestamp>)")
    ap.add_argument("--note", default="", help="free text recorded in the results, e.g. server settings")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
