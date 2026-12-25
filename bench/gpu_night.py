"""Every benchmark that is waiting for a quiet machine, in one unattended command.

    caffeinate -is python -m bench.gpu_night      # the whole queue; run it again to resume
    python -m bench.gpu_night --list              # the queue and what is done of it
    python -m bench.gpu_night --only baseline_mix

docs/gpu-night.md says what each job answers, how long the queue takes and what to install first.

A job is a scenario and the server configurations to compare on it. Each configuration is measured
REPS times, alternating (off, on, off, on, ...), each time against a server started for that one
measurement. A result is saved when it finishes, in bench/results/gpu_night/<job>/<fingerprint>/.
The fingerprint covers what the numbers come from (see fingerprint()), so a result is only reused
while all of that is as it was. Running the command again measures what is not there. If the code or
a scenario changes while the queue runs, nothing further is measured.

Before a measurement the machine has to be on AC power with Low Power Mode off and quiet
(bench.quiet). If it does not get there within WAIT_MINUTES, the rest of the job is skipped. A timed
run that something disturbed is kept under another name and made again. A job that fails does not
stop the ones after it.

The gate is the prefix cache's, set before anything was measured, and is printed from whatever has
been measured. Its limits are not to be adjusted.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path

import httpx

from server.config import Config

from . import quiet, stats
from .chunked_prefill import _out
from .loadgen import (
    DIRTY_PATHSPEC,
    Scenario,
    closed_loop,
    environment,
    measured_requests,
    plan,
    run_once,
    server_identity,
    write_json,
)

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "bench" / "results" / "gpu_night"
SCENARIOS = REPO / "bench" / "scenarios"
MODELS = REPO / "models"
PREDICTION = "GPU night: predictions"
PORT = 8005
REPS = 3
WAIT_MINUTES = 30
HOLD_BEFORE_SERVER_S = 30  # as bench.kv_unified: one look can fall between two processes of a loop
HOLD_BEFORE_RUN_S = 10
START_LIMIT_S = 300
RUN_LIMIT_S = 45 * 60
STOP_LIMIT_S = 60
REQUEST_LIMIT_S = 600  # one request of the overload burst
DISTURBED_RETRIES = 2
ATTEMPT_TIME = "%Y%m%d-%H%M%S-%f"  # in the name of an attempt's log: when it began
SERVER_ENV: dict[str, str] = {}  # tests put the mock engine here
OLLAMA_MODEL = "slm-night-phi4-mini"
COMMANDS = {"ollama": "ollama", "llama_server": "llama-server"}

# The gate
MAX_TTFT_RATIO = 0.25
MIN_SHARED_SPEEDUP = 1.5
MAX_THROUGHPUT_LOSS = 0.02
MAX_SHORT_SLOWDOWN = 0.10


# --- the queue ---


@dataclass(frozen=True)
class Variant:
    name: str
    env: dict[str, str] = field(default_factory=dict)  # SLM_* settings, for this repo's server
    server: str = "slm"  # "slm" | "ollama" | "llama_server"
    model: str = "phi-4-mini-q4km.gguf"  # in models/


@dataclass(frozen=True)
class Job:
    name: str
    question: str
    scenario: str  # in bench/scenarios/
    variants: tuple[Variant, ...]
    clients: int | None = None  # None: the scenario's own
    requests: int | None = None
    overload: bool = False


def _slm(**settings) -> dict[str, str]:
    env = {"SLM_SCHEDULER": "continuous", "SLM_MAX_SEQS": "8"}
    return env | {f"SLM_{name.upper()}": str(value) for name, value in settings.items()}


CACHE = (Variant("off", _slm(prefix_cache=0)), Variant("on", _slm(prefix_cache=1)))
# With 8 slots, an idle server takes 16 requests of a burst and refuses the rest.
SMALL = {"kv_budget_mb": 1024, "max_waiting": 8}
QUANTS = {"q4": "phi-4-mini-q4km.gguf", "q6": "phi-4-mini-q6k.gguf", "q8": "phi-4-mini-q8.gguf"}

JOBS = (
    Job(
        "shared_prompt_c1",
        "1 client, one system prompt for every request: how much of the time to first token does the prefix cache save?",
        "shared_system_prompt.json",
        CACHE,
        clients=1,
    ),
    Job(
        "shared_prompt_c8",
        "8 clients, one system prompt for every request: how much throughput does the cache add?",
        "shared_system_prompt.json",
        CACHE,
        clients=8,
    ),
    Job("baseline_mix", "Prompts that share nothing, 8 clients: what does the cache cost?", "baseline_mix.json", CACHE),
    Job(
        "overload",
        "A burst past a small KV budget and wait queue: does every request complete or get a clean 503, "
        "and does the server survive?",
        "baseline_mix.json",
        (Variant("cache_off", _slm(prefix_cache=0, **SMALL)), Variant("cache_on", _slm(prefix_cache=1, **SMALL))),
        clients=32,
        requests=64,
        overload=True,
    ),
    Job(
        "quant_sweep",
        "1 client, Q4, Q6 and Q8 of one model: how do tokens per second fall as the model gets larger?",
        "baseline_mix.json",
        tuple(Variant(name, _slm(max_seqs=1, prefix_cache=0), model=model) for name, model in QUANTS.items()),
        clients=1,
    ),
    Job(
        "ollama",
        "This server against Ollama, same weights and load, 8 clients",
        "baseline_mix.json",
        (Variant("slm", _slm()), Variant("ollama", server="ollama")),
    ),
    Job(
        "llama_server",
        "This server against llama.cpp's own server, same weights and load, 8 clients",
        "baseline_mix.json",
        (Variant("slm", _slm()), Variant("llama_server", server="llama_server")),
    ),
)


def scenario_of(job: Job) -> Scenario:
    changes = {"concurrency": job.clients, "num_requests": job.requests}
    return replace(Scenario.load(SCENARIOS / job.scenario), **{k: v for k, v in changes.items() if v is not None})


def _hash(digest, paths) -> None:
    for path in paths:
        digest.update(path.name.encode() + path.read_bytes())


def _stamp(path: str | Path | None) -> str:
    """Which file this is, without reading it: a model is gigabytes."""
    if path is None or not os.path.isfile(path):
        return "absent"
    found = os.stat(path)
    return f"{os.path.realpath(path)}:{found.st_size}:{found.st_mtime_ns}"


def fingerprint(job: Job) -> str:
    """Of what a job's numbers come from: the server's code and llama-cpp-python, the load generator and
    the summaries, the scenario, the job's settings and the model files. The overload burst and the other
    servers are driven from this file, so for those this file and the other program count too."""
    variants = [(v.name, v.server, v.model, sorted(v.env.items())) for v in job.variants]
    others = [v for v in job.variants if v.server != "slm"]
    digest = hashlib.sha256(repr((job.scenario, job.clients, job.requests, job.overload, variants)).encode())
    bench = ["loadgen", "stats", *(["gpu_night"] if job.overload or others else [])]
    _hash(digest, sorted((REPO / "server").glob("*.py")))
    _hash(digest, [*(REPO / "bench" / f"{name}.py" for name in bench), SCENARIOS / job.scenario])
    digest.update(importlib.metadata.version("llama-cpp-python").encode())
    for v in job.variants:
        digest.update(_stamp(MODELS / v.model).encode())
    for v in others:
        digest.update(_stamp(shutil.which(COMMANDS[v.server])).encode())
    return digest.hexdigest()[:10]


def code_state() -> str:
    """Of every file a run of the queue depends on, as it is on disk now."""
    digest = hashlib.sha256()
    bench = ["gpu_night", "quiet", "loadgen", "stats", "chunked_prefill"]
    _hash(digest, sorted((REPO / "server").glob("*.py")))
    _hash(digest, [*(REPO / "bench" / f"{name}.py" for name in bench), *sorted(SCENARIOS.glob("*.json"))])
    return digest.hexdigest()


def folder_of(job: Job) -> Path:
    return RESULTS / job.name / fingerprint(job)


def saved(job: Job) -> dict[str, list[dict]]:
    """{variant: its finished results for the code, settings and models as they are now}"""
    folder = folder_of(job)
    paths = {v.name: [folder / f"{v.name}-r{rep}.json" for rep in range(1, REPS + 1)] for v in job.variants}
    return {name: [json.loads(p.read_text()) for p in found if p.is_file()] for name, found in paths.items()}


# --- why a job cannot run ---


class Skip(RuntimeError):
    """The job cannot be measured here; nothing is wrong."""


def unknown_settings(names) -> list[str]:
    """Those of the SLM_* variables `names` that the server's Config does not read."""
    return sorted(set(names) - {f"SLM_{f.name.upper()}" for f in fields(Config)})


def unmet_settings(env: dict[str, str], config: dict) -> list[str]:
    """Which of the settings in `env` the config the server reports does not show."""
    wrong = []
    for name, wanted in env.items():
        got = config.get(name.removeprefix("SLM_").lower())
        if isinstance(got, bool):
            met = got == (wanted.lower() in ("1", "true", "yes", "on"))
        elif isinstance(got, (int, float)):
            met = got == float(wanted)
        else:
            met = got == wanted
        if not met:
            wrong.append(f"{name}={wanted} (the server reports {got!r})")
    return wrong


def skip_reason(job: Job) -> str | None:
    """What can be known without starting anything."""
    if unknown := unknown_settings(name for v in job.variants for name in v.env):
        return f"the server in this code has no setting {', '.join(unknown)}"
    if missing := dict.fromkeys(str(MODELS / v.model) for v in job.variants if not (MODELS / v.model).is_file()):
        return f"model files missing: {', '.join(missing)}"
    for v in job.variants:
        if v.server != "slm" and not shutil.which(COMMANDS[v.server]):
            return f"{COMMANDS[v.server]} is not installed"
    return None


# --- servers ---


@dataclass
class Server:
    process: subprocess.Popen
    url: str
    model: str  # the name requests ask for
    identity: dict  # what ran: the server's commit and settings, or the command and its version


def listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _tail(log: Path, lines: int = 5) -> str:
    return " | ".join(log.read_text(errors="replace").splitlines()[-lines:])


def wait_until_ready(process: subprocess.Popen, url: str, log: Path) -> None:
    deadline = time.monotonic() + START_LIMIT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the server exited with {process.returncode}: {_tail(log)}")
        with suppress(httpx.TransportError):
            if httpx.get(url, timeout=5).status_code == 200:
                return
        time.sleep(0.5)
    raise RuntimeError(f"the server was not ready within {START_LIMIT_S} s: {_tail(log)}")


def stop(process: subprocess.Popen) -> None:
    """SIGINT to the server's process group, then SIGKILL to whatever is left of it."""
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGINT)
    with suppress(subprocess.TimeoutExpired):
        process.wait(STOP_LIMIT_S)
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def command_of(variant: Variant) -> tuple[list[str], dict[str, str], str]:
    """(command, environment, path that answers 200 once it is ready)"""
    # Settings left in the shell would change what is measured. OLLAMA_MODELS only says where the models are.
    env = {k: v for k, v in os.environ.items() if k == "OLLAMA_MODELS" or not k.startswith(("SLM_", "LLAMA_ARG_", "OLLAMA_"))}
    model = str(MODELS / variant.model)
    if variant.server == "slm":
        env |= SERVER_ENV | variant.env | {"SLM_HOST": "127.0.0.1", "SLM_PORT": str(PORT), "SLM_MODEL_PATH": model}
        return [sys.executable, "-m", "server"], env, "/healthz"
    if variant.server == "ollama":
        env |= {
            "OLLAMA_HOST": f"127.0.0.1:{PORT}",
            "OLLAMA_NUM_PARALLEL": "8",
            "OLLAMA_CONTEXT_LENGTH": "4096",
            "OLLAMA_KEEP_ALIVE": "-1",
            "OLLAMA_FLASH_ATTENTION": "1",
        }
        return ["ollama", "serve"], env, "/"
    # -c is the whole context, shared out over the -np slots: 4096 tokens each, as this server has.
    args = ["-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(8 * 4096), "-np", "8", "-ngl", "99"]
    return ["llama-server", *args], env, "/health"


def identify(variant: Variant, url: str, command: list[str]) -> tuple[str, dict]:
    """(model name to ask for, what is running). Raises Skip if it is not what was asked for."""
    if variant.server == "slm":
        model = httpx.get(f"{url}/v1/models").json()["data"][0]["id"]
        metrics = httpx.get(f"{url}/metrics").json()
        identity = server_identity(metrics)
        config = identity["config"] if isinstance(identity["config"], dict) else {}
        if unmet := unmet_settings(variant.env, config):
            raise Skip(f"the server does not run with {', '.join(unmet)}")
        return model, {"engine": metrics["engine"], **identity}
    version = subprocess.run([command[0], "--version"], capture_output=True, text=True, timeout=30)
    identity = {"command": " ".join(command), "version": (version.stdout + version.stderr).strip()}
    if variant.server == "ollama":
        names = [m["name"] for m in httpx.get(f"{url}/api/tags").json()["models"]]
        if not any(name.split(":")[0] == OLLAMA_MODEL for name in names):
            raise Skip(f"ollama has no model {OLLAMA_MODEL}: docs/gpu-night.md says how to import it")
        return OLLAMA_MODEL, identity
    return httpx.get(f"{url}/v1/models").json()["data"][0]["id"], identity


@contextmanager
def serving(variant: Variant, log: Path):
    if listening(PORT):
        raise RuntimeError(f"something is already listening on port {PORT}")
    command, env, ready = command_of(variant)
    url = f"http://127.0.0.1:{PORT}"
    with log.open("w") as out:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_until_ready(process, url + ready, log)
        yield Server(process, url, *identify(variant, url, command))
    finally:
        stop(process)


# --- load ---


async def run_external(client: httpx.AsyncClient, model: str, scenario: Scenario) -> dict:
    """bench.loadgen's run_once for a server that does not have this one's /metrics."""
    warmup, _ = plan(scenario)
    records, _ = await closed_loop(client, model, scenario, warmup)
    if failed := [r["error"] for r in records if r["error"]]:
        raise RuntimeError(f"warm-up request failed: {failed[0]}")
    records, wall_s = await closed_loop(client, model, scenario, measured_requests(scenario))
    return {"summary": stats.summarize(records, wall_s), "requests": records}


def classify(status: int, text: str, stream: bool) -> tuple[str, str]:
    """("completed" | "rejected" | "unclean", what was wrong) for one response of the overload burst.
    Rejected is the clean refusal: HTTP 503 with code "server_overloaded"."""
    try:
        if status == 503:
            code = json.loads(text)["error"]["code"]
            return ("rejected", "") if code == "server_overloaded" else ("unclean", f"503 with code {code!r}")
        if status != 200:
            return "unclean", f"HTTP {status}: {text[:200]}"
        if not stream:
            finished = json.loads(text)["choices"][0]["finish_reason"]
            return ("completed", "") if finished else ("unclean", "no finish_reason")
        data = [line.removeprefix("data: ") for line in text.splitlines() if line.startswith("data: ")]
        if not data or data[-1] != "[DONE]":
            return "unclean", f"the stream ended without [DONE]: {data[-1][:200] if data else 'it was empty'}"
        chunks = [json.loads(line) for line in data[:-1]]
        if errors := [c["error"] for c in chunks if "error" in c]:
            return "unclean", f"an error in the stream: {errors[0]['message']}"
        if not any(choice.get("finish_reason") for c in chunks for choice in c["choices"]):
            return "unclean", "the stream ended without a finish_reason"
        return "completed", ""
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return "unclean", f"HTTP {status} with a body that could not be read ({exc!r}): {text[:200]}"


async def try_request(
    client: httpx.AsyncClient, model: str, prompt: str, max_tokens: int, seed: int, stream: bool
) -> tuple[str, str]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "seed": seed,
        "stream": stream,
    }
    try:
        response = await client.post("/v1/chat/completions", json=body, timeout=REQUEST_LIMIT_S)
    except httpx.HTTPError as exc:
        return "unclean", f"{type(exc).__name__}: {exc}"
    return classify(response.status_code, response.text, stream)


async def why_lost(client: httpx.AsyncClient, server: Server) -> str | None:
    """Why the server did not come through the burst, or None if it did."""
    try:
        if server.process.poll() is not None:
            return f"the server exited with {server.process.returncode}"
        outcome, detail = await try_request(client, server.model, "Say hello.", 8, 0, False)
        if outcome != "completed":
            return f"a request sent afterwards was not completed: {outcome} {detail}"
        for _ in range(60):
            metrics = (await client.get("/metrics", timeout=30)).raise_for_status()
            if not (active := metrics.json()["requests_active"]):
                break
            await asyncio.sleep(0.5)
        else:
            return f"{active} requests were still active 30 s after the burst"
        if (await client.get("/healthz", timeout=30)).status_code != 200:
            return "/healthz no longer answers 200"
    except Exception as exc:  # whatever goes wrong here, the server did not come through whole
        return f"{type(exc).__name__}: {exc}"
    return None if server.process.poll() is None else "the server exited after the burst"


async def overload(client: httpx.AsyncClient, server: Server, scenario: Scenario) -> dict:
    """The scenario's requests from more clients than the server can take, every other one streamed."""
    _, requests = plan(scenario)
    slots = asyncio.Semaphore(scenario.concurrency)

    async def one(r) -> dict:
        async with slots:
            stream = r.index % 2 == 0
            started = time.perf_counter()
            outcome, detail = await try_request(client, server.model, r.prompt, r.max_tokens, r.seed, stream)
            took = time.perf_counter() - started
            return {"index": r.index, "stream": stream, "outcome": outcome, "detail": detail, "latency_s": took}

    outcomes = await asyncio.gather(*map(one, requests))
    lost = await why_lost(client, server)
    counts = {kind: sum(o["outcome"] == kind for o in outcomes) for kind in ("completed", "rejected", "unclean")}
    return {"requests": outcomes, **counts, "survived": lost is None, "why_not": lost}


async def load(job: Job, variant: Variant, server: Server) -> tuple[dict, str | None]:
    """The run, and why it does not count if it does not."""
    why = None
    scenario = scenario_of(job)
    limits = httpx.Limits(max_connections=scenario.concurrency + 2)
    timeout = httpx.Timeout(None, connect=10.0)
    async with httpx.AsyncClient(base_url=server.url, limits=limits, timeout=timeout) as client:
        if job.overload:
            return await overload(client, server, scenario), None
        if variant.server == "slm":
            run = await run_once(client, server.model, scenario)
            if run["problems"]:
                why = f"the server was not this runner's alone: {'; '.join(run['problems'])}"
            run["metrics_after"] = (await client.get("/metrics")).json()
        else:
            run = await run_external(client, server.model, scenario)
    if errors := [r["error"] for r in run["requests"] if r["error"]]:
        why = f"{len(errors)} of {len(run['requests'])} requests failed, the first: {errors[0]}"
    return run, why


def describe_memory(memory: dict) -> str:
    return (
        f"memory pressure {memory['pressure']}, {memory['free_percent']}% free, swap used {memory['swap_used_mb']} MB, "
        f"{memory['swapouts_pages']} pages swapped out since boot"
    )


def measure(job: Job, variant: Variant, machine: quiet.Machine, say, log: Path) -> dict:
    """One measurement against a server of its own, with the state of the machine around it."""

    def wait(hold_s: float) -> list[int]:
        return quiet.wait_until_quiet(machine, os.getpid(), WAIT_MINUTES * 60, hold_s, say)

    wait(HOLD_BEFORE_SERVER_S)
    with serving(variant, log) as server:
        gpu = wait(HOLD_BEFORE_RUN_S)
        before = machine.memory()
        say(f"before the run: {describe_memory(before)}")
        with quiet.watching(machine, os.getpid(), say) as disturbances:
            run, why = asyncio.run(asyncio.wait_for(load(job, variant, server), RUN_LIMIT_S))
        after = machine.memory()
        say(f"after the run: {describe_memory(after)}")
    return {
        "meta": environment(),
        "server": server.identity,
        "model": server.model,
        "model_bytes": (MODELS / variant.model).stat().st_size,
        "scenario": asdict(scenario_of(job)),
        "gpu_percent_before": gpu,
        "memory": {"before": before, "after": after},
        # The gate does not time the overload burst, so what else ran beside it does not spoil it.
        "disturbed": [] if job.overload else disturbances,
        "run": run,
        "why": why,
    }


# --- the runner ---


def run_job(job: Job, machine: quiet.Machine, say, started_with: str) -> str:
    """Measure what is missing of a job. Returns "done", "skipped: why" or "failed: why". `started_with`
    is code_state() as the queue started: what runs must be what the results are filed under."""
    changed = "skipped: the code, a scenario or a model changed while the queue was running: run it again"
    folder = folder_of(job)
    todo = [
        (rep, variant)
        for rep in range(1, REPS + 1)
        for variant in job.variants
        if not (folder / f"{variant.name}-r{rep}.json").is_file()
    ]
    if not todo:
        return "done"
    if why := skip_reason(job):
        return f"skipped: {why}"
    folder.mkdir(parents=True, exist_ok=True)
    for rep, variant in todo:
        name = f"{variant.name}-r{rep}"
        for _ in range(1 + DISTURBED_RETRIES):
            say(f"{job.name}: {variant.name}, result {rep} of {REPS}")
            attempt = f"{name}.{datetime.now():{ATTEMPT_TIME}}"
            record = {"job": job.name, "variant": variant.name, "rep": rep, "settings": variant.env, "log": f"{attempt}.log"}
            if code_state() != started_with or fingerprint(job) != folder.name:
                return changed
            try:
                record |= measure(job, variant, machine, say, folder / record["log"])
            except quiet.NotQuiet as why:
                return f"skipped: the machine was not quiet within {WAIT_MINUTES:g} minutes: {why}"
            except Skip as why:
                return f"skipped: {why}"
            except Exception as exc:
                why = f"{type(exc).__name__}: {exc}"
                write_json(folder / f"{attempt}.failed.json", {**record, "status": "failed", "why": why})
                return f"failed: {name}: {why}"
            if why := record.pop("why"):
                write_json(folder / f"{attempt}.failed.json", {**record, "status": "failed", "why": why})
                return f"failed: {name}: {why}"
            if code_state() != started_with or fingerprint(job) != folder.name:
                write_json(folder / f"{attempt}.failed.json", {**record, "status": "failed", "why": changed})
                return changed
            if not record["disturbed"]:
                write_json(folder / f"{name}.json", {**record, "status": "complete"})
                break
            write_json(folder / f"{attempt}.disturbed.json", {**record, "status": "disturbed"})
        else:
            return f"skipped: {name} was disturbed {1 + DISTURBED_RETRIES} times, the last time by: {record['disturbed'][0]}"
    return "done"


# --- the gate and the summary ---


def ttft(record: dict) -> float:
    return record["run"]["summary"]["ttft_s_p50"]


def throughput(record: dict) -> float:
    return record["run"]["summary"]["throughput_tok_s"]


def slowest_short(record: dict) -> float:
    """The latency of the slowest of the run's requests with the smallest max_tokens."""
    requests = record["run"]["requests"]
    short = min(r["max_tokens"] for r in requests)
    return max(r["latency_s"] for r in requests if r["max_tokens"] == short)


CLAUSES = (
    (
        "shared_prompt_c1",
        "1 client, shared prompt: median TTFT with the cache at most 25% of without",
        ttft,
        "s",
        lambda ratio: ratio <= MAX_TTFT_RATIO,
    ),
    (
        "shared_prompt_c8",
        "8 clients, shared prompt: throughput at least 1.5x",
        throughput,
        "tok/s",
        lambda ratio: ratio >= MIN_SHARED_SPEEDUP,
    ),
    (
        "baseline_mix",
        "baseline_mix: throughput no more than 2% lower",
        throughput,
        "tok/s",
        lambda ratio: ratio >= 1 - MAX_THROUGHPUT_LOSS,
    ),
    (
        "baseline_mix",
        "baseline_mix: slowest short request no more than 10% worse",
        slowest_short,
        "s",
        lambda ratio: ratio <= 1 + MAX_SHORT_SLOWDOWN,
    ),
)


def overload_clause(results: dict[str, list[dict]]) -> tuple[str, str, str]:
    clause = "overload: every request completes or gets a clean 503, and the server survives"
    runs = [record["run"] for records in results.values() for record in records]
    expected = REPS * next(len(job.variants) for job in JOBS if job.overload)
    total = {key: sum(run[key] for run in runs) for key in ("completed", "rejected", "unclean")}
    lost = sum(not run["survived"] for run in runs)
    measured = (
        f"{len(runs)} of {expected} results: {total['completed']} completed, {total['rejected']} refused with 503, "
        f"{total['unclean']} unclean, server lost in {lost}"
    )
    if total["unclean"] or lost:
        return clause, measured, "fail"
    if len(runs) < expected:
        return clause, measured, "not measured"
    if not all(run["rejected"] for run in runs):
        return clause, f"{measured}; a run with no 503 never reached overload", "not measured"
    return clause, measured, "pass"


def gate(results: dict[str, dict[str, list[dict]]]) -> list[tuple[str, str, str]]:
    """(clause, what was measured, "pass" | "fail" | "not measured" | "not checked here") from
    {job: {variant: finished results}}. A comparison is of the medians over REPS results a side."""
    clauses = []
    for job, clause, number, unit, passes in CLAUSES:
        off, on = (results.get(job, {}).get(name, []) for name in ("off", "on"))
        if min(len(off), len(on)) < REPS:
            clauses.append((clause, f"{len(off) + len(on)} of {2 * REPS} results", "not measured"))
            continue
        without, with_cache = (statistics.median(map(number, records)) for records in (off, on))
        ratio = round(with_cache / without, 9)  # so that a value on the limit is not lost to float rounding
        measured = f"off {without:.2f} {unit}, on {with_cache:.2f} {unit}: {ratio:.3f}x"
        clauses.append((clause, measured, "pass" if passes(ratio) else "fail"))
    clauses.append(overload_clause(results.get("overload", {})))
    clauses.append(("reply correctness", "", "not checked here"))
    return clauses


def verdict(clauses: list[tuple[str, str, str]]) -> str:
    found = {result for *_, result in clauses}
    return "fail" if "fail" in found else "not decided" if "not measured" in found else "pass"


def _swapped_mb(record: dict) -> float:
    before, after = (record["memory"][when]["swapouts_pages"] or 0 for when in ("before", "after"))
    return (after - before) * os.sysconf("SC_PAGE_SIZE") / 2**20


def job_table(job: Job, results: dict[str, list[dict]]) -> str:
    """A row per variant: medians over its results."""
    rows = []
    for name, records in results.items():
        if not records:
            continue
        if job.overload:
            runs = [record["run"] for record in records]
            cells = [str(sum(run[key] for run in runs)) for key in ("completed", "rejected", "unclean")]
            refused = [r["latency_s"] for run in runs for r in run["requests"] if r["outcome"] == "rejected"]
            slowest = f"{max(refused):.2f}" if refused else "n/a"
            rows.append([name, str(len(records)), *cells, str(sum(run["survived"] for run in runs)), slowest])
            continue
        numbers = stats.median_summary([record["run"]["summary"] for record in records])
        median = lambda key, fmt: fmt.format(numbers[key]) if key in numbers else "n/a"
        started = sorted(f"{datetime.strptime(r['log'].split('.')[1], ATTEMPT_TIME):%m-%d %H:%M}" for r in records)
        requests = [r for record in records for r in record["run"]["requests"]]
        tokens = statistics.mean(r["prompt_tokens"] for r in requests)
        cached = [r["cached_tokens"] for r in requests if r.get("cached_tokens") is not None]
        size = records[0]["model_bytes"] / 1e9
        row = [
            name,
            str(len(records)),
            median("throughput_tok_s", "{:.1f}"),
            median("ttft_s_p50", "{:.2f}"),
            f"{statistics.median(map(slowest_short, records)):.2f}",
            median("decode_tok_s_p50", "{:.1f}"),
            f"{tokens:.0f}",
            f"{statistics.mean(cached):.0f}" if cached else "n/a",
            f"{size:.2f}",
            f"{sum(map(_swapped_mb, records)):.0f}",
            f"{started[0]} to {started[-1]}",
        ]
        if job.name == "quant_sweep":
            decode = numbers.get("decode_tok_s_p50")
            row.append("n/a" if decode is None else f"{decode * size:.0f}")
        rows.append(row)
    if job.overload:
        header = ["variant", "results", "completed", "refused (503)", "unclean", "runs survived", "slowest 503 (s)"]
    else:
        header = ["variant", "results", "tok/s", "TTFT p50 (s)", "slowest short (s)", "decode tok/s", "prompt tokens", "cached tokens"]
        header += ["model GB", "swapped out (MB)", "started"]
        header += ["decode tok/s x model GB"] if job.name == "quant_sweep" else []
    return stats.markdown_table(header, rows)


def report(outcomes: dict[str, str]) -> str:
    results = {job.name: saved(job) for job in JOBS}
    have = {job.name: f"{sum(map(len, results[job.name].values()))}/{REPS * len(job.variants)}" for job in JOBS}
    env = environment()
    lines = [f"# GPU night, {env['date']}, commit {env['commit']}", "", "## Jobs", ""]
    lines += [stats.markdown_table(["job", "results", "this run"], [[j.name, have[j.name], outcomes.get(j.name, "not run")] for j in JOBS])]
    for job in JOBS:
        if any(results[job.name].values()):
            folder = folder_of(job).relative_to(RESULTS)
            lines += ["", f"## {job.name}", "", job.question, "", job_table(job, results[job.name]), "", f"Files: {folder}/"]
    clauses = gate(results)
    lines += ["", "## The gate, set before measuring", "", stats.markdown_table(["clause", "measured", ""], [list(c) for c in clauses])]
    lines += ["", f"Gate: {verdict(clauses)}. Reply correctness is not checked here.", ""]
    return "\n".join(lines)


def listing(jobs) -> str:
    lines = []
    for job in jobs:
        have, total = sum(map(len, saved(job).values())), REPS * len(job.variants)
        why = None if have == total else skip_reason(job)
        state = "done" if have == total else f"would be skipped: {why}" if why else "to do"
        lines += [f"{job.name:18} {have}/{total}  {state}", f"{'':18} {job.question}"]
    return "\n".join(lines)


def unpredicted(jobs) -> list[str]:
    """The jobs without a prediction. One counts from the commit that adds its heading to NOTES.md, and until
    there are results of other code: it was made for those."""
    written = _out("git", "log", "-1", "--format=%ct", f"-G^#+ .*{PREDICTION}", "--", "NOTES.md").strip()
    found = []
    for job in jobs:
        older = [p for p in (RESULTS / job.name).glob("*/*-r?.json") if p.parent != folder_of(job)]
        dates = [datetime.fromisoformat(json.loads(p.read_text())["meta"]["date"]).timestamp() for p in older]
        if not written or max(dates, default=0) > int(written):
            found.append(job.name)
    return found


def refusal(jobs) -> str | None:
    """Why nothing at all should be measured from this tree."""
    if dirty := _out("git", "status", "--porcelain", "--", *DIRTY_PATHSPEC, "bench/scenarios/"):
        return f"uncommitted changes in the code a result depends on:\n{dirty}"
    if names := unpredicted(jobs):
        return (
            f"no prediction for {', '.join(names)}: before measuring, write one in NOTES.md under a new heading with "
            f'"{PREDICTION}", and commit it'
        )
    return None


def run_queue(jobs, machine: quiet.Machine) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)

    def say(text: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}"
        # A terminal that went away or a full disk must not end the queue.
        with suppress(OSError):
            print(line, flush=True)
        with suppress(OSError), (RESULTS / "runs.log").open("a") as out:
            out.write(line + "\n")

    started_with = code_state()
    outcomes = {}
    for job in jobs:
        try:
            outcomes[job.name] = run_job(job, machine, say, started_with)
        except Exception as exc:  # a fault of the runner's own: the other jobs still run
            outcomes[job.name] = f"failed: {type(exc).__name__}: {exc}"
        say(f"{job.name}: {outcomes[job.name]}")
    text = report(outcomes)
    summary = RESULTS / f"summary-{datetime.now():%Y%m%d-%H%M%S-%f}.md"
    summary.write_text(text)
    with suppress(OSError):
        print(f"\n{text}\nwrote {summary}")
    return 1 if any(outcome.startswith("failed") for outcome in outcomes.values()) else 0


def _interrupt(signum, frame):
    raise KeyboardInterrupt  # so that the server is stopped on the way out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run every waiting benchmark, unattended; run again to resume.")
    ap.add_argument("--list", action="store_true", help="show the queue and what is done of it")
    ap.add_argument("--only", choices=[job.name for job in JOBS], help="run one job")
    args = ap.parse_args(argv)
    jobs = [job for job in JOBS if args.only in (None, job.name)]
    if args.list:
        print(listing(jobs))
        return 0
    if why := refusal(jobs):
        print(why, file=sys.stderr)
        return 3
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) != signal.SIG_IGN:  # nohup asks for SIGHUP to be ignored
            signal.signal(number, _interrupt)
    try:
        return run_queue(jobs, quiet.Machine())
    except KeyboardInterrupt:
        with suppress(OSError):  # the terminal may be the thing that went away
            print("interrupted: finished results are saved, run the command again to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
