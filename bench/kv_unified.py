"""Chunked prefill with the shared KV buffer under load: bench.loadgen's workload against continuous
servers that differ in SLM_KV_UNIFIED and SLM_PREFILL_CHUNK.

    python -m bench.kv_unified run --clients 8 --layout unified --chunk 512 --out kv_unified_c8_unified_chunk512 --server-log /tmp/x.log
    python -m bench.kv_unified report --out kv_unified \
        --group "8 clients (baseline_mix)" "streams, chunk 0=kv_unified_c8_streams_chunk0" "unified, chunk 512=..." \
        --group "16 clients (baseline_mix_c16)" ...

`run` is bench.chunked_prefill's `run` with the KV layout as one more setting:
one result as bench.loadgen produces it (bench/results/<out>.md, .json and
charts) against a server started for this result and stopped afterwards,
SLM_SCHEDULER=continuous with one slot per client. Before the server starts
and before each run it requires AC power with Low Power Mode off and waits
until no pytest, uvicorn or "python -m server" process has been running
anywhere but under this server for half a minute and the GPU is idle; it
refuses a tree with uncommitted changes. Such a process that appears during
a run, or the machine leaving AC power during one, is named in the log and
makes the exit status 1. <out>.server.log
keeps what the runner saw and the engine's log lines.

`report` prints one markdown table per group, the gate, and writes
bench/results/<out>.svg. The first result of a group is its baseline. The
longest pause is read from the engine's log: each time the engine goes idle
it logs the longest time between two consecutive tokens of one request since
it was last idle, and a run's measured requests are one such stretch.

The gate, set before measuring (PLAN.md Phase 6, NOTES.md 2026-12-21): the
candidate against the group's baseline, 256-token median at least 5% faster,
throughput no more than 2% lower, short-request p99 no more than 10% worse.
"""

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import httpx

from . import stats
from .chunked_prefill import BASE_URL, CHART, GPU_IDLE_PERCENT, REPO, ROWS, SCENARIOS, _out, chart_svg, gpu_percent, load, others, stop, wait_until_quiet
from .loadgen import RESULTS_DIR, Scenario, build_charts, environment, report_markdown, run_once, server_identity, write_json

PREDICTION = "Phase 6, kv_unified: predictions"
IDLE = re.compile(r"idle after (\d+) requests: longest pause between two tokens of a request (\d+) ms")
PAUSE_ROW = ("Longest pause between two tokens of a request (s)", "pause_s", "{:.2f}")
PAUSE_CHART = ("Longest pause between two tokens", "seconds, lower is better", "pause_s", "{:.1f} s")
# (what the gate says, key, the change it allows: at most this, as a fraction)
GATE = [
    ("256-token median at least 5% faster", "latency_s_p50_256", -0.05),
    ("throughput no more than 2% lower", "throughput_tok_s", -0.02),
    ("short p99 no more than 10% worse", "latency_s_p99_32", 0.10),
]


def wait_until_still_quiet(own: int | None, limit_s: float, say, hold_s: float = 30.0) -> list[int]:
    """bench.chunked_prefill's check, then nothing else running for hold_s more, then three GPU readings.
    Another agent's test loop leaves a second between one pytest process and the next, and a single look
    can fall into that gap."""
    deadline = time.monotonic() + limit_s
    while True:
        wait_until_quiet(own, max(deadline - time.monotonic(), 0.0), say)
        held_until = time.monotonic() + hold_s
        seen: list[str] = []
        while not seen and time.monotonic() < held_until:
            time.sleep(1)
            seen = others(own)
        gpu = []
        for _ in range(0 if seen else 3):
            gpu.append(gpu_percent())
            time.sleep(1)
        if not seen and max(gpu) <= GPU_IDLE_PERCENT and not others(own):
            return gpu
        say(f"quiet, but not for {hold_s:.0f} s: {seen[0] if seen else f'GPU {gpu}% busy'}")


@contextmanager
def noticing(say, own: int | None = None, every_s: float = 5.0):
    """While the block runs, says which pytest, uvicorn or server processes other than `own` are running,
    each folder and command once, and if the machine leaves AC power. Yields the set of what it said,
    which stays empty for an undisturbed block."""
    seen: set[str] = set()
    done = threading.Event()

    def watch() -> None:
        while not done.wait(every_s):
            # Without the pid: a test loop is a new process every time.
            found = [process.partition(" in ")[2] for process in others(own)]
            if "AC Power" not in _out("pmset", "-g", "batt"):
                found.append("not on AC power")
            for what in found:
                if what not in seen:
                    seen.add(what)
                    say(f"during the measurement: {what}")

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield seen
    finally:
        done.set()
        thread.join()


async def measure(args: argparse.Namespace) -> int:
    scenario = Scenario.load(REPO / "bench" / "scenarios" / SCENARIOS[args.clients])
    targets = [RESULTS_DIR / f"{args.out}{suffix}" for suffix in (".md", ".json", ".server.log")]
    if existing := [str(p) for p in targets if p.exists()]:
        stop(f"refusing to overwrite {', '.join(existing)}: results are append-only")
    if dirty := _out("git", "status", "--porcelain"):
        stop(f"uncommitted changes, not measuring:\n{dirty}")
    if PREDICTION not in (REPO / "NOTES.md").read_text():
        stop("no prediction in NOTES.md: not measuring")

    notes = []

    def say(text: str) -> None:
        notes.append(f"{time.strftime('%H:%M:%S')} {text}")
        print(notes[-1], flush=True)

    gpu = wait_until_still_quiet(None, args.wait_minutes * 60, say)
    say(f"quiet before the server starts, GPU {gpu}% busy")
    settings = {
        "SLM_SCHEDULER": "continuous",
        "SLM_MAX_SEQS": str(args.clients),
        "SLM_PREFILL_CHUNK": str(args.chunk),
        "SLM_PREFIX_CACHE": "0",  # off when these results were measured
        "SLM_KV_UNIFIED": "1" if args.layout == "unified" else "0",
    }
    log_path = Path(args.server_log)
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "server"], cwd=REPO, env={**os.environ, **settings}, stdout=log, stderr=subprocess.STDOUT
        )
    disturbed: set[str] = set()
    try:
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=httpx.Timeout(None, connect=10.0)) as client:
            for _ in range(240):
                if server.poll() is not None:
                    stop(f"the server exited with {server.returncode}, see {log_path}")
                try:
                    if (await client.get("/healthz")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.5)
            else:
                stop("the server did not come up in 2 minutes")
            model = (await client.get("/v1/models")).json()["data"][0]["id"]
            metrics = (await client.get("/metrics")).json()
            served = metrics["server"]["config"]
            if (served["kv_unified"], served["prefill_chunk"], served["max_seqs"]) != (args.layout == "unified", args.chunk, args.clients):
                stop(f"the server on {BASE_URL} is not the one this runner started: {served}")
            note = (
                f"Phase 6, kv_unified: {' '.join(f'{k}={v}' for k, v in settings.items())}, server started fresh for this "
                f"result. AC power, Low Power Mode off, no pytest, uvicorn or other server process before each run; GPU busy "
                f"before the server started: {'/'.join(map(str, gpu))}%."
            )
            meta = {
                **environment(),
                "base_url": BASE_URL,
                "model": model,
                "engine": metrics["engine"],
                "server": server_identity(metrics),
                "note": note,
            }
            # On disk as each run finishes: a later failure must not cost the runs before it.
            raw = {"meta": meta, "scenario": asdict(scenario), "status": "running", "runs": []}
            runs = raw["runs"]
            for i in range(args.runs):
                gpu = wait_until_still_quiet(server.pid, args.wait_minutes * 60, say)
                say(f"run {i + 1}/{args.runs}: quiet, GPU {gpu}% busy")
                with noticing(say, server.pid) as seen:
                    runs.append(await run_once(client, model, scenario))
                disturbed |= seen
                if runs[-1]["problems"]:
                    raw["status"] = f"failed: run {i + 1} was not the server's only traffic: {'; '.join(runs[-1]['problems'])}"
                write_json(targets[1], raw)
                if runs[-1]["problems"]:
                    stop(f"{raw['status']}; the raw records are in {targets[1]}")
                s = runs[-1]["summary"]
                say(f"run {i + 1}/{args.runs}: {s['throughput_tok_s']:.2f} tok/s over {s['wall_s']:.1f} s, {s['errors']} errors")
            rss = _out("ps", "-o", "rss=", "-p", str(server.pid)).strip()
            say(f"server memory after the runs: {int(rss) / 2**20:.1f} GiB" if rss else "server memory unknown")
    finally:
        server.send_signal(signal.SIGINT)
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()

    # The numbers first: a mistake in the report must not cost a measurement.
    summaries = [run["summary"] for run in runs]
    raw.update(status="complete", median=stats.median_summary(summaries))
    write_json(targets[1], raw)
    engine_lines = [line for line in log_path.read_text().splitlines() if " slm.engine " in line]
    targets[2].write_text("\n".join(["# the runner", *notes, "", "# the engine", *engine_lines]) + "\n")
    charts = build_charts(args.out, runs)
    for name, (_, svg) in charts.items():
        (RESULTS_DIR / name).write_text(svg)
    targets[0].write_text(
        report_markdown(f"{args.out} ({scenario.name})", meta, scenario, runs, {n: alt for n, (alt, _) in charts.items()})
    )
    print(f"wrote {', '.join(str(p) for p in targets)}")
    return 1 if disturbed or any(s["errors"] for s in summaries) else 0


# --- report ---


def pauses(name: str, requests: int) -> list[float]:
    """Seconds: the longest pause of each run's measured requests, from the engine's log. A stretch
    between two idle moments with fewer requests than a run measures is a warm-up."""
    text = (RESULTS_DIR / f"{name}.server.log").read_text()
    return [int(ms) / 1000 for n, ms in IDLE.findall(text) if int(n) >= requests]


def load_with_pause(name: str) -> dict:
    numbers = load(name)
    raw = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    per_run = pauses(name, raw["scenario"]["num_requests"])
    if len(per_run) != numbers["runs"]:
        sys.exit(f"{name}: {numbers['runs']} runs but {len(per_run)} idle lines with a run's requests in the engine log")
    numbers.update(pause_s=max(per_run), pause_per_run=per_run)
    return numbers


def gate(baseline: dict, candidate: dict) -> list[tuple[str, float, bool]]:
    """(clause, the candidate's change against the baseline as a fraction, met) for each clause of the gate."""
    out = []
    for clause, key, limit in GATE:
        change = candidate[key] / baseline[key] - 1
        # A latency may rise by at most `limit` (or must fall by it); throughput may fall by at most `limit`.
        met = change >= limit if key == "throughput_tok_s" else change <= limit
        out.append((clause, change, met))
    return out


def report(args: argparse.Namespace) -> int:
    target = args.out and RESULTS_DIR / f"{args.out}.svg"
    if target and target.exists():
        sys.exit(f"refusing to overwrite {target}: results are append-only")
    groups = []
    for label, *pairs in args.group:
        results = {name: load_with_pause(result) for name, result in (pair.split("=", 1) for pair in pairs)}
        groups.append((label, results))
        rows = [[text] + [fmt.format(numbers[key]) for numbers in results.values()] for text, key, fmt in [*ROWS[:-2], PAUSE_ROW, *ROWS[-2:]]]
        rows.append(["Longest pause, per run (s)"] + [", ".join(f"{v:.2f}" for v in n["pause_per_run"]) for n in results.values()])
        rows.append(["tok/s per run"] + [", ".join(f"{v:.2f}" for v in numbers["per_run"]) for numbers in results.values()])
        rows.append(["started, commit"] + [f"{n['meta']['date'][11:16]}, {n['meta']['commit']}" for n in results.values()])
        rows.append(["result"] + [f"`{numbers['result']}`" for numbers in results.values()])
        print(f"### {label}\n\n{stats.markdown_table(['metric'] + list(results), rows)}\n")
    if args.gate:
        rows = []
        for label, results in groups:
            if args.gate not in results:
                continue
            baseline = next(iter(results.values()))
            for clause, change, met in gate(baseline, results[args.gate]):
                rows.append([label, clause, f"{change:+.1%}", "met" if met else "not met"])
        verdict = "passes" if rows and all(row[3] == "met" for row in rows) else "fails"
        print(f"### The gate: {args.gate} against each group's first result\n\n{stats.markdown_table(['', 'clause', 'measured', ''], rows)}\n")
        print(f"The gate {verdict}.\n")
    if target:
        runs = "/".join(map(str, sorted({numbers["runs"] for _, results in groups for numbers in results.values()})))
        subtitle = (
            f"Continuous batching, one slot per client; median of {runs} runs, by-length columns pool all runs, the pause is "
            "the longest of all runs; percentages are against the block's first row"
        )
        target.write_text(chart_svg(args.title, subtitle, groups, [*CHART, PAUSE_CHART]))
        print(f"wrote {target}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark the shared KV buffer with and without chunked prefill.")
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="one result against a server started for it")
    run.add_argument("--clients", type=int, choices=sorted(SCENARIOS), required=True)
    run.add_argument("--layout", choices=["streams", "unified"], required=True, help="SLM_KV_UNIFIED off or on")
    run.add_argument("--chunk", type=int, required=True, help="SLM_PREFILL_CHUNK of the server")
    run.add_argument("--out", required=True, help="result name under bench/results/")
    run.add_argument("--runs", type=int, default=3)
    run.add_argument("--wait-minutes", type=float, default=60, help="how long to wait for a quiet machine before giving up")
    run.add_argument("--server-log", required=True, help="where the server's whole output goes (outside the repository)")
    rep = sub.add_parser("report", help="tables, the gate and the chart for results already measured")
    rep.add_argument("--group", nargs="+", action="append", required=True, metavar="LABEL_OR_NAME=RESULT")
    rep.add_argument("--gate", help="the name, within each group, of the result the gate is about")
    rep.add_argument("--out", help="name of the chart under bench/results/ (<out>.svg)")
    rep.add_argument("--title", default="Chunked prefill with a KV stream per sequence and with one shared KV buffer")
    args = ap.parse_args()
    return asyncio.run(measure(args)) if args.command == "run" else report(args)


if __name__ == "__main__":
    sys.exit(main())
