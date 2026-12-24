"""Chunked prefill under load: bench.loadgen's workload against continuous servers with different SLM_PREFILL_CHUNK.

    python -m bench.chunked_prefill run --clients 8 --chunk 256 --out chunked_c8_chunk256
    python -m bench.chunked_prefill report --out chunked_prefill \
        --group "8 clients (baseline_mix)" 0=chunked_c8_chunk0 128=chunked_c8_chunk128 ... \
        --group "16 clients (baseline_mix_c16)" 0=chunked_c16_chunk0 ...

`run` produces one result as bench.loadgen does, with the same functions and
the same files (bench/results/<out>.md, .json and charts), against a server it
starts for this result and stops afterwards: SLM_SCHEDULER=continuous, one
slot per client. What it adds is the waiting. Before the server starts and
before each run it checks that the machine is on AC power with Low Power Mode
off, and waits until no pytest, uvicorn or "python -m server" process is
running anywhere but under this server and the GPU is idle. It refuses to
start on a tree with uncommitted changes, so that the commit in the report is
the code that ran. While a run is on, it keeps looking for such processes and
says in <out>.server.log what it saw; that file also keeps the engine's log
lines (admissions, and at shutdown the cost of its decode steps).

`report` prints one markdown table per group and writes
bench/results/<out>.svg. Headline numbers are per-metric medians over a
result's runs; rows by max_tokens pool the requests of all runs, as in the
loadgen reports.

`logs` adds up what the engines logged at shutdown, over each server's life:
its plain decode steps, its steps that carried a prompt chunk, and the prompts
it decoded whole.
"""

import argparse
import asyncio
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from html import escape
from pathlib import Path

import httpx

from . import stats
from .loadgen import RESULTS_DIR, Scenario, build_charts, environment, report_markdown, run_once, server_identity, write_json

REPO = Path(__file__).resolve().parent.parent
SCENARIOS = {8: "baseline_mix.json", 16: "baseline_mix_c16.json"}
BASE_URL = "http://127.0.0.1:8000"
BUSY = re.compile(r"pytest|uvicorn|python\S* -m server")
GPU_IDLE_PERCENT = 10  # the idle desktop read 0 to 5 while this was written


def stop(message: str) -> None:
    """A precondition failed. Exit status 3; 1 is for a result that was measured and has errors."""
    print(message, file=sys.stderr)
    sys.exit(3)


def _out(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True, cwd=REPO).stdout


def others(own: int | None = None) -> list[str]:
    """pytest, uvicorn and "python -m server" processes, except the server with pid `own`."""
    found = []
    for line in _out("ps", "-axo", "pid=,command=").splitlines():
        pid, _, command = line.strip().partition(" ")
        if BUSY.search(command) and int(pid) not in (own, os.getpid()):
            cwd = [row[1:] for row in _out("lsof", "-a", "-p", pid, "-d", "cwd", "-Fn").splitlines() if row.startswith("n")]
            found.append(f"{pid} in {cwd[0] if cwd else '?'}: {command[:120]}")
    return found


def gpu_percent() -> int:
    busy = re.findall(r'"Device Utilization %"=(\d+)', _out("ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"))
    return max(map(int, busy), default=0)


def wait_until_quiet(own: int | None, limit_s: float, say) -> list[int]:
    """Returns three GPU readings, a second apart, taken once nothing else is running. Exits if the
    machine is not on AC power, or does not become quiet within limit_s."""
    deadline = time.monotonic() + limit_s
    while True:
        if "AC Power" not in _out("pmset", "-g", "batt"):
            stop("not on AC power: not measuring")
        if not re.search(r"lowpowermode\s+0", _out("pmset", "-g")):
            stop("Low Power Mode is on: not measuring")
        running = others(own)
        gpu = []
        if not running:
            for _ in range(3):
                gpu.append(gpu_percent())
                time.sleep(1)
            if max(gpu) <= GPU_IDLE_PERCENT and not others(own):
                return gpu
        if time.monotonic() > deadline:
            stop(f"not quiet after {limit_s / 60:.0f} minutes ({running or f'GPU {gpu}% busy'}): not measuring")
        say(f"waiting: {'; '.join(running) if running else f'GPU {gpu}% busy'}")
        time.sleep(15)


async def measure(args: argparse.Namespace) -> int:
    scenario = Scenario.load(REPO / "bench" / "scenarios" / SCENARIOS[args.clients])
    targets = [RESULTS_DIR / f"{args.out}{suffix}" for suffix in (".md", ".json", ".server.log")]
    if existing := [str(p) for p in targets if p.exists()]:
        stop(f"refusing to overwrite {', '.join(existing)}: results are append-only")
    if dirty := _out("git", "status", "--porcelain"):
        stop(f"uncommitted changes, not measuring:\n{dirty}")
    if "Phase 5.5 (chunked prefill): predictions" not in (REPO / "NOTES.md").read_text():
        stop("no prediction in NOTES.md: not measuring")

    notes = []

    def say(text: str) -> None:
        notes.append(f"{time.strftime('%H:%M:%S')} {text}")
        print(notes[-1], flush=True)

    gpu = wait_until_quiet(None, args.wait_minutes * 60, say)
    say(f"quiet before the server starts, GPU {gpu}% busy")
    env = {
        **os.environ,
        "SLM_SCHEDULER": "continuous",
        "SLM_MAX_SEQS": str(args.clients),
        "SLM_PREFILL_CHUNK": str(args.chunk),
        "SLM_PREFIX_CACHE": "0",  # off when these results were measured
    }
    log_path = Path(args.server_log)
    with log_path.open("w") as log:
        server = subprocess.Popen([sys.executable, "-m", "server"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    seen: set[str] = set()
    running = threading.Event()

    def watch() -> None:
        while server.poll() is None:
            if running.is_set():
                for process in others(server.pid):
                    if process not in seen:
                        seen.add(process)
                        say(f"during a run: {process}")
            time.sleep(5)

    threading.Thread(target=watch, daemon=True).start()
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
            note = (
                f"Phase 5.5, chunked prefill: SLM_SCHEDULER=continuous SLM_MAX_SEQS={args.clients} "
                f"SLM_PREFILL_CHUNK={args.chunk}, server started fresh for this result. AC power, Low Power Mode off, "
                f"no pytest, uvicorn or other server process before each run; GPU busy before the server started: "
                f"{'/'.join(map(str, gpu))}%."
            )
            meta = {
                **environment(),
                "base_url": BASE_URL,
                "model": model,
                "engine": metrics["engine"],
                "server": server_identity(metrics),
                "note": note,
            }
            # On disk as each run finishes: a later failure, or a mistake in the report, must not cost a measurement.
            raw = {"meta": meta, "scenario": asdict(scenario), "status": "running", "runs": []}
            runs = raw["runs"]
            for i in range(args.runs):
                gpu = wait_until_quiet(server.pid, args.wait_minutes * 60, say)
                say(f"run {i + 1}/{args.runs}: quiet, GPU {gpu}% busy")
                running.set()
                runs.append(await run_once(client, model, scenario))
                running.clear()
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
    return 1 if seen or any(s["errors"] for s in summaries) else 0


# --- report ---

ROWS = [
    ("Aggregate throughput (tok/s)", "throughput_tok_s", "{:.1f}"),
    ("TTFT p50 (s)", "ttft_s_p50", "{:.2f}"),
    ("TTFT mean (s)", "ttft_s_mean", "{:.2f}"),
    ("TTFT p99 (s)", "ttft_s_p99", "{:.2f}"),
    ("Latency p50 (s)", "latency_s_p50", "{:.2f}"),
    ("Latency p99 (s)", "latency_s_p99", "{:.2f}"),
    ("Short requests (max_tokens 32): TTFT p50 (s)", "ttft_s_p50_32", "{:.2f}"),
    ("Short requests: latency p50 (s)", "latency_s_p50_32", "{:.2f}"),
    ("Short requests: latency p99 (s)", "latency_s_p99_32", "{:.2f}"),
    ("128-token requests: latency p50 (s)", "latency_s_p50_128", "{:.2f}"),
    ("256-token requests: TTFT p50 (s)", "ttft_s_p50_256", "{:.2f}"),
    ("256-token requests: latency p50 (s)", "latency_s_p50_256", "{:.2f}"),
    ("256-token requests: latency p99 (s)", "latency_s_p99_256", "{:.2f}"),
    ("Per-request decode tok/s, p50", "decode_tok_s_p50", "{:.1f}"),
    ("Wall time of a run (s)", "wall_s", "{:.1f}"),
    ("Errors", "errors", "{:.0f}"),
]
CHART = [
    ("Aggregate throughput", "tok/s, higher is better", "throughput_tok_s", "{:.1f}"),
    ("Time to first token, p50", "seconds, lower is better", "ttft_s_p50", "{:.2f} s"),
    ("Short requests: p99 latency", "seconds, lower is better", "latency_s_p99_32", "{:.1f} s"),
    ("256-token requests: p50 latency", "seconds, lower is better", "latency_s_p50_256", "{:.1f} s"),
]


def load(name: str) -> dict:
    raw = json.loads((RESULTS_DIR / f"{name}.json").read_text())
    summaries = [run["summary"] for run in raw["runs"]]
    numbers = stats.median_summary(summaries)
    pooled = [r for run in raw["runs"] for r in run["requests"]]
    numbers["ttft_s_mean"] = statistics.median(statistics.fmean(r["ttft_s"] for r in run["requests"]) for run in raw["runs"])
    for row in stats.breakdown(pooled, "max_tokens"):
        for key in ("ttft_s_p50", "latency_s_p50", "latency_s_p99"):
            numbers[f"{key}_{row['max_tokens']}"] = row[key]
    numbers.update(runs=len(summaries), result=name, per_run=[s["throughput_tok_s"] for s in summaries], meta=raw["meta"])
    return numbers


def chart_svg(title: str, subtitle: str, groups: list[tuple[str, dict[str, dict]]], columns: list[tuple] | None = None) -> str:
    """Small multiples: a column of horizontal bars per metric, a block per group, a row per chunk size.
    One hue: the rows are named at the left and every bar carries its value, and from the second row
    of a block on its difference from the block's first row. A metric keeps one scale down the blocks.
    `columns` are the metrics in the form of CHART's entries; CHART itself if none are given."""
    columns = columns or CHART
    text, secondary, grid, series = "#191919", "#666666", "#e3e3e3", "#257de0"
    label_w, col_w, bar_max, band, thick, r = 160, 212, 104, 24, 14, 4
    rows_n = max(len(results) for _, results in groups)
    width = 16 + label_w + col_w * len(columns) + 8
    head = 100
    block_h = 24 + band * rows_n + 16
    height = head + block_h * len(groups) + 4
    tops = [max(numbers[key] for _, results in groups for numbers in results.values()) for _, _, key, _ in columns]
    body = []
    for c, (header, note, _, _) in enumerate(columns):
        x0 = 16 + label_w + col_w * c
        body += [
            f'<text x="{x0}" y="72" font-size="12" font-weight="600" fill="{text}">{escape(header)}</text>',
            f'<text x="{x0}" y="88" font-size="11" fill="{secondary}">{escape(note)}</text>',
        ]
    for b, (label, results) in enumerate(groups):
        y_block = head + block_h * b
        y_rows = y_block + 24
        bottom = y_rows + band * len(results) + 2
        body.append(f'<text x="16" y="{y_block + 12}" font-size="12" font-weight="600" fill="{text}">{escape(label)}</text>')
        for s, name in enumerate(results):
            body.append(f'<text x="28" y="{y_rows + band * s + band / 2 + 4}" font-size="12" fill="{text}">{escape(name)}</text>')
        for c, (_, _, key, value_fmt) in enumerate(columns):
            x0 = 16 + label_w + col_w * c
            body.append(f'<line x1="{x0}" y1="{y_rows - 2}" x2="{x0}" y2="{bottom}" stroke="{grid}" stroke-width="1"/>')
            first = next(iter(results.values()))[key]
            for s, numbers in enumerate(results.values()):
                y = y_rows + band * s + (band - thick) / 2
                w = max(numbers[key] / tops[c] * bar_max, r)
                delta = numbers[key] / first - 1
                # The repeats differ from the first row by a fraction of a percent, which +0% would hide.
                percent = "0.0%" if abs(delta) < 0.0005 else f"{delta:+.1%}" if abs(delta) < 0.00995 else f"{delta:+.0%}"
                change = f'<tspan dx="8" fill="{secondary}">{percent}</tspan>' if s else ""
                body += [
                    f'<path d="M{x0},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{thick - 2 * r} '
                    f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{series}"/>',
                    f'<text x="{x0 + w + 6:.1f}" y="{y + thick / 2 + 4}" font-size="12" fill="{text}">'
                    f"{value_fmt.format(numbers[key])}{change}</text>",
                ]
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f"font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" role=\"img\" aria-label=\"{escape(title, quote=True)}\">",
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<text x="16" y="26" font-size="14" font-weight="600" fill="{text}">{escape(title)}</text>',
            f'<text x="16" y="44" font-size="12" fill="{secondary}">{escape(subtitle)}</text>',
            *body,
            "</svg>",
        ]
    ) + "\n"


def report(args: argparse.Namespace) -> int:
    target = args.out and RESULTS_DIR / f"{args.out}.svg"
    if target and target.exists():
        sys.exit(f"refusing to overwrite {target}: results are append-only")
    groups = []
    for label, *pairs in args.group:
        results = {name: load(result) for name, result in (pair.split("=", 1) for pair in pairs)}
        groups.append((label, results))
        rows = [[text] + [fmt.format(numbers[key]) for numbers in results.values()] for text, key, fmt in ROWS]
        rows.append(["tok/s per run"] + [", ".join(f"{v:.2f}" for v in numbers["per_run"]) for numbers in results.values()])
        rows.append(["started, commit"] + [f"{n['meta']['date'][11:16]}, {n['meta']['commit']}" for n in results.values()])
        rows.append(["result"] + [f"`{numbers['result']}`" for numbers in results.values()])
        print(f"### {label}\n\n{stats.markdown_table(['metric'] + list(results), rows)}\n")
    if target:
        runs = "/".join(map(str, sorted({numbers["runs"] for _, results in groups for numbers in results.values()})))
        subtitle = (
            f"Continuous batching, one slot per client; median of {runs} runs, by-length columns pool all runs; "
            "percentages are against the block's first row"
        )
        target.write_text(chart_svg(args.title, subtitle, [(label, results) for label, results in groups]))
        print(f"wrote {target}")
    return 0


PLAIN = re.compile(r"decode steps of (\d+) sequences: (\d+), mean ([\d.]+) ms")
WHOLE = re.compile(r"prefill: (\d+) prompt tokens in ([\d.]+) s")
CHUNK = re.compile(r"steps with a prompt chunk and (\d+) tokens out: (\d+), mean ([\d.]+) ms, (\d+) prompt tokens")


def engine_totals(name: str) -> dict:
    text = (RESULTS_DIR / f"{name}.server.log").read_text()
    plain = {int(n): (int(steps), float(ms)) for n, steps, ms in PLAIN.findall(text)}
    chunk = {int(n): (int(steps), float(ms), int(tokens)) for n, steps, ms, tokens in CHUNK.findall(text)}
    whole = WHOLE.search(text)
    return {
        "plain": plain,
        "chunk": chunk,
        "plain_steps": sum(steps for steps, _ in plain.values()),
        "plain_tokens": sum(n * steps for n, (steps, _) in plain.items()),
        "plain_s": sum(steps * ms for steps, ms in plain.values()) / 1000,
        "chunk_steps": sum(steps for steps, _, _ in chunk.values()),
        "chunk_tokens": sum(n * steps for n, (steps, _, _) in chunk.items()),
        "chunk_prompt_tokens": sum(tokens for _, _, tokens in chunk.values()),
        "chunk_s": sum(steps * ms for steps, ms, _ in chunk.values()) / 1000,
        "whole_prompt_tokens": int(whole[1]),
        "whole_s": float(whole[2]),
    }


def logs(args: argparse.Namespace) -> int:
    header = [
        "result",
        "plain steps",
        "tokens out",
        "time (s)",
        "steps with a chunk",
        "tokens out",
        "prompt tokens",
        "time (s)",
        "prompts decoded whole: tokens",
        "time (s)",
        "engine time (s)",
    ]
    rows, every = [], {}
    for name in args.results:
        t = every[name] = engine_totals(name)
        rows.append(
            [
                f"`{name}`",
                f"{t['plain_steps']:,}",
                f"{t['plain_tokens']:,}",
                f"{t['plain_s']:.1f}",
                f"{t['chunk_steps']:,}",
                f"{t['chunk_tokens']:,}",
                f"{t['chunk_prompt_tokens']:,}",
                f"{t['chunk_s']:.1f}",
                f"{t['whole_prompt_tokens']:,}",
                f"{t['whole_s']:.1f}",
                f"{t['plain_s'] + t['chunk_s'] + t['whole_s']:.1f}",
            ]
        )
    print(stats.markdown_table(header, rows))
    sizes = sorted({n for t in every.values() for n in (*t["plain"], *t["chunk"])})
    print("\nMean step (ms) by the number of requests that got a token from it: plain / with a prompt chunk (prompt tokens per such step)\n")
    rows = []
    for name, t in every.items():
        cells = []
        for n in sizes:
            plain = f"{t['plain'][n][1]:.0f}" if n in t["plain"] else "-"
            chunk = f"{t['chunk'][n][1]:.0f} ({t['chunk'][n][2] / t['chunk'][n][0]:.0f})" if n in t["chunk"] else "-"
            cells.append(f"{plain} / {chunk}")
        rows.append([f"`{name}`", *cells])
    print(stats.markdown_table(["result", *map(str, sizes)], rows))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark chunked prefill: one loadgen result per server, and the comparison.")
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="one result against a server started for it")
    run.add_argument("--clients", type=int, choices=sorted(SCENARIOS), required=True)
    run.add_argument("--chunk", type=int, required=True, help="SLM_PREFILL_CHUNK of the server")
    run.add_argument("--out", required=True, help="result name under bench/results/")
    run.add_argument("--runs", type=int, default=3)
    run.add_argument("--wait-minutes", type=float, default=60, help="how long to wait for a quiet machine before giving up")
    run.add_argument("--server-log", required=True, help="where the server's whole output goes (outside the repository)")
    rep = sub.add_parser("report", help="tables and the chart for results already measured")
    rep.add_argument("--group", nargs="+", action="append", required=True, metavar="LABEL_OR_NAME=RESULT")
    rep.add_argument("--out", help="name of the chart under bench/results/ (<out>.svg)")
    rep.add_argument("--title", default="Chunked prefill: prompt tokens per decode step beside the running requests")
    sub.add_parser("logs", help="what the engines of these results logged").add_argument("results", nargs="+")
    args = ap.parse_args()
    return asyncio.run(measure(args)) if args.command == "run" else report(args) if args.command == "report" else logs(args)


if __name__ == "__main__":
    sys.exit(main())
