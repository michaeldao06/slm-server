"""What the KV layout costs continuous batching, with the standard scenario's requests.

    python -m bench.kv_layout --out kv_layout --note "..."
    python -m bench.kv_layout --seqs 8 16 --rounds 3 --steps 16 --replay 48

Phase 5 has to choose how sequences live in the llama.cpp context.

Per-sequence KV streams (kv_unified off): llama.cpp computes sequences in one
pass over the model only while their seq ids are consecutive, and slots free
up out of order, so a hole in the ids splits the step into several passes.
Keeping the ids consecutive means moving a running sequence into the hole
with llama_memory_seq_cp(), which copies a whole stream at the next
llama_decode().

One shared buffer (kv_unified on): any set of sequences is one pass, but
every token attends over a buffer that holds everyone's cells.

For each number of sequences N and each layout, this loads the configured
model into a context of N sequences and measures two things.

Arrangements, in every round:

1. fills seq ids 0..N-1 with the first N prompts of baseline_mix and times
   decode steps of all N                                         ("full")
2. retires one sequence in the middle                            ("one hole")
3. retires every third sequence, as when the short requests of a batch have
   finished                                                      ("a third gone")
4. per-sequence streams only: moves the survivors onto consecutive ids,
   times the step that carries the copies, then the steps after  ("compacted")
5. prefills one long prompt into a free id while the others stay ("joiner")
6. fills the remaining free ids again                            ("refilled")

The replay, once: the first --replay measured requests of baseline_mix, run
the way continuous batching runs them for N clients in a closed loop. A
request that has produced its max_tokens is retired at the next step, and its
client's next request is admitted one step after that, as happens when there
are as many clients as sequences: the new request reaches the server while
the step with the gap is being decoded. Three policies:

- "slot ids": per-sequence streams, a new request takes the lowest free id,
  so every retirement but the highest id's leaves a gap for one step
- "consecutive ids": per-sequence streams, and the sequence with the highest
  id is moved into every gap that no new request fills in the same step
- "shared buffer": kv_unified, a new request takes the lowest free id

The arrangements isolate what a gap and a move cost. The replay adds what
they leave out: how often each happens under the standard workload, and what
a shared buffer costs once the cells of many sequences interleave in it.

A decode step is one llama_decode() of one token per active sequence plus an
argmax over each one's logits; sampling is greedy and a request always runs
to its max_tokens. Results go to bench/results/<out>.md and .json; existing
result files are never overwritten.
"""

import argparse
import json
import statistics
import sys
import time
from collections import deque
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from server.config import Config
from server.engine import BatchedLlama

from . import stats
from .batch_sweep import battery_percent
from .loadgen import RESULTS_DIR, Scenario, environment, plan

SCENARIO = Path(__file__).parent / "scenarios" / "baseline_mix.json"
ARRANGEMENTS = ("full", "one hole", "a third gone", "compacted", "with the joiner", "refilled")
# Replay policies: name -> (kv_unified, close gaps by moving)
POLICIES = {"slot ids": (False, False), "consecutive ids": (False, True), "shared buffer": (True, False)}


def passes(ids: list[int]) -> list[int]:
    """Sizes of the runs of consecutive ids: the passes per-sequence streams need."""
    runs: list[int] = []
    previous = None
    for seq in sorted(ids):
        if previous is not None and seq == previous + 1:
            runs[-1] += 1
        else:
            runs.append(1)
        previous = seq
    return runs


def prefill(llm: BatchedLlama, seq: int, prompt: list[int], last: dict[int, int]) -> float:
    start = time.perf_counter()
    last[seq] = int(llm.decode({seq: prompt})[seq].argmax())
    return time.perf_counter() - start


def decode_steps(llm: BatchedLlama, last: dict[int, int], steps: int) -> list[float]:
    """Seconds of each of `steps` decode steps over the sequences in `last`."""
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        rows = llm.decode({seq: [token] for seq, token in last.items()})
        for seq in last:
            last[seq] = int(rows[seq].argmax())
        times.append(time.perf_counter() - start)
    return times


def one_round(llm: BatchedLlama, prompts: list[list[int]], joiner: list[int], steps: int) -> dict:
    n = llm.n_seq_max
    for seq in range(n):
        llm.clear(seq)
    last: dict[int, int] = {}
    out: dict = {"steps": {}, "active": {}, "passes": {}}

    def measure(name: str) -> None:
        ids = sorted(last)
        ordered = {seq: last[seq] for seq in ids}
        out["steps"][name] = decode_steps(llm, ordered, steps)
        last.update(ordered)
        out["active"][name] = len(ids)
        out["passes"][name] = [len(ids)] if llm.kv_unified else passes(ids)

    fill_s = sum(prefill(llm, seq, prompt, last) for seq, prompt in enumerate(prompts))
    out["fill_tok_s"] = sum(len(p) for p in prompts) / fill_s
    measure("full")

    gone = list(range(1, n, 3))
    hole = gone[len(gone) // 2]
    llm.clear(hole)
    del last[hole]
    measure("one hole")

    for seq in gone:
        if seq != hole:
            llm.clear(seq)
            del last[seq]
    measure("a third gone")

    free = sorted(gone)
    if not llm.kv_unified:
        moves = 0
        while free[0] < max(last):
            src = max(last)
            dst = free.pop(0)
            llm.move(src, dst)
            last[dst] = last.pop(src)
            free.append(src)
            free.sort()
            moves += 1
        ordered = {seq: last[seq] for seq in sorted(last)}
        out["moves"] = moves
        out["move_step_s"] = decode_steps(llm, ordered, 1)[0]  # this llama_decode() carries the copies
        last.update(ordered)
        measure("compacted")

    seq = free.pop(0)
    out["joiner_tok_s"] = len(joiner) / prefill(llm, seq, joiner, last)
    measure("with the joiner")

    for seq, prompt in zip(free, (prompts[i] for i in gone)):
        prefill(llm, seq, prompt, last)
    measure("refilled")
    return out


def replay(llm: BatchedLlama, requests: list[tuple[list[int], int]], compact: bool) -> dict:
    """Run (prompt tokens, max_tokens) requests as continuous batching would for
    as many closed-loop clients as the context has sequences. With `compact`,
    gaps in the seq ids are closed by moving the highest id down."""
    n = llm.n_seq_max
    for seq in range(n):
        llm.clear(seq)
    waiting = deque(requests)
    arrivals = deque([0] * n)  # the steps from which a client's next request can be admitted
    running: dict[int, list[int]] = {}  # seq id -> [last token, tokens still to come]
    steps = []  # per decode step: [sequences, passes, seconds, moves it carried]
    prefill_tokens = moves = 0
    prefill_s = 0.0
    step = 0
    while running or waiting:
        for seq in [seq for seq, (_, left) in running.items() if left == 0]:
            llm.clear(seq)
            del running[seq]
            arrivals.append(step + 1)
        admitted = set()
        carried = 0  # moves whose copies the next llama_decode() makes
        while waiting and arrivals and arrivals[0] <= step:
            arrivals.popleft()
            prompt, max_new = waiting.popleft()
            seq = min(set(range(n)) - set(running))
            started = time.perf_counter()
            token = int(llm.decode({seq: prompt})[seq].argmax())
            prefill_s += time.perf_counter() - started
            prefill_tokens += len(prompt)
            running[seq] = [token, max_new - 1]
            admitted.add(seq)
        if compact:
            while running and (gaps := sorted(set(range(max(running))) - set(running))):
                top = max(running)
                llm.move(top, gaps[0])
                running[gaps[0]] = running.pop(top)
                carried += 1
        feed = {seq: [running[seq][0]] for seq in sorted(running) if seq not in admitted}
        if feed:
            started = time.perf_counter()
            rows = llm.decode(feed)
            for seq in feed:
                running[seq][0] = int(rows[seq].argmax())
                running[seq][1] -= 1
            seconds = time.perf_counter() - started
            steps.append([len(feed), [len(feed)] if llm.kv_unified else passes(list(feed)), seconds, carried])
            moves += carried
        step += 1
    return {
        "requests": len(requests),
        "output_tokens": sum(max_new for _, max_new in requests),
        "prefill_tokens": prefill_tokens,
        "prefill_s": prefill_s,
        "moves": moves,
        "steps": steps,
    }


def summarize_replay(run: dict) -> dict:
    steps = run["steps"]
    decode_s = sum(seconds for _, _, seconds, _ in steps)
    plain: dict[int, list[float]] = {}  # sequences -> seconds of the one-pass steps that carried no move
    for n, in_passes, seconds, carried in steps:
        if len(in_passes) == 1 and not carried:
            plain.setdefault(n, []).append(seconds)
    by_running = {}
    for n in sorted({n for n, _, _, _ in steps}):
        seconds = [s for m, _, s, _ in steps if m == n]
        by_running[n] = {"steps": len(seconds), "step_ms": statistics.median(seconds) * 1000}
    split = [s for _, in_passes, s, _ in steps if len(in_passes) > 1]
    # What a move adds: the steps that carried moves against one-pass steps of as many sequences without any.
    moved = [(s - statistics.median(plain[n]), carried) for n, _, s, carried in steps if carried and n in plain]
    return {
        "requests": run["requests"],
        "output_tokens": run["output_tokens"],
        "total_s": run["prefill_s"] + decode_s,
        "tok_s": run["output_tokens"] / (run["prefill_s"] + decode_s),
        "prefill_tok_s": run["prefill_tokens"] / run["prefill_s"],
        "prefill_s": run["prefill_s"],
        "decode_s": decode_s,
        "decode_steps": len(steps),
        "step_ms_mean": decode_s / len(steps) * 1000,
        "split_steps": len(split),
        "split_step_ms_mean": statistics.mean(split) * 1000 if split else None,
        "moves": run["moves"],
        "ms_per_move": sum(extra for extra, _ in moved) / sum(carried for _, carried in moved) * 1000 if moved else None,
        "by_running": by_running,
    }


def summarize(rounds: list[dict]) -> dict:
    """Medians over the rounds of each round's median step."""
    summary: dict = {"arrangements": {}}
    for name in ARRANGEMENTS:
        if name not in rounds[0]["steps"]:
            continue
        medians = [statistics.median(r["steps"][name]) * 1000 for r in rounds]
        active = rounds[0]["active"][name]
        step_ms = statistics.median(medians)
        summary["arrangements"][name] = {
            "active": active,
            "passes": rounds[0]["passes"][name],
            "step_ms": step_ms,
            "step_ms_min": min(medians),
            "step_ms_max": max(medians),
            "tok_s": active / step_ms * 1000,
        }
    summary["fill_tok_s"] = statistics.median(r["fill_tok_s"] for r in rounds)
    summary["joiner_tok_s"] = statistics.median(r["joiner_tok_s"] for r in rounds)
    if "moves" in rounds[0]:
        compacted = summary["arrangements"]["compacted"]["step_ms"]
        summary["moves"] = rounds[0]["moves"]
        summary["move_step_ms"] = statistics.median(r["move_step_s"] for r in rounds) * 1000
        summary["ms_per_move"] = (summary["move_step_ms"] - compacted) / rounds[0]["moves"]
    return summary


def report_markdown(title: str, meta: dict, results: list[dict], note: str) -> str:
    lines = [f"# KV layout: {title}", ""]
    if note:
        lines += [note, ""]
    lines += [
        f"- Date: {meta['date']}",
        f"- Model `{meta['model']}`, flash_attn {str(meta['flash_attn']).lower()}, a context of N sequences x "
        f"{meta['n_ctx_seq']} cells in either layout",
        f"- Machine: {meta['platform']}, Python {meta['python']}, power: {meta['power']}, battery "
        f"{meta['battery_start']}% at the start and {meta['battery_end']}% at the end",
        f"- Commit: {meta['commit']}",
        f"- Prompts: the first N measured requests of `{meta['scenario']}` (seed {meta['seed']}), "
        f"{meta['prompt_tokens_min']}-{meta['prompt_tokens_max']} tokens; the joiner is {meta['joiner_tokens']} tokens",
        f"- Arrangements: {meta['rounds']} rounds per context; every number is the median over the rounds of the "
        f"median of {meta['steps']} decode steps, greedy",
        f"- Replay: the first {meta['replay']} measured requests, once per policy",
        "",
    ]
    if meta["rounds"]:
        lines += arrangement_tables(results)
    if meta["replay"]:
        lines += replay_tables(results)
    lines += [
        "## Method",
        "",
        "- `passes` is how many sequences each pass over the model computes: with per-sequence streams, one pass per "
        "run of consecutive seq ids; with the shared buffer, always one.",
        "- `fill tok/s` is prefilling the N prompts one after another into an empty context; `joiner tok/s` is "
        "prefilling one long prompt while the other sequences keep their cells.",
        "- A move is `llama_memory_seq_cp()` to the free id, then dropping the old id. Among the arrangements, "
        "`ms per move` is the step that carries the copies minus a compacted step, divided by the number of moves. "
        "In the replay it is what the steps that carried moves took beyond the median one-pass step of as many "
        "sequences without a move, per move.",
        "- Replay `tok/s` is the requests' output tokens over prefill time plus decode step time. The first token of "
        "a request comes out of its prefill, so a request of max_tokens M takes part in M - 1 decode steps.",
        "- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers.",
        "",
    ]
    return "\n".join(lines)


def replay_tables(results: list[dict]) -> list[str]:
    def optional(value, fmt: str) -> str:
        return "" if value is None else fmt.format(value)

    rows, by_running = [], []
    for result in results:
        for policy, replayed in result["replays"].items():
            r = replayed["summary"]
            rows.append(
                [
                    str(result["n_seqs"]),
                    policy,
                    f"{r['tok_s']:.1f}",
                    f"{r['total_s']:.1f}",
                    f"{r['prefill_s']:.1f}",
                    f"{r['prefill_tok_s']:.0f}",
                    f"{r['decode_s']:.1f}",
                    str(r["decode_steps"]),
                    f"{r['step_ms_mean']:.1f}",
                    str(r["split_steps"]),
                    optional(r["split_step_ms_mean"], "{:.1f}"),
                    str(r["moves"]),
                    optional(r["ms_per_move"], "{:.1f}"),
                ]
            )
            for running, at in r["by_running"].items():
                if at["steps"] >= 0.03 * r["decode_steps"]:
                    by_running.append([str(result["n_seqs"]), policy, str(running), str(at["steps"]), f"{at['step_ms']:.1f}"])
    header = ["N", "policy", "tok/s", "total (s)", "prefill (s)", "prefill tok/s", "decode (s)", "decode steps"]
    header += ["mean step (ms)", "steps in several passes", "their mean (ms)", "moves", "ms per move"]
    return [
        "## Replay of the standard workload",
        "",
        stats.markdown_table(header, rows),
        "",
        "Median step time by the number of sequences in the step (counts that make up at least 3% of a replay's steps):",
        "",
        stats.markdown_table(["N", "policy", "sequences", "steps", "median step (ms)"], by_running),
        "",
    ]


def arrangement_tables(results: list[dict]) -> list[str]:
    lines = ["## Decode step time by arrangement", ""]
    rows = []
    for result in results:
        for name, a in result["summary"]["arrangements"].items():
            rows.append(
                [
                    str(result["n_seqs"]),
                    result["layout"],
                    name,
                    str(a["active"]),
                    " + ".join(map(str, a["passes"])),
                    f"{a['step_ms']:.1f}",
                    f"{a['step_ms_min']:.1f}-{a['step_ms_max']:.1f}",
                    f"{a['step_ms'] / a['active']:.1f}",
                    f"{a['tok_s']:.1f}",
                ]
            )
    lines.append(
        stats.markdown_table(
            ["N", "layout", "arrangement", "active", "passes", "step (ms)", "rounds (ms)", "ms per sequence", "tok/s"],
            rows,
        )
    )
    lines += ["", "## Prefill and moves", ""]
    rows = []
    for result in results:
        s = result["summary"]
        rows.append(
            [
                str(result["n_seqs"]),
                result["layout"],
                f"{s['fill_tok_s']:.0f}",
                f"{s['joiner_tok_s']:.0f}",
                str(s["moves"]) if "moves" in s else "",
                f"{s['move_step_ms']:.1f}" if "moves" in s else "",
                f"{s['ms_per_move']:.1f}" if "moves" in s else "",
            ]
        )
    lines.append(
        stats.markdown_table(
            ["N", "layout", "fill tok/s", "joiner tok/s", "moves", "step with the moves (ms)", "ms per move"], rows
        )
    )
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="Decode step time by KV layout and seq-id arrangement.")
    ap.add_argument("--seqs", type=int, nargs="+", default=[8, 16], help="sequences in the context")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=16, help="decode steps timed per arrangement")
    ap.add_argument("--replay", type=int, default=48, help="requests of the scenario to replay per policy; 0 for none")
    ap.add_argument("--out", help="name of the result files in bench/results/")
    ap.add_argument("--note", default="", help="free text for the report")
    args = ap.parse_args()

    out = args.out and RESULTS_DIR / args.out
    if out:
        existing = [str(p) for p in (out.with_suffix(".md"), out.with_suffix(".json")) if p.exists()]
        if existing:
            print(f"refusing to overwrite {', '.join(existing)}", file=sys.stderr)
            return 1

    config = Config.from_env()
    scenario = Scenario.load(SCENARIO)
    planned = plan(scenario)[1]
    battery_start = battery_percent()
    results = []
    meta: dict = {}
    for n_seqs in args.seqs:
        for unified in (False, True):
            llm = BatchedLlama(replace(config, n_ctx=config.n_ctx * n_seqs), n_seqs, kv_unified=unified)
            llm.load()
            with closing(llm):
                tokenized = [llm.tokenize([{"role": "user", "content": r.prompt}]) for r in planned]
                prompts = tokenized[:n_seqs]
                joiner = max(tokenized[n_seqs:], key=len)
                layout = "shared buffer" if unified else "per-sequence streams"
                rounds = []
                for i in range(args.rounds):
                    rounds.append(one_round(llm, prompts, joiner, args.steps))
                    full = statistics.median(rounds[-1]["steps"]["full"]) * 1000
                    print(f"N {n_seqs:>2}  {layout:<21} round {i + 1}: full step {full:6.1f} ms", flush=True)
                requests = [(tokens, r.max_tokens) for tokens, r in zip(tokenized, planned)][: args.replay]
                replays = {}
                for policy, (policy_unified, compact) in POLICIES.items():
                    if requests and policy_unified == unified:
                        run = replay(llm, requests, compact)
                        replays[policy] = {"summary": summarize_replay(run), "run": run}
                        r = replays[policy]["summary"]
                        print(f"N {n_seqs:>2}  replay, {policy:<16} {r['tok_s']:6.1f} tok/s in {r['total_s']:.1f} s", flush=True)
                results.append(
                    {
                        "n_seqs": n_seqs,
                        "layout": layout,
                        "kv_unified": unified,
                        "summary": summarize(rounds) if rounds else None,
                        "rounds": rounds,
                        "replays": replays,
                    }
                )
                meta.update(
                    n_ctx_seq=config.n_ctx,
                    prompt_tokens_min=min(map(len, tokenized)),
                    prompt_tokens_max=max(map(len, tokenized)),
                    joiner_tokens=len(joiner),
                )
    meta.update(
        environment(),
        model=config.model_id,
        flash_attn=config.flash_attn,
        scenario=scenario.name,
        seed=scenario.seed,
        rounds=args.rounds,
        steps=args.steps,
        replay=args.replay,
        battery_start=battery_start,
        battery_end=battery_percent(),
    )
    report = report_markdown(args.out or "not saved", meta, results, args.note)
    print(report)
    if out:
        out.with_suffix(".md").write_text(report)
        out.with_suffix(".json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))
        print(f"wrote {out.with_suffix('.md')}, {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
