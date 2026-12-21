"""Is a decode step that also carries a prompt chunk one pass over the model, or two?

    python -m bench.kv_unified_step --out kv_unified_step --note "..."
    python -m bench.kv_unified_step --seqs 8 16 --chunks 32 128 512 --rounds 3

Phase 6 asks whether chunked prefill pays once all sequences share one KV
buffer (kv_unified). The claim to check: with a KV stream per sequence
llama.cpp computes a step of n decode tokens and a prompt chunk as two passes
(one token of every sequence, then the rest of the chunk), and with the
shared buffer as one, so that the decode tokens ride on the chunk.

For each number of sequences N and each layout this loads the configured
model into a context shaped like the server's (N x n_ctx cells, n_batch
512 + N) and fills N - 1 seq ids with the first prompts of baseline_mix: the
running requests. The last id is the joiner's, a long prompt of the same
scenario. Three things are then measured.

Timing, in every round and for every chunk size, on the joiner's first three
chunks:

1. apart: the chunk in a llama_decode() of its own, then a plain decode step
   of the N - 1 running sequences;
2. together: the same chunk and one token of every running sequence in one
   llama_decode(), as the engine sends a step with chunked prefill.

One pass shows as "together" costing little more than the chunk alone, two
passes as the chunk plus a decode step. "512-N+1" in --chunks stands for the
chunk that makes the whole step 512 tokens: the Metal matmul kernel works in
blocks of 32 tokens, so the chunk sizes come in pairs, one that fills its
last block together with the running tokens and one that spills into a
further block.

Passes, counted and not timed: a second context of the same shape is created
with llama.cpp's eval callback set, which the graph scheduler asks once per
graph node of every pass. A llama_decode() of a single token is one pass, so
its number of asks is the unit, and the same llama_decode()s as above are
counted in it. "unified, n_ubatch 512" is the shared buffer in a context
whose passes take 512 tokens, to show what the engine's larger n_ubatch is
for.

Seq ids: one running sequence is retired from the middle, steps are timed
with the gap, then the sequence with the highest id is moved into it as the
engine does, and the move, the step after it and the steps after that are
timed.

Greedy sampling; nothing is detokenized or streamed and there is no HTTP in
the path. Before it loads anything it requires AC power and waits until no
pytest, uvicorn or "python -m server" process is running and the GPU is
idle, as bench.chunked_prefill does. Results go to bench/results/<out>.md and
.json; existing result files are never overwritten.
"""

import argparse
import json
import statistics
import sys
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path

from server.config import Config
from server.engine import N_BATCH, BatchedLlama

from . import stats
from .batch_sweep import battery_percent
from .kv_unified import noticing, wait_until_still_quiet
from .loadgen import RESULTS_DIR, Scenario, environment, plan

SCENARIO = Path(__file__).parent / "scenarios" / "baseline_mix.json"
CHUNKS_PER_SIZE = 3
LAYOUTS = {"per-sequence streams": False, "shared buffer": True}


def step(llm, last: dict[int, int], extra: dict[int, list[int]] | None = None) -> float:
    """Seconds of one llama_decode() with a token of every sequence in `last`, plus `extra`."""
    started = time.perf_counter()
    rows = llm.decode({**{seq: [token] for seq, token in last.items()}, **(extra or {})})
    for seq in last:
        last[seq] = int(rows[seq].argmax())
    return time.perf_counter() - started


def fill(llm, runners: list[list[int]]) -> dict[int, int]:
    """Clear the context and prefill the running sequences into ids 0..: seq id -> its next token."""
    for seq in range(llm.n_seq_max):
        llm.clear(seq)
    return {seq: int(llm.decode({seq: prompt})[seq].argmax()) for seq, prompt in enumerate(runners)}


def pieces(joiner: list[int], chunk: int) -> list[list[int]]:
    return [joiner[i * chunk : (i + 1) * chunk] for i in range(CHUNKS_PER_SIZE)]


def time_round(llm, runners: list[list[int]], joiner: list[int], chunks: list[int], plain_steps: int) -> dict:
    """One round: plain steps, then per chunk size the joiner's first chunks apart and together."""
    joiner_id = llm.n_seq_max - 1
    last = fill(llm, runners)
    out: dict = {"plain": [step(llm, last) for _ in range(plain_steps)], "chunks": {}}
    for chunk in chunks:
        alone, after, together = [], [], []
        for piece in pieces(joiner, chunk):
            started = time.perf_counter()
            llm.decode({joiner_id: piece})
            alone.append(time.perf_counter() - started)
            after.append(step(llm, last))
        llm.clear(joiner_id)
        for piece in pieces(joiner, chunk):
            together.append(step(llm, last, {joiner_id: piece}))
        llm.clear(joiner_id)
        out["chunks"][chunk] = {"alone": alone, "plain_after": after, "together": together}
    return out


def time_moves(llm, runners: list[list[int]], steps: int) -> dict:
    """Retire a sequence from the middle, time steps with the gap, close it as the engine does, time again."""
    last = fill(llm, runners)
    gone = len(runners) // 2
    top = len(runners) - 1
    llm.clear(gone)
    del last[gone]
    gap = [step(llm, dict(sorted(last.items()))) for _ in range(steps)]
    last = fill(llm, runners)  # the same cells again, so that both arrangements start alike
    llm.clear(gone)
    del last[gone]
    started = time.perf_counter()
    llm.move(top, gone)
    move_s = time.perf_counter() - started
    last[gone] = last.pop(top)
    last = dict(sorted(last.items()))
    carried = step(llm, last)  # with per-sequence streams this llama_decode() makes the copy
    closed = [step(llm, last) for _ in range(steps)]
    return {"sequences": len(last), "gap": gap, "move_call": move_s, "step_with_move": carried, "closed": closed}


@contextmanager
def counting_asks():
    """While this is open, contexts are created with an eval callback that counts what the graph
    scheduler asks it: once per graph node of every pass over the model. Yields the counter."""
    import llama_cpp

    asks = [0]

    def on_node(tensor, ask, user_data) -> bool:
        asks[0] += 1
        return False  # no, this node's data is not wanted: the pass is computed as it would be without us

    callback = llama_cpp.ggml_backend_sched_eval_callback(on_node)
    default = llama_cpp.llama_context_default_params

    def params():
        cparams = default()
        cparams.cb_eval = callback
        return cparams

    # BatchedLlama has no hook for this, and one check is no reason to give it one.
    llama_cpp.llama_context_default_params = params
    try:
        yield asks
    finally:
        llama_cpp.llama_context_default_params = default


def count_passes(llm, asks: list[int], runners: list[list[int]], joiner: list[int], chunks: list[int]) -> dict:
    """Passes per llama_decode(), in units of what a single-token llama_decode() asks."""
    joiner_id = llm.n_seq_max - 1
    last = fill(llm, runners)

    def asked(feed: dict[int, list[int]]) -> int:
        before = asks[0]
        rows = llm.decode(feed)
        for seq in feed:
            if seq in last:
                last[seq] = int(rows[seq].argmax())
        return asks[0] - before

    unit = asked({0: [last[0]]})
    out = {"unit_asks": unit, "one token": 1.0, "plain step": asked({seq: [token] for seq, token in last.items()}) / unit}
    for chunk in chunks:
        piece = pieces(joiner, chunk)[0]
        out[f"chunk {chunk} alone"] = asked({joiner_id: piece}) / unit
        llm.clear(joiner_id)
        out[f"chunk {chunk} with the running tokens"] = asked({**{seq: [token] for seq, token in last.items()}, joiner_id: piece}) / unit
        llm.clear(joiner_id)
    return out


def summarize(rounds: list[dict], moves: dict, chunks: list[int]) -> dict:
    ms = lambda values: statistics.median(values) * 1000  # noqa: E731
    plain = ms([s for r in rounds for s in r["plain"]])
    by_chunk = {}
    for chunk in chunks:
        every = [r["chunks"][chunk] for r in rounds]
        alone = ms([s for c in every for s in c["alone"]])
        together = ms([s for c in every for s in c["together"]])
        # Compared chunk by chunk: a chunk costs more the more of the prompt is behind it.
        extra = ms([t - a for c in every for a, t in zip(c["alone"], c["together"])])
        by_chunk[chunk] = {
            "alone_ms": alone,
            "plain_after_ms": ms([s for c in every for s in c["plain_after"]]),
            "apart_ms": alone + plain,
            "together_ms": together,
            "extra_ms": extra,
            "extra_in_plain_steps": extra / plain,
        }
    return {
        "plain_ms": plain,
        "chunks": by_chunk,
        "moves": {
            "sequences": moves["sequences"],
            "gap_ms": ms(moves["gap"]),
            "closed_ms": ms(moves["closed"]),
            "move_call_ms": moves["move_call"] * 1000,
            "step_with_move_ms": moves["step_with_move"] * 1000,
        },
    }


def report_markdown(title: str, meta: dict, results: list[dict], note: str) -> str:
    lines = [f"# Mixed steps by KV layout: {title}", ""]
    if note:
        lines += [note, ""]
    lines += [
        f"- Date: {meta['date']}",
        f"- Model `{meta['model']}`, flash_attn {str(meta['flash_attn']).lower()}, contexts of N x {meta['n_ctx_seq']} cells, "
        f"n_batch 512 + N; n_ubatch 512 with per-sequence streams and 512 + N with the shared buffer, as the server sets them",
        f"- Machine: {meta['platform']}, Python {meta['python']}, power: {meta['power']}, battery "
        f"{meta['battery_start']}% at the start and {meta['battery_end']}% at the end",
        f"- Commit: {meta['commit']}",
        f"- N - 1 running sequences: the first measured requests of `{meta['scenario']}` (seed {meta['seed']}); the joiner "
        f"is a prompt of {meta['joiner_tokens']} tokens",
        f"- {meta['rounds']} rounds; a round times {meta['plain_steps']} plain steps and, per chunk size, the joiner's first "
        f"{CHUNKS_PER_SIZE} chunks apart and together; every number is the median over all of them",
        "",
        "## A step with a prompt chunk against its parts",
        "",
    ]
    rows = []
    for r in results:
        if r["summary"] is None:
            continue
        s = r["summary"]
        for chunk, c in s["chunks"].items():
            rows.append(
                [
                    str(r["n_seqs"]),
                    r["layout"],
                    str(chunk),
                    str(r["n_seqs"] - 1 + int(chunk)),
                    f"{s['plain_ms']:.1f}",
                    f"{c['alone_ms']:.1f}",
                    f"{c['apart_ms']:.1f}",
                    f"{c['together_ms']:.1f}",
                    f"{c['extra_ms']:+.1f}",
                    f"{c['extra_in_plain_steps']:.2f}",
                ]
            )
    header = ["N", "layout", "chunk", "tokens in the step", "plain step (ms)", "chunk alone (ms)"]
    header += ["apart: chunk + plain step (ms)", "together (ms)", "together - chunk alone (ms)", "in plain steps"]
    lines += [stats.markdown_table(header, rows), "", "## Passes per llama_decode(), counted", ""]
    for n_seqs in dict.fromkeys(r["n_seqs"] for r in results):  # a table per N: the chunk sizes depend on it
        counted = [r for r in results if r["n_seqs"] == n_seqs]
        kinds = [k for k in counted[0]["passes"] if k != "unit_asks"]
        rows = [[str(n_seqs), r["layout"], str(r["passes"]["unit_asks"]), *(f"{r['passes'][k]:.2f}" for k in kinds)] for r in counted]
        lines += [stats.markdown_table(["N", "layout", "graph nodes asked for one token", *kinds], rows), ""]
    lines += ["## A gap in the seq ids, and closing it", ""]
    rows = []
    for r in results:
        if r["summary"] is None:
            continue
        m = r["summary"]["moves"]
        rows.append(
            [
                str(r["n_seqs"]),
                r["layout"],
                str(m["sequences"]),
                f"{m['gap_ms']:.1f}",
                f"{m['closed_ms']:.1f}",
                f"{m['move_call_ms']:.2f}",
                f"{m['step_with_move_ms']:.1f}",
            ]
        )
    header = ["N", "layout", "sequences left", "step with the gap (ms)", "step after closing it (ms)", "the move() call (ms)"]
    lines += [
        stats.markdown_table(header + ["first step after the move (ms)"], rows),
        "",
        "## Method",
        "",
        "- `together - chunk alone` is taken chunk by chunk (first with first, and so on) and then the median, because a "
        "chunk costs more the more of its prompt is already in the context. `in plain steps` divides it by the plain "
        "step of the N - 1 running sequences: about 1 means the running tokens cost a pass of their own, well under 1 "
        "that they rode on the chunk's pass.",
        "- Passes are counted in a second context of the same shape, created with llama.cpp's `cb_eval`. The graph "
        "scheduler asks that callback once per graph node of each pass; the callback only counts. A `llama_decode()` of "
        "one token is one pass, so the table gives every count as a multiple of it. A pass whose graph has a few nodes "
        "more or fewer than the one-token graph shows as a multiple slightly off a whole number.",
        "- A move is `llama_memory_seq_cp()` to the free id and `llama_memory_seq_rm()` of the old one, as "
        "`BatchedLlama.move()` does it. With per-sequence streams the copy of the stream is made inside the next "
        "`llama_decode()`.",
        "- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers.",
        "",
    ]
    if meta.get("runner_notes"):
        lines += ["## The runner's log", "", "```text", *meta["runner_notes"], "```", ""]
    return "\n".join(lines)


def chunk_sizes(specs: list[str], n_seqs: int) -> list[int]:
    """"128" is 128 prompt tokens; "128-N+1" is the chunk that makes a step of N sequences 128 tokens."""
    return [int(spec.removesuffix("-N+1")) - (n_seqs - 1 if spec.endswith("-N+1") else 0) for spec in specs]


def main() -> int:
    ap = argparse.ArgumentParser(description="Time and count the passes of a decode step that carries a prompt chunk.")
    ap.add_argument("--seqs", type=int, nargs="+", default=[8, 16], help="sequences in the context")
    ap.add_argument(
        "--chunks",
        nargs="+",
        default=["32-N+1", "32", "128-N+1", "128", "512-N+1", "512"],
        help="prompt tokens in the chunk; K-N+1 is the chunk that makes the whole step K tokens",
    )
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--plain-steps", type=int, default=8)
    ap.add_argument("--wait-minutes", type=float, default=60, help="how long to wait for a quiet machine before giving up")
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
    notes = []

    def say(text: str) -> None:
        notes.append(f"{time.strftime('%H:%M:%S')} {text}")
        print(notes[-1], flush=True)

    results = []
    meta: dict = {}
    disturbed: set[str] = set()  # other test runs or servers seen while a context was being timed
    for n_seqs in args.seqs:
        chunks = chunk_sizes(args.chunks, n_seqs)
        contexts = [(name, unified, None) for name, unified in LAYOUTS.items()] + [("shared buffer, n_ubatch 512", True, N_BATCH)]
        for layout, unified, n_ubatch in contexts:

            def context() -> BatchedLlama:
                llm = BatchedLlama(replace(config, n_ctx=config.n_ctx * n_seqs), n_seqs, kv_unified=unified, n_batch=N_BATCH + n_seqs)
                if n_ubatch is not None:
                    llm.n_ubatch = n_ubatch
                llm.load()
                return llm

            summary = rounds = moves = None
            if n_ubatch is None:  # the layouts the server runs are timed; the third context is only counted
                gpu = wait_until_still_quiet(None, args.wait_minutes * 60, say)
                say(f"N {n_seqs}, {layout}: quiet, GPU {gpu}% busy")
                llm = context()
                with closing(llm), noticing(say) as seen:
                    tokenized = [llm.tokenize([{"role": "user", "content": r.prompt}]) for r in planned]
                    runners, joiner = tokenized[: n_seqs - 1], max(tokenized[n_seqs - 1 :], key=len)
                    rounds = [time_round(llm, runners, joiner, chunks, args.plain_steps) for _ in range(args.rounds)]
                    moves = time_moves(llm, runners, args.plain_steps)
                disturbed |= seen
                summary = summarize(rounds, moves, chunks)
                for chunk, c in summary["chunks"].items():
                    say(
                        f"N {n_seqs}, {layout}, chunk {chunk}: alone {c['alone_ms']:.1f} ms, together {c['together_ms']:.1f} ms, "
                        f"plain step {summary['plain_ms']:.1f} ms"
                    )
            with counting_asks() as asks:
                llm = context()
                with closing(llm):
                    tokenized = [llm.tokenize([{"role": "user", "content": r.prompt}]) for r in planned]
                    runners, joiner = tokenized[: n_seqs - 1], max(tokenized[n_seqs - 1 :], key=len)
                    passes = count_passes(llm, asks, runners, joiner, chunks)
            say(f"N {n_seqs}, {layout}: passes {passes}")
            results.append(
                {"n_seqs": n_seqs, "layout": layout, "kv_unified": unified, "n_ubatch": n_ubatch or (N_BATCH + n_seqs if unified else N_BATCH),
                 "summary": summary, "rounds": rounds, "moves": moves, "passes": passes}
            )
            meta.update(joiner_tokens=len(joiner))
    meta.update(
        environment(),
        model=config.model_id,
        flash_attn=config.flash_attn,
        n_ctx_seq=config.n_ctx,
        scenario=scenario.name,
        seed=scenario.seed,
        rounds=args.rounds,
        plain_steps=args.plain_steps,
        battery_start=battery_start,
        battery_end=battery_percent(),
        runner_notes=notes,
    )
    if out:  # the numbers first: a mistake in the report must not cost a measurement
        out.with_suffix(".json").write_text(json.dumps({"meta": meta, "note": args.note, "results": results}, indent=1) + "\n")
    report = report_markdown(args.out or "not saved", meta, results, args.note)
    print(report)
    if out:
        out.with_suffix(".md").write_text(report)
        print(f"wrote {out.with_suffix('.md')}, {out.with_suffix('.json')}")
    return 1 if disturbed else 0


if __name__ == "__main__":
    sys.exit(main())
