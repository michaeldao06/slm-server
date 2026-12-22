"""Throughput against batch size, for static batches of same-length requests.

    python -m bench.batch_sweep --out batch_sweep --note "..."
    python -m bench.batch_sweep --batch-sizes 1 2 4 8 16 --prompt-tokens 64 --max-new 128 --runs 3

Loads the configured model in-process (no HTTP, no queue) into one
BatchedLlama context with room for the largest batch; the context is sized
by the sweep, so SLM_N_CTX is ignored. A run at batch size B takes B requests
as one static batch with greedy sampling. Every request has its own prompt of
exactly --prompt-tokens tokens and is expected to generate exactly --max-new
tokens; a run in which a sequence stops early does not have that fixed shape
and is marked invalid.

What is timed. The step that evaluates the prompts is reported separately,
as prefill. Every step after it is one llama_decode() of B tokens, one per
sequence, followed by choosing the B next tokens. "Step time" is those two
together, and "aggregate decode tok/s" is the tokens those steps produced
divided by their total time.

Batch sizes are visited round-robin, one run each per round, so drift over
the session spreads evenly across them. Each gets one short untimed run
first. Results go to bench/results/<out>.md, .json and a chart SVG; existing
result files are never overwritten.
"""

import argparse
import math
import random
import re
import statistics
import sys
from contextlib import closing
from dataclasses import replace
from datetime import datetime

from server.config import Config
from server.engine import N_BATCH, BatchedLlama, generate_static

from . import stats
from .loadgen import INSTRUCTION, RESULTS_DIR, WORDS, _command, environment, write_json

PROMPT_TOKENS = 64  # default prompt length; bench.batch_check rebuilds the sweep's prompts with it
WARMUP_TOKENS = 8


def fixed_conversations(tokenize, n: int, prompt_tokens: int, seed: int = 0) -> list[list[dict]]:
    """n one-message conversations, each exactly prompt_tokens long once
    `tokenize` has applied the chat template. Each opens with a different
    word, is padded with random words, and ends with the instruction that
    asks for a long answer."""
    rng = random.Random(seed)

    def conversation(words: list[str]) -> list[dict]:
        return [{"role": "user", "content": " ".join(words) + "\n\n" + INSTRUCTION}]

    conversations = []
    for opener in rng.sample(WORDS, n):
        words = [opener]
        length = len(tokenize(conversation(words)))
        if length > prompt_tokens:
            raise ValueError(f"the shortest possible prompt is {length} tokens, over the {prompt_tokens} asked for")
        misses = 0
        while length < prompt_tokens:
            longer = words + [rng.choice(WORDS)]
            grown = len(tokenize(conversation(longer)))
            if grown <= prompt_tokens:
                words, length = longer, grown
            else:  # that word would overshoot; draw another
                misses += 1
                if misses > 1000:
                    raise RuntimeError(f"could not build a prompt of exactly {prompt_tokens} tokens")
        conversations.append(conversation(words))
    return conversations


def battery_percent() -> int | None:
    """The battery's charge as pmset reports it; None on a machine without a battery."""
    match = re.search(r"(\d+)%", _command("pmset", "-g", "batt"))
    return int(match.group(1)) if match else None


def measure(llm, prompts: list[list[int]], max_new: int, batch_size: int) -> dict:
    """Run the first batch_size prompts as one static batch and time its decode steps.
    A batch whose sequences all ended at their first token has none: it is
    invalid and its decode numbers are None."""
    run = generate_static(llm, prompts[:batch_size], [max_new] * batch_size, batch_size)
    prefill = run.steps[0]
    decode = [s for s in run.steps[1:] if s.result.advanced]  # the last step only retires the batch
    step_ms = [(s.decode_s + s.sample_s) * 1000 for s in decode]
    tokens = sum(len(s.result.advanced) for s in decode)
    return {
        "batch_size": batch_size,
        "valid": bool(decode) and all(reason == "length" for reason in run.finish_reasons),
        "prefill_tokens": prefill.tokens_in,
        "prefill_s": prefill.decode_s + prefill.sample_s,
        "decode_steps": len(decode),
        "decode_tokens": tokens,
        "tok_s": tokens / (sum(step_ms) / 1000) if decode else None,
        "step_ms": statistics.median(step_ms) if decode else None,
        "step_ms_p95": stats.percentile(step_ms, 95),
        "sample_ms": statistics.median(s.sample_s * 1000 for s in decode) if decode else None,
        "step_ms_all": [round(ms, 3) for ms in step_ms],
    }


def summarize(records: list[dict]) -> list[dict]:
    """One row per batch size: medians over its valid runs. A run in which a
    sequence ended early has a different shape and is left out of the medians
    and of the lowest and highest run; a size with no valid run has no row.
    Speedup is relative to the smallest batch size that has a row, and
    `of_linear` is that speedup as a share of what scaling in proportion to
    batch size would give."""
    rows = []
    for size in sorted({r["batch_size"] for r in records}):
        runs = [r for r in records if r["batch_size"] == size]
        valid = [r for r in runs if r["valid"]]
        if not valid:
            continue
        tok_s = [r["tok_s"] for r in valid]
        rows.append(
            {
                "batch_size": size,
                "runs": len(runs),
                "valid_runs": len(valid),
                "tok_s": statistics.median(tok_s),
                "tok_s_min": min(tok_s),
                "tok_s_max": max(tok_s),
                "step_ms": statistics.median(r["step_ms"] for r in valid),
                "sample_ms": statistics.median(r["sample_ms"] for r in valid),
                "prefill_tok_s": statistics.median(r["prefill_tokens"] / r["prefill_s"] for r in valid),
            }
        )
    if rows:
        base = rows[0]
        for row in rows:
            row["seq_tok_s"] = row["tok_s"] / row["batch_size"]
            row["speedup"] = row["tok_s"] / base["tok_s"]
            row["of_linear"] = row["speedup"] * base["batch_size"] / row["batch_size"]
    return rows


def median_of(rows: list[dict], runs: int) -> str:
    """What the medians in `rows` are medians of."""
    if all(row["valid_runs"] == row["runs"] for row in rows):
        return f"median of {runs} runs"
    return f"median of the valid runs, of {runs} per batch size"


SUMMARY_COLUMNS = [
    ("batch_size", "batch size", "{}"),
    ("tok_s", "aggregate tok/s", "{:.1f}"),
    ("tok_s_min", "lowest run", "{:.1f}"),
    ("tok_s_max", "highest run", "{:.1f}"),
    ("speedup", "speedup", "{:.2f}x"),
    ("of_linear", "of linear", "{:.0%}"),
    ("seq_tok_s", "tok/s per sequence", "{:.1f}"),
    ("step_ms", "step time (ms)", "{:.1f}"),
    ("sample_ms", "of which sampling (ms)", "{:.2f}"),
    ("prefill_tok_s", "prefill tok/s", "{:.0f}"),
]

RUN_COLUMNS = [
    ("round", "round", "{}"),
    ("batch_size", "batch size", "{}"),
    ("tok_s", "aggregate tok/s", "{:.1f}"),
    ("step_ms", "step time, median (ms)", "{:.1f}"),
    ("step_ms_p95", "step time, p95 (ms)", "{:.1f}"),
    ("prefill_s", "prefill (s)", "{:.2f}"),
    ("valid", "fixed shape held", "{}"),
]


def table(columns: list[tuple[str, str, str]], rows: list[dict]) -> tuple[list[str], list[list[str]]]:
    cells = [["n/a" if row[key] is None else fmt.format(row[key]) for key, _, fmt in columns] for row in rows]
    return [label for _, label, _ in columns], cells


def chart_svg(meta: dict, rows: list[dict]) -> str:
    base = rows[0]
    return stats.line_chart_svg(
        "Decode throughput by batch size",
        f"{meta['model']}: aggregate tok/s, {median_of(rows, meta['runs'])}; {meta['prompt_tokens']}-token prompts, "
        f"{meta['max_new']} new tokens each",
        [(row["batch_size"], row["tok_s"]) for row in rows],
        "batch size (sequences decoded together), log scale",
        "{:.0f} tok/s",
        reference=(base["tok_s"] / base["batch_size"], "linear scaling"),
    )


def report_markdown(title: str, meta: dict, rows: list[dict], records: list[dict], chart_name: str) -> str:
    m = meta
    invalid = sum(not r["valid"] for r in records)
    left_out = sorted({r["batch_size"] for r in records} - {row["batch_size"] for row in rows})
    battery = ""
    if None not in (m["battery_start"], m["battery_end"]):
        battery = f", battery {m['battery_start']}% at the start and {m['battery_end']}% at the end"
    lines = [
        f"# {title}",
        "",
        *([m["note"], ""] if m["note"] else []),
        f"- Date: {m['date']}",
        f"- Model `{m['model']}` in one context: n_ctx {m['n_ctx']}, {m['n_seq_max']} sequences of "
        f"{m['n_ctx_seq']} cells, kv_unified {str(m['kv_unified']).lower()}, "
        f"flash_attn {str(m['flash_attn']).lower()}, at most {m['n_batch']} tokens per llama_decode()",
        f"- Machine: {m['platform']}, Python {m['python']}, power: {m['power']}{battery}",
        f"- Commit: {m['commit']}",
        f"- Workload: static batches of {'/'.join(str(b) for b in m['batch_sizes'])} sequences; every sequence has "
        f"its own prompt of exactly {m['prompt_tokens']} tokens and generates {m['max_new']} tokens, greedy sampling",
        f"- {m['runs']} runs per batch size, round-robin, after one untimed {m['warmup_tokens']}-token run of each",
        "",
        f"## Results ({median_of(rows, m['runs'])})",
        "",
        stats.markdown_table(*table(SUMMARY_COLUMNS, rows)),
        "",
        f"![Decode throughput by batch size]({chart_name})",
        "",
        "## Runs",
        "",
        stats.markdown_table(*table(RUN_COLUMNS, records)),
        "",
        *(
            [
                f"{invalid} of {len(records)} runs did not keep the fixed shape: a sequence ended before {m['max_new']} tokens. "
                "They are left out of the medians and of the lowest and highest run.",
                "",
            ]
            if invalid
            else []
        ),
        *(
            [f"Batch size {', '.join(map(str, left_out))} had no run that kept the fixed shape and has no row above or point in the chart.", ""]
            if left_out
            else []
        ),
        "## Method",
        "",
        "- The first step of a batch evaluates all its prompts and yields each sequence's first token. It is reported as prefill and is not part of the decode numbers.",
        "- Every later step is one `llama_decode()` of one token per sequence, then an argmax over each sequence's logits. Step time is both together; the clock stops after the GPU has finished, because fetching the logits waits for it.",
        "- Aggregate decode tok/s is the number of tokens those steps produced divided by their total time. Tok/s per sequence is that divided by the batch size: what one client would see.",
        "- Speedup is relative to the smallest batch size in the table. `of linear` is the speedup as a share of what scaling in proportion to batch size would give.",
        "- The dashed line in the chart is that proportional scaling.",
        "- Nothing is detokenized or streamed and there is no HTTP in the path, so these are engine numbers, not server numbers.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Decode throughput against batch size for slm-server's batched path.")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS, help="exact prompt length of every sequence")
    ap.add_argument("--max-new", type=int, default=128, help="tokens every sequence generates")
    ap.add_argument("--runs", type=int, default=3, help="runs per batch size; medians are reported")
    ap.add_argument("--kv-unified", action="store_true", help="one KV buffer shared by all sequences")
    ap.add_argument("--out", help="result name under bench/results/ (default: batch_sweep-<timestamp>)")
    ap.add_argument("--note", default="", help="free text recorded in the results")
    args = ap.parse_args()
    if args.max_new < 2:
        ap.error("--max-new must be at least 2: the first token comes out of the prefill step")
    sizes = sorted(set(args.batch_sizes))

    out = args.out or f"batch_sweep-{datetime.now():%Y%m%d-%H%M%S}"
    chart_name = f"{out}.throughput.svg"
    targets = [RESULTS_DIR / f"{out}.md", RESULTS_DIR / f"{out}.json", RESULTS_DIR / chart_name]
    existing = [str(p) for p in targets if p.exists()]
    if existing:
        print(f"refusing to overwrite {', '.join(existing)}: results are append-only", file=sys.stderr)
        return 2

    battery_start = battery_percent()
    cells = 256 * math.ceil((args.prompt_tokens + args.max_new) / 256)
    config = replace(Config.from_env(), n_ctx=cells * sizes[-1])
    llm = BatchedLlama(config, n_seq_max=sizes[-1], kv_unified=args.kv_unified)
    llm.load()
    with closing(llm):
        prompts = [llm.tokenize(c) for c in fixed_conversations(llm.tokenize, sizes[-1], args.prompt_tokens)]
        meta = {
            **environment(),
            "battery_start": battery_start,
            "battery_end": None,
            "note": args.note,
            "model": config.model_id,
            "n_ctx": llm.n_ctx,
            "n_ctx_seq": llm.n_ctx_seq,
            "n_seq_max": llm.n_seq_max,
            "n_batch": N_BATCH,
            "kv_unified": args.kv_unified,
            "flash_attn": config.flash_attn,
            "batch_sizes": sizes,
            "prompt_tokens": args.prompt_tokens,
            "max_new": args.max_new,
            "runs": args.runs,
            "warmup_tokens": WARMUP_TOKENS,
        }
        # Each run goes to disk as it finishes, so a failure part-way keeps the runs before it.
        records = []
        raw = {"meta": meta, "status": "running", "runs": records}
        RESULTS_DIR.mkdir(exist_ok=True)
        write_json(targets[1], raw)
        try:
            for size in sizes:
                measure(llm, prompts, WARMUP_TOKENS, size)
            for round_number in range(1, args.runs + 1):
                for size in sizes:
                    record = {"round": round_number, **measure(llm, prompts, args.max_new, size)}
                    records.append(record)
                    write_json(targets[1], raw)
                    tok_s, step_ms = ("n/a" if record[key] is None else f"{record[key]:.1f}" for key in ("tok_s", "step_ms"))
                    print(
                        f"round {round_number}  batch {size:>3}  {tok_s:>7} tok/s  "
                        f"step {step_ms:>6} ms{'' if record['valid'] else '  INVALID: a sequence ended early'}",
                        flush=True,
                    )
        except BaseException as exc:
            raw["status"] = f"failed: {type(exc).__name__}: {exc}" if isinstance(exc, Exception) else "interrupted"
            write_json(targets[1], raw)
            print(f"{len(records)} runs finished before the failure; their raw records are in {targets[1]}", file=sys.stderr)
            raise
        meta["battery_end"] = battery_percent()

    rows = summarize(records)
    if not rows:
        raw["status"] = "failed: no batch size had a run that kept the fixed shape"
        write_json(targets[1], raw)
        print(f"{raw['status']}; the raw records are in {targets[1]}", file=sys.stderr)
        return 1
    raw.update(status="complete", summary=rows)
    write_json(targets[1], raw)
    targets[0].write_text(report_markdown(f"Batch-size sweep: {out}", meta, rows, records, chart_name))
    targets[2].write_text(chart_svg(meta, rows))
    print()
    print(stats.text_table(*table(SUMMARY_COLUMNS, rows)))
    print(f"\nwrote {', '.join(str(p) for p in targets)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
