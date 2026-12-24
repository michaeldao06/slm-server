"""Does chunked prefill change what a request gets back?

    python -m bench.chunked_check
    python -m bench.chunked_check --chunks 16 128 256 512 --max-seqs 8 16 --max-new 200

Greedy sampling (temperature 0) on the configured model, through the HTTP API
of servers started in this process, as in bench.continuous_check. The prompts
are the questions of bench.batch_check behind preambles of 0, 450 and 1,400
filler words in turn, so that prompts are shorter than a chunk, a few chunks
long and many chunks long, and long answers still alternate with short ones.

The reference is every request alone on a continuous server with
SLM_PREFILL_CHUNK=0: its prompt decoded whole, nothing else in the context.
Then, for every chunk size and number of slots, a server with that chunk is
sent the same requests twice:

1. alone: one after another. Only the chunking differs from the reference.
2. together: one every --stagger seconds, as streams, so that prompts go in
   chunk by chunk beside requests that are generating, wait for a step with
   room in its chunk, and take over slots that others have left.

The engine shows every logits row it is about to choose a token from, and
each request of both passes is followed against its reference run step by
step, as bench.batch_check follows the sequences of a static batch. Chunking
changes the passes a prompt is computed in and company changes the kernels,
so a reply may leave its reference run at a near-tie (a fork). What tells
that from a bookkeeping bug (a prompt slice out of order or under the wrong
seq id) is read off the logits, as bench.batch_check explains. A reply that
differs from its reference without the logits showing a fork stops the check.

Last, the sequential engine is asked the same questions and its replies are
compared with the reference. Nothing is timed and nothing is written to disk.
"""

import argparse
import asyncio
import logging
import random
import statistics
import sys
from dataclasses import replace

import numpy as np

from server.config import Config

from . import stats
from .batch_check import QUESTIONS, common_prefix, follow, top_k, verdict
from .continuous_check import Admissions, ask, serving
from .loadgen import WORDS


def prompts(preambles: list[int]) -> list[str]:
    """The questions, each behind a preamble of filler words; the lengths are used in turn."""
    out = []
    for i, question in enumerate(QUESTIONS):
        n = preambles[i % len(preambles)]
        filler = " ".join(random.Random(i).choices(WORDS, k=n))
        out.append(f"Here is a list of words to ignore: {filler}.\n\n{question}" if n else question)
    return out


async def reference(config: Config, questions: list[str], max_new: int) -> dict:
    """Every question alone, its prompt decoded whole: replies, and the top logits of every step."""
    index = {question: i for i, question in enumerate(questions)}
    steps: list[list] = [[] for _ in questions]
    mixed_up = []  # the control: every run measured against the previous question's

    def record(generation, row: np.ndarray) -> None:
        i = index[generation.messages[0]["content"]]
        step = len(steps[i])
        if i and step < len(steps[i - 1]):
            ids, values = steps[i - 1][step]
            mixed_up.append(float(np.abs(row[ids] - values).max()))
        steps[i].append(top_k(row))

    async with serving(replace(config, prefill_chunk=0)) as (engine, client):
        engine.on_logits = record
        replies = [await ask(client, config.model_id, question, max_new, stream=False) for question in questions]
        usage = [engine.count_tokens([{"role": "user", "content": question}]) for question in questions]
    for i, (_, reason, tokens) in enumerate(replies):
        # A turn the model ends itself has one more row than tokens: the one that chose the end-of-turn token.
        if len(steps[i]) != tokens + (reason == "stop"):
            raise RuntimeError(f"question {i}: {tokens} tokens ({reason}) but the engine showed {len(steps[i])} rows")
    return {"replies": replies, "steps": steps, "mixed_up": mixed_up, "prompt_tokens": usage}


async def followed(engine, client, model: str, questions: list[str], ref: dict, max_new: int, stagger: float | None) -> dict:
    """One pass against a server, every request followed against its reference run.
    stagger None: one request at a time. Raises if a reply differs where the logits do not."""
    index = {question: i for i, question in enumerate(questions)}
    on_logits, shifts, forks = follow(ref["steps"])
    seq_ids: dict[int, int] = {}
    moved = []

    def watch(generation, row: np.ndarray) -> None:
        i = index[generation.messages[0]["content"]]
        if seq_ids.setdefault(i, generation.seq_id) != generation.seq_id:
            seq_ids[i] = generation.seq_id
            moved.append(i)
        on_logits(i, row)

    async def later(i: int, question: str) -> tuple[str, str, int]:
        await asyncio.sleep(i * stagger)
        return await ask(client, model, question, max_new, stream=True)

    admissions = Admissions()
    engine_log = logging.getLogger("slm.engine")
    level = engine_log.level
    engine_log.addHandler(admissions)
    engine_log.setLevel(logging.INFO)
    chunk_steps = {n: list(cost) for n, cost in engine._chunk_cost.items()}
    engine.on_logits = watch
    try:
        if stagger is None:
            replies = [await ask(client, model, question, max_new, stream=False) for question in questions]
        else:
            replies = await asyncio.gather(*(later(i, question) for i, question in enumerate(questions)))
    finally:
        engine.on_logits = None
        engine_log.setLevel(level)
        engine_log.removeHandler(admissions)
    for i, reply in enumerate(replies):
        if reply != ref["replies"][i] and i not in forks:
            same = common_prefix(reply[0], ref["replies"][i][0])
            raise RuntimeError(f"question {i}: the reply differs from its reference after {same} characters but the logits show no fork")
    # Steps that carried a prompt chunk during this pass, by how many requests got a token from them.
    carried = {n: cost[0] - chunk_steps.get(n, [0])[0] for n, cost in engine._chunk_cost.items()}
    return {
        "replies": replies,
        "shifts": shifts,
        "forks": forks,
        "admissions": admissions.rows,
        "moved": moved,
        "chunk_steps": sum(carried.values()),
        "chunk_steps_in_company": sum(steps for n, steps in carried.items() if n > 0),
    }


async def run(args: argparse.Namespace) -> int:
    # Without the prefix cache: every prompt has to be decoded whole, or in chunks, to be compared.
    base = replace(Config.from_env(), scheduler="continuous", prefix_cache=False)
    questions = prompts(args.preamble)
    ref = await reference(replace(base, max_seqs=min(args.max_seqs)), questions, args.max_new)
    replies = ref["replies"]
    reasons = [reason for _, reason, _ in replies]
    margins = [float(values[0] - values[1]) for steps in ref["steps"] for _, values in steps]
    print(
        f"{base.model_id}, flash_attn {str(base.flash_attn).lower()}: {len(questions)} questions behind preambles of "
        f"{'/'.join(map(str, args.preamble))} words, prompts of {min(ref['prompt_tokens'])} to {max(ref['prompt_tokens'])} tokens "
        f"({sorted(ref['prompt_tokens'])}), up to {args.max_new} new tokens each, greedy"
    )
    print(
        f"reference (alone, prompt decoded whole): {sum(tokens for _, _, tokens in replies)} tokens, "
        f"{reasons.count('stop')} ended on their own after "
        f"{sorted(tokens for _, reason, tokens in replies if reason == 'stop')} tokens, {reasons.count('length')} ran to the limit"
    )
    print(
        f"for scale: over the {len(margins)} reference steps, the top logit leads the runner-up by "
        f"{statistics.median(margins):.2f} at the median and by under {stats.percentile(margins, 1):.3f} in 1% of them"
    )
    print(
        f"control: against the wrong question's reference run, the shift is {statistics.median(ref['mixed_up']):.2f} "
        f"at the median and never under {min(ref['mixed_up']):.2f} ({len(ref['mixed_up'])} steps)"
    )

    summary, details = [], []
    suspects = 0
    for chunk in args.chunks:
        for max_seqs in sorted(set(args.max_seqs)):
            config = replace(base, max_seqs=max_seqs, prefill_chunk=chunk)
            async with serving(config) as (engine, client):
                alone = await followed(engine, client, config.model_id, questions, ref, args.max_new, None)
                together = await followed(engine, client, config.model_id, questions, ref, args.max_new, args.stagger)
            joins = [row for row in together["admissions"] if row[1] > row[0]]
            print(
                f"\nchunk {chunk}, {max_seqs} slots. alone: {alone['chunk_steps']} steps carried a prompt chunk. "
                f"together, one every {args.stagger} s: {together['chunk_steps']} steps carried a prompt chunk, "
                f"{together['chunk_steps_in_company']} of them beside requests that got a token; "
                f"{sum(row[0] for row in joins)} of {sum(row[0] for row in together['admissions'])} admissions into a batch "
                f"that was already running, up to {max(row[1] for row in together['admissions'])} running and "
                f"{max(row[2] for row in together['admissions'])} waiting at an admission; {len(together['moved'])} moves "
                f"to another seq id, of {len(set(together['moved']))} requests"
            )
            for name, result in (("alone", alone), ("together", together)):
                forks, shifts = result["forks"], result["shifts"]
                for i, fork in sorted(forks.items()):
                    before = max(shifts[i], default=0.0)
                    outcome = verdict(fork, before)
                    suspects += outcome != "float drift"
                    same = common_prefix(result["replies"][i][0], replies[i][0])
                    details.append(
                        [
                            str(chunk),
                            str(max_seqs),
                            name,
                            str(i),
                            str(ref["prompt_tokens"][i]),
                            f"{fork.at} of {replies[i][2]}",
                            f"{fork.margin:.4f}",
                            f"{fork.shift:.4f}",
                            f"{before:.4f}",
                            "-" if fork.other is None else f"{fork.other:.4f}",
                            "-" if fork.rank is None else str(fork.rank),
                            repr(replies[i][0][same : same + 24]),
                            repr(result["replies"][i][0][same : same + 24]),
                            outcome,
                        ]
                    )
                at = [fork.at for fork in forks.values()]
                every = [shift for per_question in shifts for shift in per_question]
                spread = [statistics.median(every), stats.percentile(every, 99), max(every)] if every else []
                summary.append(
                    [
                        str(chunk),
                        str(max_seqs),
                        name,
                        f"{len(questions) - len(forks)} of {len(questions)}",
                        str(len(forks)),
                        str(min(at)) if at else "-",
                        *([f"{value:.4f}" for value in spread] or ["-", "-", "-"]),
                    ]
                )

    print("\nshift = largest |this run - reference| over the reference run's top logits, for every step up to a request's fork\n")
    header = ["chunk", "slots", "pass", "identical", "forked", "earliest fork", "shift: median", "p99", "max"]
    print(stats.text_table(header, summary))
    if details:
        print(
            "\nforks (shift at the fork and the largest before it; other question = the shift at the fork measured "
            "against the nearest\nother question's reference run instead; rank 2 = the request picked the reference's runner-up)\n"
        )
        header = ["chunk", "slots", "pass", "question", "prompt tokens", "at token", "margin", "shift", "shift before"]
        print(stats.text_table(header + ["other question", "rank", "reference goes on", "this run goes on", "verdict"], details))
    print(f"\n{suspects or 'no'} fork{'' if suspects == 1 else 's'} that float drift does not explain")

    if not args.skip_sequential:
        config = replace(base, scheduler="sequential")
        async with serving(config) as (_, client):
            sequential = [await ask(client, config.model_id, question, args.max_new, stream=False) for question in questions]
        differing = [i for i, reply in enumerate(sequential) if reply != replies[i]]
        print(f"\nsequential engine against the reference: {len(questions) - len(differing)} of {len(questions)} identical")
        for i in differing:
            same = common_prefix(sequential[i][0], replies[i][0])
            print(
                f"  question {i} ({ref['prompt_tokens'][i]} prompt tokens) differs after {same} characters: sequential "
                f"{sequential[i][0][same : same + 24]!r} ({sequential[i][2]} tokens, {sequential[i][1]}), reference "
                f"{replies[i][0][same : same + 24]!r} ({replies[i][2]} tokens, {replies[i][1]})"
            )
    return 1 if suspects else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare replies from servers with chunked prefill with the same requests alone and unchunked.")
    ap.add_argument("--chunks", type=int, nargs="+", default=[128, 256, 512], help="SLM_PREFILL_CHUNK of the servers to check")
    ap.add_argument("--max-seqs", type=int, nargs="+", default=[8, 16], help="slots of the servers to check")
    ap.add_argument("--max-new", type=int, default=200, help="max_tokens of every request")
    ap.add_argument("--stagger", type=float, default=0.25, help="seconds between two arrivals in the together pass")
    ap.add_argument("--preamble", type=int, nargs="+", default=[0, 450, 1400], help="filler words before the questions, used in turn")
    ap.add_argument("--skip-sequential", action="store_true", help="do not compare with the sequential engine")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
