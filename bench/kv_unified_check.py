"""Does the shared KV buffer change what a request gets back, with and without chunked prefill?

    python -m bench.kv_unified_check
    python -m bench.kv_unified_check --chunks 0 512 --max-seqs 8 16 --max-new 200

bench.chunked_check with one more thing varied. The requests are the same:
the questions of bench.batch_check behind preambles of 0, 450 and 1,400
filler words in turn, greedy, through the HTTP API of servers started in
this process.

The reference is every request alone on the continuous server as Phase 5
left it: a KV stream per sequence, the prompt decoded whole. That server
gives the sequential engine's replies (bench.chunked_check), and the check
confirms it again at the end. Then, for every chunk size and number of
slots, a server with SLM_KV_UNIFIED=1 is sent the same requests twice:

1. alone: one after another. Only the KV layout differs from the reference,
   and the chunking if there is any.
2. together: one every --stagger seconds, as streams, so that requests join
   a running batch, wait for a slot, change seq ids when others leave, and
   with a chunk have their prompts decoded in the same pass as the running
   requests' tokens.

Every logits row the engine is about to choose a token from is compared
with the same step of the request's reference run, as in Phase 5: the shift
over the reference's top logits, a fork where another token wins, and the
control (the same comparison against the wrong question's reference run),
which is what a seq id or KV mix-up would look like. A reply that differs
from its reference without the logits showing a fork stops the check.
Nothing is timed and nothing is written to disk.
"""

import argparse
import asyncio
import statistics
import sys
from dataclasses import replace

from server.config import Config

from . import stats
from .batch_check import common_prefix, verdict
from .chunked_check import followed, prompts, reference
from .continuous_check import ask, serving


async def run(args: argparse.Namespace) -> int:
    # Without the prefix cache: every prompt has to be decoded whole, or in chunks, to be compared.
    base = replace(Config.from_env(), scheduler="continuous", prefix_cache=False)
    questions = prompts(args.preamble)
    ref = await reference(replace(base, max_seqs=min(args.max_seqs), kv_unified=False), questions, args.max_new)
    replies = ref["replies"]
    reasons = [reason for _, reason, _ in replies]
    margins = [float(values[0] - values[1]) for steps in ref["steps"] for _, values in steps]
    print(
        f"{base.model_id}, flash_attn {str(base.flash_attn).lower()}: {len(questions)} questions behind preambles of "
        f"{'/'.join(map(str, args.preamble))} words, prompts of {min(ref['prompt_tokens'])} to {max(ref['prompt_tokens'])} tokens, "
        f"up to {args.max_new} new tokens each, greedy"
    )
    print(
        f"reference (alone, a KV stream per sequence, prompt decoded whole): {sum(tokens for _, _, tokens in replies)} tokens, "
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
            config = replace(base, max_seqs=max_seqs, prefill_chunk=chunk, kv_unified=True)
            async with serving(config) as (engine, client):
                if not engine._llm.kv_unified:
                    raise RuntimeError("the server under test does not have the shared KV buffer")
                alone = await followed(engine, client, config.model_id, questions, ref, args.max_new, None)
                together = await followed(engine, client, config.model_id, questions, ref, args.max_new, args.stagger)
            joins = [row for row in together["admissions"] if row[1] > row[0]]
            print(
                f"\nshared buffer, chunk {chunk}, {max_seqs} slots. alone: {alone['chunk_steps']} steps carried a prompt chunk. "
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
                # The largest shift, and the largest once the single step with the most movement is left out.
                worst = max(((shift, i, step) for i, per_question in enumerate(shifts) for step, shift in enumerate(per_question)), default=None)
                rest = max((shift for i, per_question in enumerate(shifts) for step, shift in enumerate(per_question) if worst and (i, step) != worst[1:]), default=0.0)
                summary.append(
                    [
                        str(chunk),
                        str(max_seqs),
                        name,
                        f"{len(questions) - len(forks)} of {len(questions)}",
                        str(len(forks)),
                        str(min(at)) if at else "-",
                        *([f"{value:.4f}" for value in spread] or ["-", "-", "-"]),
                        f"question {worst[1]}, token {worst[2]}" if worst else "-",
                        f"{rest:.4f}",
                    ]
                )

    print("\nshift = largest |this run - reference| over the reference run's top logits, for every step up to a request's fork\n")
    header = ["chunk", "slots", "pass", "identical", "forked", "earliest fork", "shift: median", "p99", "max", "where the max is", "max elsewhere"]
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
            print(f"  question {i} differs after {same} characters: sequential {sequential[i][0][same : same + 24]!r}, reference {replies[i][0][same : same + 24]!r}")
    return 1 if suspects else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare replies from servers with the shared KV buffer with the same requests alone on the Phase 5 server.")
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 512], help="SLM_PREFILL_CHUNK of the servers to check")
    ap.add_argument("--max-seqs", type=int, nargs="+", default=[8, 16], help="slots of the servers to check")
    ap.add_argument("--max-new", type=int, default=200, help="max_tokens of every request")
    ap.add_argument("--stagger", type=float, default=0.25, help="seconds between two arrivals in the together pass")
    ap.add_argument("--preamble", type=int, nargs="+", default=[0, 450, 1400], help="filler words before the questions, used in turn")
    ap.add_argument("--skip-sequential", action="store_true", help="do not compare with the sequential engine")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
