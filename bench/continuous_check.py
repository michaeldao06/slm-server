"""Does a request get the same reply from the batching server as it does alone?

    python -m bench.continuous_check
    python -m bench.continuous_check --max-seqs 4 8 16 --max-new 200 --stagger 0.25
    python -m bench.continuous_check --scheduler static --max-seqs 8

Greedy sampling (temperature 0) on the configured model, through the HTTP API
of a server started in this process on a free local port. For each --max-seqs
the server gets that many slots and the questions of bench.batch_check are
sent twice:

1. alone: one after another, each with the server to itself;
2. together: one every --stagger seconds, as streams. Long answers alternate
   with short ones, so requests join a batch that is already running, wait
   when there are more of them than slots, and take over slots that others
   have just left. The engine keeps running requests on consecutive seq ids,
   so some of them are moved to another seq id on the way; the report counts
   those moves.

The engine shows every logits row it is about to choose a token from. Each
request of the second pass is followed against its own solo run step by step,
the way bench.batch_check follows the sequences of a static batch. A reply
may leave its solo run (a fork), because llama.cpp computes different batch
shapes with different kernels; what tells that from a bookkeeping bug is read
off the logits, as bench.batch_check explains. A reply that differs from its
solo run without the logits showing a fork stops the check.

Last, the sequential engine (the server of Phases 1 to 3) is asked the same
questions and its replies are compared with the solo ones. It has no logits
to show, so a difference there is only reported. Nothing is timed and nothing
is written to disk.
"""

import argparse
import asyncio
import json
import logging
import statistics
import sys
from contextlib import asynccontextmanager
from dataclasses import replace

import httpx
import numpy as np
import uvicorn

from server.api import create_app
from server.config import Config
from server.engine import build_engine

from . import stats
from .batch_check import QUESTIONS, common_prefix, follow, top_k, verdict


@asynccontextmanager
async def serving(config: Config):
    """The server on a free local port, in this process: (engine, client)."""
    engine = build_engine(config)
    app = create_app(config, engine)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            task.result()
            raise RuntimeError("the server stopped while starting")
        await asyncio.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=None) as client:
            yield engine, client
    finally:
        server.should_exit = True
        await task


async def ask(client: httpx.AsyncClient, model: str, question: str, max_new: int, stream: bool) -> tuple[str, str, int]:
    """(reply, finish_reason, completion tokens) of one greedy request."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "max_tokens": max_new,
        "temperature": 0,
    }
    if not stream:
        resp = await client.post("/v1/chat/completions", json=body)
        resp.raise_for_status()
        reply = resp.json()
        choice = reply["choices"][0]
        return choice["message"]["content"], choice["finish_reason"], reply["usage"]["completion_tokens"]
    text, reason, tokens = "", None, None
    body |= {"stream": True, "stream_options": {"include_usage": True}}
    async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line.removeprefix("data: "))
            if "error" in chunk:
                raise RuntimeError(f"the stream ended with an error: {chunk['error']['message']}")
            for choice in chunk["choices"]:
                text += choice["delta"].get("content") or ""
                reason = choice["finish_reason"] or reason
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
    return text, reason, tokens


class Admissions(logging.Handler):
    """Keeps what the engine logs each time it admits requests: (admitted, then running, still waiting)."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.rows: list[tuple[int, int, int]] = []

    def emit(self, record: logging.LogRecord) -> None:
        if str(record.msg).startswith("step %d: admitted"):
            self.rows.append(tuple(record.args[1:]))


async def check(engine, client, model: str, questions: list[str], max_new: int, stagger: float) -> dict:
    """Both passes against one server. Raises if a reply differs from its solo run where the logits do not."""
    index = {question: i for i, question in enumerate(questions)}
    solo_steps: list[list] = [[] for _ in questions]
    mixed_up = []  # the control: every solo run measured against the previous question's

    def record(generation, row: np.ndarray) -> None:
        i = index[generation.messages[0]["content"]]
        step = len(solo_steps[i])
        if i and step < len(solo_steps[i - 1]):
            ids, values = solo_steps[i - 1][step]
            mixed_up.append(float(np.abs(row[ids] - values).max()))
        solo_steps[i].append(top_k(row))

    engine.on_logits = record
    solo = [await ask(client, model, question, max_new, stream=False) for question in questions]
    for i, (_, reason, tokens) in enumerate(solo):
        # A turn the model ends itself has one more row than tokens: the one that chose the end-of-turn token.
        if len(solo_steps[i]) != tokens + (reason == "stop"):
            raise RuntimeError(f"question {i}: {tokens} tokens ({reason}) but the engine showed {len(solo_steps[i])} rows")

    on_logits, shifts, forks = follow(solo_steps)
    seq_ids: dict[int, int] = {}
    moved = []  # a question, once for every time its request was seen on another seq id than before

    def followed(generation, row: np.ndarray) -> None:
        i = index[generation.messages[0]["content"]]
        if seq_ids.setdefault(i, generation.seq_id) != generation.seq_id:
            seq_ids[i] = generation.seq_id
            moved.append(i)
        on_logits(i, row)

    engine.on_logits = followed
    admissions = Admissions()
    engine_log = logging.getLogger("slm.engine")
    level = engine_log.level
    engine_log.addHandler(admissions)
    engine_log.setLevel(logging.INFO)  # admissions are logged at INFO, which nothing shows by default

    async def later(i: int, question: str) -> tuple[str, str, int]:
        await asyncio.sleep(i * stagger)
        return await ask(client, model, question, max_new, stream=True)

    try:
        together = await asyncio.gather(*(later(i, question) for i, question in enumerate(questions)))
    finally:
        engine_log.setLevel(level)
        engine_log.removeHandler(admissions)
        engine.on_logits = None
    for i, reply in enumerate(together):
        if reply != solo[i] and i not in forks:
            same = common_prefix(reply[0], solo[i][0])
            raise RuntimeError(f"question {i}: the reply differs from its solo run after {same} characters but the logits show no fork")
    return {
        "solo": solo,
        "together": together,
        "solo_steps": solo_steps,
        "mixed_up": mixed_up,
        "shifts": shifts,
        "forks": forks,
        "admissions": admissions.rows,
        "moved": moved,
    }


async def run(args: argparse.Namespace) -> int:
    # Without the prefix cache, or the replies "together" would start from cells the solo runs left.
    base = replace(Config.from_env(), scheduler=args.scheduler, prefix_cache=False)
    questions = QUESTIONS
    summary, details = [], []
    solo_replies: dict[int, list] = {}
    suspects = 0
    for max_seqs in sorted(set(args.max_seqs)):
        config = replace(base, max_seqs=max_seqs)
        async with serving(config) as (engine, client):
            result = await check(engine, client, config.model_id, questions, args.max_new, args.stagger)
        solo, forks, shifts = result["solo"], result["forks"], result["shifts"]
        solo_replies[max_seqs] = solo
        reasons = [reason for _, reason, _ in solo]
        margins = [float(values[0] - values[1]) for steps in result["solo_steps"] for _, values in steps]
        joins = [row for row in result["admissions"] if row[1] > row[0]]
        print(
            f"\n{config.model_id}, {args.scheduler}, {max_seqs} slots of {config.n_ctx} tokens, flash_attn "
            f"{str(config.flash_attn).lower()}: {len(questions)} questions, up to {args.max_new} new tokens each, greedy"
        )
        print(
            f"alone: {sum(tokens for _, _, tokens in solo)} tokens, {reasons.count('stop')} ended on their own after "
            f"{sorted(tokens for _, reason, tokens in solo if reason == 'stop')} tokens, "
            f"{reasons.count('length')} ran to the limit"
        )
        print(
            f"for scale: over the {len(margins)} solo steps, the top logit leads the runner-up by "
            f"{statistics.median(margins):.2f} at the median and by under {stats.percentile(margins, 1):.3f} "
            f"in 1% of them"
        )
        print(
            f"control: against the wrong question's solo run, the shift is {statistics.median(result['mixed_up']):.2f} "
            f"at the median and never under {min(result['mixed_up']):.2f} ({len(result['mixed_up'])} steps)"
        )
        print(
            f"together, one every {args.stagger} s: {sum(row[0] for row in result['admissions'])} admissions in "
            f"{len(result['admissions'])} steps, {sum(row[0] for row in joins)} of them into a batch that was already "
            f"running; up to {max(row[1] for row in result['admissions'])} running and "
            f"{max(row[2] for row in result['admissions'])} waiting at an admission; {len(result['moved'])} moves "
            f"to another seq id, of {len(set(result['moved']))} requests"
        )
        for i, fork in sorted(forks.items()):
            before = max(shifts[i], default=0.0)
            outcome = verdict(fork, before)
            suspects += outcome != "float drift"
            same = common_prefix(result["together"][i][0], solo[i][0])
            details.append(
                [
                    str(max_seqs),
                    str(i),
                    f"{fork.at} of {solo[i][2]}",
                    f"{fork.margin:.4f}",
                    f"{fork.shift:.4f}",
                    f"{before:.4f}",
                    "-" if fork.other is None else f"{fork.other:.4f}",
                    "-" if fork.rank is None else str(fork.rank),
                    repr(solo[i][0][same : same + 24]),
                    repr(result["together"][i][0][same : same + 24]),
                    outcome,
                ]
            )
        at = [fork.at for fork in forks.values()]
        followed = [shift for per_question in shifts for shift in per_question]
        spread = [statistics.median(followed), stats.percentile(followed, 99), max(followed)] if followed else []
        summary.append(
            [
                str(max_seqs),
                f"{len(questions) - len(forks)} of {len(questions)}",
                str(len(forks)),
                str(min(at)) if at else "-",
                *([f"{value:.4f}" for value in spread] or ["-", "-", "-"]),
            ]
        )

    print("\nshift = largest |together - solo| over the solo run's top logits, for every step up to a request's fork\n")
    print(stats.text_table(["slots", "identical", "forked", "earliest fork", "shift: median", "p99", "max"], summary))
    if details:
        print(
            "\nforks (shift at the fork and the largest before it; other question = the shift at the fork measured "
            "against the nearest\nother question's solo run instead; rank 2 = the request picked the solo runner-up)\n"
        )
        header = ["slots", "question", "at token", "solo margin", "shift", "shift before", "other question", "rank"]
        print(stats.text_table(header + ["solo goes on", "together goes on", "verdict"], details))
    print(f"\n{suspects or 'no'} fork{'' if suspects == 1 else 's'} that float drift does not explain")

    if not args.skip_sequential:
        config = replace(base, scheduler="sequential")
        async with serving(config) as (_, client):
            sequential = [await ask(client, config.model_id, question, args.max_new, stream=False) for question in questions]
        print()
        for max_seqs, solo in solo_replies.items():
            differing = [i for i, reply in enumerate(sequential) if reply != solo[i]]
            print(
                f"sequential engine against the solo replies with {max_seqs} slots: "
                f"{len(questions) - len(differing)} of {len(questions)} identical"
            )
            for i in differing:
                same = common_prefix(sequential[i][0], solo[i][0])
                print(
                    f"  question {i} differs after {same} characters: sequential {sequential[i][0][same : same + 24]!r} "
                    f"({sequential[i][2]} tokens, {sequential[i][1]}), solo {solo[i][0][same : same + 24]!r} "
                    f"({solo[i][2]} tokens, {solo[i][1]})"
                )
    return 1 if suspects else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare replies from the batching server with the same requests sent alone.")
    ap.add_argument("--max-seqs", type=int, nargs="+", default=[4, 8, 16], help="slots of the servers to check")
    ap.add_argument("--max-new", type=int, default=200, help="max_tokens of every request")
    ap.add_argument("--stagger", type=float, default=0.25, help="seconds between two arrivals in the second pass")
    ap.add_argument("--scheduler", choices=["static", "continuous"], default="continuous")
    ap.add_argument("--skip-sequential", action="store_true", help="do not compare with the sequential engine")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
