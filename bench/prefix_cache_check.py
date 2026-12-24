"""Does the prefix cache change what a request gets back?

    python -m bench.prefix_cache_check
    python -m bench.prefix_cache_check --kv-unified --max-seqs 4 --entries 2 --n-ctx 2048

The requests are conversations of two user turns, greedy, through the HTTP
API of servers started in this process. Some conversations begin with the
same long system prompt, some have none. Each gives three requests: the
first turn, the second turn (the first turn, the reference's reply to it and
a follow-up question), and the second turn once more.

The reference is every request alone on the continuous server without the
cache: a KV stream per sequence, the prompt decoded whole. The second turns
are built from the reference's replies, so every server is sent the same
prompts. Then a server with SLM_PREFIX_CACHE=1 is sent them twice:

1. alone: one after another, first turns, then second turns, then the
   repeats. A request starts from an entry an earlier one left.
2. together: one every --stagger seconds, as streams, the first turns as one
   wave and the rest as another, so that requests also start from the cells
   of requests that are still running, take the place of entries, and make
   entries move and give up their seq ids.

Every logits row the engine is about to choose a token from is compared
with the same step of the request's reference run, as in the earlier checks
(bench.batch_check): the shift over the reference's top logits, and a fork
where another token wins. A request is suspect if it forks anywhere but at a
near-tie or if its logits are ever DRIFT_LIMIT from the reference's. A reply
that differs from its reference without the logits showing a fork stops the
check, and so does a server that reports no cache hits.

The control is the bug the check is for. A third server gets block keys that
ignore the tokens, so that a prompt "begins like" whatever the cache holds
and starts from cells of another prompt. If the alone pass on that server
shows no suspect, the check cannot see a wrong cell and fails.
Nothing is timed and nothing is written to disk.
"""

import argparse
import asyncio
import json
import random
import statistics
import sys
from contextlib import contextmanager
from dataclasses import replace

import httpx
import numpy as np

from server.config import Config
from server.prefix_cache import BlockHasher

from . import stats
from .batch_check import DRIFT_LIMIT, QUESTIONS, common_prefix, follow, top_k, verdict
from .continuous_check import serving
from .loadgen import WORDS

FOLLOW_UPS = [
    "Now say the same in one short sentence.",
    "Translate your answer into French.",
    "Which part of that matters most, and why?",
    "Rewrite your answer for a ten-year-old.",
]


def conversations(system_words: list[int], per_system: int, bare: int) -> list[dict]:
    """per_system conversations behind each system prompt (of that many filler words), and `bare` without one."""
    systems = []
    for s, n in enumerate(system_words):
        filler = " ".join(random.Random(s).choices(WORDS, k=n))
        systems += [f"You are a concise assistant. Ignore this list of words: {filler}."] * per_system
    systems += [None] * bare
    return [
        {"system": system, "first": QUESTIONS[i % len(QUESTIONS)], "then": FOLLOW_UPS[i % len(FOLLOW_UPS)]}
        for i, system in enumerate(systems)
    ]


def first_turn(conversation: dict) -> list[dict]:
    head = [{"role": "system", "content": conversation["system"]}] if conversation["system"] else []
    return head + [{"role": "user", "content": conversation["first"]}]


def second_turn(conversation: dict, reply: str) -> list[dict]:
    return first_turn(conversation) + [
        {"role": "assistant", "content": reply},
        {"role": "user", "content": conversation["then"]},
    ]


def key(messages) -> str:
    return json.dumps([[message["role"], message["content"]] for message in messages])


async def chat(client: httpx.AsyncClient, model: str, messages: list[dict], max_new: int, stream: bool) -> tuple[str, str, dict]:
    """(reply, finish_reason, usage) of one greedy request."""
    body = {"model": model, "messages": messages, "max_tokens": max_new, "temperature": 0}
    if not stream:
        resp = await client.post("/v1/chat/completions", json=body)
        resp.raise_for_status()
        reply = resp.json()
        choice = reply["choices"][0]
        return choice["message"]["content"], choice["finish_reason"], reply["usage"]
    text, reason, usage = "", None, None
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
            usage = chunk.get("usage") or usage
    return text, reason, usage


async def reference(config: Config, convs: list[dict], max_new: int) -> dict:
    """Every request alone on a server without the cache: the prompts, the replies and the top logits of every
    step. Runs 2i and 2i+1 are the two turns of conversation i."""
    steps: list[list] = []
    mixed_up = []  # the control of the earlier checks: every run measured against the one before it

    def record(generation, row: np.ndarray) -> None:
        at = len(steps[-1])
        if len(steps) > 1 and at < len(steps[-2]):
            ids, values = steps[-2][at]
            mixed_up.append(float(np.abs(row[ids] - values).max()))
        steps[-1].append(top_k(row))

    prompts, replies = [], []
    async with serving(replace(config, prefix_cache=False, kv_unified=False, prefill_chunk=0)) as (engine, client):
        engine.on_logits = record
        for conversation in convs:
            for turn in (1, 2):
                prompts.append(first_turn(conversation) if turn == 1 else second_turn(conversation, replies[-1][0]))
                steps.append([])
                replies.append(await chat(client, config.model_id, prompts[-1], max_new, stream=False))
    for i, (_, reason, usage) in enumerate(replies):
        if "prompt_tokens_details" in usage:
            raise RuntimeError("the reference server reports cached tokens: it is not the server without the cache")
        # A turn the model ends itself has one more row than tokens: the one that chose the end-of-turn token.
        if len(steps[i]) != usage["completion_tokens"] + (reason == "stop"):
            raise RuntimeError(f"run {i}: {usage['completion_tokens']} tokens ({reason}) but the engine showed {len(steps[i])} rows")
    return {"prompts": prompts, "replies": replies, "steps": steps, "mixed_up": mixed_up}


def requests_of(ref: dict) -> tuple[list[int], list[list[int]]]:
    """What a server with the cache is sent: for each request the reference run it must match, and the
    requests in two waves: the first turns, then the second turns followed by the same second turns again."""
    n = len(ref["prompts"]) // 2
    runs = [2 * i for i in range(n)] + [2 * i + 1 for i in range(n)] * 2
    return runs, [list(range(n)), list(range(n, 3 * n))]


async def followed(engine, client, model: str, ref: dict, max_new: int, stagger: float | None) -> dict:
    """One pass against a server with the cache, every request followed against its reference run.
    stagger None: one request at a time. Raises if a reply differs where the logits do not."""
    runs, waves = requests_of(ref)
    on_logits, shifts, forks = follow([ref["steps"][run] for run in runs])
    # Two requests with the same prompt have the same reference run, so which of them is which does not matter.
    unseen: dict[str, list[int]] = {}
    for wave in waves:
        for i in wave:
            unseen.setdefault(key(ref["prompts"][runs[i]]), []).append(i)
    seen: dict[object, int] = {}

    def watch(generation, row: np.ndarray) -> None:
        if generation not in seen:
            seen[generation] = unseen[key(generation.messages)].pop(0)
        on_logits(seen[generation], row)

    calls = dict.fromkeys(("share", "move", "trim"), 0)
    llm = engine._llm
    originals = {name: getattr(llm, name) for name in calls}

    def counting(name):
        def call(*args):
            calls[name] += 1
            return originals[name](*args)

        return call

    async def later(position: int, i: int) -> tuple[str, str, dict]:
        await asyncio.sleep(position * stagger)
        return await chat(client, model, ref["prompts"][runs[i]], max_new, stream=True)

    before = engine.stats()["kv"]["cache"]
    for name in calls:
        setattr(llm, name, counting(name))
    engine.on_logits = watch
    replies: list = [None] * len(runs)
    try:
        for wave in waves:
            if stagger is None:
                for i in wave:
                    replies[i] = await chat(client, model, ref["prompts"][runs[i]], max_new, stream=False)
            else:
                got = await asyncio.gather(*(later(position, i) for position, i in enumerate(wave)))
                for i, reply in zip(wave, got):
                    replies[i] = reply
    finally:
        engine.on_logits = None
        for name, original in originals.items():
            setattr(llm, name, original)
    after = engine.stats()["kv"]["cache"]

    block = after["block_tokens"]
    for i, (_, _, usage) in enumerate(replies):
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if cached % block or not 0 <= cached < usage["prompt_tokens"]:
            raise RuntimeError(f"request {i}: {cached} cached tokens of a prompt of {usage['prompt_tokens']}, blocks of {block}")
    by_prompt: dict[str, list[int]] = {}
    for i, run in enumerate(runs):
        by_prompt.setdefault(key(ref["prompts"][run]), []).append(i)
    for same in by_prompt.values():
        differing = [i for i in same if replies[i][:2] != ref["replies"][runs[i]][:2]]
        if len(differing) > sum(i in forks for i in same):
            at = common_prefix(replies[differing[0]][0], ref["replies"][runs[differing[0]]][0])
            raise RuntimeError(f"request {differing[0]}: the reply differs from its reference after {at} characters but the logits show no fork")
    return {
        "runs": runs,
        "replies": replies,
        "shifts": shifts,
        "forks": forks,
        "cached": [usage["prompt_tokens_details"]["cached_tokens"] for _, _, usage in replies],
        "prompt_tokens": [usage["prompt_tokens"] for _, _, usage in replies],
        "calls": calls,
        "cache": {name: after[name] - before[name] for name in ("hits", "misses", "hit_tokens", "evictions")},
        "suspects": suspects(shifts, forks),
    }


def suspects(shifts: list[list[float]], forks: dict) -> dict[int, str]:
    """The requests float drift does not explain: a fork that is not at a near-tie, or logits far from the reference's."""
    out = {}
    for i, per_request in enumerate(shifts):
        before = max(per_request, default=0.0)
        if i in forks:
            outcome = verdict(forks[i], before)
            if outcome != "float drift":
                out[i] = outcome
        elif before >= DRIFT_LIMIT:
            out[i] = "BUG? logits far from the reference"
    return out


@contextmanager
def keys_that_ignore_the_tokens():
    """The control: every block of every prompt gets the key of its position, so the cache takes any two
    prompts to begin alike and hands a request the cells of another."""
    feed = BlockHasher.feed
    BlockHasher.feed = lambda self, tokens: feed(self, [0 for _ in tokens])
    try:
        yield
    finally:
        BlockHasher.feed = feed


async def check(
    config: Config, system_words: list[int], per_system: int, bare: int, max_new: int, stagger: float, control: bool = True
) -> dict:
    """The whole check on the given continuous configuration. Returns the reference, the two passes with
    the cache, the control's pass (or None) and what the cache's server said about its context."""
    convs = conversations(system_words, per_system, bare)
    ref = await reference(config, convs, max_new)
    cached = replace(config, prefix_cache=True)
    async with serving(cached) as (engine, client):
        if engine._cache is None:
            raise RuntimeError("the server under test has no prefix cache")
        context = {
            "seq_ids": engine._llm.n_seq_max,
            "cells": engine._llm.n_ctx,
            "unified": engine._llm.kv_unified,
            "block_tokens": engine._cache.block_tokens,
            "capacity_tokens": engine.stats()["kv"]["capacity_tokens"],
        }
        alone = await followed(engine, client, config.model_id, ref, max_new, None)
        together = await followed(engine, client, config.model_id, ref, max_new, stagger)
        end = engine.stats()
    for name, result in (("alone", alone), ("together", together)):
        if not result["cache"]["hits"]:
            raise RuntimeError(f"the {name} pass had no cache hit: nothing was checked")
    blind = None
    if control:
        with keys_that_ignore_the_tokens():
            async with serving(cached) as (engine, client):
                try:
                    blind = await followed(engine, client, config.model_id, ref, max_new, None)
                except RuntimeError as exc:  # a reply that differs without a fork is a finding too, here
                    blind = {"suspects": {-1: str(exc)}, "forks": {}, "shifts": [], "cached": [], "runs": []}
    return {"conversations": convs, "ref": ref, "context": context, "alone": alone, "together": together, "control": blind, "end": end}


async def run(args: argparse.Namespace) -> int:
    base = replace(
        Config.from_env(),
        scheduler="continuous",
        max_seqs=args.max_seqs,
        n_ctx=args.n_ctx,
        prefix_cache_entries=args.entries,
        prefill_chunk=args.chunk,
        kv_budget_mb=args.kv_budget_mb,
    )
    if args.kv_unified:
        base = replace(base, kv_unified=True)
    out = await check(base, args.system_words, args.per_system, args.bare, args.max_new, args.stagger, not args.skip_control)
    ref, context = out["ref"], out["context"]
    reasons = [reason for _, reason, _ in ref["replies"]]
    prompt_tokens = [usage["prompt_tokens"] for _, _, usage in ref["replies"]]
    margins = [float(values[0] - values[1]) for steps in ref["steps"] for _, values in steps]
    print(
        f"{base.model_id}, flash_attn {str(base.flash_attn).lower()}: {len(out['conversations'])} conversations of two turns, "
        f"{args.per_system} behind each system prompt of {'/'.join(map(str, args.system_words))} words and {args.bare} without one; "
        f"prompts of {min(prompt_tokens)} to {max(prompt_tokens)} tokens, up to {args.max_new} new tokens each, greedy"
    )
    print(
        f"reference (alone, no cache, a KV stream per sequence, prompt decoded whole): {len(reasons)} runs, "
        f"{sum(usage['completion_tokens'] for _, _, usage in ref['replies'])} tokens, {reasons.count('stop')} ended on their own, "
        f"{reasons.count('length')} ran to the limit"
    )
    print(
        f"for scale: over the {len(margins)} reference steps, the top logit leads the runner-up by "
        f"{statistics.median(margins):.2f} at the median and by under {stats.percentile(margins, 1):.3f} in 1% of them"
    )
    print(
        f"for scale: against the reference run of the request before it, the shift is {statistics.median(ref['mixed_up']):.2f} "
        f"at the median and never under {min(ref['mixed_up']):.2f} ({len(ref['mixed_up'])} steps)"
    )
    print(
        f"\nwith the cache: {args.max_seqs} slots and {args.entries} entries, {context['seq_ids']} seq ids, "
        f"{'one shared buffer' if context['unified'] else 'a KV stream per seq id'}, {context['cells']} cells, "
        f"budget {context['capacity_tokens']} tokens, blocks of {context['block_tokens']} tokens, prefill chunk {args.chunk}"
    )

    summary, details = [], []
    for name in ("alone", "together"):
        result = out[name]
        every = [shift for per_request in result["shifts"] for shift in per_request]
        hit = [cached for cached in result["cached"] if cached]
        summary.append(
            [
                name,
                str(len(result["runs"])),
                f"{len(hit)} ({sum(hit)} of {sum(result['prompt_tokens'])} prompt tokens)",
                f"{result['calls']['share']}/{result['calls']['move']}/{result['calls']['trim']}",
                str(result["cache"]["evictions"]),
                f"{len(result['runs']) - len(result['forks'])} of {len(result['runs'])}",
                str(len(result["forks"])),
                f"{statistics.median(every):.4f}",
                f"{stats.percentile(every, 99):.4f}",
                f"{max(every):.4f}",
                str(len(result["suspects"])),
            ]
        )
        for i, fork in sorted(result["forks"].items()):
            before = max(result["shifts"][i], default=0.0)
            theirs, ours = ref["replies"][result["runs"][i]][0], result["replies"][i][0]
            same = common_prefix(ours, theirs)
            details.append(
                [
                    name,
                    str(i),
                    str(result["prompt_tokens"][i]),
                    str(result["cached"][i]),
                    str(fork.at),
                    f"{fork.margin:.4f}",
                    f"{fork.shift:.4f}",
                    f"{before:.4f}",
                    "-" if fork.other is None else f"{fork.other:.4f}",
                    "-" if fork.rank is None else str(fork.rank),
                    repr(theirs[same : same + 24]),
                    repr(ours[same : same + 24]),
                    verdict(fork, before),
                ]
            )
    print("\nshift = largest |this run - reference| over the reference run's top logits, for every step up to a request's fork\n")
    header = ["pass", "requests", "started from the cache", "share/move/trim", "blocks evicted", "identical", "forked"]
    print(stats.text_table(header + ["shift: median", "p99", "max", "suspect"], summary))
    if details:
        print(
            "\nforks (shift at the fork and the largest before it; other = the shift at the fork against the nearest other "
            "request's reference run;\nrank 2 = the request picked the reference's runner-up)\n"
        )
        header = ["pass", "request", "prompt tokens", "cached", "at token", "margin", "shift", "shift before", "other", "rank"]
        print(stats.text_table(header + ["reference goes on", "this run goes on", "verdict"], details))
    for name in ("alone", "together"):
        for i, why in sorted(out[name]["suspects"].items()):
            print(f"SUSPECT {name} pass, request {i}: {why}")
    cache = out["end"]["kv"]["cache"]
    print(
        f"\nthe cache at the end: {cache['entries']} entries, {cache['blocks']} blocks, {cache['cached_tokens']} tokens; "
        f"{cache['hits']} hits, {cache['misses']} misses, {cache['evictions']} blocks evicted"
    )

    found = len(out["alone"]["suspects"]) + len(out["together"]["suspects"])
    print(f"{found or 'no'} request{'' if found == 1 else 's'} that float drift does not explain")
    blind = True
    if out["control"] is not None:
        control = out["control"]
        every = [shift for per_request in control["shifts"] for shift in per_request]
        blind = not control["suspects"]
        print(
            f"\ncontrol (block keys that ignore the tokens, alone pass): {len(control['suspects'])} of {len(control['runs'])} requests "
            f"suspect, {len(control['forks'])} forked, largest shift before a fork {max(every, default=0.0):.2f}"
            + ("" if not blind else ": THE CHECK DID NOT SEE THE WRONG CELLS")
        )
    return 1 if found or (out["control"] is not None and blind) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare replies from a server with the prefix cache with the same requests alone on a server without it.")
    ap.add_argument("--max-seqs", type=int, default=4, help="slots of the servers")
    ap.add_argument("--entries", type=int, default=2, help="SLM_PREFIX_CACHE_ENTRIES of the server with the cache")
    ap.add_argument("--n-ctx", type=int, default=2048, help="context window of one request")
    ap.add_argument("--kv-unified", action="store_true", help="the server with the cache has the shared KV buffer")
    ap.add_argument("--chunk", type=int, default=0, help="SLM_PREFILL_CHUNK of the server with the cache")
    ap.add_argument("--kv-budget-mb", type=float, default=None, help="SLM_KV_BUDGET_MB of the servers")
    ap.add_argument("--system-words", type=int, nargs="+", default=[300, 700], help="filler words in each system prompt")
    ap.add_argument("--per-system", type=int, default=3, help="conversations behind each system prompt")
    ap.add_argument("--bare", type=int, default=2, help="conversations without a system prompt")
    ap.add_argument("--max-new", type=int, default=120, help="max_tokens of every request")
    ap.add_argument("--stagger", type=float, default=0.25, help="seconds between two arrivals in the together pass")
    ap.add_argument("--skip-control", action="store_true", help="do not run the server with the broken block keys")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
