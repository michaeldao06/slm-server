"""Measure prefill speed (prompt evaluation) at several prompt lengths.

    python -m bench.prefill [target_tokens ...]      # default: 50 500 1500 3000

Loads the configured model in-process (no HTTP, no queue) and, for each
prompt, times engine.generate_stream() up to its first token with
max_tokens=1. Prefill tok/s is prompt_tokens divided by that time, so it
includes tokenizing the prompt and sampling one token.

Prompts come from loadgen.make_prompt, each opening with a different word
from the one before, so the only KV-cache prefix shared with the previous
prompt is the chat template's leading token. Lengths are visited round-robin so drift over the
session spreads evenly across them.
"""

import itertools
import random
import statistics
import sys
import time

from server.config import Config
from server.engine import GenParams, LlamaEngine

from .loadgen import WORDS, make_prompt

REPEATS = 5


def prompt_near(engine, rng: random.Random, openers, target: int) -> list[dict]:
    """A fresh prompt of roughly `target` tokens, opening with the next word of `openers`."""
    opener = next(openers)
    messages = [{"role": "user", "content": make_prompt(rng, opener, target)}]
    words = round(target * target / engine.count_tokens(messages))
    return [{"role": "user", "content": make_prompt(rng, opener, words)}]


def time_prefill(engine, messages: list[dict]) -> tuple[int, float]:
    """(prompt tokens, seconds from the call to the engine's first event).
    The first event is a text delta, or "done" if the one sampled token was
    end-of-turn or had no text; either way the prompt has been evaluated by
    then. The rest of the stream is drained so the engine is idle again."""
    t0 = time.perf_counter()
    first = result = None
    for kind, payload in engine.generate_stream(messages, GenParams(max_tokens=1, temperature=0.0)):
        if first is None:
            first = time.perf_counter() - t0
        if kind == "done":
            result = payload
    if result is None:
        raise RuntimeError("the engine ended the generation without a done event")
    return result.prompt_tokens, first


def measure(engine, targets: list[int], repeats: int = REPEATS) -> dict[int, list[tuple[int, float]]]:
    """(prompt tokens, seconds) for `repeats` fresh prompts at each target, one round of all targets at a time."""
    rng = random.Random(0)
    # Cycled, so any number of prompts is possible. Neighbouring prompts still open with
    # different words, which is all the prefix reuse between consecutive prompts depends on.
    openers = itertools.cycle(rng.sample(WORDS, len(WORDS)))
    time_prefill(engine, prompt_near(engine, rng, openers, 200))  # warm-up
    samples: dict[int, list[tuple[int, float]]] = {t: [] for t in targets}
    for _ in range(repeats):
        for target in targets:
            samples[target].append(time_prefill(engine, prompt_near(engine, rng, openers, target)))
    return samples


def table(samples: dict[int, list[tuple[int, float]]]) -> list[str]:
    repeats = len(next(iter(samples.values())))
    lines = [
        f"| target | prompt tokens | time to first token, median of {repeats} (ms) | prefill tok/s, median | min–max |",
        "|---|---|---|---|---|",
    ]
    for target, runs in samples.items():
        rates = [tokens / seconds for tokens, seconds in runs]
        tokens = sorted({tokens for tokens, _ in runs})
        token_range = str(tokens[0]) if len(tokens) == 1 else f"{tokens[0]}–{tokens[-1]}"
        lines.append(
            f"| ~{target} | {token_range} | {statistics.median(s for _, s in runs) * 1000:.0f} "
            f"| {statistics.median(rates):.0f} | {min(rates):.0f}–{max(rates):.0f} |"
        )
    return lines


def main() -> None:
    targets = [int(a) for a in sys.argv[1:]] or [50, 500, 1500, 3000]
    engine = LlamaEngine(Config.from_env())
    engine.load()
    print("\n".join(table(measure(engine, targets))))


if __name__ == "__main__":
    main()
