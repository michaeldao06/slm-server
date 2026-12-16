"""Measure prefill speed (prompt evaluation) at several prompt lengths.

    python -m bench.prefill [target_tokens ...]      # default: 50 500 1500 3000

Loads the configured model in-process (no HTTP, no queue) and, for each
prompt, times engine.generate_stream() up to its first token with
max_tokens=1. Prefill tok/s is prompt_tokens divided by that time, so it
includes tokenizing the prompt and sampling one token.

Prompts come from loadgen.make_prompt with a different opening word each
time, so the only KV-cache prefix shared with the previous prompt is the chat
template's leading token. Lengths are visited round-robin so drift over the
session spreads evenly across them.
"""

import random
import statistics
import sys
import time

from server.config import Config
from server.engine import GenParams, LlamaEngine

from .loadgen import WORDS, make_prompt

REPEATS = 5


def main() -> None:
    targets = [int(a) for a in sys.argv[1:]] or [50, 500, 1500, 3000]
    engine = LlamaEngine(Config.from_env())
    engine.load()
    rng = random.Random(0)
    openers = iter(rng.sample(WORDS, len(WORDS)))

    def prompt_near(target: int) -> list[dict]:
        """A fresh prompt of roughly `target` tokens."""
        opener = next(openers)
        messages = [{"role": "user", "content": make_prompt(rng, opener, target)}]
        words = round(target * target / engine.count_tokens(messages))
        return [{"role": "user", "content": make_prompt(rng, opener, words)}]

    def time_prefill(messages: list[dict]) -> tuple[int, float]:
        t0 = time.perf_counter()
        events = engine.generate_stream(messages, GenParams(max_tokens=1, temperature=0.0))
        next(events)
        elapsed = time.perf_counter() - t0
        result = [payload for kind, payload in events if kind == "done"][0]
        return result.prompt_tokens, elapsed

    time_prefill(prompt_near(200))  # warm-up
    samples: dict[int, list[tuple[int, float]]] = {t: [] for t in targets}
    for _ in range(REPEATS):
        for target in targets:
            samples[target].append(time_prefill(prompt_near(target)))

    print(f"| target | prompt tokens | time to first token, median of {REPEATS} (ms) | prefill tok/s, median | min–max |")
    print("|---|---|---|---|---|")
    for target, runs in samples.items():
        rates = [tokens / seconds for tokens, seconds in runs]
        tokens = sorted({tokens for tokens, _ in runs})
        token_range = str(tokens[0]) if len(tokens) == 1 else f"{tokens[0]}–{tokens[-1]}"
        print(
            f"| ~{target} | {token_range} | {statistics.median(s for _, s in runs) * 1000:.0f} "
            f"| {statistics.median(rates):.0f} | {min(rates):.0f}–{max(rates):.0f} |"
        )


if __name__ == "__main__":
    main()
