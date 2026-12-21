"""bench.kv_unified_step on a model that only records what it is asked."""

import llama_cpp
import numpy as np

from bench import kv_unified_step
from bench.kv_unified_step import chunk_sizes, count_passes, counting_asks, report_markdown, summarize, time_moves, time_round


class Recorder:
    """BatchedLlama's interface: every sequence's next token is 1, and each call is kept."""

    def __init__(self, n_seq_max, asks=None, passes=lambda feed: 1):
        self.n_seq_max = n_seq_max
        self.calls = []
        self.asks, self.passes = asks, passes

    def clear(self, seq):
        self.calls.append(("clear", seq))

    def move(self, src, dst):
        self.calls.append(("move", src, dst))

    def decode(self, feed):
        self.calls.append(("decode", {seq: list(tokens) for seq, tokens in feed.items()}))
        if self.asks is not None:
            self.asks[0] += 10 * self.passes(feed)
        return {seq: np.array([0.0, 1.0]) for seq in feed}


RUNNERS = [[10, 11], [20, 21, 22], [30]]
JOINER = list(range(100, 114))


def test_a_round_times_each_chunk_alone_then_the_same_chunk_with_a_token_of_every_running_sequence():
    llm = Recorder(4)
    out = time_round(llm, RUNNERS, JOINER, chunks=[4], plain_steps=2)
    calls = llm.calls[4:]  # after the four clears that empty the context
    running = {0: [1], 1: [1], 2: [1]}
    assert calls[:5] == [("decode", {0: RUNNERS[0]}), ("decode", {1: RUNNERS[1]}), ("decode", {2: RUNNERS[2]}), ("decode", running), ("decode", running)]
    slices = [JOINER[0:4], JOINER[4:8], JOINER[8:12]]
    apart = [call for piece in slices for call in (("decode", {3: piece}), ("decode", running))]
    together = [("decode", {**running, 3: piece}) for piece in slices]
    assert calls[5:] == [*apart, ("clear", 3), *together, ("clear", 3)]
    assert len(out["plain"]) == 2
    assert {kind: len(times) for kind, times in out["chunks"][4].items()} == {"alone": 3, "plain_after": 3, "together": 3}


def test_the_move_check_times_the_gap_and_then_closes_it_the_way_the_engine_does():
    llm = Recorder(4)
    out = time_moves(llm, RUNNERS, steps=2)
    steps = [call[1] for call in llm.calls if call[0] == "decode" and all(len(tokens) == 1 for tokens in call[1].values()) and len(call[1]) > 1]
    assert [sorted(feed) for feed in steps] == [[0, 2], [0, 2], [0, 1], [0, 1], [0, 1]]  # the gap at 1, then 2 moved into it
    assert [call for call in llm.calls if call[0] == "move"] == [("move", 2, 1)]
    assert (out["sequences"], len(out["gap"]), len(out["closed"])) == (2, 2, 2)
    assert out["move_call"] >= 0 and out["step_with_move"] > 0


def test_passes_are_counted_in_units_of_a_single_token_decode():
    asks = [0]
    two_if_mixed = lambda feed: 2 if len(feed) > 1 and max(map(len, feed.values())) > 1 else 1  # noqa: E731
    passes = count_passes(Recorder(4, asks, two_if_mixed), asks, RUNNERS, JOINER, chunks=[4])
    assert passes == {"unit_asks": 10, "one token": 1.0, "plain step": 1.0, "chunk 4 alone": 1.0, "chunk 4 with the running tokens": 2.0}


def test_the_ask_counter_is_installed_only_while_it_is_open():
    default = llama_cpp.llama_context_default_params
    assert not default().cb_eval
    with counting_asks() as asks:
        cparams = llama_cpp.llama_context_default_params()
        assert cparams.cb_eval and cparams.cb_eval(None, True, None) is False and asks == [1]
    assert llama_cpp.llama_context_default_params is default


def test_chunk_sizes_can_be_given_as_the_size_of_the_whole_step():
    assert chunk_sizes(["32", "512-N+1", "512"], 16) == [32, 497, 512]
    assert chunk_sizes(["128-N+1"], 8) == [121]


def test_the_summary_compares_chunk_by_chunk_and_the_report_shows_all_three_tables():
    rounds = [
        {"plain": [0.100, 0.102], "chunks": {64: {"alone": [0.20, 0.30, 0.40], "plain_after": [0.1] * 3, "together": [0.21, 0.32, 0.50]}}},
        {"plain": [0.098, 0.100], "chunks": {64: {"alone": [0.20, 0.30, 0.40], "plain_after": [0.1] * 3, "together": [0.21, 0.32, 0.50]}}},
    ]
    moves = {"sequences": 6, "gap": [0.12, 0.12], "move_call": 0.0002, "step_with_move": 0.111, "closed": [0.10, 0.10]}
    summary = summarize(rounds, moves, [64])
    chunk = summary["chunks"][64]
    assert round(summary["plain_ms"]) == 100 and round(chunk["alone_ms"]) == 300 and round(chunk["together_ms"]) == 320
    assert round(chunk["extra_ms"]) == 20 and round(chunk["extra_in_plain_steps"], 1) == 0.2  # the median of +10, +20, +100
    assert round(chunk["apart_ms"]) == 400
    assert summary["moves"] == {"sequences": 6, "gap_ms": 120.0, "closed_ms": 100.0, "move_call_ms": 0.2, "step_with_move_ms": 111.0}

    meta = dict(
        date="d", model="m", flash_attn=True, n_ctx_seq=4096, platform="p", python="3", power="AC Power", battery_start=80,
        battery_end=80, commit="abc", scenario="baseline_mix", seed=42, joiner_tokens=1606, rounds=2, plain_steps=2,
    )
    passes = {"unit_asks": 10, "one token": 1.0, "plain step": 1.0, "chunk 64 alone": 1.0, "chunk 64 with the running tokens": 2.0}
    results = [
        {"n_seqs": 8, "layout": "per-sequence streams", "summary": summary, "passes": passes},
        {"n_seqs": 8, "layout": "shared buffer, n_ubatch 512", "summary": None, "passes": passes},  # counted, not timed
    ]
    report = report_markdown("toy", meta, results, "a note")
    assert "| 8 | per-sequence streams | 64 | 71 | 100.0 | 300.0 | 400.0 | 320.0 | +20.0 | 0.20 |" in report
    assert "| 8 | shared buffer, n_ubatch 512 | 10 | 1.00 | 1.00 | 1.00 | 2.00 |" in report
    assert "| 8 | per-sequence streams | 6 | 120.0 | 100.0 | 0.20 | 111.0 |" in report
    assert report.count("shared buffer, n_ubatch 512") == 1 and "a note" in report
    assert kv_unified_step.LAYOUTS == {"per-sequence streams": False, "shared buffer": True}
