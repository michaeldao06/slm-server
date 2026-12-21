"""bench.kv_unified_step on a model that only records what it is asked."""

from pathlib import Path

import llama_cpp
import numpy as np

from bench import chunked_prefill, kv_unified, kv_unified_step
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

    # With another N the "K-N+1" chunks are other sizes, so its passes are another table.
    other = {"unit_asks": 10, "one token": 1.0, "plain step": 1.0, "chunk 49 alone": 1.0, "chunk 49 with the running tokens": 1.0}
    both = report_markdown("toy", meta, [*results, {"n_seqs": 16, "layout": "shared buffer", "summary": None, "passes": other}], "")
    assert "| N | layout | graph nodes asked for one token | one token | plain step | chunk 49 alone |" in both
    assert "| 16 | shared buffer | 10 | 1.00 | 1.00 | 1.00 | 1.00 |" in both
    assert kv_unified_step.LAYOUTS == {"per-sequence streams": False, "shared buffer": True}


# --- bench.kv_unified: the gate and the pause, read from results ---


def test_the_gate_is_three_clauses_against_the_baseline():
    baseline = {"latency_s_p50_256": 50.0, "throughput_tok_s": 40.0, "latency_s_p99_32": 20.0}
    passing = kv_unified.gate(baseline, {"latency_s_p50_256": 47.4, "throughput_tok_s": 39.3, "latency_s_p99_32": 21.9})
    assert [clause for clause, _, _ in passing] == [
        "256-token median at least 5% faster",
        "throughput no more than 2% lower",
        "short p99 no more than 10% worse",
    ]
    assert [met for _, _, met in passing] == [True, True, True]
    assert [round(change, 4) for _, change, _ in passing] == [-0.052, -0.0175, 0.095]
    failing = kv_unified.gate(baseline, {"latency_s_p50_256": 47.6, "throughput_tok_s": 39.1, "latency_s_p99_32": 22.1})
    assert [met for _, _, met in failing] == [False, False, False]
    # faster, more throughput and a better p99 than the baseline is not a failure of any clause
    better = kv_unified.gate(baseline, {"latency_s_p50_256": 40.0, "throughput_tok_s": 44.0, "latency_s_p99_32": 15.0})
    assert [met for _, _, met in better] == [True, True, True]


def test_the_longest_pause_of_a_run_is_the_idle_line_that_counts_the_runs_requests(monkeypatch, tmp_path):
    monkeypatch.setattr(kv_unified, "RESULTS_DIR", tmp_path)
    (tmp_path / "r.server.log").write_text(
        "# the engine\n"
        "2026-12-21 10:00:00,000 slm.engine step 1: admitted 1, 0 running, 1 waiting\n"
        "2026-12-21 10:00:05,000 slm.engine idle after 2 requests: longest pause between two tokens of a request 2950 ms\n"
        "2026-12-21 10:03:05,000 slm.engine idle after 48 requests: longest pause between two tokens of a request 11873 ms\n"
        "2026-12-21 10:03:09,000 slm.engine idle after 2 requests: longest pause between two tokens of a request 2940 ms\n"
        "2026-12-21 10:06:09,000 slm.engine idle after 50 requests: longest pause between two tokens of a request 1034 ms\n"
    )
    assert kv_unified.pauses("r", 48) == [11.873, 1.034]  # a warm-up that ran into its run still counts as the run


def test_the_engine_line_the_report_reads_is_the_one_the_engine_writes():
    line = "idle after %d requests: longest pause between two tokens of a request %.0f ms" % (48, 1034.4)
    assert kv_unified.IDLE.findall(line) == [("48", "1034")]
    source = (Path(kv_unified.__file__).parent.parent / "server" / "engine.py").read_text()
    assert '"idle after %d requests: longest pause between two tokens of a request %.0f ms"' in source


def test_the_comparison_chart_takes_the_pause_as_a_fifth_column():
    numbers = {"throughput_tok_s": 36.8, "ttft_s_p50": 1.3, "latency_s_p99_32": 17.3, "latency_s_p50_256": 53.0, "pause_s": 11.8}
    groups = [("8 clients", {"streams, chunk 0": numbers, "unified, chunk 512": {**numbers, "pause_s": 1.1}})]
    four = chunked_prefill.chart_svg("t", "s", groups)
    five = chunked_prefill.chart_svg("t", "s", groups, [*chunked_prefill.CHART, kv_unified.PAUSE_CHART])
    assert "Longest pause between two tokens" in five and "Longest pause" not in four
    assert "11.8 s" in five and "1.1 s" in five and "-91%" in five


# --- the quiet-machine checks ---


def test_one_quiet_look_is_not_enough_when_a_test_loop_leaves_gaps(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(kv_unified.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(kv_unified.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(kv_unified, "gpu_percent", lambda: 4)
    looks = []

    def single_look(own, limit_s, say):
        looks.append(clock[0])
        while kv_unified.others(own):
            clock[0] += 1
        return [0, 0, 0]

    monkeypatch.setattr(kv_unified, "wait_until_quiet", single_look)
    # A pytest process shows up 10 s after the first quiet look and runs for 2 s.
    monkeypatch.setattr(kv_unified, "others", lambda own: ["7 in /elsewhere: python -m pytest"] if 10 <= clock[0] < 12 else [])
    said = []
    assert kv_unified.wait_until_still_quiet(None, 600, said.append, hold_s=30) == [4, 4, 4]
    assert looks == [0.0, 10.0]  # the half minute started over
    assert said == ["quiet, but not for 30 s: 7 in /elsewhere: python -m pytest"]
    assert clock[0] >= 12 + 30


def test_processes_that_appear_during_a_measurement_are_named_once_each(monkeypatch):
    rounds = iter([[], ["7 in /a: python -m pytest tests"], ["8 in /a: python -m pytest tests", "9 in /b: uvicorn app"]])
    power = ["Now drawing from 'AC Power'"]
    monkeypatch.setattr(kv_unified, "others", lambda own: next(rounds, []))
    monkeypatch.setattr(kv_unified, "_out", lambda *args: power[0])
    said = []
    with kv_unified.noticing(said.append, every_s=0.01) as seen:
        while len(said) < 2:
            pass
        power[0] = "Now drawing from 'Battery Power'"
        while len(said) < 3:
            pass
    assert said == [
        "during the measurement: /a: python -m pytest tests",
        "during the measurement: /b: uvicorn app",
        "during the measurement: not on AC power",
    ]
    assert seen == {"/a: python -m pytest tests", "/b: uvicorn app", "not on AC power"}
    power[0] = "Now drawing from 'AC Power'"
    with kv_unified.noticing(said.append, every_s=0.01) as seen:
        pass
    assert seen == set()
