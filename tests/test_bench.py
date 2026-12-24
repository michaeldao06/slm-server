import argparse
import asyncio
import hashlib
import itertools
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from bench import batch_check, batch_sweep, compare, continuous_check, kv_layout, loadgen, prefill, stats
from bench.loadgen import INSTRUCTION, WORDS, Scenario, plan, run_once
from server.api import create_app
from server.config import Config
from server.engine import BatchedEngine, BatchRun, BatchStep, GenResult, MockEngine, check_config
from server.metrics import Metrics
from server.scheduler import StepResult


@pytest.fixture
def anyio_backend():
    return "asyncio"


def scenario(**overrides) -> Scenario:
    base = dict(
        name="t",
        concurrency=3,
        num_requests=12,
        warmup_requests=2,
        seed=7,
        prompt_words=[40, 120],
        max_tokens=[4, 8, 64],
    )
    return Scenario(**{**base, **overrides})


def record(**overrides) -> dict:
    base = dict(
        index=0,
        prompt_words=50,
        max_tokens=32,
        started_s=0.0,
        ttft_s=1.0,
        latency_s=2.0,
        prompt_tokens=60,
        completion_tokens=32,
        decode_tok_s=40.0,
        finish_reason="length",
        error=None,
    )
    return {**base, **overrides}


def test_percentile_interpolates():
    assert stats.percentile([], 50) is None
    assert stats.percentile([5.0], 99) == 5.0
    assert stats.percentile([1, 2, 3, 4], 50) == 2.5
    assert stats.percentile([4, 1, 3, 2], 0) == 1
    assert stats.percentile([1, 2, 3, 4], 100) == 4
    assert stats.percentile(list(range(101)), 95) == 95
    assert stats.percentile([10, 20], 25) == 12.5


def test_summarize_uses_usage_tokens_and_excludes_errors():
    records = [
        record(completion_tokens=30, latency_s=1.0, ttft_s=0.5, finish_reason="length"),
        record(completion_tokens=10, latency_s=3.0, ttft_s=1.5, finish_reason="stop"),
        record(completion_tokens=None, latency_s=None, ttft_s=None, finish_reason=None, error="boom"),
    ]
    s = stats.summarize(records, wall_s=4.0)
    assert s["requests"] == 3
    assert s["errors"] == 1
    assert s["output_tokens"] == 40
    assert s["throughput_tok_s"] == 10.0
    assert s["requests_per_s"] == 0.5
    assert s["latency_s_p50"] == 2.0
    assert s["ttft_s_p50"] == 1.0
    assert s["finish_length_frac"] == 0.5
    assert s["finish_stop_frac"] == 0.5


def test_median_summary_is_per_metric():
    runs = [stats.summarize([record(completion_tokens=n, latency_s=l)], wall_s=1.0) for n, l in [(10, 9.0), (30, 1.0), (20, 5.0)]]
    median = stats.median_summary(runs)
    assert median["throughput_tok_s"] == 20.0
    assert median["latency_s_p50"] == 5.0


def test_breakdown_groups_by_field():
    records = [record(max_tokens=32, ttft_s=1.0), record(max_tokens=32, ttft_s=3.0), record(max_tokens=256, ttft_s=5.0, finish_reason="stop")]
    rows = stats.breakdown(records, "max_tokens")
    assert [(r["max_tokens"], r["requests"], r["ttft_s_p50"], r["finish_length_frac"]) for r in rows] == [
        (32, 2, 2.0, 1.0),
        (256, 1, 5.0, 0.0),
    ]


def test_plan_is_seeded_balanced_and_prompts_diverge_at_the_first_word():
    sc = scenario()
    warmup, measured = plan(sc)
    assert (warmup, measured) == plan(sc)
    assert plan(scenario(seed=8)) != (warmup, measured)
    assert len(warmup) == 2 and len(measured) == 12
    assert [r.index for r in warmup + measured] == list(range(-2, 12))

    assert sorted(r.prompt_words for r in measured) == [40] * 6 + [120] * 6
    assert sorted(r.max_tokens for r in measured) == [4] * 4 + [8] * 4 + [64] * 4

    openers = [r.prompt.split()[0] for r in warmup + measured]
    assert len(set(openers)) == len(openers)
    for r in warmup + measured:
        assert len(r.prompt.split()) == r.prompt_words
        assert r.prompt.endswith(INSTRUCTION)
    assert len(set(WORDS)) == len(WORDS)


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [True, False])
async def test_run_once_against_mock_server(stream):
    engine = MockEngine(reply_tokens=16)
    app = create_app(Config(engine="mock"), engine)
    sc = scenario(stream=stream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = await run_once(client, "mock", sc)
        metrics = (await client.get("/metrics")).json()

    records = run["requests"]
    assert [r["index"] for r in records] == list(range(12))
    assert all(r["error"] is None for r in records)
    for r in records:
        assert r["completion_tokens"] == min(r["max_tokens"], 16)
        assert r["finish_reason"] == ("length" if r["max_tokens"] <= 16 else "stop")
        assert r["prompt_tokens"] == 1 + r["prompt_words"]
        assert (r["ttft_s"] is not None) == stream
    summary = run["summary"]
    assert summary["errors"] == 0
    assert summary["output_tokens"] == 4 * (4 + 8 + 16)
    assert summary["finish_length_frac"] == pytest.approx(2 / 3)
    assert metrics["requests_total"] == 14  # 12 measured + 2 warm-up


@pytest.mark.anyio
async def test_request_errors_are_recorded_not_raised():
    app = create_app(Config(engine="mock"), MockEngine(n_ctx=110))
    sc = scenario(warmup_requests=0)  # only the 120-word prompts overflow n_ctx=110
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = await run_once(client, "mock", sc)
    assert run["summary"]["errors"] == 6
    assert all("context_length_exceeded" in r["error"] for r in run["requests"] if r["error"])


def test_report_tables_and_charts_render():
    runs = [stats.summarize([record(), record(max_tokens=256, latency_s=4.0)], wall_s=5.0) for _ in range(3)]
    header, rows = stats.headline_rows(runs)
    assert header == ["metric", "median of 3", "run 1", "run 2", "run 3"]
    assert ["Aggregate throughput (tok/s)", "12.8", "12.8", "12.8", "12.8"] in rows
    table = stats.markdown_table(header, rows)
    assert table.splitlines()[1] == "|---|---:|---:|---:|---:|"

    bars = stats.bar_chart_svg("T", "S", [("a", 1.0), ("b", 2.0)], "{:.1f} s")
    curve = stats.sorted_curve_svg("T", "S", [1.0, 2.0, 3.0, 10.0], "s")
    for svg in (bars, curve):
        assert svg.startswith("<svg ") and svg.rstrip().endswith("</svg>")
    assert "2.0 s" in bars and "p50: 2.5 s" in curve


def test_line_chart_labels_the_ends_and_the_reference_curve():
    cut_off = stats.line_chart_svg("T", "S", [(1, 30.0), (4, 90.0), (16, 100.0)], "x", "{:.0f} tok/s", (30.0, "ref"))
    to_the_edge = stats.line_chart_svg("T", "S", [(1, 30.0), (16, 470.0)], "x", "{:.0f} tok/s", (30.0, "ref"))
    assert (cut_off.count("<circle"), to_the_edge.count("<circle")) == (3, 2)  # a marker on every point
    for svg in (cut_off, to_the_edge):
        assert svg.startswith("<svg ") and svg.rstrip().endswith("</svg>")
        assert svg.count(" tok/s</text>") == 2  # values on the first and last point only
        assert "30 tok/s" in svg and "stroke-dasharray" in svg
    # x is on a log scale: 1, 4 and 16 are evenly spaced
    assert [float(cx) for cx in re.findall(r'<circle cx="([0-9.]+)"', cut_off)] == [72.0, 308.0, 544.0]
    # y = 30x leaves a plot that tops out at 100 at x = 3.33. One that tops out at 600 it crosses to x = 16, y = 480,
    # by way of x = 4, y = 120 at the middle of the axis: a curve, where a straight line would pass y = 255.
    assert ' 277.0,76.0" fill="none" stroke="#666666"' in cut_off
    assert " 308.0,274.4 " in to_the_edge and ' 544.0,125.6" fill="none" stroke="#666666"' in to_the_edge
    assert 'text-anchor="start" fill="#666666">ref<' in cut_off  # above the plot, where the curve leaves it
    assert 'text-anchor="end" fill="#666666">ref<' in to_the_edge
    assert "stroke-dasharray" not in stats.line_chart_svg("T", "S", [(1, 30.0), (2, 50.0)], "x", "{:.0f}")
    assert stats.line_chart_svg("T", "S", [(8, 30.0)], "x", "{:.0f}").count("<circle") == 1  # one point still draws


def test_line_chart_drops_an_x_label_that_would_run_into_the_previous_one():
    points = [(8, 60.0), (9, 110.0), (32, 345.0), (33, 220.0), (64, 380.0)]
    svg = stats.line_chart_svg("T", "S", points, "x", "{:.0f}")
    assert svg.count("<circle") == 5  # every point keeps its marker
    assert re.findall(r'text-anchor="middle" fill="#666666">([^<]+)<', svg) == ["8", "9", "32", "64", "x"]


def uneven_tokenizer(conversation: list[dict]) -> list[int]:
    """Four tokens of template, then one per word and two per long word."""
    return [0] * (4 + sum(1 + (len(word) > 5) for word in conversation[0]["content"].split()))


def test_comparison_chart_keeps_one_scale_per_metric_and_one_colour_per_series():
    svg = stats.comparison_chart_svg(
        "T",
        "S",
        ["a", "b"],
        [("Rate", "higher is better", "{:.0f}"), ("Wait", "lower is better", "{:.1f} s")],
        [("first", [[50.0, 4.0], [100.0, 1.0]]), ("second", [[25.0, None], [100.0, 8.0]])],
    )
    assert svg.startswith("<svg ") and svg.rstrip().endswith("</svg>")
    bars = re.findall(r'<path d="M(\d+),[\d.]+ h([\d.]+) [^"]*" fill="(#\w+)"/>', svg)
    rate, wait = sorted({x for x, _, _ in bars})
    # a bar's straight part is its width less the rounded end of 4; the largest value of a metric is 128 wide
    assert [(float(h) + 4, colour) for x, h, colour in bars if x == rate] == [
        (64.0, "#257de0"),
        (128.0, "#f47230"),
        (32.0, "#257de0"),  # the second block is drawn to the first block's scale
        (128.0, "#f47230"),
    ]
    assert [(float(h) + 4, colour) for x, h, colour in bars if x == wait] == [
        (64.0, "#257de0"),
        (16.0, "#f47230"),
        (128.0, "#f47230"),  # the missing value draws nothing
    ]
    assert svg.count(">a</text>") == 2 and svg.count(">b</text>") == 2  # every row is named: colour is never the only cue
    for text in ("first", "second", "Rate", "higher is better", "Wait", "lower is better", ">25</text>", ">8.0 s</text>"):
        assert text in svg
    with pytest.raises(ValueError, match="at most 3 series"):
        stats.comparison_chart_svg("T", "S", list("abcd"), [("Rate", "", "{}")], [("first", [[1.0]] * 4)])


def test_compare_puts_results_side_by_side_and_never_overwrites_the_chart(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)

    def result(name: str, short_latency: float, wall_s: float) -> None:
        runs = []
        for k in range(3):
            requests = [
                record(index=0, max_tokens=32, ttft_s=1.0 + k, latency_s=short_latency + k),
                record(index=1, max_tokens=256, latency_s=20.0, completion_tokens=256),
            ]
            runs.append({"summary": stats.summarize(requests, wall_s + k), "requests": requests})
        (tmp_path / f"{name}.json").write_text(json.dumps({"runs": runs}))

    result("slow", 10.0, 30.0)
    result("fast", 2.0, 20.0)
    numbers = compare.load("fast")
    assert (numbers["runs"], numbers["result"], numbers["short_max_tokens"]) == (3, "fast", 32)
    assert numbers["wall_s"] == 21.0 and numbers["throughput_tok_s"] == pytest.approx(288 / 21)  # the median run
    # the short requests of all three runs pooled: latencies 2, 3 and 4
    assert numbers["short_latency_s_p50"] == 3.0 and numbers["short_latency_s_p99"] == pytest.approx(3.98)
    assert numbers["short_ttft_s_p50"] == 2.0

    arguments = ["--group", "two clients", "one=slow", "other=fast", "--group", "four clients", "one=fast", "other=slow"]
    monkeypatch.setattr(sys, "argv", ["compare", "--out", "toy", *arguments])
    assert compare.main() == 0
    out = capsys.readouterr().out
    assert "### two clients" in out and "### four clients" in out and out.count("| metric | one | other |") == 2
    assert "| Aggregate throughput (tok/s) | 9.3 | 13.7 |" in out and "| Aggregate throughput (tok/s) | 13.7 | 9.3 |" in out
    assert "| Short requests: latency p50 (s) | 11.00 | 3.00 |" in out
    # one distinct short request: its 99th percentile is the largest value, and is called that
    assert "| Short requests: latency max (s) (n < 100: no p99) | 12.00 | 4.00 |" in out and "latency p99" not in out
    assert "| Runs (result) | 3 (`slow`) | 3 (`fast`) |" in out
    svg = (tmp_path / "toy.money.svg").read_text()
    assert "two clients" in svg and "four clients" in svg and ">one</text>" in svg and ">12.0 s</text>" in svg
    assert "Median of 3 runs; short requests are those with max_tokens 32, all runs pooled" in svg

    assert compare.main() == 2  # the chart exists now
    assert "refusing to overwrite" in capsys.readouterr().err and (tmp_path / "toy.money.svg").read_text() == svg

    monkeypatch.setattr(sys, "argv", ["compare", "--group", "a", "one=slow", "other=fast", "--group", "b", "other=fast", "one=slow"])
    with pytest.raises(SystemExit):  # the rows of the chart would not line up
        compare.main()


def test_fixed_conversations_have_exactly_the_asked_length_and_distinct_openers():
    conversations = batch_sweep.fixed_conversations(uneven_tokenizer, 16, prompt_tokens=96)
    assert [len(uneven_tokenizer(c)) for c in conversations] == [96] * 16
    assert len({c[0]["content"].split()[0] for c in conversations}) == 16
    assert all(c[0]["content"].endswith(INSTRUCTION) for c in conversations)
    assert conversations == batch_sweep.fixed_conversations(uneven_tokenizer, 16, prompt_tokens=96)
    with pytest.raises(ValueError):
        batch_sweep.fixed_conversations(uneven_tokenizer, 2, prompt_tokens=len(INSTRUCTION.split()))


def static_run(batch_size: int, decode_steps: int, reasons: list[str] | None = None) -> BatchRun:
    """A static batch as generate_static() reports it: one prefill step, then
    decode steps of 100 ms + 10 ms of sampling, then the step that retires it."""
    ids = tuple((i, i) for i in range(batch_size))
    steps = [BatchStep(StepResult(1, (), ids, ids, ()), 64 * batch_size, 0.5, 0.01)]
    steps += [BatchStep(StepResult(n + 2, (), (), ids, ()), batch_size, 0.1, 0.01) for n in range(decode_steps)]
    steps.append(BatchStep(StepResult(decode_steps + 2, ids, (), (), ()), 0, 0.0, 0.0))
    return BatchRun([[1] * (decode_steps + 1)] * batch_size, reasons or ["length"] * batch_size, steps)


def test_measure_reports_decode_steps_apart_from_prefill(monkeypatch):
    calls = []

    def fake_generate(llm, prompts, max_new, batch_size):
        calls.append((prompts, max_new, batch_size))
        return static_run(batch_size, decode_steps=max_new[0] - 1)

    monkeypatch.setattr(batch_sweep, "generate_static", fake_generate)
    prompts = [[i] * 64 for i in range(16)]
    record = batch_sweep.measure(None, prompts, max_new=5, batch_size=4)
    assert calls == [(prompts[:4], [5, 5, 5, 5], 4)]
    assert (record["decode_steps"], record["decode_tokens"], record["prefill_tokens"]) == (4, 16, 256)
    assert record["tok_s"] == pytest.approx(16 / 0.44)
    assert record["step_ms"] == pytest.approx(110) and record["sample_ms"] == pytest.approx(10)
    assert record["prefill_s"] == pytest.approx(0.51)
    assert record["valid"]

    monkeypatch.setattr(batch_sweep, "generate_static", lambda *a: static_run(2, 4, reasons=["length", "stop"]))
    assert not batch_sweep.measure(None, prompts, max_new=5, batch_size=2)["valid"]


def sweep_record(batch_size: int, tok_s: float, round_number: int = 1) -> dict:
    return {
        "round": round_number,
        "batch_size": batch_size,
        "valid": True,
        "prefill_tokens": 64 * batch_size,
        "prefill_s": 0.5,
        "tok_s": tok_s,
        "step_ms": 1000 * batch_size / tok_s,
        "step_ms_p95": 1100 * batch_size / tok_s,
        "sample_ms": 0.2 * batch_size,
    }


def test_sweep_summary_takes_medians_and_compares_with_linear_scaling():
    rounds = [(30, 100), (37, 96), (32, 113)]  # tok/s at batch sizes 1 and 4
    records = [sweep_record(b, v, r) for r, row in enumerate(rounds, 1) for b, v in zip((1, 4), row)]
    one, four = batch_sweep.summarize(records)
    assert (one["tok_s"], one["tok_s_min"], one["tok_s_max"], one["runs"]) == (32, 30, 37, 3)
    assert (one["speedup"], one["of_linear"], one["seq_tok_s"]) == (1.0, 1.0, 32)
    assert (four["tok_s"], four["speedup"], four["of_linear"], four["seq_tok_s"]) == (100, 3.125, 0.78125, 25)
    assert four["step_ms"] == pytest.approx(40) and four["prefill_tok_s"] == pytest.approx(512)

    meta = dict(
        note="", date="d", model="m", n_ctx=4096, n_ctx_seq=256, n_seq_max=16, kv_unified=False, flash_attn=True,
        n_batch=512, platform="p", python="3", power="Battery Power", battery_start=80, battery_end=78, commit="c",
        batch_sizes=[1, 4], prompt_tokens=64, max_new=128, runs=3, warmup_tokens=8,
    )  # fmt: skip
    report = batch_sweep.report_markdown("T", meta, [one, four], records, "t.throughput.svg")
    assert "power: Battery Power, battery 80% at the start and 78% at the end\n" in report
    no_battery = batch_sweep.report_markdown("T", {**meta, "battery_start": None}, [one, four], records, "t.svg")
    assert "power: Battery Power\n" in no_battery
    assert "| 4 | 100.0 | 96.0 | 113.0 | 3.12x | 78% | 25.0 | 40.0 | 0.80 | 512 |" in report
    assert "![Decode throughput by batch size](t.throughput.svg)" in report
    assert "did not keep the fixed shape" not in report
    assert "1 of 6 runs did not keep the fixed shape" in batch_sweep.report_markdown(
        "T", meta, [one, four], [{**records[0], "valid": False}] + records[1:], "t.throughput.svg"
    )
    chart = batch_sweep.chart_svg(meta, [one, four])
    assert "32 tok/s" in chart and "100 tok/s" in chart and "linear scaling" in chart
    assert ">batch size (sequences decoded together), log scale<" in chart


class ToyLlama:
    """Stands in for BatchedLlama in the sweep: every sequence generates token 1 for ever."""

    def __init__(self, config, n_seq_max, kv_unified=False):
        self.n_seq_max = n_seq_max
        self.n_ctx, self.n_ctx_seq = config.n_ctx, config.n_ctx // n_seq_max

    def load(self):
        pass

    def close(self):
        pass

    def tokenize(self, conversation):
        return uneven_tokenizer(conversation)

    def decode(self, feed):
        return {slot: np.array([0.0, 1.0]) for slot in feed}

    def clear(self, slot):
        pass

    def is_eog(self, token):
        return False


def test_sweep_runs_end_to_end_and_never_overwrites_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(batch_sweep, "BatchedLlama", ToyLlama)
    monkeypatch.setattr(batch_sweep, "RESULTS_DIR", tmp_path)
    environment = dict(date="d", platform="p", python="3", power="AC", commit="c")
    monkeypatch.setattr(batch_sweep, "environment", lambda: environment)
    monkeypatch.setattr(
        sys, "argv", ["batch_sweep", "--batch-sizes", "4", "1", "2", "--max-new", "6", "--runs", "2", "--out", "toy"]
    )
    measured = []
    measure = batch_sweep.measure

    def recording_measure(llm, prompts, max_new, batch_size):
        measured.append((max_new, batch_size))
        return measure(llm, prompts, max_new, batch_size)

    def falling_battery():
        measured.append("battery")
        return 91 - measured.count("battery")

    monkeypatch.setattr(batch_sweep, "measure", recording_measure)
    monkeypatch.setattr(batch_sweep, "battery_percent", falling_battery)
    assert batch_sweep.main() == 0
    warmup = [(batch_sweep.WARMUP_TOKENS, size) for size in (1, 2, 4)]
    # the battery is read before the first run and after the last; one short untimed run per size, then round-robin
    assert measured == ["battery"] + warmup + [(6, 1), (6, 2), (6, 4)] * 2 + ["battery"]
    result = json.loads((tmp_path / "toy.json").read_text())
    assert (result["meta"]["battery_start"], result["meta"]["battery_end"]) == (90, 89)
    assert "battery 90% at the start and 89% at the end" in (tmp_path / "toy.md").read_text()
    assert [(r["round"], r["batch_size"]) for r in result["runs"]] == [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4)]
    for run in result["runs"]:
        assert run["valid"] and run["prefill_tokens"] == 64 * run["batch_size"]
        assert (run["decode_steps"], run["decode_tokens"]) == (5, 5 * run["batch_size"])
    assert [row["batch_size"] for row in result["summary"]] == [1, 2, 4]
    assert (result["meta"]["n_ctx"], result["meta"]["n_ctx_seq"], result["meta"]["n_seq_max"]) == (1024, 256, 4)
    assert "| 4 |" in (tmp_path / "toy.md").read_text()
    assert (tmp_path / "toy.throughput.svg").read_text().startswith("<svg ")

    assert batch_sweep.main() == 2
    assert "refusing to overwrite" in capsys.readouterr().err


def test_batch_check_follows_a_sequence_until_it_picks_another_token():
    rng = np.random.default_rng(0)
    solo_rows = [rng.permutation(12).astype(np.float32) for _ in range(3)]  # logits 0..11, so every margin is 1
    solo_steps = [[batch_check.top_k(row) for row in solo_rows]]
    ids, values = solo_steps[0][0]
    assert list(values) == [11, 10, 9, 8, 7, 6, 5, 4] and list(solo_rows[0][ids]) == list(values)

    on_logits, shifts, forks = batch_check.follow(solo_steps)
    on_logits(0, solo_rows[0] + np.float32(0.25))  # same winner, logits moved
    overtaken = solo_rows[1].copy()
    overtaken[np.argsort(overtaken)[-2]] += 1.5  # the runner-up wins
    on_logits(0, overtaken)
    on_logits(0, solo_rows[2] + 5)  # after the fork nothing is compared
    assert shifts == [[0.25]]
    assert forks == {0: batch_check.Fork(prompt=0, at=1, margin=1.0, shift=1.5, rank=2, other=None)}

    on_logits, shifts, forks = batch_check.follow(solo_steps)
    outsider = solo_rows[0].copy()
    outsider[np.argmin(outsider)] = 50  # a token the solo run did not have in its top K
    on_logits(0, outsider)
    assert forks[0].rank is None and forks[0].at == 0 and shifts == [[]]


def test_batch_check_measures_a_fork_against_the_other_prompts_too():
    rising, falling = np.arange(12, dtype=np.float32), np.arange(12, dtype=np.float32)[::-1].copy()
    later = np.roll(rising, 3)
    solo_steps = [[batch_check.top_k(rising), batch_check.top_k(later)], [batch_check.top_k(falling)]]

    on_logits, shifts, forks = batch_check.follow(solo_steps)
    on_logits(0, falling)  # sequence 0 is handed the logits of prompt 1
    assert forks[0] == batch_check.Fork(prompt=0, at=0, margin=1.0, shift=11.0, rank=None, other=0.0)
    assert batch_check.verdict(forks[0], 0.0) == "BUG? logits of another prompt"

    on_logits, shifts, forks = batch_check.follow(solo_steps)
    on_logits(0, rising)
    overtaken = later.copy()
    overtaken[np.argsort(overtaken)[-2]] += 1.5
    on_logits(0, overtaken)  # a fork at a step that prompt 1's solo run never reached
    assert (forks[0].at, forks[0].other) == (1, None)

    on_logits, shifts, forks = batch_check.follow(solo_steps)
    near_tie = falling.copy()
    near_tie[1] += 1.25  # prompt 1's runner-up overtakes; prompt 0's solo run is far from this row
    on_logits(1, near_tie)
    assert forks[1] == batch_check.Fork(prompt=1, at=0, margin=1.0, shift=1.25, rank=2, other=11.0)


def test_batch_check_verdict_and_common_prefix():
    assert batch_check.common_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert batch_check.common_prefix([1, 2], [1, 2, 3]) == 2
    assert batch_check.common_prefix([], [1]) == 0

    fork = batch_check.Fork(prompt=0, at=24, margin=0.01, shift=0.03, rank=2, other=4.2)
    assert batch_check.verdict(fork, 0.09) == "float drift"
    assert batch_check.verdict(replace(fork, other=None), 0.09) == "float drift"
    assert batch_check.verdict(replace(fork, other=0.03), 0.09) == "float drift"  # no closer to another prompt
    assert batch_check.verdict(replace(fork, other=0.02), 0.09) == "BUG? logits of another prompt"
    assert batch_check.verdict(fork, batch_check.DRIFT_LIMIT) == "BUG? logits far from solo"
    assert batch_check.verdict(replace(fork, shift=3.0), 0.09) == "BUG? logits far from solo"
    assert batch_check.verdict(replace(fork, shift=3.0, other=2.0), 0.09) == "BUG? logits far from solo"  # from both
    assert batch_check.verdict(replace(fork, shift=3.0, other=0.2), 0.09) == "BUG? logits of another prompt"
    assert batch_check.verdict(replace(fork, rank=None), 0.09) == "BUG? logits far from solo"


def test_battery_percent_reads_the_charge_from_pmset(monkeypatch):
    on_battery = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=21626979)\t97%; discharging; 9:41 remaining"
    for text, expected in [(on_battery, 97), ("Now drawing from 'AC Power'", None), ("", None)]:
        monkeypatch.setattr(batch_sweep, "_command", lambda *args, text=text: text)
        assert batch_sweep.battery_percent() == expected


class ToyCheckLlama:
    """Stands in for BatchedLlama in the check. A sequence's logits are a
    function of the tokens it holds. `fault` changes what sequences get when
    they are decoded together: "rotated" shifts every row by one token (garbage),
    "swapped" hands every sequence its neighbour's row (a seq id mix-up), and
    "nudged" lets the runner-up overtake wherever the two leaders are within
    0.3 of each other (what float drift does at a near-tie)."""

    fault = None

    def __init__(self, config, n_seq_max, kv_unified=False):
        self.n_seq_max = n_seq_max
        self.n_ctx, self.n_ctx_seq = config.n_ctx, config.n_ctx // n_seq_max
        self.held = [[] for _ in range(n_seq_max)]

    def load(self):
        pass

    def close(self):
        pass

    def tokenize(self, conversation):
        return [len(word) for word in conversation[0]["content"].split()]

    def detokenize(self, tokens):
        return " ".join(map(str, tokens))

    def decode(self, feed):
        rows = {}
        for slot, tokens in feed.items():
            held = self.held[slot] = self.held[slot] + list(tokens)
            seed = sum((k + 1) * token for k, token in enumerate(held))
            rows[slot] = (5 * np.random.default_rng(seed).normal(size=32)).astype(np.float32)
        if len(feed) == 1 or self.fault is None:
            return rows
        if self.fault == "rotated":
            return {slot: np.roll(row, 1) for slot, row in rows.items()}
        if self.fault == "swapped":
            slots = list(rows)
            return {slot: rows[slots[(n + 1) % len(slots)]] for n, slot in enumerate(slots)}
        for row in rows.values():
            second, first = np.argsort(row)[-2:]
            if row[first] - row[second] < 0.3:
                row[second] += 0.3
        return rows

    def clear(self, slot):
        self.held[slot] = []

    def is_eog(self, token):
        return token == 0


def check_summary(out: str, prompts: int = 16) -> list[tuple[int, ...]]:
    """(batch size, sequences identical to solo, sequences forked) for every row of the check's summary table."""
    return [tuple(map(int, row)) for row in re.findall(rf"^(\d+) +(\d+) of {prompts} +(\d+) ", out, re.M)]


def test_batch_check_passes_a_consistent_model_and_reports_garbage(monkeypatch, capsys):
    monkeypatch.setattr(batch_check, "BatchedLlama", ToyCheckLlama)
    monkeypatch.setattr(sys, "argv", ["batch_check", "--batch-sizes", "2", "4", "--max-new", "12"])
    assert batch_check.main() == 0
    out = capsys.readouterr().out
    assert check_summary(out) == [(2, 16, 0), (4, 16, 0)] and "BUG?" not in out
    assert out.count(" 11 of 16 ") == 2  # at both sizes the same 11 sequences ran to the token limit as alone
    assert "no forks that float drift does not explain" in out

    monkeypatch.setattr(ToyCheckLlama, "fault", "rotated")
    assert batch_check.main() == 1
    out = capsys.readouterr().out
    assert check_summary(out) == [(2, 0, 16), (4, 0, 16)]  # every sequence forks at its first token
    assert out.count("BUG?") == 32 and "float drift  " not in out
    assert "32 forks that float drift does not explain" in out


def test_batch_check_tells_a_seq_id_mix_up_from_flips_at_near_ties(monkeypatch, capsys):
    monkeypatch.setattr(batch_check, "BatchedLlama", ToyCheckLlama)
    monkeypatch.setattr(sys, "argv", ["batch_check", "--batch-sizes", "2", "4", "--max-new", "12"])
    monkeypatch.setattr(ToyCheckLlama, "fault", "swapped")
    assert batch_check.main() == 1
    out = capsys.readouterr().out
    assert check_summary(out) == [(2, 0, 16), (4, 0, 16)]
    # all but one fork land on a row that is exactly another prompt's solo row; that one comes after the
    # neighbour had itself left its solo run, and is far from every solo run
    assert out.count("BUG? logits of another prompt") == 31 and out.count("BUG? logits far from solo") == 1

    monkeypatch.setattr(ToyCheckLlama, "fault", "nudged")
    assert batch_check.main() == 0
    out = capsys.readouterr().out
    assert check_summary(out) == [(2, 7, 9), (4, 7, 9)]
    assert out.count("  float drift") == 18 and "BUG?" not in out  # every fork: shift 0.3, the solo runner-up picked
    others = re.findall(r" 0\.3000 +0\.0000 +(\d+\.\d{4}) +2 ", out)  # shift, shift before, other prompt, rank
    assert len(others) == 18 and min(map(float, others)) > 5  # and nowhere near any other prompt's solo run
    assert "no forks that float drift does not explain" in out


def test_batch_check_stops_if_the_tokens_disagree_with_the_logits_it_followed(monkeypatch):
    monkeypatch.setattr(batch_check, "BatchedLlama", ToyCheckLlama)
    monkeypatch.setattr(sys, "argv", ["batch_check", "--batch-sizes", "2", "--max-new", "12"])
    generate_static = batch_check.generate_static

    def credited_to_the_wrong_prompt(llm, prompts, max_new, batch_size, on_logits=None):
        run = generate_static(llm, prompts, max_new, batch_size, on_logits=on_logits)
        if batch_size > 1:
            run.outputs[0], run.outputs[2] = run.outputs[2], run.outputs[0]
        return run

    monkeypatch.setattr(batch_check, "generate_static", credited_to_the_wrong_prompt)
    with pytest.raises(RuntimeError, match="tokens differ at 0 but the logits say None"):
        batch_check.main()


def test_batch_check_takes_the_sweep_prompts_and_refuses_batches_it_cannot_fill(monkeypatch, capsys):
    monkeypatch.setattr(batch_check, "BatchedLlama", ToyCheckLlama)
    argv = ["batch_check", "--sweep-prompts", "4", "--batch-sizes", "2", "4", "--max-new", "12"]
    monkeypatch.setattr(sys, "argv", argv)
    assert batch_check.main() == 0
    out = capsys.readouterr().out
    assert "4 prompts of 64-64 tokens" in out and check_summary(out, prompts=4) == [(2, 4, 0), (4, 4, 0)]

    for arguments in (["--batch-sizes", "32"], ["--sweep-prompts", "4", "--batch-sizes", "8"]):
        monkeypatch.setattr(sys, "argv", ["batch_check", *arguments])
        with pytest.raises(SystemExit):
            batch_check.main()
        assert "cannot be filled" in capsys.readouterr().err


def test_passes_are_the_runs_of_consecutive_seq_ids():
    assert kv_layout.passes([0, 1, 2, 3]) == [4]
    assert kv_layout.passes([7, 0, 2, 3, 5, 6]) == [1, 2, 3]
    assert kv_layout.passes([]) == []


class LayoutToy:
    """Stands in for BatchedLlama in the layout measurement and writes down what it is asked."""

    calls: list = []

    def __init__(self, config, n_seq_max, kv_unified=False):
        self.n_seq_max, self.kv_unified = n_seq_max, kv_unified
        self.calls.append(("context", config.n_ctx, n_seq_max, kv_unified))

    def load(self):
        pass

    def close(self):
        pass

    def tokenize(self, conversation):
        return [1] * len(conversation[0]["content"].split())

    def decode(self, feed):
        self.calls.append(("decode", {seq: len(tokens) for seq, tokens in feed.items()}))
        return {seq: np.array([0.0, 1.0]) for seq in feed}

    def clear(self, seq):
        self.calls.append(("clear", seq))

    def move(self, src, dst):
        self.calls.append(("move", src, dst))


def test_layout_measurement_runs_each_arrangement_and_never_overwrites_results(monkeypatch, tmp_path, capsys):
    LayoutToy.calls = []
    monkeypatch.setattr(kv_layout, "BatchedLlama", LayoutToy)
    monkeypatch.setattr(kv_layout, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(kv_layout, "environment", lambda: dict(date="d", platform="p", python="3", power="AC", commit="c"))
    monkeypatch.setattr(kv_layout, "battery_percent", lambda: 80)
    monkeypatch.setenv("SLM_N_CTX", "2048")
    argv = ["kv_layout", "--seqs", "8", "--rounds", "2", "--steps", "3", "--replay", "12", "--out", "toy"]
    monkeypatch.setattr(sys, "argv", argv)
    assert kv_layout.main() == 0

    streams, shared = json.loads((tmp_path / "toy.json").read_text())["results"]
    assert (streams["layout"], shared["layout"]) == ("per-sequence streams", "shared buffer")
    assert [c for c in LayoutToy.calls if c[0] == "context"] == [("context", 8 * 2048, 8, False), ("context", 8 * 2048, 8, True)]
    assert {name: (a["active"], a["passes"]) for name, a in streams["summary"]["arrangements"].items()} == {
        "full": (8, [8]),
        "one hole": (7, [4, 3]),
        "a third gone": (5, [1, 2, 2]),
        "compacted": (5, [5]),
        "with the joiner": (6, [6]),
        "refilled": (8, [8]),
    }
    assert {name: (a["active"], a["passes"]) for name, a in shared["summary"]["arrangements"].items()} == {
        "full": (8, [8]),
        "one hole": (7, [7]),
        "a third gone": (5, [5]),
        "with the joiner": (6, [6]),
        "refilled": (8, [8]),
    }
    assert streams["summary"]["moves"] == 2 and "moves" not in shared["summary"]
    assert len(streams["rounds"]) == 2 and all(len(times) == 3 for times in streams["rounds"][0]["steps"].values())

    # One round on per-sequence streams, as the model saw it.
    start = LayoutToy.calls.index(("context", 8 * 2048, 8, False)) + 1
    calls = LayoutToy.calls[start : LayoutToy.calls.index(("clear", 0), start + 8)]
    kinds = [c if c[0] != "decode" else ("decode", sorted(c[1])) for c in calls]
    everyone, survivors = list(range(8)), [0, 2, 3, 5, 6]
    assert kinds == (
        [("clear", seq) for seq in range(8)]
        + [("decode", [seq]) for seq in range(8)]  # the prompts, one at a time
        + [("decode", everyone)] * 3
        + [("clear", 4)]
        + [("decode", [0, 1, 2, 3, 5, 6, 7])] * 3
        + [("clear", 1), ("clear", 7)]
        + [("decode", survivors)] * 3
        + [("move", 6, 1), ("move", 5, 4)]
        + [("decode", [0, 1, 2, 3, 4])] * 4  # the step that carries the copies, then the timed ones
        + [("decode", [5])]  # the joiner takes the next id
        + [("decode", [0, 1, 2, 3, 4, 5])] * 3
        + [("decode", [6]), ("decode", [7])]
        + [("decode", everyone)] * 3
    )
    report = (tmp_path / "toy.md").read_text()
    assert "| 8 | per-sequence streams | one hole | 7 | 4 + 3 |" in report
    assert "| 8 | shared buffer | a third gone | 5 | 5 |" in report
    assert "a context of N sequences x 2048 cells" in report

    # The replay: both policies of per-sequence streams on that context, the third on the shared buffer.
    assert list(streams["replays"]) == ["slot ids", "consecutive ids"] and list(shared["replays"]) == ["shared buffer"]
    slots, consecutive, buffer = (r["summary"] for r in (*streams["replays"].values(), *shared["replays"].values()))
    tokens = sum(r.max_tokens for r in plan(Scenario.load(kv_layout.SCENARIO))[1][:12])
    for replayed in (slots, consecutive, buffer):
        assert (replayed["requests"], replayed["output_tokens"]) == (12, tokens)
    assert slots["moves"] == 0 and slots["split_steps"] > 0 and slots["ms_per_move"] is None
    assert consecutive["moves"] > 0 and consecutive["split_steps"] == 0
    assert buffer["moves"] == 0 and buffer["split_steps"] == 0
    assert slots["decode_steps"] == consecutive["decode_steps"] == buffer["decode_steps"]  # the same schedule
    assert "## Replay of the standard workload" in report and "| 8 | consecutive ids |" in report

    assert kv_layout.main() == 1
    assert "refusing to overwrite" in capsys.readouterr().err

    # Without rounds there are no arrangements to report, only the replay.
    monkeypatch.setattr(sys, "argv", ["kv_layout", "--seqs", "8", "--rounds", "0", "--replay", "9", "--out", "replay"])
    assert kv_layout.main() == 0
    report = (tmp_path / "replay.md").read_text()
    assert "## Decode step time by arrangement" not in report and "| 8 | shared buffer |" in report


def replay_calls(n_seqs: int, requests: list[tuple[int, int]], compact: bool) -> tuple[list, dict]:
    """What the model is asked while (prompt length, max_tokens) requests are replayed, and the result."""
    LayoutToy.calls = []
    llm = LayoutToy(Config(), n_seqs)
    run = kv_layout.replay(llm, [([1] * length, max_new) for length, max_new in requests], compact)
    calls = [call if call[0] != "decode" else ("decode", call[1]) for call in LayoutToy.calls[1:]]
    return calls, run


def test_replay_retires_a_request_at_the_next_step_and_admits_the_client_again_one_step_later():
    calls, run = replay_calls(2, [(3, 3), (2, 2), (4, 2)], compact=False)
    assert calls == [
        ("clear", 0),
        ("clear", 1),
        ("decode", {0: 3}),  # step 0: both clients' first requests, whose prefill gives their first token
        ("decode", {1: 2}),
        ("decode", {0: 1, 1: 1}),  # step 1: the second request now has its 2 tokens
        ("clear", 1),  # step 2: it is retired, and its client's next request is not here yet
        ("decode", {0: 1}),
        ("clear", 0),  # step 3: the first request is retired and the third admitted, to the lowest free id
        ("decode", {0: 4}),
        ("decode", {0: 1}),
        ("clear", 0),
    ]
    assert (run["requests"], run["output_tokens"], run["prefill_tokens"], run["moves"]) == (3, 7, 9, 0)
    assert [step[:2] + step[3:] for step in run["steps"]] == [[2, [2], 0], [1, [1], 0], [1, [1], 0]]


def test_replay_closes_gaps_by_moving_the_highest_id_only_when_asked_to():
    requests = [(1, 4), (1, 2), (1, 4), (1, 2)]
    calls, run = replay_calls(3, requests, compact=True)
    assert calls == [
        ("clear", 0),
        ("clear", 1),
        ("clear", 2),
        ("decode", {0: 1}),
        ("decode", {1: 1}),
        ("decode", {2: 1}),
        ("decode", {0: 1, 1: 1, 2: 1}),
        ("clear", 1),  # the gap between ids 0 and 2
        ("move", 2, 1),
        ("decode", {0: 1, 1: 1}),  # this step carries the copy
        ("decode", {2: 1}),  # the fourth request takes the id on top
        ("decode", {0: 1, 1: 1}),
        ("clear", 0),
        ("clear", 1),
        ("move", 2, 0),
        ("decode", {0: 1}),
        ("clear", 0),
    ]
    assert run["moves"] == 2
    assert [step[:2] + step[3:] for step in run["steps"]] == [[3, [3], 0], [2, [2], 1], [2, [2], 0], [1, [1], 1]]

    calls, run = replay_calls(3, requests, compact=False)
    assert ("move", 2, 1) not in calls and run["moves"] == 0
    assert [step[:2] + step[3:] for step in run["steps"]] == [[3, [3], 0], [2, [1, 1], 0], [2, [1, 1], 0], [1, [1], 0]]
    summary = kv_layout.summarize_replay(run)
    assert (summary["decode_steps"], summary["split_steps"], summary["ms_per_move"]) == (4, 2, None)
    assert {n: at["steps"] for n, at in summary["by_running"].items()} == {1: 1, 2: 2, 3: 1}


def test_replay_summary_charges_a_move_what_its_step_took_beyond_a_plain_step_of_that_size():
    steps = [[4, [4], 0.100, 0], [4, [4], 0.102, 0], [4, [4], 0.162, 2], [3, [3], 0.080, 0], [3, [2, 1], 0.130, 0], [3, [3], 0.105, 1]]
    run = dict(requests=2, output_tokens=40, prefill_tokens=600, prefill_s=1.0, moves=3, steps=steps)
    summary = kv_layout.summarize_replay(run)
    assert summary["ms_per_move"] == pytest.approx(((162 - 101) + (105 - 80)) / 3)
    assert (summary["split_steps"], summary["split_step_ms_mean"]) == (1, pytest.approx(130))
    assert summary["tok_s"] == pytest.approx(40 / (1.0 + 0.679)) and summary["prefill_tok_s"] == 600
    assert summary["step_ms_mean"] == pytest.approx(679 / 6)


class ToyServedLlama(ToyCheckLlama):
    """ToyCheckLlama with the rest of what BatchedEngine asks of a model."""

    def __init__(self, n_seq_max):
        super().__init__(Config(n_ctx=256 * n_seq_max), n_seq_max)
        self.hold = lambda: None

    def tokenize(self, conversation):
        if threading.current_thread().name == "engine":  # not when the API counts a prompt's tokens
            self.hold()
        return super().tokenize(conversation)

    def decode(self, feed):
        self.rows = super().decode(feed)
        return self.rows

    def set_sampler(self, seq, temperature, top_p, seed):
        pass

    def sample(self, seq):
        return int(self.rows[seq].argmax())

    def move(self, src, dst):
        self.held[dst], self.held[src] = self.held[src], []
        self.rows[dst] = self.rows.pop(src, None)

    def piece(self, token, special=False):
        return f"{token} ".encode()


@asynccontextmanager
async def toy_serving(config):
    """Stands in for continuous_check.serving(): the app in this process over
    the toy model. The sequential engine is played by one slot of it. In the
    second pass the engine takes in its first request only once all 16 have
    arrived, so that what is decoded together does not depend on thread timing."""
    check_config(config)  # as build_engine() would: the real server must accept what the check asks for
    sequential = config.scheduler == "sequential"
    llm = ToyServedLlama(1 if sequential else config.max_seqs)
    engine = BatchedEngine(llm, config.model_id, 256, static=config.scheduler == "static")
    engine.load()
    arrived = []
    start = engine.start

    def counting_start(messages, params):
        arrived.append(messages)
        return start(messages, params)

    def hold():
        while 16 < len(arrived) < 32:
            time.sleep(0.001)

    engine.start, llm.hold = counting_start, hold
    transport = httpx.ASGITransport(app=create_app(config, engine))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=None) as client:
            yield engine, client
    finally:
        engine.close()


def continuous_check_output(monkeypatch, capsys, *arguments) -> tuple[int, str]:
    monkeypatch.setattr(continuous_check, "serving", toy_serving)
    monkeypatch.setattr(sys, "argv", ["continuous_check", "--max-new", "12", "--stagger", "0", *arguments])
    code = continuous_check.main()
    return code, capsys.readouterr().out


@pytest.mark.parametrize("scheduler", ["continuous", "static"])
def test_continuous_check_passes_a_consistent_model(monkeypatch, capsys, scheduler):
    code, out = continuous_check_output(monkeypatch, capsys, "--max-seqs", "16", "3", "--scheduler", scheduler)
    assert code == 0
    assert check_summary(out) == [(3, 16, 0), (16, 16, 0)] and "BUG?" not in out
    assert f", {scheduler}, 3 slots of 4096 tokens" in out and f", {scheduler}, 16 slots of 4096 tokens" in out
    assert out.count("5 ended on their own") == 2 and out.count("11 ran to the limit") == 2
    # on 3 slots 13 requests wait for one; on 16 slots all are admitted in the same step
    assert "up to 3 running and 13 waiting at an admission" in out
    assert "16 admissions in 1 steps, 0 of them into a batch that was already running; up to 16 running and 0 waiting" in out
    # which requests share the 3 slots depends on the order they arrive in, which threads decide
    joined = int(re.search(r"16 admissions in \d+ steps, (\d+) of them into a batch that was already running", out)[1])
    assert joined >= 1 if scheduler == "continuous" else joined == 0
    # 5 of the 16 end early, and unless they hold the highest seq ids others are moved into their places:
    # at most one move for each request that leaves, and which ones depends on the order of arrival again
    moves = [tuple(map(int, found)) for found in re.findall(r"; (\d+) moves to another seq id, of (\d+) requests", out)]
    assert len(moves) == 2 and all(requests <= count <= 15 for count, requests in moves)
    assert sum(count for count, _ in moves) > 0
    assert "no forks that float drift does not explain" in out
    assert out.count("16 of 16 identical") == 2 and "sequential engine against the solo replies with 3 slots" in out


def test_continuous_check_reports_garbage_and_tells_it_from_flips_at_near_ties(monkeypatch, capsys):
    monkeypatch.setattr(ToyCheckLlama, "fault", "rotated")
    code, out = continuous_check_output(monkeypatch, capsys, "--max-seqs", "16", "--skip-sequential")
    assert code == 1
    ((slots, identical, forked),) = check_summary(out)
    # every request that is still running when the others have joined forks, and none of them by float drift
    assert (slots, identical + forked) == (16, 16) and forked >= 11
    assert out.count("BUG?") == forked and "float drift  " not in out
    assert f"{forked} forks that float drift does not explain" in out
    assert "sequential engine" not in out

    monkeypatch.setattr(ToyCheckLlama, "fault", "swapped")
    code, out = continuous_check_output(monkeypatch, capsys, "--max-seqs", "16", "--skip-sequential")
    assert code == 1 and out.count("BUG? logits of another prompt") >= 12  # a seq id mix-up is named as one

    monkeypatch.setattr(ToyCheckLlama, "fault", "nudged")
    code, out = continuous_check_output(monkeypatch, capsys, "--max-seqs", "16", "--skip-sequential")
    ((slots, identical, forked),) = check_summary(out)
    assert code == 0 and forked >= 1 and identical + forked == 16
    assert out.count("float drift") == forked + 1 and "BUG?" not in out  # one per fork, and the last line


def test_continuous_check_stops_if_a_reply_differs_where_the_logits_do_not(monkeypatch, capsys):
    ask = continuous_check.ask

    async def garbled_stream(client, model, question, max_new, stream):
        text, reason, tokens = await ask(client, model, question, max_new, stream)
        return (text + "?" if stream and question == continuous_check.QUESTIONS[3] else text), reason, tokens

    monkeypatch.setattr(continuous_check, "ask", garbled_stream)
    with pytest.raises(RuntimeError, match="question 3: the reply differs from its solo run after .* but the logits show no fork"):
        continuous_check_output(monkeypatch, capsys, "--max-seqs", "4", "--skip-sequential")


def git(repo, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True
    )


def test_dirty_check_looks_at_server_and_bench_python_only(monkeypatch, tmp_path):
    for path in ("server/engine.py", "bench/loadgen.py", "bench/results/r.json", "bench/scenarios/s.json", "docs/d.md", "NOTES.md"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("v1")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "x")
    monkeypatch.setattr(loadgen, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path.parent)  # the answer must not depend on where the harness is started from

    def dirty() -> bool:
        env = loadgen.environment()
        assert env["commit"].endswith("uncommitted changes in server/ or bench/*.py") == env["dirty"]
        return env["dirty"]

    assert not dirty()
    # what a result is committed with: new results, edited results, notes, docs and scenarios
    for path in ("bench/results/r.json", "docs/d.md", "NOTES.md", "bench/scenarios/s.json"):
        (tmp_path / path).write_text("v2")
    (tmp_path / "bench/results/new.md").write_text("new")
    (tmp_path / "docs/new.md").write_text("new")
    assert not dirty()
    for path in ("server/engine.py", "bench/loadgen.py"):
        git(tmp_path, "stash", "-q", "--include-untracked")
        (tmp_path / path).write_text("v2")
        assert dirty()
        git(tmp_path, "checkout", "-q", path)
        git(tmp_path, "stash", "pop", "-q")
    (tmp_path / "bench/new_check.py").write_text("new")  # an untracked module counts too
    assert dirty()


def test_environment_outside_a_git_checkout_says_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(loadgen, "REPO_ROOT", tmp_path)
    env = loadgen.environment()
    assert (env["commit"], env["dirty"]) == ("unknown", None)


def test_server_identity_records_unknown_for_what_the_server_does_not_report():
    full = {"commit": "abc1234", "dirty": False, "config": {"n_ctx": 4096, "flash_attn": True}}
    assert loadgen.server_identity({"engine": "mock", "server": full}) == full
    nothing = {"commit": "unknown", "dirty": "unknown", "config": "unknown"}
    assert loadgen.server_identity({"engine": "mock"}) == nothing
    assert loadgen.server_identity({"server": None}) == nothing
    assert loadgen.server_identity({"server": {"commit": "abc1234"}}) == {**nothing, "commit": "abc1234"}
    assert loadgen.describe_server(full) == "abc1234, clean tree; settings: n_ctx=4096, flash_attn=True"
    assert loadgen.describe_server({**full, "dirty": True}).startswith("abc1234, uncommitted changes;")
    assert loadgen.describe_server(nothing) == "unknown commit, dirty flag unknown; settings: unknown"


def test_exclusivity_problems_name_what_moved():
    before = dict(requests_total=10, requests_active=0, requests_cancelled=2)
    assert loadgen.exclusivity_problems(before, {**before, "requests_total": 24}, sent=14) == []
    (more,) = loadgen.exclusivity_problems(before, {**before, "requests_total": 25}, sent=14)
    assert "counted 15 requests" in more and "sent 14" in more
    (fewer,) = loadgen.exclusivity_problems(before, {**before, "requests_total": 23}, sent=14)
    assert "counted 13 requests" in fewer
    (cancelled,) = loadgen.exclusivity_problems(before, {**before, "requests_total": 24, "requests_cancelled": 3}, sent=14)
    assert "1 cancelled" in cancelled
    assert len(loadgen.exclusivity_problems(before, {**before, "requests_total": 25, "requests_cancelled": 3}, sent=14)) == 2


class SecondClient(httpx.AsyncBaseTransport):
    """The app behind a transport on which a second client sends a request of
    its own when the n-th request of the first one arrives."""

    def __init__(self, app, at: int | None = None) -> None:
        self.inner = httpx.ASGITransport(app=app)
        self.at, self.count = at, 0

    async def handle_async_request(self, request):
        self.count += 1
        if self.count == self.at:
            async with httpx.AsyncClient(transport=self.inner, base_url="http://test") as other:
                body = {"model": "mock", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
                assert (await other.post("/v1/chat/completions", json=body)).status_code == 200
        return await self.inner.handle_async_request(request)


@pytest.mark.anyio
async def test_run_once_records_the_server_counters_and_finds_nothing_wrong_when_alone():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    async with httpx.AsyncClient(transport=SecondClient(app), base_url="http://test") as client:
        run = await run_once(client, "mock", scenario())
    assert run["problems"] == []
    before, after = run["server_counters"]["before"], run["server_counters"]["after"]
    assert (before["requests_total"], after["requests_total"]) == (0, 14)
    assert (after["requests_active"], after["requests_cancelled"]) == (0, 0)


@pytest.mark.anyio
async def test_run_once_reports_a_request_from_another_client_during_the_run():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    # request 1 is the check before the run, 2 is the first warm-up request
    async with httpx.AsyncClient(transport=SecondClient(app, at=5), base_url="http://test") as client:
        run = await run_once(client, "mock", scenario())
    (problem,) = run["problems"]
    assert "counted 15 requests" in problem and "sent 14" in problem
    assert run["summary"]["errors"] == 0  # the numbers are still there, flagged


@pytest.mark.anyio
async def test_run_once_refuses_to_start_on_a_busy_server_and_sends_nothing():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"requests_total": 5, "requests_active": 2, "requests_cancelled": 0})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        with pytest.raises(loadgen.ServerNotIdle, match="2 requests in flight"):
            await run_once(client, "mock", scenario())
    assert seen == [("GET", "/metrics")]


def cli_args(tmp_path, **overrides) -> argparse.Namespace:
    scenario_file = tmp_path / "scenario.json"
    scenario_file.write_text(
        json.dumps(dict(name="toy", concurrency=2, num_requests=4, warmup_requests=1, seed=3, prompt_words=[40], max_tokens=[4, 8]))
    )
    defaults = {"scenario": scenario_file, "base_url": "http://test", "runs": 2, "out": "toy", "note": "", "duration": None, "ramp_up": None, "vary_order": False}
    return argparse.Namespace(**{**defaults, **overrides})


def serve_through(monkeypatch, tmp_path, transport) -> None:
    """Make loadgen.main_async talk to `transport`, write into tmp_path and skip the machine queries."""
    monkeypatch.setattr(loadgen, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(loadgen, "environment", lambda: dict(date="d", platform="p", python="3", power="AC", commit="c", dirty=False))
    factory = lambda **kwargs: httpx.AsyncClient(transport=transport, base_url=kwargs["base_url"])  # noqa: E731
    monkeypatch.setattr(loadgen, "httpx", SimpleNamespace(AsyncClient=factory, Limits=httpx.Limits, Timeout=httpx.Timeout))


@pytest.mark.anyio
async def test_a_result_records_what_the_server_says_it_is_or_that_it_does_not_say(monkeypatch, tmp_path, capsys):
    import server.api

    # A server from before /metrics reported itself: everything is "unknown", and the run still counts.
    monkeypatch.setattr(server.api, "server_info", lambda config: None)
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path)) == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    assert result["meta"]["server"] == {"commit": "unknown", "dirty": "unknown", "config": "unknown"}
    assert "does not report its commit, dirty flag and config in full" in capsys.readouterr().err
    assert "Server code and settings, as the server reports them: unknown commit, dirty flag unknown; settings: unknown" in (tmp_path / "toy.md").read_text()
    assert [run["problems"] for run in result["runs"]] == [[], []]  # a run is checked before the next starts

    # A server that reports itself: recorded exactly as reported.
    reported = {"commit": "abc1234", "dirty": True, "config": {"n_ctx": 4096, "flash_attn": True, "n_gpu_layers": -1}}
    monkeypatch.setattr(server.api, "server_info", lambda config: reported)
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path, out="toy2")) == 0
    result = json.loads((tmp_path / "toy2.json").read_text())
    assert result["meta"]["server"] == reported
    assert "abc1234, uncommitted changes; settings: n_ctx=4096, flash_attn=True, n_gpu_layers=-1" in (tmp_path / "toy2.md").read_text()
    assert "does not report" not in capsys.readouterr().err

    # This repo's own server, unpatched: what /metrics reports is what the result records.
    monkeypatch.undo()
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path, out="toy3")) == 0
    recorded = json.loads((tmp_path / "toy3.json").read_text())["meta"]["server"]
    assert recorded == server.api.server_info(Config(engine="mock"))
    assert isinstance(recorded["commit"], str) and isinstance(recorded["dirty"], bool)
    assert recorded["config"]["engine"] == "mock"
    assert "does not report" not in capsys.readouterr().err


@pytest.mark.anyio
async def test_a_run_that_shared_the_server_stops_the_command_and_keeps_its_records(monkeypatch, tmp_path, capsys):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, SecondClient(app, at=5))
    assert await loadgen.main_async(cli_args(tmp_path)) == 1
    assert "run 1 was not the server's only traffic: the server counted 6 requests during the run but this client sent 5" in capsys.readouterr().err
    result = json.loads((tmp_path / "toy.json").read_text())
    assert result["status"].startswith("failed: RuntimeError: run 1 was not the server's only traffic")
    (run,) = result["runs"]  # the run is kept, flagged, and the second one never started
    assert len(run["problems"]) == 1 and len(run["requests"]) == 4
    assert not (tmp_path / "toy.md").exists()


@pytest.mark.anyio
async def test_runs_reach_the_disk_as_they_finish_so_a_late_failure_keeps_them(monkeypatch, tmp_path, capsys):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    on_disk = []
    real_run_once = loadgen.run_once

    async def failing_third_run(client, model, sc, run):
        if path.exists():
            on_disk.append(json.loads(path.read_text()))
        if len(on_disk) == 3:  # the file is there before the first run and after each one
            raise RuntimeError("warm-up request failed: boom")
        return await real_run_once(client, model, sc, run)

    path = tmp_path / "toy.json"
    monkeypatch.setattr(loadgen, "run_once", failing_third_run)
    assert await loadgen.main_async(cli_args(tmp_path, runs=3)) == 1
    assert [(d["status"], len(d["runs"])) for d in on_disk] == [("running", 0), ("running", 1), ("running", 2)]
    assert "2 of 3 runs finished" in capsys.readouterr().err
    result = json.loads(path.read_text())
    assert (result["status"], len(result["runs"])) == ("failed: RuntimeError: warm-up request failed: boom", 2)
    assert all(len(run["requests"]) == 4 and run["summary"]["errors"] == 0 for run in result["runs"])
    assert result["meta"]["engine"] == "mock" and result["scenario"]["name"] == "toy"
    assert not (tmp_path / "toy.md").exists() and not list(tmp_path.glob("*.tmp"))

    monkeypatch.setattr(loadgen, "run_once", real_run_once)  # the name is taken, the failed result is not overwritten
    assert await loadgen.main_async(cli_args(tmp_path, runs=3)) == 2
    assert json.loads(path.read_text()) == result


@pytest.mark.anyio
async def test_an_interrupted_command_marks_the_result_and_lets_the_interrupt_through(monkeypatch, tmp_path):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    real_run_once = loadgen.run_once
    calls = []

    async def cancelled_second_run(client, model, sc, run):
        calls.append(1)
        if len(calls) == 2:
            raise asyncio.CancelledError
        return await real_run_once(client, model, sc, run)

    monkeypatch.setattr(loadgen, "run_once", cancelled_second_run)
    with pytest.raises(asyncio.CancelledError):
        await loadgen.main_async(cli_args(tmp_path, runs=3))
    result = json.loads((tmp_path / "toy.json").read_text())
    assert (result["status"], len(result["runs"])) == ("interrupted", 1)


@pytest.mark.anyio
async def test_a_complete_result_says_so_and_carries_the_median(monkeypatch, tmp_path):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path, runs=3)) == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    assert (result["status"], len(result["runs"])) == ("complete", 3) and "median" in result
    assert (tmp_path / "toy.md").exists() and not list(tmp_path.glob("*.tmp"))


def sweep_main(monkeypatch, tmp_path, *argv: str) -> int:
    """batch_sweep.main() over the toy model, writing into tmp_path."""
    monkeypatch.setattr(batch_sweep, "BatchedLlama", ToyLlama)
    monkeypatch.setattr(batch_sweep, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(batch_sweep, "environment", lambda: dict(date="d", platform="p", python="3", power="AC", commit="c"))
    monkeypatch.setattr(batch_sweep, "battery_percent", lambda: 80)
    monkeypatch.setattr(sys, "argv", ["batch_sweep", "--max-new", "6", "--out", "toy", *argv])
    return batch_sweep.main()


def test_sweep_runs_reach_the_disk_as_they_finish_so_a_late_failure_keeps_them(monkeypatch, tmp_path, capsys):
    measure = batch_sweep.measure
    calls, on_disk = [], []

    def failing_late(llm, prompts, max_new, batch_size):
        calls.append((max_new, batch_size))
        path = tmp_path / "toy.json"
        if len(calls) > 3 and path.exists():  # after the three untimed runs
            on_disk.append(len(json.loads(path.read_text())["runs"]))
        if len(calls) == 3 + 4:  # the fourth timed run: round 2, batch size 1
            raise RuntimeError("decode failed")
        return measure(llm, prompts, max_new, batch_size)

    monkeypatch.setattr(batch_sweep, "measure", failing_late)
    with pytest.raises(RuntimeError, match="decode failed"):
        sweep_main(monkeypatch, tmp_path, "--batch-sizes", "1", "2", "4", "--runs", "2")
    assert on_disk == [0, 1, 2, 3]  # written before the first run and after every run
    assert "3 runs finished before the failure" in capsys.readouterr().err
    result = json.loads((tmp_path / "toy.json").read_text())
    assert result["status"] == "failed: RuntimeError: decode failed"
    assert [(r["round"], r["batch_size"]) for r in result["runs"]] == [(1, 1), (1, 2), (1, 4)]
    assert result["meta"]["battery_start"] == 80 and result["meta"]["battery_end"] is None
    assert "summary" not in result and not (tmp_path / "toy.md").exists() and not list(tmp_path.glob("*.tmp"))

    assert sweep_main(monkeypatch, tmp_path, "--batch-sizes", "1", "--runs", "1") == 2  # the failed result stays


def test_a_complete_sweep_says_so(monkeypatch, tmp_path):
    assert sweep_main(monkeypatch, tmp_path, "--batch-sizes", "1", "2", "--runs", "2") == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    assert (result["status"], len(result["runs"]), len(result["summary"])) == ("complete", 4, 2)
    assert result["meta"]["battery_end"] == 80


def test_sweep_medians_leave_out_runs_that_lost_their_fixed_shape():
    # batch size 4: a sequence ended early in the second run, which is also its fastest: it decoded fewer tokens
    rounds = [(30, 100, True), (37, 300, False), (32, 113, True)]
    records = [
        {**sweep_record(b, v, r), "valid": valid or b == 1} for r, (one, four, valid) in enumerate(rounds, 1) for b, v in ((1, one), (4, four))
    ]
    one, four = batch_sweep.summarize(records)
    assert (one["runs"], one["valid_runs"], one["tok_s"]) == (3, 3, 32)
    assert (four["runs"], four["valid_runs"]) == (3, 2)
    assert (four["tok_s"], four["tok_s_min"], four["tok_s_max"]) == (106.5, 100, 113)  # not 113, 100 and 300
    assert four["step_ms"] == pytest.approx((40 + 1000 * 4 / 113) / 2)
    assert four["prefill_tok_s"] == pytest.approx(512)
    assert four["speedup"] == pytest.approx(106.5 / 32)

    meta = dict(
        note="", date="d", model="m", n_ctx=4096, n_ctx_seq=256, n_seq_max=16, kv_unified=False, flash_attn=True,
        n_batch=512, platform="p", python="3", power="AC", battery_start=None, battery_end=None, commit="c",
        batch_sizes=[1, 4], prompt_tokens=64, max_new=128, runs=3, warmup_tokens=8,
    )  # fmt: skip
    report = batch_sweep.report_markdown("T", meta, [one, four], records, "t.svg")
    assert "## Results (median of the valid runs, of 3 per batch size)" in report
    assert "1 of 6 runs did not keep the fixed shape" in report and "left out of the medians" in report
    assert "median of the valid runs, of 3 per batch size" in batch_sweep.chart_svg(meta, [one, four])
    assert "| 4 | 106.5 | 100.0 | 113.0 |" in report


def test_sweep_leaves_out_a_batch_size_with_no_valid_run_and_says_so():
    records = [{**sweep_record(b, v, r), "valid": b != 2} for r in (1, 2) for b, v in ((1, 30), (2, 55), (4, 100))]
    rows = batch_sweep.summarize(records)
    assert [row["batch_size"] for row in rows] == [1, 4]
    assert batch_sweep.summarize([{**sweep_record(1, 30), "valid": False}]) == []
    # with the smallest size gone, speedup is relative to the next
    rows = batch_sweep.summarize([{**r, "valid": r["batch_size"] != 1} for r in records])
    assert [(row["batch_size"], row["speedup"]) for row in rows] == [(2, 1.0), (4, pytest.approx(100 / 55))]

    meta = dict(
        note="", date="d", model="m", n_ctx=4096, n_ctx_seq=256, n_seq_max=16, kv_unified=False, flash_attn=True,
        n_batch=512, platform="p", python="3", power="AC", battery_start=None, battery_end=None, commit="c",
        batch_sizes=[1, 2, 4], prompt_tokens=64, max_new=128, runs=2, warmup_tokens=8,
    )  # fmt: skip
    report = batch_sweep.report_markdown("T", meta, batch_sweep.summarize(records), records, "t.svg")
    assert "Batch size 2 had no run that kept the fixed shape and has no row above or point in the chart." in report
    assert "median of 2 runs" in report  # every size that has a row kept all its runs
    assert "| 2 | 55.0 |" not in report.split("## Runs")[0]


def test_a_sweep_in_which_no_batch_size_keeps_its_shape_fails_with_the_records_on_disk(monkeypatch, tmp_path, capsys):
    def shapeless(llm, prompts, max_new, size):
        return {k: v for k, v in sweep_record(size, 30.0).items() if k != "round"} | {"valid": False}

    monkeypatch.setattr(batch_sweep, "measure", shapeless)
    assert sweep_main(monkeypatch, tmp_path, "--batch-sizes", "1", "2", "--runs", "2") == 1
    assert "no batch size had a run that kept the fixed shape" in capsys.readouterr().err
    result = json.loads((tmp_path / "toy.json").read_text())
    assert result["status"].startswith("failed: no batch size") and len(result["runs"]) == 4
    assert not (tmp_path / "toy.md").exists()


class ScriptedEngine:
    """An engine whose generate_stream() plays back the events it is given and writes down the prompts."""

    def __init__(self, events) -> None:
        self.events, self.prompts, self.drained = events, [], False

    def count_tokens(self, messages):
        return 1 + len(messages[0]["content"].split())

    def generate_stream(self, messages, params):
        self.prompts.append(messages[0]["content"])
        assert params.max_tokens == 1
        yield from self.events
        self.drained = True


def test_prefill_timing_survives_a_first_token_with_no_text():
    done = ("done", GenResult(prompt_tokens=7, completion_tokens=1, finish_reason="stop"))
    ended_at_once = ScriptedEngine([done])  # the one token sampled was end-of-turn: no delta, only "done"
    tokens, seconds = prefill.time_prefill(ended_at_once, [{"role": "user", "content": "x"}])
    assert (tokens, seconds > 0, ended_at_once.drained) == (7, True, True)

    with_text = ScriptedEngine([("delta", "w"), done])
    assert prefill.time_prefill(with_text, [{"role": "user", "content": "x"}])[0] == 7
    assert with_text.drained  # the stream is read to the end either way

    with pytest.raises(RuntimeError, match="without a done event"):
        prefill.time_prefill(ScriptedEngine([("delta", "w")]), [{"role": "user", "content": "x"}])
    with pytest.raises(RuntimeError, match="without a done event"):
        prefill.time_prefill(ScriptedEngine([]), [{"role": "user", "content": "x"}])


def test_prefill_can_make_more_prompts_than_there_are_opening_words():
    done = ("done", GenResult(prompt_tokens=50, completion_tokens=1, finish_reason="length"))
    engine = ScriptedEngine([("delta", "w"), done])
    repeats = len(WORDS) + 10  # one opening word per prompt, so this used to end in StopIteration
    samples = prefill.measure(engine, [50, 100], repeats=repeats)
    assert [len(runs) for runs in samples.values()] == [repeats, repeats]
    assert len(engine.prompts) == 1 + 2 * repeats
    openers = [prompt.split()[0] for prompt in engine.prompts]
    assert all(a != b for a, b in zip(openers, openers[1:]))  # neighbours never share a prefix, wrap-around included
    assert len(set(openers)) == len(WORDS)
    assert [1 + len(p.split()) for p in engine.prompts[1:3]] == [50, 100]  # the toy tokenizer counts 1 + words; both hit their target


def test_prefill_table_reports_the_median_and_the_range():
    samples = {500: [(498, 1.0), (500, 2.0), (502, 4.0)], 50: [(50, 0.5)] * 3}
    assert prefill.table(samples) == [
        "| target | prompt tokens | time to first token, median of 3 (ms) | prefill tok/s, median | min–max |",
        "|---|---|---|---|---|",
        "| ~500 | 498–502 | 2000 | 250 | 126–498 |",
        "| ~50 | 50 | 500 | 100 | 100–100 |",
    ]


def timed(n: int, **overrides) -> list[dict]:
    """n successful requests whose latencies are 1, 2, ... n seconds."""
    return [record(index=i, latency_s=float(i + 1), ttft_s=(i + 1) / 10, **overrides) for i in range(n)]


def row(rows: list[list[str]], start: str) -> list[str]:
    (found,) = [r for r in rows if r[0].startswith(start)]
    return found


def test_summary_keeps_the_p99_and_adds_the_maximum():
    summary = stats.summarize(timed(48), wall_s=10.0)
    assert summary["latency_s_max"] == 48.0 and summary["ttft_s_max"] == pytest.approx(4.8)
    assert summary["latency_s_p99"] == pytest.approx(47.53)  # between the two largest values: what compare.py reads
    assert stats.summarize([record(error="boom", latency_s=None, ttft_s=None, completion_tokens=None)], 1.0)["latency_s_max"] is None


def test_under_a_hundred_requests_the_top_percentile_is_reported_as_the_maximum():
    header, rows = stats.headline_rows([stats.summarize(timed(48), wall_s=10.0)])
    assert row(rows, "Requests measured") == ["Requests measured (n)", "48"]
    assert row(rows, "Latency p50") == ["Latency p50 (s)", "24.50"]  # the rest of the table is as before
    assert row(rows, "Latency max") == ["Latency max (s) (n < 100: no p99)", "48.00"]  # the largest, not the interpolated 47.53
    assert row(rows, "TTFT max") == ["TTFT max (s) (n < 100: no p99)", "4.80"]
    assert not [r for r in rows if "p99" in r[0].replace("no p99", "")]

    _, rows = stats.headline_rows([stats.summarize(timed(120), wall_s=10.0)])
    assert row(rows, "Latency p99") == ["Latency p99 (s)", "118.81"]
    assert row(rows, "Requests measured")[1] == "120" and not [r for r in rows if r[0].startswith(("TTFT max", "Latency max"))]

    # one run short of a hundred puts every column on the maximum
    _, rows = stats.headline_rows([stats.summarize(timed(120), 10.0), stats.summarize(timed(99), 10.0), stats.summarize(timed(120), 10.0)])
    assert row(rows, "Latency max") == ["Latency max (s) (n < 100: no p99)", "120.00", "120.00", "99.00", "120.00"]
    # failed requests are not observations
    failed = timed(100)[:99] + [record(index=99, error="boom", latency_s=None, ttft_s=None, completion_tokens=None)]
    _, rows = stats.headline_rows([stats.summarize(failed, 10.0)])
    assert row(rows, "Requests measured")[1] == "99" and row(rows, "Latency max")[1] == "99.00"


def test_breakdown_counts_distinct_requests_because_replayed_runs_add_none():
    one_run = [record(index=i, max_tokens=32 if i % 2 else 256, latency_s=float(i + 1)) for i in range(40)]
    pooled = one_run * 3  # three runs of the same plan: 120 records, 40 requests
    buckets = stats.breakdown(pooled, "max_tokens")
    assert [(b["max_tokens"], b["requests"], b["distinct_requests"]) for b in buckets] == [(32, 60, 20), (256, 60, 20)]
    header, rows = stats.breakdown_rows(pooled, "max_tokens", "max_tokens")
    top = header.index("latency max (s)")
    assert [r[top] for r in rows] == ["40.00", "39.00"]
    assert [r[1] for r in rows] == ["60", "60"]  # the pooled count stays visible

    many = [record(index=i, max_tokens=32, latency_s=float(i + 1)) for i in range(150)]
    header, rows = stats.breakdown_rows(many * 2, "max_tokens", "max_tokens")
    assert rows[0][header.index("latency p99 (s)")] == "149.00" and "latency max (s)" not in header
    # a table with a short bucket and a long one uses one statistic down the column
    header, rows = stats.breakdown_rows(many + [record(index=i, max_tokens=256) for i in range(10)], "max_tokens", "max_tokens")
    assert rows[0][header.index("latency max (s)")] == "150.00" and "latency p99 (s)" not in header


def test_the_latency_chart_marks_the_maximum_unless_there_are_enough_requests_for_a_p99():
    def chart(distinct: int, runs: int = 3) -> str:
        requests = [timed(distinct)] * runs
        svg = loadgen.build_charts("c", [{"requests": r} for r in requests])["c.latency_sorted.svg"][1]
        return re.findall(r">(p\d+|max): ", svg)

    assert chart(48) == ["p50", "max"]  # 144 pooled latencies, but 48 requests
    assert chart(99) == ["p50", "max"]
    assert chart(100) == ["p50", "p99"]
    assert chart(150, runs=1) == ["p50", "p99"]
    svg = stats.sorted_curve_svg("T", "S", [1.0, 2.0, 3.0, 10.0], "s", marks=(50, 100))
    assert "max: 10.0 s" in svg and "p100" not in svg


@pytest.mark.anyio
async def test_a_report_says_how_many_requests_it_is_made_of_and_what_its_top_percentile_is(monkeypatch, tmp_path, capsys):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path)) == 0
    report = (tmp_path / "toy.md").read_text()
    assert "| Requests measured (n) | 4 | 4 | 4 |" in report
    assert "| Latency max (s) (n < 100: no p99) |" in report and "Latency p99" not in report
    assert "| max_tokens | requests | mean prompt tokens | mean output tokens | TTFT p50 (s) | latency p50 (s) | latency max (s) |" in report
    assert "reports the maximum under that name instead" in report and "it is the number of distinct requests" in report
    assert "latency max (s)" in capsys.readouterr().out  # the console tables are the same tables


def open_scenario(**overrides) -> Scenario:
    return scenario(**{"concurrency": None, "arrival_rate": 500.0, "num_requests": 8, "warmup_requests": 1, **overrides})


def test_a_scenario_is_a_closed_loop_or_an_open_loop_and_closed_is_what_the_files_say():
    with pytest.raises(ValueError, match="exactly one of the two"):
        scenario(arrival_rate=2.0)  # both
    with pytest.raises(ValueError, match="exactly one of the two"):
        scenario(concurrency=None)  # neither
    for rate in (0, -1.5):
        with pytest.raises(ValueError, match="must be positive"):
            scenario(concurrency=None, arrival_rate=rate)
    assert (scenario().concurrency, scenario().arrival_rate) == (3, None)
    assert (open_scenario().concurrency, open_scenario().arrival_rate) == (None, 500.0)
    for name in ("smoke", "baseline_mix", "baseline_mix_c16"):
        committed = Scenario.load(Path(loadgen.__file__).parent / "scenarios" / f"{name}.json")
        assert committed.concurrency and committed.arrival_rate is None


def test_closed_loop_plans_are_the_ones_the_committed_results_were_made_with():
    """The requests of the committed scenarios, hashed from bench/loadgen.py at 86ac2b2, before open loop existed."""
    expected = {"baseline_mix": "b6b22de137003e24", "baseline_mix_c16": "b6b22de137003e24", "smoke": "7ca45c361ed35a98"}
    for name, digest in expected.items():
        warmup, measured = plan(Scenario.load(Path(loadgen.__file__).parent / "scenarios" / f"{name}.json"))
        assert all(r.arrival_s is None for r in warmup + measured)
        rows = [[r.index, r.prompt_words, r.max_tokens, r.seed, r.prompt] for r in warmup + measured]
        assert hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16] == digest


def test_open_loop_arrivals_are_seeded_poisson_and_the_requests_are_the_closed_loop_ones():
    sc = open_scenario(num_requests=2000, arrival_rate=4.0, prompt_words=[40])
    warmup, measured = plan(sc)
    assert (warmup, measured) == plan(sc)  # every run replays the same plan
    assert all(r.arrival_s is None for r in warmup)
    times = [r.arrival_s for r in measured]
    assert times == sorted(times) and times[0] > 0 and len(set(times)) == 2000
    gaps = [b - a for a, b in zip([0.0] + times, times)]
    # Poisson: independent exponential gaps, whose mean is 1/rate and whose spread is as large as their mean
    assert statistics.mean(gaps) == pytest.approx(1 / 4.0, rel=0.1)
    assert statistics.stdev(gaps) == pytest.approx(statistics.mean(gaps), rel=0.1)
    assert 2000 / times[-1] == pytest.approx(4.0, rel=0.1)
    assert max(gaps) > 5 * min(gaps)  # not a metronome

    assert [r.arrival_s for r in plan(replace(sc, seed=sc.seed + 1))[1]] != times  # a different seed, different arrivals
    assert [r.arrival_s for r in plan(replace(sc, arrival_rate=8.0))[1]] == pytest.approx([t / 2 for t in times])  # same draws, faster
    assert loadgen.arrival_times(sc, 10) == times[:10]  # asking for fewer requests does not move the first ones
    closed = plan(replace(sc, concurrency=3, arrival_rate=None))
    assert [replace(r, arrival_s=None) for r in measured] == closed[1] and warmup == closed[0]


class InFlight(httpx.AsyncBaseTransport):
    """The app, counting how many chat requests are being served at once."""

    def __init__(self, app) -> None:
        self.inner, self.now, self.peak = httpx.ASGITransport(app=app), 0, 0

    async def handle_async_request(self, request):
        chat = request.method == "POST"
        self.now += chat
        self.peak = max(self.peak, self.now)
        try:
            return await self.inner.handle_async_request(request)
        finally:
            self.now -= chat


@pytest.mark.anyio
async def test_open_loop_sends_requests_on_schedule_however_slowly_the_server_answers():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3, token_delay_s=0.02))  # 60 ms a request, one at a time
    transport = InFlight(app)
    sc = open_scenario()
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await run_once(client, "mock", sc)
        second = await run_once(client, "mock", sc)
    for run in (first, second):
        assert run["problems"] == [] and run["summary"]["errors"] == 0
        records = run["requests"]
        assert [r["index"] for r in records] == list(range(8))
        assert [r["scheduled_s"] for r in records] == [r.arrival_s for r in plan(sc)[1]]
        for r in records:
            assert r["started_s"] >= r["scheduled_s"] - 0.005  # never early
        assert 0 <= run["summary"]["arrival_lag_s_max"] < 0.3
        # the server needs about half a second for the eight, but the arrivals are over long before
        assert max(r["started_s"] for r in records) < 0.3 < records[-1]["latency_s"] + records[-1]["started_s"]
        assert records[-1]["latency_s"] > records[0]["latency_s"]  # a queue formed
    assert transport.peak >= 5  # no cap of a few clients: most of the eight were in flight together
    assert [r["scheduled_s"] for r in first["requests"]] == [r["scheduled_s"] for r in second["requests"]]


@pytest.mark.anyio
async def test_closed_loop_records_have_no_schedule_and_no_arrival_lag():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = await run_once(client, "mock", scenario())
    assert all(r["scheduled_s"] is None for r in run["requests"]) and "arrival_lag_s_max" not in run["summary"]


@pytest.mark.anyio
async def test_an_open_loop_result_says_how_the_load_was_offered(monkeypatch, tmp_path):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    args = cli_args(tmp_path, runs=2)
    args.scenario.write_text(
        json.dumps(dict(name="toy", arrival_rate=500.0, num_requests=8, warmup_requests=1, seed=3, prompt_words=[40], max_tokens=[4, 8]))
    )
    assert await loadgen.main_async(args) == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    assert result["scenario"]["arrival_rate"] == 500.0 and result["scenario"]["concurrency"] is None
    assert result["status"] == "complete" and all(len(run["requests"]) == 8 for run in result["runs"])
    report = (tmp_path / "toy.md").read_text()
    assert "open loop, Poisson arrivals at 500 requests/s (the seeded arrivals of this plan average" in report
    assert "closed loop" not in report and "concurrency" not in report
    assert "| Client arrival lag, max (s) |" in report
    assert "Requests are sent at their scheduled arrival times whatever the server is doing" in report
    assert "Warm-up requests are sent one at a time" in report


SCENARIOS = Path(loadgen.__file__).parent / "scenarios"


def common_prefix_words(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.split(), b.split()):
        if x != y:
            break
        n += 1
    return n


def test_a_shared_system_prompt_is_the_same_for_every_request_and_the_user_parts_are_not():
    sc = scenario(system_prompt_words=60, prompt_words=[40, 120])
    warmup, measured = plan(sc)
    systems = {r.system for r in warmup + measured}
    (system,) = systems
    assert len(system.split()) == 60 and system.startswith(loadgen.SYSTEM_PREAMBLE)
    assert (warmup, measured) == plan(sc)
    assert plan(replace(sc, seed=8))[1][0].system != system  # seeded

    # the user prompts are exactly the ones the scenario has without a system message
    plain_warmup, plain_measured = plan(scenario(prompt_words=[40, 120]))
    assert [r.prompt for r in warmup + measured] == [r.prompt for r in plain_warmup + plain_measured]
    assert all(r.system is None for r in plain_warmup + plain_measured)

    # what any two requests have in common is the system message and nothing of the user part
    requests = warmup + measured
    for a, b in itertools.combinations(requests, 2):
        assert common_prefix_words(f"{a.system} {a.prompt}", f"{b.system} {b.prompt}") == 60

    for words in (1, 10):
        with pytest.raises(ValueError, match="no system message"):
            scenario(system_prompt_words=words)


@pytest.mark.anyio
async def test_every_request_reaches_the_server_with_the_system_message_first():
    class Recording(MockEngine):
        seen: list = []

        def generate_stream(self, messages, params):
            self.seen.append(messages)
            return super().generate_stream(messages, params)

    engine = Recording(reply_tokens=3)
    app = create_app(Config(engine="mock"), engine)
    sc = scenario(system_prompt_words=60, stream=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = await run_once(client, "mock", sc)
    assert run["summary"]["errors"] == 0 and len(Recording.seen) == 14
    assert [[m["role"] for m in messages] for messages in Recording.seen] == [["system", "user"]] * 14
    assert len({messages[0]["content"] for messages in Recording.seen}) == 1
    assert len({messages[1]["content"] for messages in Recording.seen}) == 14
    for r in run["requests"]:  # the mock counts 1 + words per message
        assert r["prompt_tokens"] == (1 + 60) + (1 + r["prompt_words"])


def test_the_committed_shared_prefix_scenario_is_about_a_thousand_tokens_of_system_prompt():
    sc = Scenario.load(SCENARIOS / "shared_system_prompt.json")
    assert sc.arrival_rate is None and sc.concurrency and sc.system_prompt_words == 940
    warmup, measured = plan(sc)
    assert len(warmup + measured) == 50 and len({r.system for r in warmup + measured}) == 1
    assert len(measured[0].system.split()) == 940

    # Nothing was tokenized: the estimate is the baseline's own words-to-tokens ratio on its longest prompts.
    baseline = json.loads((SCENARIOS.parent / "results" / "baseline.json").read_text())
    longest = [r for run in baseline["runs"] for r in run["requests"] if r["prompt_words"] == 1500 and r["error"] is None]
    tokens_per_word = statistics.mean(r["prompt_tokens"] / r["prompt_words"] for r in longest)
    assert 950 <= 940 * tokens_per_word <= 1050
    assert {r.prompt_words for r in measured} == {50, 200} and {r.max_tokens for r in measured} == {32, 128}


@pytest.mark.anyio
async def test_a_shared_prefix_report_does_not_claim_the_prompts_diverge_at_once(monkeypatch, tmp_path):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    args = cli_args(tmp_path, runs=1)
    args.scenario.write_text(
        json.dumps(dict(name="toy", concurrency=2, num_requests=4, warmup_requests=1, seed=3, prompt_words=[40], max_tokens=[4, 8], system_prompt_words=60))
    )
    assert await loadgen.main_async(args) == 0
    report = (tmp_path / "toy.md").read_text()
    assert "- Shared prefix: every request starts with the same 60-word system message, then its own user message" in report
    assert "- Mix: user prompt length 40 words" in report and "| user prompt words |" in report
    assert "consecutive requests share a prefix of that length" in report
    assert "limited to the chat template's leading token" not in report
    assert json.loads((tmp_path / "toy.json").read_text())["scenario"]["system_prompt_words"] == 60

    # and a scenario without one still says what it always said
    args = cli_args(tmp_path, runs=1, out="plain")
    assert await loadgen.main_async(args) == 0
    plain = (tmp_path / "plain.md").read_text()
    assert "limited to the chat template's leading token" in plain and "Shared prefix" not in plain and "| prompt words |" in plain


def streaming_transport(clock: list[float], script: list[tuple[float, str | None]]) -> httpx.MockTransport:
    """A server that answers with one SSE chunk per (seconds since the previous one, content) of
    `script`, moving `clock` along as it goes; content None is a delta without any."""

    async def body():
        for seconds, content in script:
            clock[0] += seconds
            delta = {} if content is None else {"content": content}
            yield f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': None}]})}\n\n".encode()
        yield f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 4}})}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return httpx.MockTransport(lambda request: httpx.Response(200, content=body()))


@pytest.mark.anyio
async def test_a_record_carries_its_longest_gap_between_content_deltas(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(loadgen, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    sc = scenario()
    request = plan(sc)[1][0]

    async def gap(script) -> float | None:
        async with httpx.AsyncClient(transport=streaming_transport(clock, script), base_url="http://test") as client:
            result = await loadgen.send(client, "m", sc, request, clock[0])
        assert result["error"] is None
        return result["max_gap_s"]

    # 9 s to the first content and 7 s from the last to the end of the stream are not gaps between tokens
    assert await gap([(0.0, ""), (9.0, "a"), (0.5, "b"), (3.0, "c"), (1.0, "d"), (7.0, None)]) == pytest.approx(3.0)
    # a chunk without content in between does not split a gap
    assert await gap([(1.0, "a"), (2.0, None), (2.0, "b")]) == pytest.approx(4.0)
    assert await gap([(1.0, "a"), (5.0, None)]) is None  # one delta: no gap
    assert await gap([(1.0, None)]) is None


def test_gaps_are_reported_as_p50_and_max_per_bucket_and_overall():
    gaps = [(32, 0.1), (32, 0.2), (32, 0.6), (256, 2.0), (256, 4.0), (256, None)]
    records = [record(index=i, max_tokens=m, max_gap_s=g) for i, (m, g) in enumerate(gaps)]
    records.append(record(index=9, error="boom", latency_s=None, ttft_s=None, completion_tokens=None, max_gap_s=99.0))
    summary = stats.summarize(records, wall_s=1.0)
    assert (summary["max_gap_s_p50"], summary["max_gap_s_max"]) == (0.6, 4.0)

    _, rows = stats.headline_rows([summary])
    assert row(rows, "Longest token gap per request, p50")[1] == "0.600"
    assert row(rows, "Longest token gap per request, max")[1] == "4.000"
    header, rows = stats.breakdown_rows(records, "max_tokens", "max_tokens")
    assert header[-2:] == ["longest gap p50 (s)", "longest gap max (s)"]
    assert [(r[0], r[-2], r[-1]) for r in rows] == [("32", "0.200", "0.600"), ("256", "3.000", "4.000")]
    assert stats.gap_buckets(records) == {
        "max_tokens": {"32": {"p50": 0.2, "max": 0.6}, "256": {"p50": 3.0, "max": 4.0}},
        "prompt_words": {"50": {"p50": 0.6, "max": 4.0}},
    }

    # records from before the field existed, and runs that were not streamed, have no gap to report
    old = stats.summarize([record()], wall_s=1.0)
    assert (old["max_gap_s_p50"], old["max_gap_s_max"]) == (None, None)
    assert row(stats.headline_rows([old])[1], "Longest token gap per request, max")[1] == "n/a"
    assert stats.breakdown_rows([record()], "max_tokens", "max_tokens")[1][0][-1] == "n/a"


@pytest.mark.anyio
async def test_a_result_has_the_gaps_in_its_json_and_its_report(monkeypatch, tmp_path):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=4))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path)) == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    assert all(r["max_gap_s"] >= 0 for run in result["runs"] for r in run["requests"])
    assert all(run["summary"]["max_gap_s_max"] >= run["summary"]["max_gap_s_p50"] >= 0 for run in result["runs"])
    assert set(result["median"]) >= {"max_gap_s_p50", "max_gap_s_max"}
    buckets = result["max_gap_by_bucket"]
    assert (sorted(buckets["max_tokens"]), sorted(buckets["prompt_words"])) == (["4", "8"], ["40"])
    report = (tmp_path / "toy.md").read_text()
    assert "| Longest token gap per request, p50 (s) |" in report and "| Longest token gap per request, max (s) |" in report
    assert report.count("| longest gap p50 (s) | longest gap max (s) |") == 2  # by max_tokens and by prompt length


def test_compare_shows_the_gaps_and_says_na_for_a_result_without_them(monkeypatch, tmp_path):
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)

    def result(name: str, gaps: dict) -> None:
        requests = [record(index=0, max_tokens=32, **gaps.get(0, {})), record(index=1, max_tokens=256, **gaps.get(1, {}))]
        runs = [{"summary": stats.summarize(requests, 10.0), "requests": requests}]
        if not gaps:  # as the committed results are: no such key at all
            del runs[0]["summary"]["max_gap_s_p50"], runs[0]["summary"]["max_gap_s_max"]
        (tmp_path / f"{name}.json").write_text(json.dumps({"runs": runs}))

    result("new", {0: {"max_gap_s": 0.25}, 1: {"max_gap_s": 12.5}})
    result("old", {})
    table = compare.table({"new": compare.load("new"), "old": compare.load("old")})
    assert "| Longest token gap per request, p50 (s) | 6.375 | n/a |" in table
    assert "| Longest token gap per request, max (s) | 12.500 | n/a |" in table
    assert "| Longest token gap p50 / max (s), max_tokens 32 | 0.250 / 0.250 | n/a |" in table
    assert "| Longest token gap p50 / max (s), max_tokens 256 | 12.500 / 12.500 | n/a |" in table
    assert "| Longest token gap p50 / max (s), prompt_words 50 | 6.375 / 12.500 | n/a |" in table


def test_duration_and_ramp_up_are_off_by_default_and_must_make_sense():
    assert (scenario().duration_s, scenario().ramp_up_s, scenario().windowed) == (None, 0.0, False)
    assert scenario(duration_s=30.0).windowed and scenario(ramp_up_s=5.0).windowed
    assert scenario(duration_s=30.0, ramp_up_s=5.0).cutoff_s == 35.0
    for bad in ({"duration_s": 0}, {"duration_s": -1.0}, {"duration_s": 5.0, "num_requests": 0}):
        with pytest.raises(ValueError, match="fixed duration needs"):
            scenario(**bad)
    with pytest.raises(ValueError, match="cannot be negative"):
        scenario(ramp_up_s=-0.5)


def test_a_fixed_duration_sends_the_fixed_count_requests_first_and_then_more_of_the_same_mix():
    fixed = scenario()
    timed_run = replace(fixed, duration_s=60.0)
    assert plan(timed_run) == plan(fixed)
    stream = list(itertools.islice(loadgen.measured_requests(timed_run), 36))
    assert stream[:12] == plan(fixed)[1] and list(loadgen.measured_requests(fixed)) == plan(fixed)[1]
    assert [r.index for r in stream] == list(range(36)) and len({r.prompt for r in stream}) == 36
    assert [r.seed for r in stream] == list(range(fixed.seed + 2, fixed.seed + 38))
    for block in (stream[12:24], stream[24:]):
        assert sorted(r.max_tokens for r in block) == [4] * 4 + [8] * 4 + [64] * 4
    openers = [r.prompt.split()[0] for r in stream]
    assert all(a != b for a, b in zip(openers, openers[1:]))

    arriving = open_scenario(duration_s=60.0)
    stream = list(itertools.islice(loadgen.measured_requests(arriving), 30))
    assert [r.arrival_s for r in stream] == loadgen.arrival_times(arriving, 30)


def test_a_windowed_summary_counts_the_output_inside_the_window_over_its_length():
    carried_over = record(started_s=0.0, latency_s=4.0, completion_tokens=100, window_share=0.5)  # sent in ramp-up
    inside = record(started_s=3.0, latency_s=2.0, completion_tokens=40, window_share=1.0)
    runs_past_the_end = record(started_s=8.0, latency_s=20.0, completion_tokens=60, window_share=0.25)
    s = stats.summarize_window([inside, runs_past_the_end], [carried_over], start_s=2.0, window_s=10.0)
    assert (s["output_tokens"], s["throughput_tok_s"]) == (105.0, 10.5)
    assert s["requests_per_s"] == 0.2  # two finished inside the window
    assert (s["requests"], s["ramp_up_requests"], s["ramp_up_errors"], s["wall_s"]) == (2, 1, 0, 10.0)
    assert (s["latency_s_p50"], s["latency_s_max"]) == (11.0, 20.0)  # the measured requests, to completion

    _, rows = stats.headline_rows([s])
    assert row(rows, "Measured window")[1] == "10.0" and row(rows, "Requests sent in ramp-up")[1] == "1"
    assert row(rows, "Requests measured")[1] == "2" and not [r for r in rows if r[0].startswith("Wall time")]
    assert row(stats.headline_rows([stats.summarize([record()], 1.0)])[1], "Wall time")[1] == "1.0"


@pytest.mark.anyio
async def test_a_record_says_which_share_of_its_output_fell_in_the_window(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(loadgen, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    sc = scenario()

    async def share(script, window) -> float:
        async with httpx.AsyncClient(transport=streaming_transport(clock, script), base_url="http://test") as client:
            result = await loadgen.send(client, "m", sc, plan(sc)[1][0], clock[0], window)
        return result["window_share"]

    four = [(1.0, "a"), (1.0, "b"), (1.0, "c"), (1.0, "d")]  # arriving 1, 2, 3 and 4 s into the run
    assert await share(four, (0.0, 100.0)) == 1.0
    assert await share(four, (1.5, 3.5)) == 0.5
    assert await share(four, (9.0, 10.0)) == 0.0
    assert await share([(3.0, None)], (2.0, 5.0)) == 1.0  # no deltas: by when it finished
    assert await share([(3.0, None)], (4.0, 5.0)) == 0.0


@pytest.mark.anyio
async def test_a_fixed_duration_run_sends_for_that_long_and_leaves_out_the_ramp_up():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3, token_delay_s=0.01))
    sc = scenario(concurrency=2, num_requests=2, warmup_requests=1, duration_s=0.4, ramp_up_s=0.15)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = await run_once(client, "mock", sc)
    measured, discarded = run["requests"], run["discarded"]
    assert run["problems"] == []  # the server counted the discarded requests too
    assert len(measured) + len(discarded) > sc.num_requests and discarded and measured
    assert all(r["started_s"] < 0.15 for r in discarded)
    assert all(0.15 <= r["started_s"] < 0.56 for r in measured)
    assert [r["index"] for r in discarded + measured] == list(range(len(discarded) + len(measured)))
    assert all(r["error"] is None and r["latency_s"] is not None for r in measured)  # none cut off at the end
    assert run["summary"]["wall_s"] == 0.4 and run["summary"]["ramp_up_requests"] == len(discarded)


@pytest.mark.anyio
async def test_a_ramp_up_without_a_duration_drops_the_early_requests_of_a_fixed_count():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3, token_delay_s=0.01))
    sc = scenario(concurrency=2, num_requests=10, ramp_up_s=0.1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        run = await run_once(client, "mock", sc)
        assert len(run["discarded"]) + len(run["requests"]) == 10 and run["discarded"] and run["requests"]
        assert 0 < run["summary"]["wall_s"] < max(r["started_s"] + r["latency_s"] for r in run["requests"])
        with pytest.raises(RuntimeError, match="nothing was measured"):
            await run_once(client, "mock", replace(sc, ramp_up_s=60.0))


@pytest.mark.anyio
async def test_an_open_loop_window_goes_by_the_schedule_so_every_run_has_the_same_requests():
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=2))
    sc = open_scenario(arrival_rate=100.0, duration_s=0.2, ramp_up_s=0.1, num_requests=4)
    arrivals = list(itertools.takewhile(lambda t: t < sc.cutoff_s, loadgen.arrival_times(sc, 200)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first, second = await run_once(client, "mock", sc), await run_once(client, "mock", sc)
    for run in (first, second):
        assert [r["scheduled_s"] for r in run["discarded"]] == [t for t in arrivals if t < 0.1]
        assert [r["scheduled_s"] for r in run["requests"]] == [t for t in arrivals if t >= 0.1]
        assert run["problems"] == []
    assert len(arrivals) > sc.num_requests  # the duration, not the count, set how many were sent


@pytest.mark.anyio
async def test_the_command_line_turns_the_window_on_and_the_result_says_so(monkeypatch, tmp_path):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3, token_delay_s=0.01))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    assert await loadgen.main_async(cli_args(tmp_path, duration=0.3, ramp_up=0.1)) == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    assert (result["scenario"]["duration_s"], result["scenario"]["ramp_up_s"], result["status"]) == (0.3, 0.1, "complete")
    for run in result["runs"]:
        assert run["discarded"] and run["summary"]["wall_s"] == 0.3
    report = (tmp_path / "toy.md").read_text()
    assert "fixed duration, 0.3 s measured after a 0.1 s ramp-up, after 1 warm-up" in report
    assert "The measured window of a run starts 0.1 s into it and ends at 0.4 s" in report
    assert "| Measured window (s) |" in report and "| Requests sent in ramp-up, not measured |" in report
    assert "warm-up plus measured and discarded requests" in report
    assert "Throughput is the sum of" not in report and "They are included" not in report

    assert await loadgen.main_async(cli_args(tmp_path, out="plain")) == 0
    plain = (tmp_path / "plain.md").read_text()
    assert "Throughput is the sum of" in plain and "They are included" in plain and "ramp-up" not in plain
    assert "discarded" not in json.loads((tmp_path / "plain.json").read_text())["runs"][0]


def test_every_run_sends_the_same_order_unless_asked_to_vary_it():
    fixed = scenario()
    assert not fixed.vary_order
    for run in (0, 1, 2):
        assert list(loadgen.measured_requests(fixed, run)) == plan(fixed)[1]

    varied = replace(fixed, vary_order=True)
    assert plan(varied) == plan(fixed)
    orders = [list(loadgen.measured_requests(varied, run)) for run in (0, 1, 2)]
    assert orders[0] == plan(fixed)[1]  # the first run is the one the default sends
    assert len({tuple(r.index for r in order) for order in orders}) == 3
    for order in orders:
        assert sorted(order, key=lambda r: r.index) == plan(fixed)[1]  # the same requests, prompts and seeds included
    assert orders == [list(loadgen.measured_requests(varied, run)) for run in (0, 1, 2)]  # and repeatable

    # a fixed duration is shuffled block by block, so the mix stays balanced however far a run gets
    stream = list(itertools.islice(loadgen.measured_requests(replace(varied, duration_s=60.0), 1), 24))
    assert stream[:12] == orders[1] and sorted(r.index for r in stream[12:]) == list(range(12, 24))
    assert [r.index for r in stream[12:]] != list(range(12, 24))

    # an open loop keeps its arrival times and deals the requests out over them differently
    arriving = open_scenario(vary_order=True)
    first, second = (list(loadgen.measured_requests(arriving, run)) for run in (0, 1))
    assert [r.arrival_s for r in first] == [r.arrival_s for r in second] == loadgen.arrival_times(arriving, 8)
    assert [r.index for r in first] != [r.index for r in second]


@pytest.mark.anyio
@pytest.mark.parametrize("vary", [False, True])
async def test_the_runs_of_a_command_vary_their_order_only_with_the_flag(monkeypatch, tmp_path, vary):
    app = create_app(Config(engine="mock"), MockEngine(reply_tokens=3))
    serve_through(monkeypatch, tmp_path, httpx.ASGITransport(app=app))
    args = cli_args(tmp_path, runs=3, vary_order=vary)
    args.scenario.write_text(
        json.dumps(dict(name="toy", concurrency=1, num_requests=8, warmup_requests=1, seed=3, prompt_words=[40], max_tokens=[4, 8]))
    )
    assert await loadgen.main_async(args) == 0
    result = json.loads((tmp_path / "toy.json").read_text())
    orders = [[r["index"] for r in sorted(run["requests"], key=lambda r: r["started_s"])] for run in result["runs"]]
    assert orders[0] == list(range(8)) and all(sorted(order) == list(range(8)) for order in orders)
    assert len({tuple(order) for order in orders}) == (3 if vary else 1)
    assert result["scenario"]["vary_order"] is vary
    assert ("in an order shuffled with a seed of its own" in (tmp_path / "toy.md").read_text()) is vary


def write_result(path: Path, requests: int, latency: float, runs: int = 3, **fields) -> None:
    """A loadgen result of `runs` replays of `requests` short requests (latencies latency + 1 .. latency + requests) and one long one."""
    records = [record(index=i, max_tokens=32, latency_s=latency + i + 1, ttft_s=float(i + 1)) for i in range(requests)]
    records.append(record(index=requests, max_tokens=256, latency_s=1.0, ttft_s=0.5))
    run = {"summary": stats.summarize(records, 10.0), "requests": records}
    path.write_text(json.dumps({"runs": [run] * runs, **fields}))


@pytest.mark.parametrize("status", ["running", "interrupted", "failed: RuntimeError: warm-up request failed: boom"])
def test_compare_refuses_a_partial_result(monkeypatch, tmp_path, capsys, status):
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)
    write_result(tmp_path / "whole.json", 4, 0.0, status="complete")
    write_result(tmp_path / "old.json", 4, 0.0)  # no status: from before there was one
    write_result(tmp_path / "part.json", 4, 0.0, runs=1, status=status)
    argv = ["compare", "--out", "toy", "--group", "a", "one=whole", "other=old", "--group", "b", "one=whole", "other=part"]
    monkeypatch.setattr(sys, "argv", argv)
    assert compare.main() == 2
    out = capsys.readouterr()
    assert f"part.json is a partial result (status: {status})" in out.err
    assert out.out == "" and not (tmp_path / "toy.money.svg").exists()  # not even the group that is fine

    monkeypatch.setattr(sys, "argv", argv[:7])
    assert compare.main() == 0


def test_compare_calls_a_p99_the_maximum_below_a_hundred_distinct_requests(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(compare, "RESULTS_DIR", tmp_path)
    write_result(tmp_path / "many.json", 120, 0.0)
    write_result(tmp_path / "few.json", 40, 500.0)  # three runs: 120 short records, 40 distinct requests

    def compared(out: str, *pairs: str) -> tuple[str, str]:
        monkeypatch.setattr(sys, "argv", ["compare", "--out", out, "--group", "g", *pairs])
        assert compare.main() == 0
        return capsys.readouterr().out, (tmp_path / f"{out}.money.svg").read_text()

    table, svg = compared("big", "one=many", "other=many")
    assert "| Latency p99 (s) | 118.80 | 118.80 |" in table and "| Short requests: latency p99 (s) | 119.00 | 119.00 |" in table
    assert "no p99" not in table and "Short requests: p99 latency" in svg

    # one mode short of a hundred puts the whole row on the maximum, the other mode's too
    table, svg = compared("mixed", "one=many", "other=few")
    assert "| TTFT max (s) (n < 100: no p99) | 120.00 | 40.00 |" in table
    assert "| Latency max (s) (n < 100: no p99) | 120.00 | 540.00 |" in table
    assert "| Short requests: latency max (s) (n < 100: no p99) | 120.00 | 540.00 |" in table
    assert "| Short requests: latency p99" not in table and "| TTFT p99" not in table
    assert "Short requests: max latency" in svg and "p99" not in svg and ">540.0 s</text>" in svg

    # the headline figures go by the requests of a run, the short ones by the short requests
    write_result(tmp_path / "half.json", 99, 0.0)  # 99 short and 1 long: 100 a run
    table, _ = compared("half", "one=half")
    assert "| Latency p99 (s) |" in table and "| Short requests: latency max (s) (n < 100: no p99) |" in table


def test_measure_of_a_batch_that_ended_at_its_first_tokens_has_no_decode_numbers(monkeypatch):
    monkeypatch.setattr(batch_sweep, "generate_static", lambda *a: static_run(2, 0, reasons=["stop", "stop"]))
    record = batch_sweep.measure(None, [[1] * 64] * 2, max_new=5, batch_size=2)
    assert (record["decode_steps"], record["decode_tokens"], record["valid"]) == (0, 0, False)
    assert [record[key] for key in ("tok_s", "step_ms", "step_ms_p95", "sample_ms")] == [None] * 4
    assert record["prefill_s"] == pytest.approx(0.51)
    # even at the limit, with nothing decoded there is no throughput to report
    monkeypatch.setattr(batch_sweep, "generate_static", lambda *a: static_run(2, 0))
    assert not batch_sweep.measure(None, [[1] * 64] * 2, max_new=1, batch_size=2)["valid"]


@pytest.mark.parametrize("ending_sizes, status", [({2}, 0), ({1, 2, 4}, 1)])
def test_sweep_survives_batches_whose_sequences_all_end_at_their_first_token(monkeypatch, tmp_path, capsys, ending_sizes, status):
    # token 2 ends a turn, and it is what every sequence of the batches of `ending_sizes` picks first
    monkeypatch.setattr(ToyLlama, "decode", lambda self, feed: {slot: np.eye(3)[2 if len(feed) in ending_sizes else 1] for slot in feed})
    monkeypatch.setattr(ToyLlama, "is_eog", lambda self, token: token == 2)
    assert sweep_main(monkeypatch, tmp_path, "--batch-sizes", "1", "2", "4", "--runs", "2") == status
    out = capsys.readouterr()
    assert "batch   2      n/a tok/s  step    n/a ms  INVALID: a sequence ended early" in out.out
    result = json.loads((tmp_path / "toy.json").read_text())
    assert [r["tok_s"] is None for r in result["runs"]] == [r["batch_size"] in ending_sizes for r in result["runs"]]
    if status:
        assert result["status"].startswith("failed: no batch size") and not (tmp_path / "toy.md").exists()
    else:
        report = (tmp_path / "toy.md").read_text()
        assert [row["batch_size"] for row in result["summary"]] == [1, 4]
        assert "| 1 | 2 | n/a | n/a | n/a | 0.00 | False |" in report
