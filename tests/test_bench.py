import httpx
import pytest

from bench import stats
from bench.loadgen import INSTRUCTION, WORDS, Scenario, plan, run_once
from server.api import create_app
from server.config import Config
from server.engine import MockEngine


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
