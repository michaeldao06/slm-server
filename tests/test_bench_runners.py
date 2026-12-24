"""The two runners that start their own server, end to end: a real server
process on the mock engine, and only the checks that need the Mac faked."""

import argparse
import json
import socket

import pytest

from bench import chunked_prefill, kv_unified

RUNNERS = [chunked_prefill, kv_unified]


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def quick(monkeypatch, tmp_path):
    """Results in tmp_path, a small scenario, a free port, and a machine that is always quiet and on AC."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("SLM_ENGINE", "mock")
    monkeypatch.setenv("SLM_PORT", str(port))
    monkeypatch.setenv("SLM_MOCK_TOKEN_DELAY_S", "0.001")
    scenario = json.loads((chunked_prefill.REPO / "bench" / "scenarios" / "baseline_mix.json").read_text())
    scenario.update(num_requests=9, prompt_words=[10, 20, 40], max_tokens=[2, 3, 4])
    (tmp_path / "small.json").write_text(json.dumps(scenario))
    out = chunked_prefill._out
    answers = {"git": "", "pmset": "Now drawing from 'AC Power'"}
    for module in RUNNERS:
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
        monkeypatch.setattr(module, "BASE_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setattr(module, "SCENARIOS", {8: str(tmp_path / "small.json")})
        monkeypatch.setattr(module, "others", lambda own=None: [])
        monkeypatch.setattr(module, "wait_until_quiet", lambda own, limit_s, say: [0, 0, 0])
        monkeypatch.setattr(module, "_out", lambda *args: answers[args[0]] if args[0] in answers else out(*args))
    monkeypatch.setattr(kv_unified, "wait_until_still_quiet", lambda own, limit_s, say: [0, 0, 0])
    return argparse.Namespace(
        clients=8, chunk=16, layout="unified", out="toy", runs=2, wait_minutes=1, server_log=str(tmp_path / "server.out")
    )


@pytest.mark.anyio
@pytest.mark.parametrize("runner", RUNNERS)
async def test_a_result_is_written_whole_and_says_which_server_it_measured(runner, quick, tmp_path):
    assert await runner.measure(quick) == 0
    raw = json.loads((tmp_path / "toy.json").read_text())
    assert raw["status"] == "complete" and len(raw["runs"]) == 2 and "median" in raw
    assert raw["meta"]["server"]["config"]["prefill_chunk"] == 16
    assert raw["meta"]["server"]["config"]["prefix_cache"] is False  # as when the committed results were measured
    assert "prefill_chunk=16" in (tmp_path / "toy.md").read_text()
    assert "# the engine" in (tmp_path / "toy.server.log").read_text()


@pytest.mark.anyio
@pytest.mark.parametrize("runner", RUNNERS)
async def test_a_run_that_shared_the_server_stops_the_runner_and_keeps_its_records(runner, quick, monkeypatch, tmp_path):
    run_once = runner.run_once

    async def shared(*args):
        return {**await run_once(*args), "problems": ["the server counted 12 requests during the run but this client sent 11"]}

    monkeypatch.setattr(runner, "run_once", shared)
    with pytest.raises(SystemExit):
        await runner.measure(quick)
    raw = json.loads((tmp_path / "toy.json").read_text())
    assert raw["status"].startswith("failed: run 1 was not the server's only traffic") and len(raw["runs"]) == 1
    assert not (tmp_path / "toy.md").exists()


@pytest.mark.anyio
@pytest.mark.parametrize("runner", RUNNERS)
async def test_a_mistake_in_the_report_does_not_cost_the_measurement(runner, quick, monkeypatch, tmp_path):
    def broken(*args):
        raise KeyError("server")

    monkeypatch.setattr(runner, "report_markdown", broken)
    with pytest.raises(KeyError):
        await runner.measure(quick)
    raw = json.loads((tmp_path / "toy.json").read_text())
    assert raw["status"] == "complete" and len(raw["runs"]) == 2
