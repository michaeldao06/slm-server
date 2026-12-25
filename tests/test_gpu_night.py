"""bench.gpu_night: the queue, its gate, and end-to-end runs with real server processes on the mock
engine. Only the Mac's checks, the model files and the other servers are faked."""

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from test_quiet import FakeMachine

from bench import chunked_prefill, quiet
from bench import gpu_night as night
from bench.loadgen import Scenario

SLM_JOBS = ["shared_prompt_c1", "shared_prompt_c8", "baseline_mix", "overload", "quant_sweep"]
UNMET, WHICH = night.unmet_settings, night.shutil.which  # before any test patches them


def job(name):
    return next(j for j in night.JOBS if j.name == name)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def bench(monkeypatch, tmp_path):
    """Results in tmp_path, small scenarios, stand-in model files, a free port, the mock engine and a
    quiet machine. The settings jobs ask for are taken as known and met: this is about the runner."""
    scenarios, models = tmp_path / "scenarios", tmp_path / "models"
    scenarios.mkdir(), models.mkdir()
    for name in ("baseline_mix", "shared_system_prompt"):
        small = json.loads((night.SCENARIOS / f"{name}.json").read_text())
        small.update(num_requests=6, warmup_requests=1, prompt_words=[10, 20], max_tokens=[2, 4])
        small.update(system_prompt_words=20 if "system_prompt_words" in small else 0)
        (scenarios / f"{name}.json").write_text(json.dumps(small))
    for model in night.QUANTS.values():
        (models / model).write_bytes(b"x" * 100)
    monkeypatch.setattr(night, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(night, "SCENARIOS", scenarios)
    monkeypatch.setattr(night, "MODELS", models)
    monkeypatch.setattr(night, "PORT", free_port())
    monkeypatch.setattr(night, "SERVER_ENV", {"SLM_ENGINE": "mock", "SLM_MOCK_TOKEN_DELAY_S": "0.001"})
    monkeypatch.setattr(night, "refusal", lambda jobs: None)
    monkeypatch.setattr(night, "unknown_settings", lambda names: [])
    monkeypatch.setattr(night, "unmet_settings", lambda env, config: [])
    monkeypatch.setattr(night.shutil, "which", lambda command: None)
    monkeypatch.setattr(quiet, "Machine", FakeMachine)
    return tmp_path


def results(name):
    return night.saved(job(name))


def files(tmp_path, pattern):
    return sorted(p.name for p in (tmp_path / "results").rglob(pattern))


# --- why a job cannot run ---


def test_the_queue_is_the_jobs_asked_for():
    assert [j.name for j in night.JOBS] == [*SLM_JOBS, "ollama", "llama_server"]
    assert [v.name for v in job("shared_prompt_c1").variants] == ["off", "on"]
    assert (job("shared_prompt_c1").clients, job("shared_prompt_c8").clients) == (1, 8)
    assert all(v.env["SLM_SCHEDULER"] == "continuous" for j in night.JOBS for v in j.variants if v.server == "slm")
    for v in job("overload").variants:
        assert v.env["SLM_KV_BUDGET_MB"] == "1024" and v.env["SLM_MAX_WAITING"] == v.env["SLM_MAX_SEQS"] == "8"


def test_a_setting_this_code_does_not_have_skips_the_job():
    assert night.unknown_settings(["SLM_MAX_SEQS", "SLM_NO_SUCH_THING"]) == ["SLM_NO_SUCH_THING"]
    asked = night.Job("x", "?", "smoke.json", (night.Variant("on", {"SLM_NO_SUCH_THING": "1"}),))
    assert night.skip_reason(asked) == "the server in this code has no setting SLM_NO_SUCH_THING"


def test_missing_model_files_and_programs_skip_the_job(bench, monkeypatch):
    assert night.skip_reason(job("quant_sweep")) is None
    (night.MODELS / night.QUANTS["q6"]).unlink()
    assert night.skip_reason(job("quant_sweep")) == f"model files missing: {night.MODELS / night.QUANTS['q6']}"
    assert night.skip_reason(job("ollama")) == "ollama is not installed"
    assert night.skip_reason(job("llama_server")) == "llama-server is not installed"


def test_unmet_settings_compares_by_the_type_the_server_reports():
    env = {"SLM_PREFIX_CACHE": "0", "SLM_KV_BUDGET_MB": "1024", "SLM_MAX_WAITING": "4", "SLM_SCHEDULER": "continuous"}
    config = {"prefix_cache": False, "kv_budget_mb": 1024.0, "max_waiting": 4, "scheduler": "continuous"}
    assert night.unmet_settings(env, config) == []
    assert night.unmet_settings(env, {**config, "prefix_cache": True}) == ["SLM_PREFIX_CACHE=0 (the server reports True)"]
    assert night.unmet_settings(env, {**config, "max_waiting": 64}) == ["SLM_MAX_WAITING=4 (the server reports 64)"]
    assert night.unmet_settings({"SLM_PREFIX_CACHE": "1"}, {}) == ["SLM_PREFIX_CACHE=1 (the server reports None)"]


def test_a_result_is_not_reused_once_what_it_depends_on_changes(bench):
    before = night.fingerprint(job("baseline_mix"))
    assert night.fingerprint(job("baseline_mix")) == before
    (night.MODELS / night.QUANTS["q4"]).write_bytes(b"another model")
    assert night.fingerprint(job("baseline_mix")) != before
    other = night.fingerprint(job("baseline_mix"))
    scenario = night.SCENARIOS / "baseline_mix.json"
    scenario.write_text(scenario.read_text() + " ")
    assert night.fingerprint(job("baseline_mix")) != other


def test_the_fingerprint_covers_the_code_and_for_the_other_servers_their_program_and_this_runner(bench, monkeypatch):
    repo = bench / "repo"
    for name in ("server/engine.py", "bench/loadgen.py", "bench/stats.py", "bench/gpu_night.py", "bin/llama-server"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("1")
    monkeypatch.setattr(night, "REPO", repo)
    monkeypatch.setattr(night.shutil, "which", lambda command: str(repo / "bin" / "llama-server"))
    watched = [job("baseline_mix"), job("overload"), job("llama_server")]

    def changed_by(name):
        before = [night.fingerprint(j) for j in watched]
        (repo / name).write_text((repo / name).read_text() + "1")
        return [night.fingerprint(j) != b for j, b in zip(watched, before)]

    assert changed_by("server/engine.py") == [True, True, True]
    assert changed_by("bench/loadgen.py") == [True, True, True]
    assert changed_by("bench/stats.py") == [True, True, True]
    assert changed_by("bench/gpu_night.py") == [False, True, True]
    assert changed_by("bin/llama-server") == [False, False, True]


def test_settings_left_in_the_shell_do_not_reach_the_server(monkeypatch):
    monkeypatch.setenv("SLM_FLASH_ATTN", "0")
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q4_0")
    monkeypatch.setenv("OLLAMA_MODELS", "/elsewhere")
    monkeypatch.setattr(night, "SERVER_ENV", {})
    _, env, _ = night.command_of(job("baseline_mix").variants[0])
    assert "SLM_FLASH_ATTN" not in env and "LLAMA_ARG_CTX_SIZE" not in env and "SLM_ENGINE" not in env
    assert env["SLM_PORT"] == str(night.PORT) and env["SLM_MODEL_PATH"].endswith("models/phi-4-mini-q4km.gguf")
    _, env, _ = night.command_of(job("ollama").variants[1])
    assert "OLLAMA_KV_CACHE_TYPE" not in env and env["OLLAMA_MODELS"] == "/elsewhere"


# --- the queue: resume, failures, disturbances ---


class Measurements:
    """Stands in for night.measure: says what was asked for, and fails or is disturbed on demand."""

    def __init__(self, fail=lambda job, variant: None, disturbed=lambda job, variant: []):
        self.fail, self.disturbed = fail, disturbed
        self.asked = []

    def __call__(self, job, variant, machine, say, log):
        self.asked.append((job.name, variant.name))
        if error := self.fail(job, variant):
            raise error
        return {"disturbed": self.disturbed(job, variant), "run": {}, "why": None}


@pytest.fixture
def queue(bench, monkeypatch):
    """Two jobs of the queue with a fake measurement, and no report to make of their empty runs."""

    def run(measurements):
        monkeypatch.setattr(night, "measure", measurements)
        monkeypatch.setattr(night, "report", lambda outcomes: json.dumps(outcomes))
        code = night.run_queue([job("shared_prompt_c1"), job("baseline_mix")], FakeMachine())
        summaries = sorted((bench / "results").glob("summary-*.md"))
        return code, json.loads(summaries[-1].read_text())

    return run


def test_an_interrupted_queue_resumes_where_it_stopped(queue, bench):
    seen = []

    def stop_at_the_fourth(job, variant):
        seen.append(job)
        return KeyboardInterrupt() if len(seen) == 4 else None

    first = Measurements(fail=stop_at_the_fourth)
    with pytest.raises(KeyboardInterrupt):
        queue(first)
    assert files(bench, "*-r*.json") == ["off-r1.json", "off-r2.json", "on-r1.json"]

    second = Measurements()
    assert queue(second) == (0, {"shared_prompt_c1": "done", "baseline_mix": "done"})
    c1 = [name for measured, name in second.asked if measured == "shared_prompt_c1"]
    assert c1 == ["on", "off", "on"]  # results 2 (on) and 3, not the three already there
    assert len(second.asked) == 9

    third = Measurements()
    assert queue(third)[0] == 0 and third.asked == []


def test_a_signal_ends_the_queue_with_one_line(bench, monkeypatch, capsys):
    monkeypatch.setattr(night, "measure", Measurements(fail=lambda job, v: KeyboardInterrupt()))
    assert night.main(["--only", "baseline_mix"]) == 130
    assert "run the command again to resume" in capsys.readouterr().err


def test_off_and_on_alternate(queue):
    measurements = Measurements()
    queue(measurements)
    assert [variant for _, variant in measurements.asked[:6]] == ["off", "on"] * 3


def test_a_failing_job_does_not_stop_the_rest_and_is_tried_again(queue, bench):
    broken = Measurements(fail=lambda job, v: RuntimeError("boom") if (job.name, v.name) == ("shared_prompt_c1", "on") else None)
    code, outcomes = queue(broken)
    assert code == 1
    assert outcomes == {"shared_prompt_c1": "failed: on-r1: RuntimeError: boom", "baseline_mix": "done"}
    failed = [p for p in (bench / "results").rglob("*.failed.json")]
    assert len(failed) == 1 and json.loads(failed[0].read_text())["why"] == "RuntimeError: boom"

    mended = Measurements()
    assert queue(mended) == (0, {"shared_prompt_c1": "done", "baseline_mix": "done"})
    assert [name for measured, name in mended.asked] == ["on", "off", "on", "off", "on"]


@pytest.mark.parametrize("what", ["scenarios/baseline_mix.json", "models/phi-4-mini-q4km.gguf"])
def test_nothing_is_filed_under_old_code_once_something_changes_mid_queue(queue, bench, what):
    def edit_during_the_third(job, variant):
        if len(measurements.asked) == 3:
            (bench / what).write_text((bench / what).read_text() + " ")

    measurements = Measurements(fail=edit_during_the_third)
    code, outcomes = queue(measurements)
    changed = "skipped: the code, a scenario or a model changed while the queue was running: run it again"
    # A new scenario or code stops everything; a new model only the job under way, which the later ones are filed after.
    later = changed if what.startswith("scenarios") else "done"
    assert code == 0 and outcomes == {"shared_prompt_c1": changed, "baseline_mix": later}
    assert len(results("shared_prompt_c1")["off"]) + len(results("shared_prompt_c1")["on"]) <= 2
    assert len(list((bench / "results" / "shared_prompt_c1").rglob("*-r?.json"))) == 2
    assert len(files(bench, "*.failed.json")) == 1


def test_a_terminal_that_went_away_does_not_end_the_queue(queue, monkeypatch):
    def gone(*args, **kwargs):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(night, "print", gone, raising=False)
    assert queue(Measurements()) == (0, {"shared_prompt_c1": "done", "baseline_mix": "done"})


def test_a_disturbed_run_is_kept_aside_and_made_again(queue, bench):
    looks = []

    def once(job, variant):
        looks.append(variant)
        return ["something ran"] if len(looks) == 1 else []

    measurements = Measurements(disturbed=once)
    assert queue(measurements)[0] == 0
    assert len(measurements.asked) == 13
    assert len(files(bench, "*.disturbed.json")) == 1 and len(files(bench, "*-r?.json")) == 12


def test_a_run_disturbed_every_time_skips_the_job_with_the_reason(queue, bench):
    always = Measurements(disturbed=lambda job, v: ["7 hog is using 90% of a core"] if job.name == "shared_prompt_c1" else [])
    code, outcomes = queue(always)
    assert code == 0 and outcomes["baseline_mix"] == "done"
    assert outcomes["shared_prompt_c1"] == (
        "skipped: off-r1 was disturbed 3 times, the last time by: 7 hog is using 90% of a core"
    )
    assert len(files(bench, "*.disturbed.json")) == 3


def test_a_machine_that_stays_busy_skips_each_job_with_the_reason_and_starts_nothing(bench, monkeypatch, capsys):
    monkeypatch.setattr(quiet, "Machine", lambda: FakeMachine(hog_until=1e9))
    assert night.main(["--only", "baseline_mix"]) == 0
    out = capsys.readouterr().out
    assert "baseline_mix: skipped: the machine was not quiet within 30 minutes: 7 hog is using 100% of a core" in out
    assert files(bench, "*.log") == ["runs.log"] and files(bench, "*.json") == []


# --- the gate ---


def record(ttft=1.0, tok=100.0, short=1.0):
    requests = [{"max_tokens": 32, "latency_s": short / 2}, {"max_tokens": 32, "latency_s": short}]
    requests.append({"max_tokens": 256, "latency_s": 99.0})
    return {"run": {"summary": {"ttft_s_p50": ttft, "throughput_tok_s": tok}, "requests": requests}}


def burst(completed=4, rejected=60, unclean=0, survived=True, refused_after=(0.01,)):
    requests = [{"outcome": "rejected", "latency_s": s} for s in refused_after] + [{"outcome": "completed", "latency_s": 90.0}]
    counts = {"completed": completed, "rejected": rejected, "unclean": unclean}
    return {"run": {**counts, "survived": survived, "requests": requests}}


def measured(c1=(), c8=(), mix=(), overload=None):
    """{job: {variant: results}} with three results a side from (off, on) pairs of record arguments."""
    pairs = {"shared_prompt_c1": c1, "shared_prompt_c8": c8, "baseline_mix": mix}
    found = {name: {"off": [record(**p[0])] * 3, "on": [record(**p[1])] * 3} for name, p in pairs.items() if p}
    if overload is not None:
        found["overload"] = {"cache_off": overload[:3], "cache_on": overload[3:]}
    return found


def verdicts(found):
    return [result for *_, result in night.gate(found)]


@pytest.mark.parametrize(
    "c1, c8, mix, expected",
    [
        # on the limit passes
        ((2.0, 0.5), (100, 150), ((100, 98), (10.0, 11.0)), ["pass", "pass", "pass", "pass"]),
        # a hair past it does not
        ((2.0, 0.502), (100, 149.9), ((100, 97.9), (10.0, 11.01)), ["fail", "fail", "fail", "fail"]),
        ((31.7, 0.3), (36.7, 90.0), ((36.6, 37.5), (17.3, 17.0)), ["pass", "pass", "pass", "pass"]),
    ],
)
def test_the_gate_arithmetic(c1, c8, mix, expected):
    found = measured(
        c1=({"ttft": c1[0]}, {"ttft": c1[1]}),
        c8=({"tok": c8[0]}, {"tok": c8[1]}),
        mix=({"tok": mix[0][0], "short": mix[1][0]}, {"tok": mix[0][1], "short": mix[1][1]}),
    )
    assert verdicts(found)[:4] == expected


def test_the_gate_takes_the_median_of_three():
    found = measured(c1=({"ttft": 1.0}, {"ttft": 0.2}))
    found["shared_prompt_c1"]["on"] = [record(ttft=0.2), record(ttft=9.0), record(ttft=0.21)]
    clause, shown, result = night.gate(found)[0]
    assert result == "pass" and shown == "off 1.00 s, on 0.21 s: 0.210x"


def test_the_slowest_short_request_is_the_slowest_of_the_smallest_max_tokens():
    assert night.slowest_short(record(short=3.0)) == 3.0


def test_the_gate_says_what_it_has_not_measured_and_never_checks_correctness():
    nothing = night.gate({})
    assert [result for *_, result in nothing] == ["not measured"] * 5 + ["not checked here"]
    assert nothing[0][1] == "0 of 6 results"
    part = measured(c1=({}, {}))
    part["shared_prompt_c1"]["on"].pop()
    assert night.gate(part)[0][1:] == ("5 of 6 results", "not measured")
    assert night.verdict(nothing) == "not decided"


@pytest.mark.parametrize(
    "runs, expected",
    [
        ([burst()] * 6, "pass"),
        ([burst()] * 5 + [burst(unclean=1)], "fail"),
        ([burst()] * 5 + [burst(survived=False)], "fail"),
        ([burst(unclean=1)], "fail"),  # one violation settles it, whatever is still to run
        ([burst()] * 5, "not measured"),
        ([burst()] * 5 + [burst(rejected=0, completed=64)], "not measured"),  # never overloaded
    ],
)
def test_the_overload_clause(runs, expected):
    assert night.gate(measured(overload=runs))[4][2] == expected


def test_one_failed_clause_fails_the_gate_and_all_passed_pass_it():
    ratios = dict(c1=({"ttft": 1.0}, {"ttft": 0.1}), c8=({"tok": 1.0}, {"tok": 2.0}), mix=({}, {}))
    assert night.verdict(night.gate(measured(**ratios, overload=[burst()] * 6))) == "pass"
    assert night.verdict(night.gate(measured(**ratios))) == "not decided"
    assert night.verdict(night.gate(measured(c1=({}, {})))) == "fail"


def test_the_summary_shows_how_much_of_the_prompts_came_from_the_cache():
    def result(cached):
        requests = [{"max_tokens": 4, "latency_s": 1.0, "prompt_tokens": 100, "cached_tokens": cached}]
        memory = {"before": {"swapouts_pages": 1}, "after": {"swapouts_pages": 1}}
        run = {"summary": {"throughput_tok_s": 1.0}, "requests": requests}
        log = f"on-r1.20261224-0058{cached or 0:02}-123456.log"
        return {"meta": {"date": "2026-12-24T01:02:03"}, "model_bytes": 2e9, "memory": memory, "run": run, "log": log}

    table = night.job_table(job("shared_prompt_c1"), {"off": [result(None)], "on": [result(6), result(8)]})
    off, on = table.splitlines()[2:]
    assert "| 100 | n/a | 2.00 |" in off and "| 100 | 7 | 2.00 |" in on
    assert "| 12-24 00:58 to 12-24 00:58 |" in on  # when the attempts began, not meta's date, which is their end


def test_the_overload_table_shows_the_slowest_refusal_and_the_gate_does_not_judge_it():
    slow = [burst(refused_after=(0.01, 11.78)), burst(refused_after=(0.02,))]
    table = night.job_table(job("overload"), {"cache_off": slow, "cache_on": [burst(rejected=0, refused_after=())]})
    assert "slowest 503 (s)" in table.splitlines()[0]
    assert [row.split(" | ")[-1].strip(" |") for row in table.splitlines()[2:]] == ["11.78", "n/a"]
    assert night.overload_clause({"cache_off": slow * 2, "cache_on": slow})[2] == "pass"


def test_the_load_generator_records_the_cached_tokens_a_server_reports():
    usage = {"prompt_tokens": 100, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 96}}
    chunks = [{"choices": [{"delta": {"content": "a"}, "finish_reason": "length"}]}, {"choices": [], "usage": usage}]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    scenario = Scenario(name="t", concurrency=1, num_requests=1, warmup_requests=0, seed=1, prompt_words=[30], max_tokens=[1])

    async def run():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await night.run_external(client, "m", scenario)

    assert [r["cached_tokens"] for r in asyncio.run(run())["requests"]] == [96]


# --- overload ---


@pytest.mark.parametrize(
    "status, text, stream, expected",
    [
        (503, '{"error": {"code": "server_overloaded"}}', False, "rejected"),
        (503, '{"error": {"code": "server_overloaded"}}', True, "rejected"),
        (503, '{"error": {"code": "something_else"}}', False, "unclean"),
        (503, "Service Unavailable", False, "unclean"),
        (500, '{"error": {"code": null}}', False, "unclean"),
        (200, '{"choices": [{"finish_reason": "length"}]}', False, "completed"),
        (200, 'data: {"choices": [{"finish_reason": "length"}]}\n\ndata: [DONE]\n\n', True, "completed"),
        (200, 'data: {"choices": [{"finish_reason": null}]}\n\n', True, "unclean"),
        (200, 'data: {"choices": [{"finish_reason": null}]}\n\ndata: [DONE]\n\n', True, "unclean"),
        # overload reported after the 200 has gone out is not a clean 503
        (200, 'data: {"error": {"message": "full", "code": "server_overloaded"}}\n\ndata: [DONE]\n\n', True, "unclean"),
        (200, "", True, "unclean"),
    ],
)
def test_classifying_a_response(status, text, stream, expected):
    assert night.classify(status, text, stream)[0] == expected


@pytest.mark.parametrize(
    "refusal_status, survived, metrics_status",
    [(503, True, 200), (500, True, 200), (503, False, 200), (503, True, 500)],
)
def test_the_burst_counts_what_the_server_did_with_it(refusal_status, survived, metrics_status):
    app = FastAPI()
    state = {"running": 0, "asked": 0}

    @app.post("/v1/chat/completions")
    async def chat(body: dict):
        state["asked"] += 1
        if state["running"] >= 2:
            return JSONResponse({"error": {"code": "server_overloaded"}}, status_code=refusal_status)
        state["running"] += 1
        try:
            await asyncio.sleep(0.05)
        finally:
            state["running"] -= 1
        if body["stream"]:
            done = 'data: {"choices": [{"finish_reason": "length"}]}\n\ndata: [DONE]\n\n'
            return StreamingResponse(iter([done]), media_type="text/event-stream")
        return {"choices": [{"finish_reason": "length"}]}

    @app.get("/healthz")
    async def healthz():
        return {}

    @app.get("/metrics")
    async def metrics():
        if metrics_status != 200:
            return JSONResponse({"error": "broken"}, status_code=metrics_status)
        return {"requests_active": state["running"]}

    scenario = Scenario(name="t", concurrency=8, num_requests=16, warmup_requests=0, seed=1, prompt_words=[30], max_tokens=[4])
    process = SimpleNamespace(poll=lambda: None if survived or state["asked"] <= 16 else -9, returncode=-9)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await night.overload(client, night.Server(process, "http://test", "m", {}), scenario)

    found = asyncio.run(run())
    assert found["completed"] >= 2 and found["completed"] + found["rejected"] + found["unclean"] == 16
    assert (found["rejected"] > 0, found["unclean"] > 0) == (refusal_status == 503, refusal_status != 503)
    assert found["survived"] == (survived and metrics_status == 200)
    assert {r["stream"] for r in found["requests"]} == {True, False}


# --- end to end on the mock engine ---


def test_the_queue_end_to_end_on_the_mock_engine(bench, capsys):
    assert night.main([]) == 0
    out = capsys.readouterr().out
    for name in SLM_JOBS:
        assert f"{name}: done" in out
    assert "ollama: skipped: ollama is not installed" in out
    assert "llama_server: skipped: llama-server is not installed" in out

    for name in ("shared_prompt_c1", "shared_prompt_c8", "baseline_mix"):
        assert {variant: len(found) for variant, found in results(name).items()} == {"off": 3, "on": 3}
    one = results("shared_prompt_c1")["off"][0]
    assert one["status"] == "complete" and one["scenario"]["concurrency"] == 1 and one["run"]["summary"]["errors"] == 0
    assert one["server"]["engine"] == "mock-continuous" and one["server"]["config"]["scheduler"] == "continuous"
    assert set(one["memory"]) == {"before", "after"} and one["settings"]["SLM_PREFIX_CACHE"] == "0"
    assert {len(found) for found in results("quant_sweep").values()} == {3}
    for found in results("overload").values():
        assert [r["run"]["unclean"] for r in found] == [0, 0, 0] and all(r["run"]["survived"] for r in found)

    order = re.findall(r"shared_prompt_c8: (off|on), result (\d)", (bench / "results" / "runs.log").read_text())
    assert order == [(variant, str(rep)) for rep in (1, 2, 3) for variant in ("off", "on")]
    log = (bench / "results" / "runs.log").read_text()
    assert "before the run: memory pressure normal" in log and "after the run: memory pressure" in log
    assert not night.listening(night.PORT)

    summary = next((bench / "results").glob("summary-*.md")).read_text()
    assert "## The gate, set before measuring" in summary and "| reply correctness |  | not checked here |" in summary
    assert re.search(r"8 clients, shared prompt: throughput at least 1.5x \| off .* \| (pass|fail) \|", summary)

    before = files(bench, "*-r*.*")
    assert night.main([]) == 0
    assert files(bench, "*-r*.*") == before  # nothing measured again, no server started
    assert night.main(["--list"]) == 0
    assert re.search(r"baseline_mix +6/6 +done", capsys.readouterr().out)


def test_a_server_that_does_not_run_with_the_settings_is_not_measured(bench, monkeypatch, capsys):
    monkeypatch.setattr(night, "unmet_settings", UNMET)
    asked = night.Job("asks", "?", "baseline_mix.json", (night.Variant("on", night._slm(no_such_thing=1)),))
    monkeypatch.setattr(night, "JOBS", (asked, *night.JOBS))
    assert night.run_queue([asked], FakeMachine()) == 0
    assert "asks: skipped: the server does not run with SLM_NO_SUCH_THING=1 (the server reports None)" in capsys.readouterr().out
    assert not night.listening(night.PORT) and files(bench, "*.json") == []


@pytest.mark.parametrize(
    "spoil, why",
    [
        (lambda run: run["requests"][2].update(error="500: boom"), "1 of 6 requests failed, the first: 500: boom"),
        (lambda run: run["problems"].append("someone else's request"), "the server was not this runner's alone: someone else's request"),
    ],
)
def test_a_run_that_fails_a_check_afterwards_is_kept_with_the_reason(bench, monkeypatch, capsys, spoil, why):
    run_once = night.run_once

    async def spoiled(*args):
        run = await run_once(*args)
        spoil(run)
        return run

    monkeypatch.setattr(night, "run_once", spoiled)
    assert night.main(["--only", "baseline_mix"]) == 1
    assert f"baseline_mix: failed: off-r1: {why}" in capsys.readouterr().out
    assert files(bench, "*-r?.json") == []
    (kept,) = (bench / "results").rglob("*.failed.json")
    kept = json.loads(kept.read_text())
    assert (kept["status"], kept["why"], len(kept["run"]["requests"])) == ("failed", why, 6)
    assert kept["meta"]["date"] and kept["server"]["engine"] == "mock-continuous"


def test_a_server_that_does_not_start_fails_its_job_and_the_next_one_runs(bench, monkeypatch, capsys):
    broken = night.Job("broken", "?", "baseline_mix.json", (night.Variant("on", night._slm(scheduler="nonsense")),))
    monkeypatch.setattr(night, "JOBS", (broken, job("baseline_mix"), job("overload")))
    monkeypatch.setattr(night, "REPS", 1)
    assert night.run_queue([broken, job("baseline_mix")], FakeMachine()) == 1
    out = capsys.readouterr().out
    assert re.search(r"broken: failed: on-r1: RuntimeError: the server exited with \d+: .*unknown scheduler", out)
    assert "baseline_mix: done" in out


def test_a_taken_port_fails_the_job(bench, monkeypatch, capsys):
    with socket.socket() as other:
        other.bind(("127.0.0.1", night.PORT))
        other.listen()  # and never answers
        assert night.run_queue([job("baseline_mix")], FakeMachine()) == 1
    assert f"something is already listening on port {night.PORT}" in capsys.readouterr().out


FAKE_SERVER = """#!{python}
import os, sys
sys.path.insert(0, {repo!r})
if "--version" in sys.argv:
    print("fake 1.0")
    sys.exit()
import uvicorn
from server.api import create_app
from server.config import Config

app = create_app(Config(engine="mock", mock_token_delay_s=0.001))

@app.get("/")
@app.get("/health")
def ready():
    return {{}}

@app.get("/api/tags")
def tags():
    return {{"models": [{{"name": name}} for name in os.environ.get("FAKE_OLLAMA_MODELS", "").split()]}}

if sys.argv[1] == "serve":
    host, port = os.environ["OLLAMA_HOST"].split(":")
else:
    host, port = sys.argv[sys.argv.index("--host") + 1], sys.argv[sys.argv.index("--port") + 1]
uvicorn.run(app, host=host, port=int(port), log_level="warning")
"""


@pytest.fixture
def others(bench, monkeypatch):
    """ollama and llama-server on PATH as scripts that serve the mock engine."""
    programs = bench / "bin"
    programs.mkdir()
    for name in ("ollama", "llama-server"):
        (programs / name).write_text(FAKE_SERVER.format(python=sys.executable, repo=str(night.REPO)))
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(night.shutil, "which", WHICH)
    monkeypatch.setattr(night, "REPS", 1)


def test_the_other_servers_are_measured_beside_this_one(others, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_OLLAMA_MODELS", f"{night.OLLAMA_MODEL}:latest")
    jobs = [job("ollama"), job("llama_server")]
    assert night.run_queue(jobs, FakeMachine()) == 0
    out = capsys.readouterr().out
    assert "ollama: done" in out and "llama_server: done" in out
    theirs = results("ollama")["ollama"][0]
    assert theirs["server"] == {"command": "ollama serve", "version": "fake 1.0"} and theirs["model"] == night.OLLAMA_MODEL
    assert theirs["run"]["summary"]["errors"] == 0 and theirs["run"]["summary"]["output_tokens"] > 0
    assert "-np 8" in results("llama_server")["llama_server"][0]["server"]["command"]
    assert results("llama_server")["slm"][0]["server"]["engine"] == "mock-continuous"
    assert not night.listening(night.PORT)


def test_ollama_without_the_model_skips_the_job(others, capsys):
    assert night.run_queue([job("ollama")], FakeMachine()) == 0
    assert f"ollama: skipped: ollama has no model {night.OLLAMA_MODEL}" in capsys.readouterr().out
    assert not night.listening(night.PORT)


# --- preconditions of the whole queue ---


@pytest.fixture
def repo(monkeypatch, tmp_path):
    """A git repository in place of this one. commit(text, hour) replaces NOTES.md; result(job, fingerprint, hour) files one."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chunked_prefill, "REPO", tmp_path)  # where night._out runs its commands
    monkeypatch.setattr(night, "REPO", tmp_path)
    monkeypatch.setattr(night, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(night, "fingerprint", lambda job: "now")
    subprocess.run(["git", "init", "-q"], check=True)

    def commit(text, hour):
        (tmp_path / "NOTES.md").write_text(text)
        when = f"2026-12-24T{hour:02}:00:00+00:00"
        env = os.environ | {"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "add", "NOTES.md"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "notes"], check=True, env=env)

    def result(name, fingerprint, hour):
        folder = tmp_path / "results" / name / fingerprint
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "off-r1.json").write_text(json.dumps({"meta": {"date": f"2026-12-24T{hour:02}:00:00+00:00"}}))

    return SimpleNamespace(commit=commit, result=result, path=tmp_path)


def test_nothing_is_measured_without_a_prediction_or_from_a_changed_tree(repo, capsys):
    repo.commit("# notes\n", 1)
    assert night.main([]) == 3 and "no prediction" in capsys.readouterr().err
    repo.commit(f"# notes\nSee {night.PREDICTION}.\n", 2)  # not a heading
    assert "no prediction" in night.refusal(night.JOBS)
    notes = f"# notes\n\n## {night.PREDICTION}\n"
    (repo.path / "NOTES.md").write_text(notes)  # not committed
    assert "no prediction" in night.refusal(night.JOBS)
    repo.commit(notes, 3)
    assert night.refusal(night.JOBS) is None
    (repo.path / "server").mkdir()
    (repo.path / "server" / "engine.py").write_text("")
    assert "uncommitted changes" in night.refusal(night.JOBS)


def test_a_prediction_is_used_up_by_the_results_that_follow_it(repo):
    overload, mix = job("overload"), job("baseline_mix")
    heading = f"## {night.PREDICTION}\n"
    repo.commit(heading, 3)
    repo.result("overload", "now", 5)
    assert night.refusal([overload]) is None  # an interrupted night goes on
    repo.result("overload", "before", 4)
    assert "no prediction for overload" in night.refusal([overload, mix])  # these are results of other code
    assert night.refusal([mix]) is None  # which the prediction was written before
    repo.commit(f"{heading}\n## results\n", 6)
    assert "no prediction for overload" in night.refusal([overload])
    repo.commit(f"{heading}\n## results\n\n{heading}", 7)
    assert night.refusal([overload, mix]) is None
