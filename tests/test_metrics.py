import math
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from server import metrics as metrics_module
from server.kv import KVBudget
from server.metrics import Metrics, engine_snapshot, read_git_state
from server.prefix_cache import PrefixCache
from server.scheduler import Seq


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(metrics_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def test_recent_deltas_are_bounded_without_polling(clock):
    m = Metrics("mock", "mock")
    for _ in range(1000):  # 100 s at 10 deltas/s, and nobody asks for /metrics
        clock[0] += 0.1
        m.record_delta()
    assert len(m._recent) <= Metrics.WINDOW_S * 10 + 1

    assert m.snapshot()["tok_s_10s"] == pytest.approx(10.0, abs=0.2)


def test_window_rate_after_a_pause(clock):
    m = Metrics("mock", "mock")
    for _ in range(50):
        m.record_delta()
    assert m.snapshot()["tok_s_10s"] == pytest.approx(5.0)

    clock[0] += Metrics.WINDOW_S + 1
    assert m.snapshot()["tok_s_10s"] == 0
    m.record_delta()
    assert len(m._recent) == 1


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def git(cwd, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    done = subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True)
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A repository with a server/ directory, one commit, and a clean tree."""
    git(tmp_path, "init", "-q")
    for name in ("server/app.py", "bench/load.py", "README.md"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("v1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


@needs_git
def test_git_state_of_a_clean_tree(repo):
    commit, dirty = read_git_state(repo / "server")
    assert commit == git(repo, "rev-parse", "--short", "HEAD")
    assert dirty is False


@needs_git
@pytest.mark.parametrize(
    "change",
    [
        lambda root: (root / "server/app.py").write_text("v2\n"),
        lambda root: (root / "server/new.py").write_text("new\n"),
        lambda root: (root / "server/app.py").unlink(),
        lambda root: (
            (root / "server/app.py").write_text("v2\n"),
            git(root, "add", "server/app.py"),
        ),
    ],
    ids=["modified", "untracked", "deleted", "staged"],
)
def test_changes_under_server_are_dirty(repo, change):
    change(repo)
    assert read_git_state(repo / "server")[1] is True


@needs_git
def test_changes_outside_server_are_not_dirty(repo):
    (repo / "README.md").write_text("v2\n")
    (repo / "bench/load.py").write_text("v2\n")
    (repo / "bench/new.py").write_text("new\n")
    assert read_git_state(repo / "server")[1] is False


@needs_git
def test_commit_moves_with_head_and_a_commit_cleans_the_tree(repo):
    before, _ = read_git_state(repo / "server")
    (repo / "server/app.py").write_text("v2\n")
    git(repo, "commit", "-q", "-am", "second")
    after, dirty = read_git_state(repo / "server")
    assert after != before and dirty is False


@needs_git
def test_git_state_outside_a_repository_is_unknown_and_dirty(tmp_path):
    assert read_git_state(tmp_path) == ("unknown", True)


def test_git_state_without_git_is_unknown_and_dirty(monkeypatch, tmp_path):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(metrics_module.subprocess, "run", no_git)
    assert read_git_state(tmp_path) == ("unknown", True)


NULLS = dict.fromkeys(
    ["running", "max_seqs", "batch_occupancy", "waiting", "rejected", "kv", "kv_usage", "cache_hit_rate"]
)


def engine_with(**stats):
    return SimpleNamespace(stats=lambda: stats)


def test_engine_without_stats_reports_null():
    assert engine_snapshot(SimpleNamespace()) == NULLS


def test_engine_stats_without_a_kv_budget():
    snapshot = engine_snapshot(engine_with(running=2, max_seqs=8, waiting=3, rejected=1, kv=None))
    assert snapshot == {**NULLS, "running": 2, "max_seqs": 8, "batch_occupancy": 0.25, "waiting": 3, "rejected": 1}


def test_idle_engine_is_zero_not_null():
    snapshot = engine_snapshot(engine_with(running=0, max_seqs=8, waiting=0, rejected=0, kv=None))
    assert (snapshot["batch_occupancy"], snapshot["waiting"], snapshot["rejected"]) == (0, 0, 0)


def test_kv_usage_is_what_is_reserved_over_the_capacity():
    budget = KVBudget(200)
    budget.admit(Seq("a", prompt_tokens=30, max_new_tokens=20))
    kv = budget.stats()
    snapshot = engine_snapshot(engine_with(running=1, max_seqs=8, waiting=0, rejected=0, kv=kv))
    assert snapshot["kv"] == kv
    assert snapshot["kv_usage"] == 0.25
    assert snapshot["cache_hit_rate"] is None  # no prefix cache


def test_a_budget_without_a_limit_has_no_usage():
    assert engine_snapshot(engine_with(kv=KVBudget(math.inf).stats()))["kv_usage"] is None


def test_cache_hit_rate_is_hits_among_lookups():
    budget = KVBudget(1000, cache=PrefixCache(block_tokens=4))

    def rate():
        return engine_snapshot(engine_with(kv=budget.stats()))["cache_hit_rate"]

    assert rate() is None  # nothing looked up yet
    first = Seq("a", prompt_tokens=9, max_new_tokens=4, block_keys=[1, 2])
    budget.admit(first)
    assert rate() == 0
    first.prefilled = 9
    budget.charge(first)  # publishes its two blocks
    budget.release(first, retain=True)
    budget.admit(Seq("b", prompt_tokens=9, max_new_tokens=4, block_keys=[1, 2]))
    assert rate() == 0.5
