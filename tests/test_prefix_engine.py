"""Phase 6 in the engine: the settings, the prefix cache, the KV budget and
the bounded queue behind BatchedEngine."""

from dataclasses import replace

import pytest

from server.config import Config
from server.engine import MAX_SEQ_IDS, build_engine, check_config

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


# --- settings ---

CONTINUOUS = Config(engine="mock", scheduler="continuous")


def test_the_phase_6_settings_are_off_by_default_and_come_from_the_environment(monkeypatch):
    config = Config()
    assert (config.prefix_cache, config.prefix_cache_entries, config.kv_budget_mb, config.max_waiting) == (False, 4, None, 0)
    for name in ("SLM_PREFIX_CACHE", "SLM_PREFIX_CACHE_ENTRIES", "SLM_KV_BUDGET_MB", "SLM_MAX_WAITING"):
        monkeypatch.delenv(name, raising=False)
    assert Config.from_env() == config

    monkeypatch.setenv("SLM_PREFIX_CACHE", "1")
    monkeypatch.setenv("SLM_PREFIX_CACHE_ENTRIES", "2")
    monkeypatch.setenv("SLM_KV_BUDGET_MB", "1024")
    monkeypatch.setenv("SLM_MAX_WAITING", "16")
    config = Config.from_env()
    assert (config.prefix_cache, config.prefix_cache_entries, config.kv_budget_mb, config.max_waiting) == (True, 2, 1024.0, 16)
    monkeypatch.setenv("SLM_KV_BUDGET_MB", "0.5")
    assert Config.from_env().kv_budget_mb == 0.5
    monkeypatch.setenv("SLM_KV_BUDGET_MB", "")
    assert Config.from_env().kv_budget_mb is None  # empty is unset
    monkeypatch.setenv("SLM_KV_BUDGET_MB", "one gigabyte")
    with pytest.raises(ValueError):
        Config.from_env()


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"prefix_cache": True, "scheduler": "sequential"}, "SLM_PREFIX_CACHE needs SLM_SCHEDULER=continuous"),
        ({"prefix_cache": True, "scheduler": "static"}, "SLM_PREFIX_CACHE needs SLM_SCHEDULER=continuous"),
        ({"prefix_cache": True, "prefix_cache_entries": 0}, "SLM_PREFIX_CACHE_ENTRIES must be >= 1"),
        ({"prefix_cache": True, "prefix_cache_entries": -3}, "SLM_PREFIX_CACHE_ENTRIES must be >= 1"),
        ({"prefix_cache": True, "max_seqs": 200, "prefix_cache_entries": 56}, "need 257 seq ids"),
        ({"kv_budget_mb": 0}, "SLM_KV_BUDGET_MB must be > 0"),
        ({"kv_budget_mb": -64}, "SLM_KV_BUDGET_MB must be > 0"),
        ({"kv_budget_mb": 1024, "scheduler": "sequential"}, "SLM_KV_BUDGET_MB needs SLM_SCHEDULER"),
        ({"max_waiting": -1}, "SLM_MAX_WAITING must be >= 0"),
        ({"max_waiting": 8, "scheduler": "sequential"}, "SLM_MAX_WAITING needs SLM_SCHEDULER"),
        ({"max_waiting": 7, "max_seqs": 8}, "SLM_MAX_WAITING=7 is less than SLM_MAX_SEQS=8"),
    ],
)
@pytest.mark.parametrize("engine", ["mock", "llama"])
def test_settings_that_cannot_work_are_refused_before_anything_is_loaded(engine, settings, message):
    config = replace(CONTINUOUS, engine=engine, **settings)
    with pytest.raises(ValueError, match=message):
        check_config(config)
    with pytest.raises(ValueError, match=message):
        build_engine(config)


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"prefix_cache": True},
        {"prefix_cache": True, "prefix_cache_entries": 1},
        {"prefix_cache": True, "kv_unified": True},
        {"prefix_cache": True, "prefill_chunk": 512},
        {"prefix_cache": True, "max_seqs": 200, "prefix_cache_entries": 55},  # 256 seq ids with the spare one
        {"prefix_cache_entries": 0},  # not used without the cache
        {"kv_budget_mb": 0.5},
        {"kv_budget_mb": 1024, "scheduler": "static"},
        {"max_waiting": 8},
        {"max_waiting": 64, "scheduler": "static"},
        {"prefix_cache": True, "kv_budget_mb": 1024, "max_waiting": 16},
    ],
)
def test_settings_that_can_work_are_accepted(settings):
    check_config(replace(CONTINUOUS, **settings))
    assert MAX_SEQ_IDS == 256
