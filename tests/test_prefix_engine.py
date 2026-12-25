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

CONTINUOUS = Config(engine="mock", scheduler="continuous", prefix_cache=False)


def test_the_server_starts_with_continuous_batching_and_the_prefix_cache(monkeypatch):
    for name in ("SLM_SCHEDULER", "SLM_MAX_SEQS", "SLM_PREFIX_CACHE", "SLM_PREFIX_CACHE_ENTRIES"):
        monkeypatch.delenv(name, raising=False)
    config = Config.from_env()
    assert (config.scheduler, config.prefix_cache) == ("continuous", True)
    engine = build_engine(config)
    # 8 slots, 4 entries and the stream that stays free: 6.5 GiB on Phi-4-mini, as README says.
    assert (engine.name, engine._llm.n_seq_max, engine._llm.n_ctx) == ("llama-continuous", 13, 13 * 4096)


@pytest.mark.parametrize("scheduler, cache", [("continuous", True), ("static", False), ("sequential", False)])
def test_unless_it_is_set_the_prefix_cache_is_on_where_there_is_one(monkeypatch, scheduler, cache):
    monkeypatch.delenv("SLM_PREFIX_CACHE", raising=False)
    monkeypatch.setenv("SLM_SCHEDULER", scheduler)
    assert Config.from_env().prefix_cache is cache is Config(scheduler=scheduler).prefix_cache
    build_engine(Config(engine="mock", scheduler=scheduler))  # SLM_SCHEDULER alone is enough to pick a mode

    monkeypatch.setenv("SLM_PREFIX_CACHE", "")
    assert Config.from_env().prefix_cache is cache  # empty is unset
    monkeypatch.setenv("SLM_PREFIX_CACHE", "0")
    assert Config.from_env().prefix_cache is False
    monkeypatch.setenv("SLM_PREFIX_CACHE", "1")
    assert Config.from_env().prefix_cache is True  # asked for: check_config() refuses it if there is none


def test_the_phase_6_settings_come_from_the_environment(monkeypatch):
    config = Config()
    assert (config.prefix_cache, config.prefix_cache_entries, config.kv_budget_mb, config.max_waiting) == (True, 4, None, 0)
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
        {"max_waiting": 1, "max_seqs": 8},
        {"max_waiting": 64, "scheduler": "static"},
        {"prefix_cache": True, "kv_budget_mb": 1024, "max_waiting": 16},
    ],
)
def test_settings_that_can_work_are_accepted(settings):
    check_config(replace(CONTINUOUS, **settings))
    assert MAX_SEQ_IDS == 256


# --- hand-stepped, on a toy model that notices a wrong, missing or stale cell ---

import asyncio  # noqa: E402
import logging  # noqa: E402
import random  # noqa: E402

from server.engine import N_BATCH, BatchedEngine, GenParams, GenResult, generate_static  # noqa: E402
from server.kv import MIB  # noqa: E402
from server.scheduler import QueueFull  # noqa: E402
from test_batched_engine import Toy, drive, reply, tokens_of  # noqa: E402
from test_batching import FakeLlama  # noqa: E402

BLOCK = 4


class CacheToy(Toy):
    """Toy with what the prefix cache asks of a model. A sequence's next token
    is a hash of everything it holds, so a request that starts from the wrong
    cells, from too few, or from cells another request left behind generates
    other tokens than it does alone. The seq ids beyond the slots are for the
    cache: `entries` of them, and the one the engine keeps free."""

    def __init__(self, slots, entries=2, n_ctx_seq=256, ends=lambda held: False, unified=False):
        super().__init__(slots + entries + 1, n_ctx_seq, ends)
        self.slots = slots
        self.kv_unified = unified
        self.kv_bytes_per_token = MIB  # so a budget of n MiB is n tokens
        self.checks = 0

    def decode(self, feed):
        # One seq id is free at every decode. The requests decoded together have consecutive seq ids
        # (llama.cpp computes them in one pass only then), from 0 on unless it is one request's prompt.
        assert sum(1 for held in self.held if held) < self.n_seq_max
        assert max(feed) < self.slots
        assert sorted(feed) == list(range(min(feed), min(feed) + len(feed)))
        assert len(feed) == 1 or min(feed) == 0
        self.checks += 1
        return super().decode(feed)

    def trim(self, seq, tokens):
        self.calls.append(("trim", seq, tokens))
        assert 0 < tokens <= len(self.held[seq]), "cells that are not there"
        self.held[seq] = self.held[seq][:tokens]

    def share(self, src, dst, tokens):
        self.calls.append(("share", src, dst, tokens))
        assert not self.held[dst], "the target of a share must be empty"
        assert 0 < tokens <= len(self.held[src]), "cells that are not there"
        self.held[dst] = self.held[src][:tokens]


def cache_engine(llm, prefill_chunk=0, **kwargs) -> BatchedEngine:
    engine = BatchedEngine(
        llm, "toy", llm.n_ctx_seq, manual=True, prefill_chunk=prefill_chunk, max_seqs=llm.slots,
        prefix_cache=True, block_tokens=BLOCK, **kwargs,
    )  # fmt: skip
    engine.load()
    return engine


def alone(prompt, max_new, ends=lambda held: False) -> list[int]:
    """What the toy model generates for the prompt with nothing else in the context."""
    return generate_static(FakeLlama(1, n_ctx_seq=8192, ends=ends), [prompt], [max_new], 1).outputs[0]


def start(engine, prompt, max_new):
    return engine.start(prompt, GenParams(max_tokens=max_new, temperature=0.0))


async def run(engine, prompt, max_new):
    """One request from start to finish: its tokens and its result."""
    generation = start(engine, prompt, max_new)
    await drive(engine, generation)
    text, result = await reply(generation)
    return tokens_of(text), result


async def settle() -> None:
    """Let the event loop hear what the engine has sent it: futures resolved, and their callbacks."""
    for _ in range(3):
        await asyncio.sleep(0)


def cache_calls(llm, since=0):
    return [call for call in llm.calls[since:] if call[0] in ("trim", "share", "move", "clear")]


def decoded(llm, since=0):
    """The tokens each llama_decode() since was given, as (seq id, how many) pairs."""
    return [sorted((seq, len(tokens)) for seq, tokens in call[1].items()) for call in llm.calls[since:] if call[0] == "decode"]


def held_by_entries(engine, llm):
    """What the context holds under each entry's seq id, by the entry's request."""
    return {entry: llm.held[seq_id] for entry, seq_id in engine._kept.items()}


def check_books(engine, llm):
    """The engine's table, the cache's books and the context agree: every entry holds exactly the
    tokens the cache says, the running requests hold the lowest seq ids, and nothing else holds cells."""
    cache = engine._cache
    assert set(engine._kept) == set(cache.entries)
    for entry, path in cache.entries.items():
        assert len(llm.held[engine._kept[entry]]) == len(path) * cache.block_tokens
    assert [g.seq_id for g in engine._seqs] == list(range(len(engine._seqs)))
    in_use = set(engine._kept.values()) | set(range(len(engine._seqs)))
    assert len(in_use) == len(engine._kept) + len(engine._seqs)
    assert all(not held for seq_id, held in enumerate(llm.held) if seq_id not in in_use)


SYSTEM = list(range(1, 11))  # 10 tokens that several prompts begin with


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("chunk", [0, 3])
async def test_a_prompt_that_begins_like_an_earlier_one_starts_from_its_cells(unified, chunk):
    first, second = SYSTEM + [50, 51, 52], SYSTEM + [60, 61, 62, 63, 64]
    llm = CacheToy(2, unified=unified)
    engine = cache_engine(llm, prefill_chunk=chunk)
    assert await run(engine, first, 3) == (alone(first, 3), GenResult(13, 3, "length", cached_tokens=0))
    # 13 prompt tokens and two generated ones were decoded: three whole blocks stay, under the seq id it had.
    assert cache_calls(llm) == [("trim", 0, 12)]
    assert held_by_entries(engine, llm) == {next(iter(engine._kept)): (first + alone(first, 3))[:12]}

    seen = len(llm.calls)
    assert await run(engine, second, 4) == (alone(second, 4), GenResult(15, 4, "length", cached_tokens=8))
    # The entry is in the way of the request, so it moves; the request gets the two blocks the
    # prompts have in common and decodes the other seven tokens of its prompt.
    assert cache_calls(llm, seen)[:2] == [("move", 0, 4), ("share", 4, 0, 8)]
    assert sum(n for feed in decoded(llm, seen)[: 1 if not chunk else 3] for _, n in feed) == 7
    check_books(engine, llm)
    stats = engine.stats()["kv"]["cache"]
    assert (stats["hits"], stats["misses"], stats["hit_tokens"], stats["layout"]) == (1, 1, 8, "unified" if unified else "streams")


@pytest.mark.parametrize("unified", [False, True])
async def test_the_next_turn_of_a_conversation_takes_the_place_of_the_entry_the_last_turn_left(unified):
    prompt = SYSTEM + [50, 51, 52]
    llm = CacheToy(2, unified=unified)
    engine = cache_engine(llm)
    reply_tokens, _ = await run(engine, prompt, 8)
    assert cache_calls(llm) == [("trim", 0, 20)]  # 13 + 7 decoded tokens: five blocks, the reply's among them

    turn = prompt + reply_tokens + [70, 71, 72]  # the conversation so far, and a new message
    seen = len(llm.calls)
    assert await run(engine, turn, 5) == (alone(turn, 5), GenResult(24, 5, "length", cached_tokens=20))
    # Nothing is copied: the request goes on under the entry's seq id and decodes four tokens of its prompt.
    assert cache_calls(llm, seen)[0] == ("trim", 0, 20)
    assert not [call for call in cache_calls(llm, seen) if call[0] in ("share", "move")]
    assert decoded(llm, seen)[0] == [(0, 4)]
    check_books(engine, llm)
    assert len(engine._kept) == 1  # the entry it took the place of is gone, and it left one of its own


async def test_a_prompt_nothing_begins_like_is_decoded_whole_and_counted_as_a_miss():
    llm = CacheToy(2)
    engine = cache_engine(llm)
    a, b = list(range(1, 14)), list(range(101, 110))
    assert await run(engine, a, 3) == (alone(a, 3), GenResult(13, 3, "length", cached_tokens=0))
    seen = len(llm.calls)
    assert await run(engine, b, 3) == (alone(b, 3), GenResult(9, 3, "length", cached_tokens=0))
    assert not [call for call in cache_calls(llm, seen) if call[0] == "share"]
    assert decoded(llm, seen)[0] == [(0, 9)]
    # The same first tokens but not a whole block of them: still a miss.
    c = a[:3] + [200, 201, 202, 203, 204]
    assert await run(engine, c, 2) == (alone(c, 2), GenResult(8, 2, "length", cached_tokens=0))
    stats = engine.stats()["kv"]["cache"]
    assert (stats["hits"], stats["misses"]) == (0, 3)
    # A prompt shorter than a block has nothing to look up: neither a hit nor a miss.
    assert await run(engine, [7, 8, 9], 2) == (alone([7, 8, 9], 2), GenResult(3, 2, "length", cached_tokens=0))
    assert engine.stats()["kv"]["cache"]["misses"] == 3
    check_books(engine, llm)


async def test_a_hit_leaves_the_last_prompt_token_to_decode_and_two_requests_share_one_entry():
    prompt = list(range(1, 13))  # exactly three blocks
    llm = CacheToy(3)
    engine = cache_engine(llm)
    await run(engine, prompt, 6)
    a, b = start(engine, prompt, 4), start(engine, prompt, 7)  # the same prompt twice, in the same step
    await drive(engine, a, b)
    results = [await reply(g) for g in (a, b)]
    assert [tokens_of(text) for text, _ in results] == [alone(prompt, 4), alone(prompt, 7)]
    # Two blocks each, not three: the last prompt token has to be decoded for its logits.
    assert [result.cached_tokens for _, result in results] == [8, 8]
    check_books(engine, llm)


async def test_requests_admitted_in_the_same_step_share_nothing_that_is_not_decoded_yet():
    prompt = SYSTEM + [50, 51, 52]
    llm = CacheToy(3)
    engine = cache_engine(llm)
    a, b = start(engine, prompt, 4), start(engine, prompt + [53], 4)
    await drive(engine, a, b)
    results = [await reply(g) for g in (a, b)]
    assert [tokens_of(text) for text, _ in results] == [alone(prompt, 4), alone(prompt + [53], 4)]
    assert [result.cached_tokens for _, result in results] == [0, 0]
    assert not [call for call in llm.calls if call[0] == "share"]
    check_books(engine, llm)


@pytest.mark.parametrize("unified", [False, True])
async def test_a_request_starts_from_the_cells_of_one_that_is_still_running(unified):
    prompt = SYSTEM + [50, 51, 52]
    llm = CacheToy(3, unified=unified)
    engine = cache_engine(llm)
    a = start(engine, prompt, 30)
    engine.tick()
    engine.tick()  # a's prompt is in the context and its blocks are in the index
    b = start(engine, SYSTEM + [60, 61], 5)
    seen = len(llm.calls)
    engine.tick()
    assert cache_calls(llm, seen) == [("share", 0, 1, 8)]
    assert decoded(llm, seen) == [[(1, 4)], [(0, 1)]]  # the rest of b's prompt, then a's next token
    await drive(engine, a, b)
    assert tokens_of((await reply(a))[0]) == alone(prompt, 30)
    assert await reply(b) == (" ".join(map(str, alone(SYSTEM + [60, 61], 5))) + " ", GenResult(12, 5, "length", cached_tokens=8))
    check_books(engine, llm)


# --- eviction ---


async def test_the_entry_used_longest_ago_gives_up_its_seq_id_when_the_cache_has_no_other():
    prompts = [list(range(100 * i + 1, 100 * i + 10)) for i in range(4)]
    llm = CacheToy(1, entries=2)  # four seq ids: one slot, two entries, one free
    engine = cache_engine(llm)
    for prompt in prompts[:3]:
        assert (await run(engine, prompt, 2))[0] == alone(prompt, 2)
    # With nothing running the idle slot's seq id holds an entry too: three of them.
    assert sorted(len(held) for held in llm.held) == [0, 8, 8, 8]
    assert engine.stats()["kv"]["cache"]["evictions"] == 0
    assert (await run(engine, prompts[3], 2))[0] == alone(prompts[3], 2)
    # The fourth request needed a seq id and all but the free one held entries: the first entry was dropped.
    assert engine.stats()["kv"]["cache"]["evictions"] == 2  # its two blocks
    assert sorted(len(held) for held in llm.held) == [0, 8, 8, 8]
    check_books(engine, llm)
    assert (await run(engine, prompts[1], 2))[1].cached_tokens == 8  # the second is still there
    assert (await run(engine, prompts[0], 2))[1].cached_tokens == 0  # the first is not
    assert (await run(engine, prompts[0], 2))[0] == alone(prompts[0], 2)
    check_books(engine, llm)


@pytest.mark.parametrize("unified", [False, True])
async def test_a_small_kv_budget_takes_blocks_off_the_end_of_the_least_recently_used_entry(unified):
    old, new = list(range(1, 22)), list(range(101, 110))
    llm = CacheToy(1, entries=2, unified=unified)
    engine = cache_engine(llm, kv_budget_mb=30)  # 30 tokens
    assert engine.stats()["kv"]["capacity_tokens"] == 30 and engine.n_ctx == 30
    await run(engine, old, 4)  # 21 + 3 decoded: six blocks, 24 tokens, are kept
    assert engine.stats()["kv"]["cached_tokens"] == 24
    seen = len(llm.calls)
    assert (await run(engine, new, 3))[0] == alone(new, 3)  # reserves 12: the entry has to give up two blocks
    assert ("trim", 0, 16) in cache_calls(llm, seen) or ("trim", 3, 16) in cache_calls(llm, seen)
    stats = engine.stats()["kv"]
    assert stats["peak_total_tokens"] <= 30 and stats["cache"]["evictions"] >= 2
    check_books(engine, llm)
    # What is left of the old entry is still right: a prompt that begins like it starts from four blocks.
    again = old[:17] + [300, 301]
    assert await run(engine, again, 3) == (alone(again, 3), GenResult(19, 3, "length", cached_tokens=16))
    check_books(engine, llm)


async def test_a_request_waits_until_its_worst_case_fits_the_kv_budget():
    llm = CacheToy(3)
    engine = cache_engine(llm, kv_budget_mb=40)
    a, b = start(engine, list(range(1, 11)), 15), start(engine, list(range(101, 111)), 10)  # 25 and 20 of 40 tokens
    engine.tick()
    await settle()
    assert a.admitted.done() and not b.admitted.done()  # a slot is free, the budget is not
    assert engine.stats() == {"running": 1, "max_seqs": 3, "waiting": 1, "rejected": 0, "kv": engine.stats()["kv"]}
    assert engine.stats()["kv"]["used_tokens"] == 25
    await drive(engine, a, b)
    assert [tokens_of((await reply(g))[0]) for g in (a, b)] == [alone(list(range(1, 11)), 15), alone(list(range(101, 111)), 10)]
    assert engine.stats()["kv"]["peak_used_tokens"] == 25
    # What could never fit is refused at once, without touching the model.
    seen = len(llm.calls)
    c = start(engine, list(range(1, 31)), 11)
    engine.tick()
    with pytest.raises(ValueError, match="needs 41 tokens"):
        await reply(c)
    assert llm.calls[seen:] == []


# --- when a step falls short of its plan ---


def refuse(llm, when=lambda feed: True, fired=lambda: None):
    """Make the model refuse the next llama_decode() that `when` picks, the way BatchedLlama does: the
    sequences of the batch lose their cells and RuntimeError is raised."""

    def before_decode(feed):
        if when(feed):
            llm.before_decode = lambda feed: None
            for seq in feed:
                llm.held[seq] = []
            fired()
            raise RuntimeError("llama_decode returned 1")

    llm.before_decode = before_decode


async def test_a_request_cancelled_during_a_prefill_that_started_from_the_cache_leaves_nothing_behind(caplog):
    system = list(range(1, 21))  # five blocks
    long = system + list(range(1000, 1000 + 2 * N_BATCH))  # after the hit, three llama_decode()s
    llm = CacheToy(2, n_ctx_seq=4096)
    engine = cache_engine(llm)
    await run(engine, system + [50, 51], 3)
    blocks = len(engine._cache.blocks)
    a = start(engine, [7, 8, 9], 12)
    engine.tick()
    b = start(engine, long, 4)
    llm.before_decode = lambda feed: b.cancel()  # the client goes away while the first part is being decoded
    seen = len(llm.calls)
    engine.tick()
    llm.before_decode = lambda feed: None
    assert decoded(llm, seen) == [[(1, N_BATCH)], [(0, 1)]]  # from token 20 on, one part; then a's token
    assert llm.calls[seen + 1] == ("decode", {1: long[20 : 20 + N_BATCH]})
    engine.tick()
    await settle()
    assert b.finished.done() and await reply(b) == ("", None)
    # The plan had b's whole prompt in the context. It is not, so nothing of b was kept or indexed.
    assert len(engine._cache.blocks) == blocks + len(engine._cache.running[a])
    assert len(engine._kept) == 1
    check_books(engine, llm)
    tokens, result = await run(engine, long, 4)
    assert (tokens, result.cached_tokens) == (alone(long, 4), 20)  # the first request's entry, no more
    await drive(engine, a)
    assert tokens_of((await reply(a))[0]) == alone([7, 8, 9], 12)
    assert "engine step failed" not in caplog.text


async def test_a_request_cancelled_before_any_of_its_prompt_is_decoded_leaves_nothing_behind(caplog):
    system = list(range(1, 21))
    prompt = system + list(range(1000, 1012))
    llm = CacheToy(2)
    engine = cache_engine(llm)
    await run(engine, system + [50, 51], 3)
    b = start(engine, prompt, 4)
    llm.set_sampler = lambda *args: b.cancel()  # the step is planned and b has its seq id, but nothing is decoded yet
    seen = len(llm.calls)
    engine.tick()
    del llm.set_sampler
    assert decoded(llm, seen) == []
    engine.tick()
    await settle()
    assert b.finished.done()
    assert len(engine._kept) == 1 and len(engine._cache.blocks) == 6  # the first request's six blocks
    check_books(engine, llm)
    tokens, result = await run(engine, prompt, 4)
    assert (tokens, result.cached_tokens) == (alone(prompt, 4), 20)
    assert "engine step failed" not in caplog.text


async def test_a_request_cancelled_part_way_through_a_chunked_prefill_is_kept_as_far_as_it_got():
    system = list(range(1, 21))
    prompt = system + list(range(1000, 1040))
    llm = CacheToy(2)
    engine = cache_engine(llm, prefill_chunk=6)
    await run(engine, system + [50, 51], 3)
    b = start(engine, prompt, 4)
    engine.tick()  # the hit of 20 tokens and a chunk of 6
    engine.tick()  # 6 more
    b.cancel()  # between two steps: the context holds exactly what the plan says, 32 tokens
    engine.tick()
    await settle()
    assert b.finished.done()
    check_books(engine, llm)
    assert sorted(len(held) for held in llm.held if held) == [24, 32]
    tokens, result = await run(engine, prompt, 4)
    assert (tokens, result.cached_tokens) == (alone(prompt, 4), 32)
    check_books(engine, llm)


async def test_a_running_request_cancelled_while_a_joiners_prompt_is_decoded_is_not_kept(caplog):
    # a holds 3 prompt tokens. The step that admits b plans a's second token, which would complete a's
    # first block of four; a is cancelled during b's prefill, so that token is never decoded.
    long = list(range(100, 100 + N_BATCH + 10))  # two llama_decode()s: the cancellation is heard between them
    llm = CacheToy(2, n_ctx_seq=4096)
    engine = cache_engine(llm)
    a = start(engine, [1, 2, 3], 9)
    engine.tick()
    b = start(engine, long, 6)
    llm.before_decode = lambda feed: a.cancel()
    engine.tick()
    llm.before_decode = lambda feed: None
    assert llm.held[0] == [1, 2, 3]  # three cells, where the plan counts four
    engine.tick()
    await settle()
    assert a.finished.done() and not engine._kept  # a block that is one cell short was not kept
    assert all(a not in block.holders for block in engine._cache.blocks)
    await drive(engine, b)
    assert tokens_of((await reply(b))[0]) == alone(long, 6)
    first = alone([1, 2, 3], 9)[0]
    tokens, result = await run(engine, [1, 2, 3, first, 77, 78], 3)
    assert (tokens, result.cached_tokens) == (alone([1, 2, 3, first, 77, 78], 3), 0)
    check_books(engine, llm)
    assert "engine step failed" not in caplog.text


@pytest.mark.parametrize("unified", [False, True])
async def test_a_refused_batch_costs_the_request_that_started_from_the_cache_and_not_the_entry(unified):
    system = list(range(1, 21))
    prompt = system + list(range(1000, 1012))
    llm = CacheToy(2, unified=unified)
    engine = cache_engine(llm)
    await run(engine, system + [50, 51], 3)
    b = start(engine, prompt, 4)
    refuse(llm)  # the rest of b's prompt
    await drive(engine, b)
    with pytest.raises(RuntimeError, match="llama_decode returned 1"):
        await reply(b)
    assert len(engine._kept) == 1 and len(engine._cache.blocks) == 6  # nothing of b; the entry as it was
    check_books(engine, llm)
    tokens, result = await run(engine, prompt, 4)
    assert (tokens, result.cached_tokens) == (alone(prompt, 4), 20)
    check_books(engine, llm)


async def test_a_refused_batch_costs_the_entry_whose_place_the_request_had_taken():
    prompt = SYSTEM + [50, 51, 52]
    llm = CacheToy(2)
    engine = cache_engine(llm)
    reply_tokens, _ = await run(engine, prompt, 8)
    turn = prompt + reply_tokens + [70, 71, 72]
    b = start(engine, turn, 5)
    refuse(llm)
    await drive(engine, b)
    with pytest.raises(RuntimeError):
        await reply(b)
    assert not engine._kept and not engine._cache.blocks  # the request had the entry's cells, and they are gone
    assert all(not held for held in llm.held)
    assert await run(engine, turn, 5) == (alone(turn, 5), GenResult(24, 5, "length", cached_tokens=0))
    check_books(engine, llm)


async def test_a_refused_step_costs_every_request_in_it_and_nothing_of_them_is_kept():
    prompts = [list(range(1, 14)), list(range(101, 110)), list(range(201, 212))]
    llm = CacheToy(3)
    engine = cache_engine(llm)
    a, b = start(engine, prompts[0], 20), start(engine, prompts[1], 20)
    for _ in range(4):
        engine.tick()  # both have published blocks by now
    assert len(engine._cache.blocks) == 7  # 16 and 12 tokens are in the context
    c = start(engine, prompts[2], 3)
    refuse(llm, when=lambda feed: len(feed) == 2)  # the step with a's and b's tokens; c's prompt goes in first
    await drive(engine, a, b, c)
    for generation in (a, b):
        with pytest.raises(RuntimeError):
            await reply(generation)
    assert tokens_of((await reply(c))[0]) == alone(prompts[2], 3)
    assert len(engine._kept) == 1 and set(engine._kept) == {c}  # c was retained, a and b were not
    check_books(engine, llm)
    for prompt in prompts[:2]:  # and what a and b had published is gone from the index
        assert await run(engine, prompt, 3) == (alone(prompt, 3), GenResult(len(prompt), 3, "length", cached_tokens=0))


@pytest.mark.parametrize("chunk", [0, 5])
async def test_after_a_step_that_fails_half_way_the_cache_has_forgotten_everything(chunk):
    prompt = SYSTEM + [50, 51, 52]
    llm = CacheToy(2)
    engine = cache_engine(llm, prefill_chunk=chunk)
    await run(engine, prompt, 3)
    await run(engine, list(range(101, 115)), 3)
    assert len(engine._kept) == 2
    a, b = start(engine, prompt + [53], 6), start(engine, [9, 9, 9], 6)
    engine.tick()
    engine.tick()
    llm.sample = lambda seq: 1 // 0
    engine.tick()
    del llm.sample
    for generation in (a, b):
        with pytest.raises(ZeroDivisionError):
            await reply(generation)
    await settle()
    assert all(g.admitted.done() and g.finished.done() for g in (a, b))
    # The context was emptied, so the entries are gone too, from the engine's table and from the cache's books.
    assert all(not held for held in llm.held) and not engine._kept and not engine._cache.entries
    engine.tick()  # retires a and b
    assert not engine._cache.blocks and engine.stats()["kv"]["used_tokens"] == 0
    assert await run(engine, prompt, 3) == (alone(prompt, 3), GenResult(13, 3, "length", cached_tokens=0))
    assert (await run(engine, prompt + [53], 6))[1].cached_tokens == 12  # and the cache works again
    check_books(engine, llm)


# --- overload ---


@pytest.mark.parametrize("cache", [False, True])
async def test_a_full_queue_refuses_the_next_request_at_once(cache):
    if cache:
        llm = CacheToy(1)
        engine = cache_engine(llm, max_waiting=2)
    else:
        llm = Toy(1)
        engine = BatchedEngine(llm, "toy", llm.n_ctx_seq, manual=True, max_waiting=2)
        engine.load()
    prompts = [list(range(10 * i + 1, 10 * i + 6)) for i in range(5)]
    a, b, c = (start(engine, prompts[i], 3) for i in range(3))
    with pytest.raises(QueueFull, match="3 requests are waiting already and 1 slots are free"):
        start(engine, prompts[3], 3)  # nothing has been admitted yet: one of the three has a slot to go to
    assert engine.stats() | {"kv": None} == {"running": 0, "max_seqs": 1, "waiting": 3, "rejected": 1, "kv": None}
    engine.tick()
    await settle()
    assert engine.stats() | {"kv": None} == {"running": 1, "max_seqs": 1, "waiting": 2, "rejected": 1, "kv": None}
    with pytest.raises(QueueFull, match="2 requests are waiting already and 0 slots are free"):
        start(engine, prompts[3], 3)  # a took the slot, not a place in the queue
    b.cancel()  # a waiting request that gives up frees its place
    engine.tick()
    await settle()
    d = start(engine, prompts[3], 3)
    with pytest.raises(QueueFull):
        start(engine, prompts[4], 3)
    await drive(engine, a, b, c, d)
    await settle()
    assert [tokens_of((await reply(g))[0]) for g in (a, c, d)] == [alone(prompts[i], 3) for i in (0, 2, 3)]
    assert await reply(b) == ("", None)
    engine.tick()
    await settle()
    assert engine.stats() | {"kv": None} == {"running": 0, "max_seqs": 1, "waiting": 0, "rejected": 3, "kv": None}
    e = [start(engine, prompts[i], 3) for i in range(3)]  # idle again: the slot and two places
    with pytest.raises(QueueFull):
        start(engine, prompts[3], 3)
    await drive(engine, *e)
    assert engine._scheduler.rejected == 0  # the scheduler's own bound is never under the engine's


@pytest.mark.parametrize("static", [False, True])
async def test_the_queue_bound_counts_the_slots_a_request_could_have(static):
    llm = Toy(4)
    engine = BatchedEngine(llm, "toy", llm.n_ctx_seq, manual=True, static=static, max_waiting=1)
    engine.load()

    def burst(n):
        """How many of n requests at once are taken."""
        before = engine.stats()["rejected"]
        taken = []
        for i in range(n):
            with suppress(QueueFull):
                taken.append(start(engine, [i + 1, 2, 3], 4))
        assert engine.stats()["rejected"] - before == n - len(taken)
        return taken

    first = burst(2)
    engine.tick()
    await settle()
    assert engine.stats()["running"] == 2
    # Two slots are free. A static batch takes nobody until it has ended, so there they are of no use.
    more = burst(8)
    assert len(more) == (1 if static else 3)
    await drive(engine, *first, *more)
    engine.tick()
    await settle()
    assert engine.stats()["running"] == 0
    last = burst(8)
    assert len(last) == 5
    await drive(engine, *last)
    assert engine._scheduler.rejected == 0


@pytest.mark.parametrize("cache", [False, True])
async def test_a_burst_into_an_idle_server_fills_its_slots_before_anything_is_refused(cache):
    async with serving(max_seqs=8, max_waiting=8, prefix_cache=cache, token_delay_s=0.005) as (app, client, engine, llm):
        for n, refused in ((8, 0), (16, 0), (24, 8)):
            replies = await asyncio.gather(*(chat(client, max_tokens=4, messages=user(f"q{i}")) for i in range(n)))
            assert sorted(r.status_code for r in replies) == [200] * (n - refused) + [503] * refused
            await until(lambda: engine.stats()["running"] == 0)


async def test_requests_that_arrive_during_a_long_prefill_are_not_refused_while_slots_are_free():
    async with serving(max_seqs=8, max_waiting=8, token_delay_s=0.05) as (app, client, engine, llm):
        long = asyncio.create_task(chat(client, messages=user(words("t", 4000)), max_tokens=2))  # 8 llama_decode()s
        await until(lambda: engine.stats()["running"] == 1)
        replies = await asyncio.gather(*(chat(client, max_tokens=1, messages=user(f"q{i}")) for i in range(16)))
        assert not long.done() or len(llm.calls) >= 8
        assert sorted(r.status_code for r in replies) == [200] * 15 + [503]  # seven slots and eight places
        assert (await long).status_code == 200


async def test_stats_are_there_before_the_engine_is_loaded_and_without_a_budget_or_a_cache():
    llm = Toy(3)
    engine = BatchedEngine(llm, "toy", llm.n_ctx_seq, manual=True)
    assert engine.stats() == {"running": 0, "max_seqs": 3, "waiting": 0, "rejected": 0, "kv": None}
    engine.load()
    kv = engine.stats()["kv"]
    assert (kv["policy"], kv["capacity_tokens"], kv["used_tokens"], kv["cached_tokens"]) == ("worst_case", 3 * 256, 0, 0)
    assert "cache" not in kv and "capacity_bytes" not in kv  # the toy does not say what a token weighs
    a = start(engine, [1, 2, 3], 5)
    engine.tick()
    await settle()
    assert engine.stats()["running"] == 1 and engine.stats()["kv"]["used_tokens"] == 8
    await drive(engine, a)
    engine.tick()
    assert engine.stats()["kv"] | {"peak_used_tokens": 8} == engine.stats()["kv"]


# --- seeded random workloads ---


def turn_ends(held):
    """A deterministic end of turn for some histories, so that replies end early here and there."""
    return len(held) > 6 and sum(held) % 13 == 0


class Workload:
    """Requests that share system prompts and continue each other's replies, with cancellations,
    refused batches and steps that fail half-way, all from one seed."""

    def __init__(self, seed, unified, chunk, slots, entries, budget):
        self.rng = random.Random(seed)
        self.llm = CacheToy(slots, entries=entries, ends=turn_ends, unified=unified)
        self.engine = cache_engine(self.llm, prefill_chunk=chunk, kv_budget_mb=budget, max_waiting=2 * slots)
        self.systems = [self.fresh(self.rng.randint(5, 14)) for _ in range(3)]
        self.requests = []  # (generation, prompt, max_new)
        self.done = []  # (prompt, reply) of requests that ran to their end
        self.counts = dict.fromkeys(("refused", "failed", "cancelled", "rejected"), 0)
        self.errors: list[logging.LogRecord] = []  # what the engine logged as an error
        self.handler = logging.Handler(logging.ERROR)
        self.handler.emit = self.errors.append
        logging.getLogger("slm.engine").addHandler(self.handler)

    def close(self):
        logging.getLogger("slm.engine").removeHandler(self.handler)

    def count(self, name):
        self.counts[name] += 1

    def fresh(self, n):
        return [self.rng.randint(1, 96) for _ in range(n)]

    def prompt(self):
        kind = self.rng.random()
        if kind < 0.45:
            return self.rng.choice(self.systems) + self.fresh(self.rng.randint(1, 9))
        if kind < 0.75 and self.done:
            prompt, answer = self.rng.choice(self.done)
            return prompt + answer + self.fresh(self.rng.randint(1, 5))  # the next turn of a conversation
        if kind < 0.85 and self.done:
            return self.rng.choice(self.done)[0]  # the same prompt again
        return self.fresh(self.rng.randint(1, 20))

    async def step(self):
        rng, llm, engine = self.rng, self.llm, self.engine
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            prompt = self.prompt()
            max_new = rng.randint(1, 12)
            if len(prompt) + max_new > engine.n_ctx:
                continue
            try:
                self.requests.append((start(engine, prompt, max_new), prompt, max_new))
            except QueueFull:
                self.counts["rejected"] += 1
        live = [g for g, _, _ in self.requests if not g.finished.done()]
        if live and rng.random() < 0.15:
            rng.choice(live).cancel()
            self.counts["cancelled"] += 1
        event = rng.random()
        if event < 0.04:
            refuse(llm, fired=lambda: self.count("refused"))
        elif event < 0.06:
            llm.sample = lambda seq: self.count("failed") or 1 // 0
        engine.tick()
        llm.before_decode = lambda feed: None
        llm.__dict__.pop("sample", None)
        await settle()
        # The engine reports an error exactly when the model was made to fail: no step fails by itself.
        assert len(self.errors) == self.counts["refused"] + self.counts["failed"], self.errors[-1].getMessage()
        check_books(engine, llm)
        kv = engine.stats()["kv"]
        assert kv["used_tokens"] + kv["cached_tokens"] <= kv["capacity_tokens"]
        for generation, prompt, max_new in self.requests:
            if generation.finished.done() and not hasattr(generation, "outcome"):
                generation.outcome = await self.outcome(generation, prompt, max_new)

    async def outcome(self, generation, prompt, max_new):
        """Read a request that has left the engine, and check what it generated."""
        try:
            text, result = await reply(generation)
        except (RuntimeError, ZeroDivisionError, ValueError):
            return "error"
        expected = generate_static(FakeLlama(1, n_ctx_seq=8192, ends=turn_ends), [prompt], [max_new], 1)
        tokens = tokens_of(text)
        if result is None:  # cancelled: what it had generated so far
            assert tokens == expected.outputs[0][: len(tokens)]
            return "cancelled"
        assert tokens == expected.outputs[0]
        assert (result.finish_reason, result.completion_tokens) == (expected.finish_reasons[0], len(tokens))
        assert result.cached_tokens % BLOCK == 0 and result.cached_tokens < len(prompt)
        self.done.append((prompt, tokens))
        return "hit" if result.cached_tokens else "miss"


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("chunk", [0, 5])
async def test_random_workloads_generate_what_each_request_generates_alone(unified, chunk):
    outcomes = dict.fromkeys(("hit", "miss", "cancelled", "error"), 0)
    counts = dict.fromkeys(("refused", "failed", "cancelled", "rejected"), 0)
    calls = dict.fromkeys(("share", "trim", "move", "clear"), 0)
    for seed in range(60):
        rng = random.Random(1000 + seed)
        slots, entries = rng.randint(1, 4), rng.randint(1, 3)
        budget = rng.choice((None, None, 60, 120))
        work = Workload(seed, unified, chunk, slots, entries, budget)
        for _ in range(150):
            await work.step()
        for _ in range(400):  # nothing new: let what is there finish
            if all(g.finished.done() for g, _, _ in work.requests):
                break
            work.engine.tick()
            await settle()
            check_books(work.engine, work.llm)
        work.engine.tick()
        work.close()
        assert len(work.errors) == work.counts["refused"] + work.counts["failed"]
        for generation, prompt, max_new in work.requests:
            assert generation.finished.done()
            if not hasattr(generation, "outcome"):
                generation.outcome = await work.outcome(generation, prompt, max_new)
            outcomes[generation.outcome] += 1
        # What the entries hold at the end is the beginning of what their requests held.
        history = {g: prompt for g, prompt, _ in work.requests}
        for entry, held in held_by_entries(work.engine, work.llm).items():
            assert held[: len(history[entry])] == history[entry][: len(held)]
        assert work.engine.stats()["kv"]["used_tokens"] == 0 and not work.engine._seqs
        for name in counts:
            counts[name] += work.counts[name]
        for call in work.llm.calls:
            if call[0] in calls:
                calls[call[0]] += 1
    # The workloads did what they are for.
    assert outcomes["hit"] > 500 and outcomes["miss"] > 500 and outcomes["cancelled"] > 100 and outcomes["error"] > 50
    assert all(n > 20 for n in counts.values()), counts
    assert all(n > 100 for n in calls.values()), calls
    print(outcomes, counts, calls)


# --- through the API, on the mock ---

from contextlib import asynccontextmanager, closing, suppress  # noqa: E402

import numpy as np  # noqa: E402

from server.api import create_app  # noqa: E402
from server.engine import BatchedLlama, MockBatched  # noqa: E402
from test_api import MESSAGES, chat, client_for, parse_sse, stream_until_disconnect  # noqa: E402
from test_batched_engine import Recording, until  # noqa: E402
from test_batching import TINY, needs_tiny_model  # noqa: E402


@asynccontextmanager
async def serving(max_seqs=2, entries=2, manual=False, prefix_cache=True, **kwargs):
    engine_kwargs = {k: kwargs.pop(k) for k in ("kv_budget_mb", "max_waiting", "prefill_chunk") if k in kwargs}
    llm = Recording(max_seqs + (entries + 1 if prefix_cache else 0), **kwargs)
    engine = BatchedEngine(
        llm, "mock", llm.n_ctx_seq, name="mock-continuous", manual=manual, max_seqs=max_seqs,
        prefix_cache=prefix_cache, **engine_kwargs,
    )  # fmt: skip
    engine.load()  # ASGITransport does not run the app's lifespan
    app = create_app(Config(engine="mock"), engine)
    try:
        async with client_for(app) as client:
            yield app, client, engine, llm
    finally:
        engine.close()


def words(prefix, n):
    return " ".join(f"{prefix}{i}" for i in range(n))


def user(content):
    return [{"role": "user", "content": content}]


async def test_usage_reports_the_prompt_tokens_the_cache_had():
    system = words("s", 70)  # with the role's token, 71: two blocks of 32 and a bit
    async with serving() as (app, client, engine, llm):
        first = await chat(client, messages=user(system + " one"), max_tokens=3)
        assert first.json()["usage"] == {
            "prompt_tokens": 72, "completion_tokens": 3, "total_tokens": 75, "prompt_tokens_details": {"cached_tokens": 0},
        }  # fmt: skip
        second = await chat(client, messages=user(system + " two three"), max_tokens=3)
        assert second.json()["usage"] == {
            "prompt_tokens": 73, "completion_tokens": 3, "total_tokens": 76, "prompt_tokens_details": {"cached_tokens": 64},
        }  # fmt: skip
        assert second.json()["choices"][0]["message"]["content"] == "w0 w1 w2"
        assert ("decode", {0: 73 - 64}) in llm.calls  # only the rest of the prompt went through the model
        streamed = await chat(
            client, messages=user(system + " four"), max_tokens=3, stream=True, stream_options={"include_usage": True}
        )
        assert parse_sse(streamed)[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 64}
        kv = engine.stats()["kv"]
        assert (kv["cache"]["hits"], kv["cache"]["misses"], kv["cache"]["hit_tokens"]) == (2, 1, 128)
        assert kv["capacity_bytes"] == kv["capacity_tokens"] * 131072


async def test_without_a_prefix_cache_usage_is_what_it_always_was():
    async with serving(prefix_cache=False) as (app, client, engine, llm):
        for _ in range(2):
            resp = await chat(client, messages=user(words("s", 70)), max_tokens=3)
            assert resp.json()["usage"] == {"prompt_tokens": 71, "completion_tokens": 3, "total_tokens": 74}
        streamed = await chat(client, max_tokens=3, stream=True, stream_options={"include_usage": True})
        assert set(parse_sse(streamed)[-1]["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}
        assert "cache" not in engine.stats()["kv"]


@pytest.mark.parametrize("stream", [True, False])
async def test_a_full_queue_is_a_503_with_retry_after_before_any_of_the_response_is_sent(stream):
    async with serving(max_seqs=1, manual=True, prefix_cache=False, max_waiting=1) as (app, client, engine, llm):
        # No step has run: both are still in the queue, one for the slot and one for the place behind it.
        waiting = asyncio.gather(chat(client, max_tokens=2), chat(client, max_tokens=2))
        await until(lambda: engine.stats()["waiting"] == 2)
        resp = await chat(client, max_tokens=2, stream=stream)
        assert resp.status_code == 503
        assert resp.headers["retry-after"] == "1"
        assert resp.headers["content-type"] == "application/json"
        assert resp.json()["error"] == {
            "message": "The server is overloaded: too many requests are waiting. Try again shortly.",
            "type": "server_error",
            "param": None,
            "code": "server_overloaded",
        }
        assert engine.stats()["rejected"] == 1 and llm.calls == []
        # What must be refused anyway is still a 400, and does not count against the queue.
        assert (await chat(client, max_tokens=10**6)).status_code == 400
        assert engine.stats()["rejected"] == 1
        while not waiting.done():
            engine.tick()
            await asyncio.sleep(0)
        assert [r.json()["choices"][0]["message"]["content"] for r in waiting.result()] == ["w0 w1"] * 2
        await until(lambda: engine.stats()["waiting"] == 0)
        accepted = asyncio.create_task(chat(client, max_tokens=1, stream=stream))  # the queue has room again
        while not accepted.done():
            engine.tick()
            await asyncio.sleep(0)
        assert accepted.result().status_code == 200
        metrics = (await client.get("/metrics")).json()
        assert (metrics["requests_total"], metrics["requests_active"], metrics["queue_depth"]) == (5, 0, 0)


async def test_a_request_larger_than_the_kv_budget_is_refused_as_too_long():
    # The mock's token weighs what Phi-4-mini's does, 131072 bytes: 4 MiB is 32 tokens.
    async with serving(kv_budget_mb=4) as (app, client, engine, llm):
        assert engine.n_ctx == 32 and engine.stats()["kv"]["capacity_tokens"] == 32
        resp = await chat(client, messages=user(words("w", 40)))
        assert resp.status_code == 400 and resp.json()["error"]["code"] == "context_length_exceeded"
        assert "maximum context length is 32 tokens" in resp.json()["error"]["message"]
        resp = await chat(client, max_tokens=5)
        assert resp.json()["usage"]["completion_tokens"] == 5
        assert engine.stats()["kv"]["peak_used_tokens"] == 9 + 5


@pytest.mark.parametrize("stream", [True, False])
async def test_disconnect_during_a_prefill_that_started_from_the_cache_keeps_the_entry_and_nothing_of_the_request(stream):
    system = words("s", 100)  # 101 tokens with the role's: three blocks
    first = user(system + " " + words("a", 60))
    long = user(system + " " + words("t", 1500))  # after the hit, three llama_decode()s of 0.1 s
    async with serving(token_delay_s=0.1, reply_tokens=300) as (app, client, engine, llm):
        assert (await chat(client, messages=first, max_tokens=2)).status_code == 200
        await until(lambda: engine.stats()["kv"]["cache"]["entries"] == 1)
        blocks = engine.stats()["kv"]["cache"]["blocks"]
        seen = len(llm.calls)
        got = await stream_until_disconnect(app, {"messages": long, "stream": stream}, disconnect_after_s=0.15)
        assert got.count(b"data: ") == (1 if stream else 0)  # the role chunk at most
        await until(lambda: engine.stats()["running"] == 0)
        parts = [feed for kind, feed in llm.calls[seen:] if kind == "decode"]
        assert parts[0] == {0: 512} and len(parts) < 3  # it started after the 96 cached tokens and was cut short
        # Its prompt was planned whole and decoded in part: nothing of it is in the cache.
        cache = engine.stats()["kv"]["cache"]
        assert (cache["entries"], cache["blocks"], cache["hits"]) == (1, blocks, 1)
        resp = await chat(client, messages=long, max_tokens=2)
        assert resp.json()["usage"]["prompt_tokens_details"] == {"cached_tokens": 96}
        assert resp.json()["choices"][0]["message"]["content"] == "w0 w1"
        assert (await client.get("/metrics")).json()["requests_cancelled"] == 1


async def test_stats_can_be_read_from_the_event_loop_while_the_engine_thread_runs():
    async with serving(max_seqs=2, max_waiting=4, token_delay_s=0.002, reply_tokens=40) as (app, client, engine, llm):
        tasks = [asyncio.create_task(chat(client, messages=user(words("s", 70) + f" q{i}"), max_tokens=20)) for i in range(4)]
        seen = []
        while not all(task.done() for task in tasks):
            stats = engine.stats()
            assert set(stats) == {"running", "max_seqs", "waiting", "rejected", "kv"}
            assert 0 <= stats["running"] <= stats["max_seqs"] == 2 and 0 <= stats["waiting"] <= 4
            kv = stats["kv"]
            assert kv["used_tokens"] + kv["cached_tokens"] <= kv["capacity_tokens"]
            assert kv["cache"]["cached_tokens"] == kv["cached_tokens"]
            seen.append((stats["running"], stats["waiting"]))
            await asyncio.sleep(0.001)
        assert all(task.result().status_code == 200 for task in tasks)
        assert (2, 2) in seen  # two running, two waiting
        await until(lambda: engine.stats()["running"] == 0)
        assert engine.stats()["kv"]["cache"]["hits"] >= 2 and engine.stats()["rejected"] == 0


def test_the_context_gets_seq_ids_and_cells_for_the_cache(monkeypatch):
    llama = Config(scheduler="continuous", max_seqs=4, n_ctx=2048, prefix_cache=True, prefix_cache_entries=2)
    engine = build_engine(llama)
    # Four slots, two entries and the free one: seven streams of n_ctx cells.
    assert (engine.max_seqs, engine._llm.n_seq_max, engine._llm.n_ctx, engine.n_ctx) == (4, 7, 7 * 2048, 2048)
    unified = build_engine(replace(llama, kv_unified=True))
    # The shared buffer has cells for the slots and the entries; the free seq id needs none.
    assert (unified._llm.n_seq_max, unified._llm.n_ctx, unified._llm.kv_unified) == (7, 6 * 2048, True)
    assert unified._llm._request_ctx == 2048  # what decides the RoPE factors is one request's limit
    off = build_engine(replace(llama, prefix_cache=False))
    assert (off._llm.n_seq_max, off._llm.n_ctx, off._prefix_cache) == (4, 4 * 2048, False)

    monkeypatch.setenv("SLM_ENGINE", "mock")
    monkeypatch.setenv("SLM_SCHEDULER", "continuous")
    monkeypatch.setenv("SLM_MAX_SEQS", "3")
    monkeypatch.setenv("SLM_PREFIX_CACHE", "1")
    monkeypatch.setenv("SLM_KV_BUDGET_MB", "256")
    monkeypatch.setenv("SLM_MAX_WAITING", "5")
    engine = build_engine(Config.from_env())
    assert (type(engine._llm), engine._llm.n_seq_max, engine.max_seqs) == (MockBatched, 3 + 4 + 1, 3)
    engine.load()
    kv = engine.stats()["kv"]
    assert kv["capacity_tokens"] == 2048 and kv["cache"]["layout"] == "streams" and engine.n_ctx == 2048
    assert (engine._cache.seq_ids, engine._scheduler.max_waiting, engine._max_waiting) == (7, 5 + 3, 5)
    engine.close()
    with pytest.raises(ValueError, match="static batching has no prefix cache"):
        BatchedEngine(MockBatched(4), "mock", 4096, static=True, prefix_cache=True, max_seqs=2)
    with pytest.raises(ValueError, match="one that stays free"):
        BatchedEngine(MockBatched(3), "mock", 4096, prefix_cache=True, max_seqs=2)


# --- the tiny real model, on the CPU ---

from bench.batch_check import DRIFT_LIMIT  # noqa: E402
from bench.prefix_cache_check import check  # noqa: E402
from test_batching import TINY_CONFIG  # noqa: E402

CPU = replace(TINY_CONFIG, n_gpu_layers=0)
# On this model any change of batch shape or cell layout moves a logits row by 0.2 to 0.4, and another
# continuation is 9 away. What the cache does to cells must move it by nothing.
SAME = 0.01
LAYOUT = 0.6


@pytest.fixture(scope="module")
def pieces():
    """Token runs of the tiny model: a prefix of two blocks, what one request goes on with, and another's."""
    llm = BatchedLlama(replace(CPU, n_ctx=512), n_seq_max=1)
    llm.load()
    with closing(llm):
        text = " ".join(f"{word} {i}" for i, word in enumerate(["harbour", "lantern", "glacier", "orchard"] * 30))
        tokens = llm.tokenize([{"role": "user", "content": text}])
        other = llm.tokenize([{"role": "user", "content": "List five fruits, one per line."}])
    assert len(tokens) > 110 and len(other) >= 12
    return tokens[:64], tokens[64:100], other[:12]


def fresh(n_seq_max, unified, cells=3 * 256):
    llm = BatchedLlama(replace(CPU, n_ctx=cells), n_seq_max=n_seq_max, kv_unified=unified)
    llm.load()
    return closing(llm)


@needs_tiny_model
@pytest.mark.parametrize("unified", [False, True])
def test_shared_and_trimmed_cells_give_the_logits_of_a_sequence_that_decoded_the_tokens_itself(pieces, unified):
    prefix, rest, other = pieces
    with fresh(3, unified) as llm:  # the control: the same llama_decode() of the prefix, and no cache
        assert llm.kv_bytes_per_token == 114688  # 28 layers, keys and values of 8 heads of 128, 16 bits: llama.cpp's own figure
        llm.decode({0: prefix})
        want = llm.decode({0: other})[0].copy()
        apart = llm.decode({0: rest})[0].copy()
    assert np.abs(apart - want).max() > 5 * LAYOUT  # what other cells look like

    with fresh(3, unified) as llm:
        llm.decode({0: prefix})
        if not unified:  # a stream is copied whole and the copy cut down; in the shared buffer see below
            llm.decode({0: rest})
        llm.share(0, 1, 64)
        assert (llm._n_past[1], llm._shared) == (64, unified)
        got = llm.decode({1: other})[1].copy()
        assert np.abs(got - want).max() < SAME
        llm.share(1, 2, 64)  # a share of a share, and the first source goes away
        llm.clear(0)
        # In the shared buffer these tokens land behind seq id 1's instead of behind the prefix: a layout shift.
        assert np.abs(llm.decode({2: other})[2] - want).max() < (LAYOUT if unified else SAME)
        for src, dst, tokens in ((1, 2, 8), (1, 1, 8), (1, 0, 0), (1, 0, 77), (0, 1, 8)):  # in use, itself, nothing, too much, of nothing
            with pytest.raises(ValueError):
                llm.share(src, dst, tokens)

    if unified:  # the first cells of a longer sequence: the new tokens land behind the source's, a layout shift again
        with fresh(3, unified) as llm:
            llm.decode({0: prefix})
            llm.decode({0: rest})
            llm.share(0, 1, 64)
            assert np.abs(llm.decode({1: other})[1] - want).max() < LAYOUT

    with fresh(3, unified) as llm:
        llm.decode({0: prefix})
        llm.decode({0: rest})
        llm.set_sampler(0, 0.0, 1.0, None)
        llm.trim(0, 64)
        assert llm._n_past[0] == 64 and not llm._samplers
        assert np.abs(llm.decode({0: other})[0] - want).max() < SAME
        for tokens in (0, 77):
            with pytest.raises(ValueError):
                llm.trim(0, tokens)


@needs_tiny_model
def test_a_stream_copy_that_is_still_queued_harms_nothing_that_happens_before_the_next_decode(pieces):
    """With a stream per sequence llama.cpp copies at the start of the next llama_decode(). The engine can
    get to that decode by other ways than the design's list had measured: the target cleared and reused, a
    second copy chained from the target, a decode that llama.cpp refuses in between (the cold review's F1)."""
    prefix, rest, other = pieces
    with fresh(3, False) as llm:  # the controls: the same calls, and nothing copied
        llm.decode({0: prefix})
        llm.decode({0: rest})
        beside = llm.decode({1: other})[1].copy()  # a prompt of its own in stream 1
    with fresh(3, False) as llm:
        llm.decode({0: prefix})
        behind = llm.decode({0: other})[0].copy()  # the prefix, then these tokens
    assert np.abs(beside - behind).max() > 5 * LAYOUT

    def start():
        llm.decode({0: prefix})
        llm.decode({0: rest})
        llm.share(0, 1, 64)  # queued

    def refused(seq):
        """A llama_decode() that llama.cpp refuses itself: more tokens than a stream has cells."""
        llm.n_ctx_seq, cells = 10**6, llm.n_ctx_seq
        try:
            with pytest.raises(RuntimeError, match="llama_decode returned"):
                llm.decode({seq: (prefix + rest) * 3})
        finally:
            llm.n_ctx_seq = cells
        assert llm._n_past[seq] == 0

    with fresh(3, False) as llm:  # the target is cleared before the copy has run, and gets a prompt of its own
        start()
        llm.clear(1)
        assert np.abs(llm.decode({1: other})[1] - beside).max() < SAME
    with fresh(3, False) as llm:  # cleared, and copied into again
        start()
        llm.clear(1)
        llm.share(0, 1, 64)
        assert np.abs(llm.decode({1: other})[1] - behind).max() < SAME
    with fresh(3, False) as llm:  # a second copy from the target of the first, which then goes, with no decode yet
        start()
        llm.share(1, 2, 64)
        llm.clear(1)
        llm.move(0, 1)
        assert np.abs(llm.decode({2: other})[2] - behind).max() < SAME
        assert llm._n_past == [0, 100, 76]
    with fresh(3, False) as llm:  # llama.cpp refuses a batch of another sequence while the copy is queued
        start()
        refused(2)
        assert np.abs(llm.decode({1: other})[1] - behind).max() < SAME
    with fresh(3, False) as llm:  # it refuses a batch of the target itself, and the seq id starts again
        start()
        refused(1)
        llm.share(0, 1, 64)
        assert np.abs(llm.decode({1: other})[1] - behind).max() < SAME
    with fresh(3, False) as llm:  # the same, and the seq id gets a prompt of its own
        start()
        refused(1)
        assert np.abs(llm.decode({1: other})[1] - beside).max() < SAME


@needs_tiny_model
def test_cells_with_two_seq_ids_are_one_cell_of_the_shared_buffer(pieces):
    prefix, rest, other = pieces
    with fresh(3, unified=True, cells=256) as llm:  # llama.cpp rounds the buffer up to a multiple of 256
        assert llm.n_ctx == 256
        llm.decode({0: prefix + rest})  # 100 of 256 cells
        llm.share(0, 1, 96)
        llm.share(0, 2, 96)
        # By seq id the context holds 316 tokens. It holds 100 cells, and the 24 new ones fit.
        rows = llm.decode({1: other, 2: other})
        assert np.abs(rows[1] - rows[2]).max() < LAYOUT and sum(llm._n_past) == 100 + 2 * 108
        with pytest.raises(RuntimeError, match="llama_decode returned 1"):
            llm.decode({0: prefix + rest + prefix[:40]})  # 140 more do not: llama.cpp says so itself
        assert llm._n_past == [0, 108, 108]
        llm.clear(1)
        llm.clear(2)
        assert not llm._shared
        with pytest.raises(ValueError, match="between them"):  # with nothing shared the count is exact again
            llm.decode({0: (prefix + rest) * 2, 1: prefix})


@needs_tiny_model
@pytest.mark.parametrize("unified", [False, True])
async def test_on_the_tiny_model_the_cache_changes_a_reply_only_where_two_tokens_are_nearly_tied(unified):
    config = replace(CPU, scheduler="continuous", max_seqs=2, n_ctx=1024, prefix_cache_entries=2, kv_unified=unified)
    out = await check(config, system_words=[50, 120], per_system=2, bare=1, max_new=12, stagger=0.1, control=not unified)
    assert out["context"] == {
        "seq_ids": 5, "cells": (4 if unified else 5) * 1024, "unified": unified, "block_tokens": 32, "capacity_tokens": 4096,
    }  # fmt: skip
    for name in ("alone", "together"):
        result = out[name]
        assert result["suspects"] == {}
        assert max(shift for shifts in result["shifts"] for shift in shifts) < DRIFT_LIMIT
        for fork in result["forks"].values():
            assert fork.rank == 2 and fork.margin < 0.5  # the reference's runner-up, which was that close
        assert len(result["forks"]) <= 5  # of 15 requests
        assert sum(1 for cached in result["cached"] if cached) >= 8 and result["cache"]["hits"] >= 8
        assert all(result["calls"][call] for call in ("share", "move", "trim"))
        assert result["cache"]["evictions"] > 0
    assert sum(out["together"]["cached"]) > sum(out["alone"]["cached"]) * 0.8
    if not unified:  # the check sees a request that starts from another prompt's cells
        assert len(out["control"]["suspects"]) >= 5
