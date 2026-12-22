import math
import os
import random
import subprocess
import sys
import zlib
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import pytest

from server.kv import BUDGET_ENV, MIB, KVBudget, kv_bytes_per_token
from server.prefix_cache import LAYOUTS, BlockHasher, PrefixCache, block_hashes
from server.scheduler import QueueFull, Scheduler, Seq, SeqState, StepResult

WAITING, RUNNING, FINISHED, CANCELLED = SeqState.WAITING, SeqState.RUNNING, SeqState.FINISHED, SeqState.CANCELLED

B = 4
SYSTEM = list(range(100, 108))  # two blocks that several prompts begin with

both_layouts = pytest.mark.parametrize("layout", LAYOUTS)


def request(name: str, prompt: list[int], max_new: int) -> Seq:
    return Seq(name, len(prompt), max_new, block_hashes(prompt, B))


def cached_scheduler(layout: str, capacity: int, max_seqs: int = 2, seq_ids: int | None = None, **kwargs) -> Scheduler:
    return Scheduler(max_seqs, KVBudget(capacity, cache=PrefixCache(B, layout, seq_ids)), **kwargs)


def lengths(holders: dict) -> dict:
    return {holder: len(path) for holder, path in holders.items()}


def states(*sequences: Seq) -> list[SeqState]:
    return [s.state for s in sequences]


# --- tokens and bytes ---


def test_bytes_per_token_from_the_models_shape():
    assert kv_bytes_per_token(n_layer=32, n_embd_k=1024) == 131072  # Phi-4-mini
    assert 4096 * 131072 == 512 * MIB  # the 512 MiB a stream of 4096 cells takes (NOTES.md, Phase 5)
    assert kv_bytes_per_token(2, 3, 5, bytes_per_value=4) == 64


def test_the_budget_in_mib_is_a_budget_in_tokens(monkeypatch):
    monkeypatch.delenv(BUDGET_ENV, raising=False)
    assert KVBudget.for_context(65536, 131072).capacity == 65536
    budget = KVBudget.for_context(65536, 131072, budget_mb=1024)
    assert (budget.capacity, budget.bytes_per_token, budget.policy, budget.cache) == (8192, 131072, "worst_case", None)
    assert KVBudget.for_context(4096, 131072, budget_mb=1024).capacity == 4096  # the context is the smaller
    assert KVBudget.for_context(65536, 131072, budget_mb=0.125).capacity == 1
    assert KVBudget.for_context(65536, 1_000_000, budget_mb=2.5).capacity == 2  # whole tokens, rounded down
    with pytest.raises(ValueError, match="holds no token"):
        KVBudget.for_context(65536, 131072, budget_mb=0.1)
    with pytest.raises(ValueError, match="holds no token"):
        KVBudget.for_context(65536, 131072, budget_mb=-1)
    cache = PrefixCache(B, "streams")
    assert KVBudget.for_context(100, 10, cache=cache).cache is cache


def test_the_low_budget_mode_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(BUDGET_ENV, "1024")
    assert BUDGET_ENV == "SLM_KV_BUDGET_MB"
    assert KVBudget.for_context(65536, 131072).capacity == 8192
    assert KVBudget.for_context(65536, 131072, budget_mb=2048).capacity == 16384  # an argument wins
    monkeypatch.setenv(BUDGET_ENV, "0.5")
    assert KVBudget.for_context(65536, 131072).capacity == 4
    monkeypatch.setenv(BUDGET_ENV, "")
    assert KVBudget.for_context(65536, 131072).capacity == 65536
    monkeypatch.setenv(BUDGET_ENV, "one gigabyte")
    with pytest.raises(ValueError):
        KVBudget.for_context(65536, 131072)


def test_stats_are_in_tokens_and_in_bytes():
    cache = PrefixCache(B)
    budget = KVBudget(40, cache=cache, bytes_per_token=1000)
    sched = Scheduler(1, budget)
    sched.submit(request("a", SYSTEM + [1, 2], 3))
    sched.run()
    assert budget.stats() == {
        "policy": "worst_case",
        "capacity_tokens": 40,
        "capacity_bytes": 40_000,
        "used_tokens": 0,
        "used_bytes": 0,
        "cached_tokens": 8,
        "cached_bytes": 8_000,
        "peak_used_tokens": 13,
        "peak_used_bytes": 13_000,
        "peak_total_tokens": 13,
        "peak_total_bytes": 13_000,
        "cache": cache.stats(),
    }
    assert KVBudget(math.inf).stats() == {
        "policy": "worst_case",
        "capacity_tokens": None,
        "used_tokens": 0,
        "cached_tokens": 0,
        "peak_used_tokens": 0,
        "peak_total_tokens": 0,
    }
    assert KVBudget(math.inf, bytes_per_token=8).stats()["capacity_bytes"] is None


def test_invalid_budgets_are_rejected():
    with pytest.raises(ValueError, match="needs the worst_case policy"):
        KVBudget(40, "current", PrefixCache(B))
    with pytest.raises(ValueError, match="bytes_per_token must be >= 1"):
        KVBudget(40, bytes_per_token=0)
    assert KVBudget(40, bytes_per_token=1).stats()["capacity_bytes"] == 40
    with pytest.raises(ValueError, match="3 seq ids, fewer than max_seqs=4"):
        Scheduler(4, KVBudget(40, cache=PrefixCache(B, seq_ids=3)))
    assert Scheduler(4, KVBudget(40, cache=PrefixCache(B, seq_ids=4))).idle


# --- exact traces ---


@both_layouts
def test_three_requests_behind_one_system_prompt_step_by_step(layout):
    sched = cached_scheduler(layout, capacity=40)
    budget, cache = sched.budget, sched.budget.cache
    trace, cells = [], []

    def steps(n):
        for _ in range(n):
            trace.append(sched.step())
            cells.append((budget.used, budget.cached))

    a = sched.submit(request("a", SYSTEM + [1, 2], 3))
    steps(4)
    b = sched.submit(request("b", SYSTEM + [3, 4], 3))
    c = sched.submit(request("c", SYSTEM + [5, 6, 7], 3))
    steps(4)

    only_a, b_and_c = (("a", 0),), (("b", 0), ("c", 1))
    assert trace == [
        StepResult(1, retired=(), admitted=only_a, advanced=only_a, finished=()),
        StepResult(2, (), (), only_a, ()),
        StepResult(3, (), (), only_a, ("a",)),
        StepResult(4, retired=only_a, admitted=(), advanced=(), finished=(), cache=(("retain", "a", 8),)),
        # b takes the place of the entry a; c gets a copy from b, admitted a moment before it
        StepResult(5, (), b_and_c, b_and_c, (), cache=(("move", "b", "a", 8), ("share", "c", "b", 8))),
        StepResult(6, (), (), b_and_c, ()),
        StepResult(7, (), (), b_and_c, ("b", "c")),
        # b is not kept, because c still holds its last block when b goes; c is
        StepResult(8, b_and_c, (), (), (), cache=(("retain", "c", 8),)),
    ]
    assert [(s.cached_tokens, s.prefilled) for s in (a, b, c)] == [(0, 10), (8, 10), (8, 11)]
    # a alone reserves 10 + 3. b and c reserve 13 and 14: with one copy of the system prompt between
    # them in the shared buffer (13 + 14 - 8), with a copy each in streams.
    together = {"unified": 19, "streams": 27}[layout]
    assert cells == [(13, 0), (13, 0), (13, 0), (0, 8), (together, 0), (together, 0), (together, 0), (0, 8)]
    assert (budget.peak_used, budget.peak_total) == (together, together)
    assert (cache.hits, cache.misses, cache.hit_tokens, cache.retained, cache.evictions) == (2, 1, 16, 2, 0)
    assert lengths(cache.entries) == {"c": 2} and sched.idle


def test_the_shared_buffer_admits_what_streams_make_wait():
    seen = {}
    for layout in LAYOUTS:
        sched = cached_scheduler(layout, capacity=20)
        sched.submit(request("a", SYSTEM + [1, 2], 3))
        for _ in range(4):
            sched.step()
        b = sched.submit(request("b", SYSTEM + [3, 4], 3))
        c = sched.submit(request("c", SYSTEM + [5, 6, 7], 3))
        sched.run()
        seen[layout] = (b.admitted_step, c.admitted_step, b.cached_tokens, c.cached_tokens, sched.budget.peak_total)
    assert seen["unified"] == (5, 5, 8, 8, 19)  # c is charged its 14 less the 8 it shares with b
    assert seen["streams"] == (5, 8, 8, 8, 14)  # 13 + 14 do not fit: c waits for b, and still starts from its cells


@pytest.mark.parametrize(
    "layout, capacity, admitted",
    [("unified", 19, ["b", "c"]), ("unified", 18, ["b"]), ("streams", 27, ["b", "c"]), ("streams", 26, ["b"])],
)
def test_admission_with_a_hit_may_fill_the_budget_exactly_but_not_pass_it(layout, capacity, admitted):
    sched = cached_scheduler(layout, capacity)
    sched.submit(request("a", SYSTEM + [1, 2], 3))
    for _ in range(4):
        sched.step()
    sched.submit(request("b", SYSTEM + [3, 4], 3))
    sched.submit(request("c", SYSTEM + [5, 6, 7], 3))
    assert [seq_id for seq_id, _ in sched.step().admitted] == admitted
    assert sched.budget.total <= capacity


@both_layouts
def test_an_admission_evicts_least_recently_used_blocks_until_it_fits(layout):
    sched = cached_scheduler(layout, capacity=30, max_seqs=1)
    budget = sched.budget
    sched.submit(request("x", list(range(200, 212)), 2))  # three blocks each
    sched.submit(request("y", list(range(300, 312)), 2))
    results = [sched.step() for _ in range(4)]
    assert [r.cache for r in results] == [(), (), (("retain", "x", 12),), ()]
    assert (budget.used, budget.cached) == (14, 12)  # y beside the entry x: nothing has to go

    sched.submit(request("z", list(range(400, 416)), 4))  # 20 in the worst case
    result = sched.step()
    # y's 12 join x's 12, and z's 20 beside them would be 44 of 30: four blocks go, x's first.
    assert result.cache == (("retain", "y", 12), ("drop", "x"), ("trim", "y", 8))
    assert (budget.used, budget.cached, budget.cache.evictions) == (20, 8, 4)
    assert (budget.peak_used, budget.peak_total) == (20, 28)


@both_layouts
@pytest.mark.parametrize("capacity, evicted", [(26, ()), (25, (("trim", "x", 8),))])
def test_eviction_stops_as_soon_as_the_admission_fits(layout, capacity, evicted):
    sched = cached_scheduler(layout, capacity, max_seqs=1)
    sched.submit(request("x", list(range(200, 212)), 2))
    sched.submit(request("y", list(range(300, 312)), 2))
    results = [sched.step() for _ in range(3)]
    # y's 14 beside the 12 that x left: exactly 26
    assert results[2].cache == (("retain", "x", 12), *evicted)
    assert (sched.budget.used, sched.budget.cached, sched.budget.cache.evictions) == (14, 12 - 4 * len(evicted), len(evicted))


@both_layouts
def test_what_is_cached_never_keeps_a_sequence_waiting(layout):
    sched = cached_scheduler(layout, capacity=20, max_seqs=1)
    sched.submit(request("x", list(range(200, 212)), 2))
    sched.run()
    assert (sched.budget.used, sched.budget.cached) == (0, 12)
    sched.submit(request("w", list(range(400, 416)), 4))  # the whole budget
    result = sched.step()
    assert (result.admitted, result.cache) == ((("w", 0),), (("drop", "x"),))
    assert (sched.budget.used, sched.budget.cached) == (20, 0)


def test_a_hit_always_leaves_a_prompt_token_to_decode():
    """Two requests with the same prompt of exactly two blocks: the second shares one block, not two."""
    seen = {}
    for layout in LAYOUTS:
        sched = cached_scheduler(layout, capacity=40, max_seqs=1)
        sched.submit(request("a", SYSTEM, 2))
        sched.run()
        b = sched.submit(request("b", SYSTEM, 2))
        trace = sched.run()
        assert (b.cached_tokens, b.prefilled) == (4, 8)
        seen[layout] = ([r.cache for r in trace], lengths(sched.budget.cache.entries), sched.budget.peak_total)
    # Shared buffer: b's own second block duplicates a's, so a stays the entry and b leaves nothing.
    # The most the books held is b's 10 beside a's second block.
    assert seen["unified"] == ([(("share", "b", "a", 4),), (), ()], {"a": 2}, 14)
    # Streams: once b has decoded it, b's copy covers all of a's. The entry goes and b is kept in its place.
    # The most the books held is b's 10 beside a's 8, at b's admission and before a went.
    assert seen["streams"] == ([(("share", "b", "a", 4), ("drop", "a")), (), (("retain", "b", 8),)], {"b": 2}, 18)


@both_layouts
def test_a_chunked_prefill_carries_only_the_tokens_the_cache_does_not_have(layout):
    sched = cached_scheduler(layout, capacity=60, max_seqs=1, prefill_chunk=3)
    cache = sched.budget.cache
    sched.submit(request("a", SYSTEM + [1, 2], 2))
    trace, blocks = [], []
    while not sched.idle:
        trace.append(sched.step())
        blocks.append(len(cache.blocks))
    assert [r.prefilled for r in trace] == [(("a", 0, 3),), (("a", 0, 3),), (("a", 0, 3),), (("a", 0, 1),), (), ()]
    assert blocks == [0, 1, 2, 2, 2, 2]  # a block is published by the step that carries its last token
    assert trace[-1].cache == (("retain", "a", 8),)

    b = sched.submit(request("b", SYSTEM + [3, 4, 5, 6, 7], 2))  # 13 tokens, 8 of them cached
    trace = sched.run()
    assert (b.cached_tokens, b.prefilled) == (8, 13)
    assert [r.prefilled for r in trace] == [(("b", 0, 3),), (("b", 0, 2),), (), ()]
    assert [r.advanced for r in trace] == [(), (("b", 0),), (("b", 0),), ()]
    assert [r.cache for r in trace] == [(("move", "b", "a", 8),), (), (), (("retain", "b", 12),)]


@both_layouts
def test_a_reply_is_retained_when_the_engine_appends_its_keys(layout):
    prompt, reply = SYSTEM + [1, 2], [51, 52, 53, 54, 55, 56, 57]

    def two_turns(append_keys: bool) -> tuple[dict, int]:
        sched = cached_scheduler(layout, capacity=80, max_seqs=1)
        hasher = BlockHasher(B)
        a = sched.submit(Seq("a", len(prompt), len(reply), hasher.feed(prompt)))
        while not sched.idle:
            if sched.step().advanced and append_keys:
                a.block_keys.extend(hasher.feed([reply[a.generated - 1]]))  # the token this step sampled
        retained = lengths(sched.budget.cache.entries)
        b = sched.submit(request("b", prompt + reply + [9, 9, 9], 2))  # the next turn of the conversation
        sched.step()
        return retained, b.cached_tokens

    # At the end the context holds the prompt and six of the seven reply tokens: four blocks exactly.
    assert two_turns(append_keys=True) == ({"a": 4}, 16)
    assert two_turns(append_keys=False) == ({"a": 2}, 8)


@both_layouts
def test_a_block_is_published_by_the_step_that_decodes_its_last_token(layout):
    """Not by the step that samples it, even when its key is there already."""
    prompt, reply = SYSTEM + [1, 2], [51, 52, 53, 54, 55, 56, 57, 58]
    sched = cached_scheduler(layout, capacity=80, max_seqs=1)
    hasher = BlockHasher(B)
    a = sched.submit(Seq("a", len(prompt), len(reply), hasher.feed(prompt)))
    sched.step()
    a.block_keys.extend(hasher.feed(reply))  # an engine that knows the reply ahead of sampling it
    blocks = [len(sched.budget.cache.blocks)]
    while not sched.idle:
        sched.step()
        blocks.append(len(sched.budget.cache.blocks))
    # Tokens decoded after each step: 10, 11, 12, ... 17. The eighteenth is sampled and never decoded.
    assert blocks == [2, 2, 3, 3, 3, 3, 4, 4, 4]


@both_layouts
def test_entries_give_way_when_running_sequences_need_their_seq_ids(layout):
    sched = cached_scheduler(layout, capacity=100, max_seqs=2, seq_ids=2)
    for name, first in (("a", 200), ("b", 300)):
        sched.submit(request(name, list(range(first, first + 9)), 1))
    sched.run()
    assert lengths(sched.budget.cache.entries) == {"a": 2, "b": 2}  # both seq ids are taken by entries
    for name, first in (("c", 400), ("d", 500)):
        sched.submit(request(name, list(range(first, first + 9)), 1))
    result = sched.step()
    assert (result.admitted, result.cache) == ((("c", 0), ("d", 1)), (("drop", "a"), ("drop", "b")))
    assert sched.budget.cache.evictions == 4


@both_layouts
def test_the_operations_of_a_step_never_need_more_seq_ids_than_there_are(layout):
    """Two seq ids, both taken by entries, and a request that starts from one of them."""

    def third_request(order: tuple[str, str]) -> tuple:
        sched = cached_scheduler(layout, capacity=100, max_seqs=1, seq_ids=2)
        prompts = {"a": SYSTEM + [1, 2, 3, 4, 5], "x": list(range(200, 209))}
        for name in order:
            sched.submit(request(name, prompts[name], 1))
        sched.run()
        assert lengths(sched.budget.cache.entries) == {name: {"a": 3, "x": 2}[name] for name in order}
        n = sched.submit(request("n", SYSTEM + [7, 8], 1))
        return sched.step().cache, n.cached_tokens, list(sched.budget.cache.entries)

    # x is the colder: it gives up its seq id, and only then is a's system prompt copied for n.
    assert third_request(("x", "a")) == ((("drop", "x"), ("share", "n", "a", 8)), 8, ["a"])
    # a's own block is the colder: n takes a's seq id, with the system prompt under it.
    assert third_request(("a", "x")) == ((("move", "n", "a", 8),), 8, ["x"])


# --- what the engine did not get to ---


@both_layouts
def test_a_lost_sequence_is_not_retained(layout):
    sched = cached_scheduler(layout, capacity=40)
    cache = sched.budget.cache
    a = sched.submit(request("a", SYSTEM + [1, 2], 5))
    b = sched.submit(request("b", list(range(200, 210)), 5))
    sched.step()
    sched.step()
    assert len(cache.blocks) == 4
    assert sched.cancel("a", lost=True) is True
    assert (a.state, a.lost, b.lost) == (CANCELLED, True, False)
    result = sched.step()
    assert (result.retired, result.cache) == ((("a", 0),), ())
    assert [list(block.holders) for block in cache.blocks] == [["b"], ["b"]]
    sched.cancel("b")  # a plain cancel: the context holds what the steps planned, and it is kept
    assert sched.step().cache == (("retain", "b", 8),)
    assert (sched.budget.used, sched.budget.cached) == (0, 8)


@both_layouts
def test_lost_also_marks_a_sequence_that_has_already_finished(layout):
    sched = cached_scheduler(layout, capacity=40, max_seqs=1)
    a = sched.submit(request("a", SYSTEM + [1, 2], 2))
    waiting = sched.submit(request("w", SYSTEM + [3, 4], 2))
    sched.step()
    sched.step()
    assert a.state is FINISHED
    assert sched.cancel("a", lost=True) is False  # nothing to cancel, and still it is lost
    assert (a.state, a.lost) == (FINISHED, True)
    assert sched.cancel("w", lost=True) is True  # a waiting sequence has no cells to lose
    assert (waiting.state, waiting.lost, waiting.cached_tokens) == (CANCELLED, False, 0)
    assert sched.cancel("unknown", lost=True) is False
    result = sched.step()
    assert (result.retired, result.cache, sched.budget.cache.blocks) == ((("a", 0),), (), ())


@both_layouts
def test_a_lost_sequence_takes_an_entry_it_took_over_but_not_what_another_sequence_holds(layout):
    def after_losing_b(with_c: bool) -> tuple:
        sched = cached_scheduler(layout, capacity=60)
        sched.submit(request("a", SYSTEM + [1, 2], 2))
        sched.run()
        sched.submit(request("b", SYSTEM + [3, 4], 4))  # takes the entry a over
        if with_c:
            sched.submit(request("c", SYSTEM + [5, 6], 4))  # and c starts from b
        sched.step()
        sched.cancel("b", lost=True)
        sched.step()
        d = sched.submit(request("d", SYSTEM + [7, 8], 2))
        sched.cancel("c")
        result = sched.step()
        return len(sched.budget.cache.blocks), d.cached_tokens, result.cache

    assert after_losing_b(with_c=False) == (2, 0, ())  # the prefix went with b: d decodes it again
    assert after_losing_b(with_c=True) == (2, 8, (("retain", "c", 8), ("move", "d", "c", 8)))


@both_layouts
@pytest.mark.parametrize("lost", ["b", "c"])
def test_an_intact_sequence_is_kept_when_a_lost_one_retires_beside_it(layout, lost):
    """b in slot 0 and c in slot 1 hold the same two blocks and retire in the same step."""
    sched = cached_scheduler(layout, capacity=60)
    sched.submit(request("a", SYSTEM + [1, 2], 2))
    sched.run()
    sched.submit(request("b", SYSTEM + [3, 4], 4))
    sched.submit(request("c", SYSTEM + [5, 6], 4))
    sched.step()
    intact = "c" if lost == "b" else "b"
    sched.cancel(lost, lost=True)
    sched.cancel(intact)
    result = sched.step()
    assert (result.retired, result.cache) == ((("b", 0), ("c", 1)), (("retain", intact, 8),))


@both_layouts
def test_a_lost_context_takes_every_running_sequence_and_every_entry(layout):
    sched = cached_scheduler(layout, capacity=60)
    budget, cache = sched.budget, sched.budget.cache
    sched.submit(request("a", SYSTEM + [1, 2], 2))
    sched.submit(request("x", list(range(200, 212)), 2))
    sched.run()
    b = sched.submit(request("b", SYSTEM + [3, 4], 9))
    c = sched.submit(request("c", list(range(300, 310)), 9))
    sched.step()
    sched.step()
    assert lengths(cache.entries) == {"x": 3} and budget.cached == 12

    sched.context_lost()
    assert states(b, c) == [CANCELLED, CANCELLED] and b.lost and c.lost
    assert (cache.entries, budget.cached) == ({}, 0)
    d = sched.submit(request("d", SYSTEM + [7, 8], 2))
    result = sched.step()
    assert (result.retired, result.admitted) == ((("b", 0), ("c", 1)), (("d", 0),))
    assert result.cache == ()  # the engine has emptied the context itself: nothing to do, and nothing to start from
    assert (d.cached_tokens, budget.used, [list(block.holders) for block in cache.blocks]) == (0, 12, [["d"], ["d"]])


def test_submit_rejects_what_the_cache_could_not_account_for():
    sched = cached_scheduler("unified", capacity=40, max_seqs=1)
    three_keys = block_hashes(SYSTEM + [1, 2, 3, 4], B)
    with pytest.raises(ValueError, match="3 block keys but its prompt has only 2 whole blocks"):
        sched.submit(Seq("a", 10, 2, three_keys))
    sched.submit(request("a", SYSTEM + [1, 2], 2))
    sched.run()
    with pytest.raises(ValueError, match="'a' is still in the prefix cache"):
        sched.submit(request("a", SYSTEM + [1, 2], 2))
    assert sched.idle and sched.rejected == 0

    plain = Scheduler(1, KVBudget(40))  # without a cache the keys mean nothing
    a = plain.submit(Seq("a", 10, 2, three_keys))
    trace = plain.run()
    assert (a.cached_tokens, plain.budget.cached, [r.cache for r in trace]) == (0, 0, [(), (), ()])


@both_layouts
def test_a_prompt_of_one_token_or_none_starts_from_nothing(layout):
    sched = Scheduler(1, KVBudget(40, cache=PrefixCache(1, layout)))  # blocks of one token
    hits = []
    for name, prompt in (("a", [7]), ("b", [7]), ("c", []), ("d", [7, 8]), ("e", [7, 8])):
        seq = sched.submit(Seq(name, len(prompt), 2, block_hashes(prompt, 1)))
        sched.run()
        hits.append(seq.cached_tokens)
    assert hits == [0, 0, 0, 1, 1]  # the last token of a prompt is always decoded
    assert (sched.budget.cache.hits, sched.budget.cache.misses) == (2, 0)


# --- seeded random workloads against a stand-in for llama.cpp's memory ---


class FakeKV:
    """What a context would hold if a binding did what the steps say: per
    seq id, its cells in position order. A cell is a one-item list, so that
    two seq ids can hold the same cell (the shared buffer) or equal copies
    (streams), and cells can be counted."""

    def __init__(self, layout: str, seq_ids: int | None = None) -> None:
        self.unified = layout == "unified"
        self.seq_ids = seq_ids
        self.seqs: dict = {}

    def decode(self, seq_id, tokens) -> None:
        self.seqs.setdefault(seq_id, []).extend([token] for token in tokens)
        assert self.seq_ids is None or len(self.seqs) <= self.seq_ids, f"no seq id left to decode {seq_id!r}"

    def clear(self, seq_id) -> None:
        self.seqs.pop(seq_id, None)

    def apply(self, op: tuple) -> None:
        kind, seq_id, *args = op
        if kind == "share":
            source, tokens = args
            assert seq_id not in self.seqs, f"{op}: the sequence has cells already"
            cells = self.seqs[source][:tokens]
            assert len(cells) == tokens > 0, f"{op}: the source holds {len(cells)}"
            self.seqs[seq_id] = list(cells) if self.unified else [[token] for (token,) in cells]
        elif kind == "move":
            entry, tokens = args
            assert seq_id not in self.seqs, f"{op}: the sequence has cells already"
            cells = self.seqs.pop(entry)
            assert len(cells) >= tokens > 0, f"{op}: the entry holds {len(cells)}"
            self.seqs[seq_id] = cells[:tokens]
        elif kind in ("retain", "trim"):
            (tokens,) = args
            assert 0 < tokens <= len(self.seqs[seq_id]) - (kind == "trim"), f"{op}: it holds {len(self.seqs[seq_id])}"
            del self.seqs[seq_id][tokens:]
        else:
            assert kind == "drop", op
            del self.seqs[seq_id]
        assert self.seq_ids is None or len(self.seqs) <= self.seq_ids, f"{op}: more seq ids in use than there are"

    def tokens(self, seq_id) -> list[int]:
        return [cell[0] for cell in self.seqs.get(seq_id, ())]

    def cells(self, seq_ids=None) -> set[int]:
        """The cells the given seq ids hold between them (all seq ids if none are given)."""
        return {id(cell) for seq_id in (self.seqs if seq_ids is None else seq_ids) for cell in self.seqs.get(seq_id, ())}


@dataclass(eq=False)
class Request:
    seq: Seq
    stream: list[int]  # its prompt, then the tokens it samples, one per step it is advanced
    hasher: BlockHasher  # has seen every token whose key the "engine" has passed on
    fed: int = 0  # how many tokens of the stream its seq id has been given, shared or decoded


CAPACITY = 110


def reply_to(prompt: list[int], n: int) -> list[int]:
    """Greedy and deterministic: the same prompt always gets the same reply."""
    rng = random.Random(zlib.crc32(repr(prompt).encode()))
    return [rng.randrange(1000) for _ in range(n)]


def new_request(rng: random.Random, index: int, systems: list[list[int]], earlier: list[Request]) -> Request:
    roll = rng.random()
    replied = [r for r in earlier if r.seq.retired_step is not None and r.seq.generated]
    if roll < 0.15 and earlier:  # the same prompt as the request before it
        prompt = earlier[-1].stream[: earlier[-1].seq.prompt_tokens]
    elif roll < 0.45 and replied:  # the next turn of a conversation: its prompt, its reply so far, a new message
        previous = rng.choice(replied)
        prompt = previous.stream[: previous.seq.prompt_tokens + previous.seq.generated]
        prompt = prompt + [rng.randrange(1000) for _ in range(rng.randint(1, 6))]
    elif roll < 0.97:
        prompt = rng.choice(systems) + [rng.randrange(1000) for _ in range(rng.randint(0, 20))]
    else:
        prompt = []
    max_new = rng.randint(1, 24)
    prompt = prompt[: CAPACITY - max_new]  # it has to fit the budget alone
    hasher = BlockHasher(B)
    seq = Seq(f"req-{index}", len(prompt), max_new, hasher.feed(prompt))
    return Request(seq, prompt + reply_to(prompt, max_new), hasher)


def in_context(seq: Seq) -> int:
    """Tokens the sequence has in the context after the steps so far."""
    return seq.prefilled + max(seq.generated - 1, 0)


def drive(
    layout: str,
    seed: int = 7,
    prefill_chunk: int = 0,
    seq_ids: int | None = None,
    max_waiting: int | None = None,
    replies: bool = True,
    check=None,
):
    """A busy scripted workload on 4 slots under a tight KV budget: 60
    requests arriving over 80 steps, many behind one of three system prompts,
    some repeating a prompt, some continuing an earlier reply, with seeded
    random cancellations, early finishes, lost sequences and now and then a
    lost context. The script also plays the engine: it does to a FakeKV what
    each step says, and passes on the keys of the blocks that sampled tokens
    complete. Only the script uses randomness."""
    rng = random.Random(seed)
    cache = PrefixCache(B, layout, seq_ids)
    sched = Scheduler(4, KVBudget(CAPACITY, cache=cache), prefill_chunk=prefill_chunk, max_waiting=max_waiting)
    kv = FakeKV(layout, seq_ids)
    systems = [[rng.randrange(1000) for _ in range(length)] for length in (4, 9, 22)]
    arrivals = deque(sorted(rng.randint(0, 80) for _ in range(60)))
    requests: list[Request] = []
    by_id: dict = {}
    seen = Counter()
    trace = []
    while arrivals or not sched.idle:
        while arrivals and arrivals[0] <= sched.step_count:
            arrivals.popleft()
            arrival = new_request(rng, len(requests), systems, requests)
            try:
                sched.submit(arrival.seq)
            except QueueFull:
                seen["rejected"] += 1
                continue
            requests.append(arrival)
            by_id[arrival.seq.id] = arrival

        live = sched.waiting + sched.running
        if live and rng.random() < 0.15:
            sched.cancel(rng.choice(live).id)
        started = [s for s in sched.running if s.generated]  # only a sequence that has a token can end its turn
        if started and rng.random() < 0.15:
            sched.finish(rng.choice(started).id)
        holding = [r.seq for r in requests if r.seq.admitted_step is not None and r.seq.retired_step is None]
        if holding and rng.random() < 0.08:
            victim = rng.choice(holding)  # llama.cpp refused its batch (its cells are cleared) or its prefill was cut
            sched.cancel(victim.id, lost=True)
            seen["lost"] += 1
            if rng.random() < 0.5:
                kv.clear(victim.id)
            elif victim.id in kv.seqs:
                del kv.seqs[victim.id][rng.randrange(len(kv.seqs[victim.id]) + 1) :]
        if rng.random() < 0.01:
            kv.seqs.clear()
            sched.context_lost()
            seen["context lost"] += 1

        pending = not sched.idle
        result = sched.step()
        trace.append(result)
        assert result.retired or result.admitted or result.advanced or result.prefilled or not pending, "stuck"

        # The engine's part. Retired sequences are cleared unless the cache keeps them, then the cache's
        # operations in order, then the step's llama_decode() and sampling.
        kept = {op[1] for op in result.cache if op[0] == "retain"}
        for seq_id, _ in result.retired:
            if seq_id not in kept:
                kv.clear(seq_id)
        running_before = {
            r.seq.id for r in requests if r.seq.admitted_step not in (None, result.step) and r.seq.retired_step is None
        }
        before = ""
        for op in result.cache:
            kv.apply(op)
            seen[op[0]] += 1
            if op[0] == "share":
                seen["share from a running sequence"] += op[2] in running_before
                seen["share from a sequence admitted in the same step"] += op[2] in dict(result.admitted)
                seen["share after a drop made room for it"] += before[:1] == "d"
            before = op[0]
        for seq_id, _ in result.admitted:
            arrival = by_id[seq_id]
            arrival.fed = arrival.seq.cached_tokens
            assert len(kv.tokens(seq_id)) == arrival.fed  # what it shares is exactly what it starts with
        for arrival in requests:
            if arrival.seq.admitted_step is not None and arrival.seq.retired_step is None:
                kv.decode(arrival.seq.id, arrival.stream[arrival.fed : in_context(arrival.seq)])
                arrival.fed = in_context(arrival.seq)
        if replies:
            for seq_id, _ in result.advanced:
                arrival = by_id[seq_id]
                sampled = arrival.stream[arrival.seq.prompt_tokens + arrival.seq.generated - 1]
                arrival.seq.block_keys.extend(arrival.hasher.feed([sampled]))

        if check:
            check(sched, kv, requests, result)
    seen["rejected by the scheduler"] = sched.rejected
    return sched, kv, requests, trace, seen


def check_everything(sched: Scheduler, kv: FakeKV, requests: list[Request], result: StepResult) -> None:
    budget, cache = sched.budget, sched.budget.cache
    blocks, running, entries = cache.blocks, cache.running, cache.entries
    # A sequence the engine has lost is retired by the step that follows, so none is holding anything here.
    holding = [r for r in requests if r.seq.admitted_step is not None and r.seq.retired_step is None]
    assert not any(r.seq.lost for r in holding)

    # The index, recounted from the paths: every holder holds a whole chain from the first block,
    # every block is held by exactly the holders whose paths pass through it, and by at least one.
    assert set(running) == {r.seq.id for r in holding} and not set(running) & set(entries)
    by_key = {block.key: block for block in blocks}
    assert len(by_key) == len(blocks)
    holders: dict[int, list] = {block.key: [] for block in blocks}
    for holder, path in (*running.items(), *entries.items()):
        for i, block in enumerate(path):
            assert by_key.get(block.key) is block, "a holder's block has left the index"
            assert block.index == i and block.parent is (path[i - 1] if i else None)
            holders[block.key].append(holder)
    children = Counter(block.parent.key for block in blocks if block.parent is not None)
    for block in blocks:
        assert holders[block.key] and sorted(block.holders) == sorted(holders[block.key])
        assert block.pins == sum(1 for holder in block.holders if holder in running)
        assert block.children == children[block.key]
        assert block.parent is None or by_key.get(block.parent.key) is block.parent
    # An entry exists only while nobody else holds its last block; and nothing else is unpinned and childless.
    assert {id(path[-1]) for path in entries.values()} == {id(b) for b in blocks if b.pins == 0 and b.children == 0}
    assert all(list(path[-1].holders) == [entry] for entry, path in entries.items())
    if cache.seq_ids is not None:
        assert len(running) + len(entries) <= cache.seq_ids
        assert len(kv.seqs) <= cache.seq_ids

    # The books, recounted.
    worst = sum(r.seq.prompt_tokens + r.seq.max_new_tokens for r in holding)
    if cache.layout == "unified":
        used = worst - B * sum(len(path) for path in running.values()) + B * sum(1 for b in blocks if b.pins)
        cached = B * sum(1 for b in blocks if not b.pins)
    else:
        used = worst
        cached = B * sum(len(path) for path in entries.values())
    assert (budget.used, budget.cached) == (used, cached)
    assert budget.total <= budget.capacity
    if sched.max_waiting is not None:
        assert len(sched.waiting) <= sched.max_waiting

    # The context: every running sequence holds exactly its tokens, so no hit handed out wrong or missing
    # cells and nothing was freed under a holder. Its path is the start of them, and as long as it can
    # be: every block it has decoded and has a key for is on it, unless in the shared buffer other cells
    # stand for that block in the index.
    for r in holding:
        seq, path = r.seq, running[r.seq.id]
        assert kv.tokens(seq.id) == r.stream[: in_context(seq)]
        assert [block.key for block in path] == block_hashes(r.stream, B)[: len(path)]
        decoded = min(in_context(seq) // B, len(seq.block_keys))
        assert len(path) <= decoded
        if len(path) < decoded:
            other = by_key.get(seq.block_keys[len(path)])
            assert cache.layout == "unified" and other is not None and seq.id not in other.holders
    for entry, path in entries.items():
        assert len(kv.tokens(entry)) == len(path) * B
        assert block_hashes(kv.tokens(entry), B) == [block.key for block in path]
    assert set(entries) <= set(kv.seqs) <= set(running) | set(entries)
    # The cells really held are within what is accounted, and what only entries hold is exactly `cached`.
    assert len(kv.cells()) <= budget.total
    only_entries = kv.cells(entries) - kv.cells(running) if kv.unified else kv.cells(entries)
    assert len(only_entries) == budget.cached


WORKLOADS = [
    pytest.param(dict(), id="plain"),
    pytest.param(dict(prefill_chunk=5), id="chunked"),
    pytest.param(dict(seq_ids=4), id="no-spare-ids"),
    pytest.param(dict(seq_ids=6, prefill_chunk=3), id="two-spare-ids-chunked"),
    pytest.param(dict(max_waiting=3), id="bounded-queue"),
    pytest.param(dict(replies=False), id="prompts-only"),
]


@both_layouts
@pytest.mark.parametrize("options", WORKLOADS)
@pytest.mark.parametrize("seed", range(6))
def test_invariants_hold_at_every_step(layout, options, seed):
    sched, kv, requests, trace, seen = drive(layout, seed, check=check_everything, **options)
    budget, cache = sched.budget, sched.budget.cache
    sequences = [r.seq for r in requests]

    # Everything has ended, nothing is charged and no block is pinned: every refcount of a running sequence is back.
    assert sched.idle and budget.used == 0 and cache.running == {}
    assert all(s.state in (FINISHED, CANCELLED) for s in sequences)
    assert all(block.pins == 0 for block in cache.blocks)
    assert budget.peak_total <= budget.capacity

    # FCFS survives the cache: sequences are admitted in the order they were submitted.
    admitted = [s for s in sequences if s.admitted_step is not None]
    assert [seq_id for result in trace for seq_id, _ in result.admitted] == [s.id for s in admitted]
    # The counters agree with what the sequences saw.
    could_hit = [s for s in admitted if s.prompt_tokens > B]
    assert cache.hits == sum(1 for s in admitted if s.cached_tokens) == seen["share"] + seen["move"]
    assert cache.hits + cache.misses == len(could_hit)
    assert cache.hit_tokens == sum(s.cached_tokens for s in admitted)
    assert all(s.cached_tokens % B == 0 and s.cached_tokens < max(s.prompt_tokens, 1) for s in admitted)
    assert cache.retained == seen["retain"]
    assert seen["rejected"] == seen["rejected by the scheduler"]
    assert (seen["rejected"] > 0) == (sched.max_waiting is not None)

    # And when the cache is emptied, so is the context: no block, no cell, no seq id.
    cache.clear()
    for op in cache.take_ops():
        kv.apply(op)
    assert (cache.blocks, cache.entries, budget.cached, budget.total, kv.seqs) == ((), {}, 0, 0, {})


@both_layouts
def test_the_workloads_reach_what_they_are_meant_to(layout):
    """The invariants are only worth something if the scripts get into the corners."""
    seen = Counter()
    blocked = evicted = 0
    for seed in range(6):
        for options in (dict(), dict(prefill_chunk=5), dict(seq_ids=4)):
            sched, _, requests, trace, counts = drive(layout, seed, **options)
            seen += counts
            evicted += sched.budget.cache.evictions
            blocked += sum(1 for r in requests if (r.seq.admitted_step or 0) > r.seq.submitted_step + 1)
    for kind in ("share", "move", "retain", "trim", "drop", "lost", "context lost"):
        assert seen[kind] > 0, kind
    assert seen["share after a drop made room for it"] > 0
    assert seen["share from a running sequence"] > 0 and seen["share from a sequence admitted in the same step"] > 0
    assert seen["share"] > seen["share from a running sequence"] + seen["share from a sequence admitted in the same step"]
    assert evicted > 0 and blocked > 0


# --- determinism ---


def render(sched: Scheduler, requests: list[Request], trace: list[StepResult]) -> str:
    lines = [repr(result) for result in trace]
    for r in requests:
        s = r.seq
        steps = (s.submitted_step, s.admitted_step, s.finished_step, s.retired_step)
        lines.append(repr((s.id, s.state.value, s.slot, s.generated, s.cached_tokens, s.lost, *steps)))
    lines.append(repr(sched.budget.stats()))
    return "\n".join(lines)


@both_layouts
def test_the_same_calls_always_produce_the_same_plan(layout):
    first, _, first_requests, first_trace, _ = drive(layout, seq_ids=6)
    second, _, second_requests, second_trace, _ = drive(layout, seq_ids=6)
    assert first_trace == second_trace
    assert render(first, first_requests, first_trace) == render(second, second_requests, second_trace)
    assert len(first_trace) > 80 and sum(len(result.cache) for result in first_trace) > 50
    assert drive(layout, seed=8, seq_ids=6)[3] != first_trace  # another script, another plan


@both_layouts
def test_the_plan_does_not_depend_on_string_hash_order(layout):
    """Holders are kept in dicts keyed by string ids, which hash differently under another seed."""
    root = Path(__file__).resolve().parent.parent
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(root)}
        done = subprocess.run(
            [sys.executable, __file__, layout], env=env, capture_output=True, text=True, check=True, timeout=60
        )
        outputs.append(done.stdout)
    sched, _, requests, trace, _ = drive(layout, seq_ids=6)
    assert outputs[0] == outputs[1] == render(sched, requests, trace) + "\n"


if __name__ == "__main__":
    _sched, _, _requests, _trace, _ = drive(sys.argv[1], seq_ids=6)
    print(render(_sched, _requests, _trace))
