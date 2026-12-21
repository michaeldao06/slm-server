import pytest

from server.prefix_cache import LAYOUTS, BlockHasher, PrefixCache, block_hashes

B = 4


def chain(*names: str) -> list[int]:
    """Keys of a sequence made of the named blocks: equal names in equal places are equal blocks."""
    return block_hashes([ord(name) * 10 + i for name in names for i in range(B)], B)


def admit(cache: PrefixCache, seq_id: str, keys: list[int], limit: int | None = None) -> int:
    return cache.acquire(seq_id, keys, len(keys) if limit is None else limit)


def entry(cache: PrefixCache, seq_id: str, keys: list[int]) -> None:
    """A sequence that is admitted, decodes all its blocks and is retired and kept."""
    admit(cache, seq_id, keys)
    cache.publish(seq_id, keys, len(keys))
    cache.release(seq_id)
    cache.take_ops()


def lengths(holders: dict) -> dict:
    return {holder: len(path) for holder, path in holders.items()}


both_layouts = pytest.mark.parametrize("layout", LAYOUTS)


# --- keys ---


def test_a_key_names_its_block_and_every_token_before_it():
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    first, second = 0x087A24230771EE662BE37E5493B333D7, 0x8222AAB65152A8711AC413A3333A672C  # BLAKE2b-128, chained
    assert block_hashes(tokens, 4) == [first, second]
    assert block_hashes(tokens[:8], 4) == [first, second]  # a part of a block has no key
    assert block_hashes(tokens[:7], 4) == [first]
    assert block_hashes(tokens[:3], 4) == block_hashes([], 4) == []

    assert block_hashes([1, 2, 3, 4, 5, 6, 7, 0], 4)[0] == first
    assert block_hashes([1, 2, 3, 4, 5, 6, 7, 0], 4)[1] != second
    changed_early = block_hashes([0, 2, 3, 4, 5, 6, 7, 8], 4)
    assert changed_early[0] != first and changed_early[1] != second  # the same second block behind another first
    assert block_hashes([5, 6, 7, 8], 4) != [second]  # the same tokens in another place
    twice = block_hashes([1, 2, 3, 4, 1, 2, 3, 4], 4)
    assert twice[0] == first and twice[1] not in (first, second)
    assert len(set(block_hashes(tokens, 2))) == 4 and first not in block_hashes(tokens, 2)
    assert len(block_hashes([-1, 2**40, 0, 5], 4)) == 1


def test_a_hasher_gives_a_growing_sequence_the_same_keys():
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    first, second = block_hashes(tokens, 4)
    one_by_one = BlockHasher(4)
    assert [one_by_one.feed([t]) for t in tokens] == [[], [], [], [first], [], [], [], [second], []]
    in_parts = BlockHasher(4)
    assert (in_parts.feed(tokens[:3]), in_parts.feed(tokens[3:]), in_parts.feed([])) == ([], [first, second], [])


# --- lookup ---


@both_layouts
def test_a_lookup_follows_the_keys_from_the_first_block_and_stops_at_the_first_miss(layout):
    cache = PrefixCache(B, layout)
    entry(cache, "a", chain("s", "t", "u"))
    assert admit(cache, "b", chain("s", "t", "x")) == 8
    assert admit(cache, "c", chain("x", "t", "u")) == 0  # the same later blocks behind another first block
    assert admit(cache, "d", chain("s", "t", "u"), limit=2) == 8
    assert admit(cache, "e", chain("s", "t", "u"), limit=0) == 0
    assert admit(cache, "f", []) == 0
    # a and c missed; e and f could not have hit, so they are neither a hit nor a miss
    assert (cache.hits, cache.misses, cache.hit_tokens) == (2, 2, 16)
    assert cache.take_ops() == (("share", "b", "a", 8), ("share", "d", "a", 8))


@both_layouts
def test_keys_that_are_not_a_chain_match_nothing_and_publish_nothing(layout):
    cache = PrefixCache(B, layout)
    entry(cache, "a", chain("s", "t"))
    second_block_only = chain("s", "t")[1:]
    assert admit(cache, "b", second_block_only) == 0
    cache.publish("b", second_block_only, 1)
    assert cache.running["b"] == () and len(cache.blocks) == 2
    cache.release("b")
    assert lengths(cache.entries) == {"a": 2}


@both_layouts
def test_saving_counts_only_blocks_that_a_running_sequence_pins(layout):
    cache = PrefixCache(B, layout)
    stu = chain("s", "t", "u")
    entry(cache, "a", stu)
    assert cache.saving(stu, 3) == 0  # cached, but nobody running holds it
    admit(cache, "b", chain("s", "t", "x"))
    before = (cache.hits, cache.misses, [block.pins for block in cache.blocks], cache.take_ops())
    shared = {"unified": (8, 4, 0, 0), "streams": (0, 0, 0, 0)}[layout]
    assert (cache.saving(stu, 3), cache.saving(stu, 1), cache.saving(stu, 0), cache.saving(chain("x"), 1)) == shared
    assert (cache.hits, cache.misses, [block.pins for block in cache.blocks], cache.take_ops()) == (*before[:3], ())


# --- holders ---


@both_layouts
def test_holders_pins_and_children_follow_admission_publication_and_retirement(layout):
    cache = PrefixCache(B, layout)
    st, sx = chain("s", "t"), chain("s", "x")
    assert admit(cache, "a", st) == 0
    assert cache.blocks == ()  # nothing of it is in the context yet
    cache.publish("a", st, 1)
    (s,) = cache.blocks
    assert (s.key, s.index, s.parent, list(s.holders), s.pins, s.children) == (st[0], 0, None, ["a"], 1, 0)
    cache.publish("a", st, 2)
    s, t = cache.blocks
    assert (t.key, t.index, t.parent, list(t.holders), t.pins, s.children) == (st[1], 1, s, ["a"], 1, 1)
    cache.publish("a", st, 2)  # nothing new
    cache.publish("a", st, 5)  # more blocks than it has keys for
    assert cache.blocks == (s, t) and (s.pins, t.pins) == (1, 1) and cache.running == {"a": (s, t)}

    assert admit(cache, "b", sx) == 4  # from a, which is still running
    assert (list(s.holders), s.pins, t.pins) == (["a", "b"], 2, 1)
    cache.publish("b", sx, 2)
    x = cache.blocks[2]
    assert (x.parent, x.index, list(x.holders), s.children) == (s, 1, ["b"], 2)

    cache.release("a")  # a stays, as an entry
    assert (s.pins, t.pins, list(s.holders), list(t.holders)) == (1, 0, ["a", "b"], ["a"])
    assert (cache.entries, cache.running) == ({"a": (s, t)}, {"b": (s, x)})
    assert (cache.holds("a"), cache.holds("b"), cache.holds("c")) == (True, True, False)
    cache.release("b", retain=False)
    assert cache.blocks == (s, t) and (s.children, list(s.holders)) == (1, ["a"])
    assert cache.take_ops() == (("share", "b", "a", 4), ("retain", "a", 8))
    assert cache.take_ops() == ()


@both_layouts
def test_a_retired_sequence_is_kept_only_if_nobody_else_holds_its_last_block(layout):
    cache = PrefixCache(B, layout)
    st, stu, stuv = chain("s", "t"), chain("s", "t", "u"), chain("s", "t", "u", "v")
    admit(cache, "a", stu)
    cache.publish("a", stu, 3)
    assert admit(cache, "b", st) == 8
    cache.release("b")  # a, running, holds b's last block
    assert cache.entries == {} and len(cache.blocks) == 3
    cache.release("a")
    assert lengths(cache.entries) == {"a": 3}

    assert admit(cache, "c", st) == 8
    cache.release("c")  # the entry a holds c's last block
    assert lengths(cache.entries) == {"a": 3}

    assert admit(cache, "d", stuv) == 12  # d pins a's last block: a is redundant from here on
    assert cache.entries == {}
    cache.publish("d", stuv, 4)
    cache.release("d")
    assert lengths(cache.entries) == {"d": 4}
    assert cache.take_ops() == (
        ("share", "b", "a", 8),
        ("retain", "a", 12),
        ("share", "c", "a", 8),
        ("share", "d", "a", 12),
        ("drop", "a"),
        ("retain", "d", 16),
    )
    assert cache.retained == 2


@both_layouts
def test_a_sequence_with_no_whole_block_leaves_nothing(layout):
    cache = PrefixCache(B, layout)
    admit(cache, "a", chain("s"))
    cache.release("a")  # retired before its first block was in
    assert (cache.entries, cache.blocks, cache.take_ops(), cache.retained) == ({}, (), (), 0)


@both_layouts
def test_a_sequence_that_is_not_retained_takes_only_the_blocks_nobody_else_holds(layout):
    cache = PrefixCache(B, layout)
    stu, sx = chain("s", "t", "u"), chain("s", "x")
    admit(cache, "a", stu)
    cache.publish("a", stu, 3)
    assert admit(cache, "b", sx) == 4
    cache.publish("b", sx, 2)
    cache.release("a", retain=False)
    assert [(block.key, list(block.holders), block.children) for block in cache.blocks] == [
        (sx[0], ["b"], 1),
        (sx[1], ["b"], 0),
    ]
    cache.release("b", retain=False)
    assert (cache.blocks, cache.entries, cache.cached) == ((), {}, 0)
    assert cache.take_ops() == (("share", "b", "a", 4),)


# --- the two layouts ---


def test_a_shared_block_is_counted_once_in_the_shared_buffer_and_per_holder_with_streams():
    seen = {}
    for layout in LAYOUTS:
        cache = PrefixCache(B, layout)
        stu = chain("s", "t", "u")
        admit(cache, "a", stu)
        cache.publish("a", stu, 3)
        seen[layout] = [(cache.saved, cache.cached)]
        assert admit(cache, "b", chain("s", "t", "y")) == 8
        seen[layout].append((cache.saved, cache.cached))
        cache.release("a")  # the entry a: s and t are pinned by b, u is its own
        seen[layout].append((cache.saved, cache.cached))
        cache.release("b")  # not kept: a holds its last block
        seen[layout].append((cache.saved, cache.cached))
        assert lengths(cache.entries) == {"a": 3}
    # (tokens the running sequences share, tokens only entries hold)
    assert seen["unified"] == [(0, 0), (8, 0), (0, 4), (0, 12)]
    assert seen["streams"] == [(0, 0), (0, 0), (0, 12), (0, 12)]


def test_two_sequences_that_compute_the_same_block_in_the_same_step():
    st, su = chain("s", "t"), chain("s", "u")

    # Shared buffer: the second one's cells are a private duplicate, and it publishes nothing from there on.
    cache = PrefixCache(B, "unified")
    assert (admit(cache, "a", st), admit(cache, "b", su)) == (0, 0)  # neither has anything in the context yet
    cache.publish("a", st, 2)
    cache.publish("b", su, 2)
    assert [list(block.holders) for block in cache.blocks] == [["a"], ["a"]]
    assert lengths(cache.running) == {"a": 2, "b": 0}
    cache.release("b")
    cache.release("a")
    assert (lengths(cache.entries), cache.cached) == ({"a": 2}, 8)

    # Streams: each has a copy anyway, so both hold s.
    cache = PrefixCache(B, "streams")
    assert (admit(cache, "a", st), admit(cache, "b", su)) == (0, 0)
    cache.publish("a", st, 2)
    cache.publish("b", su, 2)
    s, t, u = cache.blocks
    assert (list(s.holders), s.pins, s.children, list(t.holders), list(u.holders)) == (["a", "b"], 2, 2, ["a"], ["b"])
    cache.release("b")
    cache.release("a")
    assert (lengths(cache.entries), cache.cached) == ({"b": 2, "a": 2}, 16)  # two copies of s


def test_a_sequence_that_fills_the_block_an_entry_ends_with():
    """A prompt of exactly two blocks: its last token is always decoded again, so the hit stops a block short."""
    st, stu = chain("s", "t"), chain("s", "t", "u")

    cache = PrefixCache(B, "unified")
    entry(cache, "a", st)
    assert admit(cache, "b", st, limit=1) == 4
    cache.publish("b", st, 2)  # its own t is a duplicate of the cached one
    cache.publish("b", stu, 3)  # so nothing after it can be published either
    assert (lengths(cache.entries), lengths(cache.running)) == ({"a": 2}, {"b": 1})
    assert cache.take_ops() == (("share", "b", "a", 4),)
    cache.release("b")
    assert lengths(cache.entries) == {"a": 2}

    cache = PrefixCache(B, "streams")
    entry(cache, "a", st)
    assert admit(cache, "b", st, limit=1) == 4
    cache.publish("b", st, 2)  # b's copy now covers all of a's
    assert (cache.entries, lengths(cache.running), cache.cached) == ({}, {"b": 2}, 0)
    assert cache.take_ops() == (("share", "b", "a", 4), ("drop", "a"))
    cache.publish("b", stu, 3)
    cache.release("b")
    assert (lengths(cache.entries), cache.take_ops()) == ({"b": 3}, (("retain", "b", 12),))


# --- eviction ---


def three_entries(layout: str) -> PrefixCache:
    cache = PrefixCache(B, layout)
    entry(cache, "old", chain("p", "q"))
    entry(cache, "a", chain("s", "t", "u"))
    entry(cache, "b", chain("s", "t", "v", "w"))  # starts from a's s and t
    return cache


@both_layouts
def test_eviction_takes_the_last_block_of_the_least_recently_used_entry(layout):
    cache = three_entries(layout)
    assert cache.cached == {"unified": 28, "streams": 36}[layout]  # 7 blocks, or 2 + 3 + 4
    seen = []
    while cache.evict():
        seen.append((cache.take_ops(), cache.cached))
    cached = {"unified": [24, 20, 16, 12, 8, 4, 0], "streams": [32, 28, 16, 12, 8, 4, 0]}[layout]
    assert seen == list(
        zip(
            [
                (("trim", "old", 4),),
                (("drop", "old"),),
                (("drop", "a"),),  # without u, all a has left is what b holds too: with streams that frees its copy
                (("trim", "b", 12),),
                (("trim", "b", 8),),
                (("trim", "b", 4),),
                (("drop", "b"),),
            ],
            cached,
        )
    )
    assert (cache.evictions, cache.blocks, cache.entries, cache.evict()) == (7, (), {}, False)


@both_layouts
def test_operations_on_the_same_entry_in_a_row_are_reported_as_one(layout):
    cache = three_entries(layout)
    for _ in range(4):
        cache.evict()
    assert cache.take_ops() == (("drop", "old"), ("drop", "a"), ("trim", "b", 12))
    for _ in range(2):
        cache.evict()
    assert cache.take_ops() == (("trim", "b", 4),)


@both_layouts
def test_a_prefix_that_is_used_again_outlives_entries_made_after_it(layout):
    cache = PrefixCache(B, layout)
    entry(cache, "a", chain("s", "t"))
    entry(cache, "other", chain("p", "q"))
    assert admit(cache, "c", chain("s", "z")) == 4  # uses s again
    cache.release("c")  # and leaves nothing whole of its own
    order = []
    while cache.evict():
        order.append(cache.take_ops()[-1])
    assert order == [("trim", "a", 4), ("trim", "other", 4), ("drop", "other"), ("drop", "a")]


@both_layouts
def test_an_admission_without_a_free_seq_id_drops_the_least_recently_used_entry(layout):
    cache = PrefixCache(B, layout, seq_ids=3)
    for name, block in (("a", "p"), ("b", "q"), ("c", "r")):
        entry(cache, name, chain(block))
    assert admit(cache, "d", chain("x")) == 0
    assert (cache.take_ops(), cache.evictions, list(cache.entries)) == ((("drop", "a"),), 1, ["b", "c"])
    assert admit(cache, "e", chain("q", "y")) == 4  # b is redundant now, which frees the id e needs
    assert (cache.take_ops(), cache.evictions, list(cache.entries)) == ((("share", "e", "b", 4), ("drop", "b")), 1, ["c"])
    assert admit(cache, "f", chain("z")) == 0
    assert (cache.take_ops(), cache.evictions, list(cache.entries)) == ((("drop", "c"),), 2, [])


@both_layouts
def test_clear_drops_every_entry_and_leaves_what_running_sequences_hold(layout):
    cache = PrefixCache(B, layout)
    entry(cache, "a", chain("s", "t"))
    entry(cache, "b", chain("p"))
    assert admit(cache, "c", chain("s", "x")) == 4
    cache.take_ops()
    cache.clear()
    assert cache.take_ops() == (("drop", "a"), ("drop", "b"))
    assert (cache.entries, cache.cached, cache.evictions) == ({}, 0, 0)
    assert [(block.key, list(block.holders)) for block in cache.blocks] == [(chain("s")[0], ["c"])]


# --- the rest ---


def test_stats_report_the_counters():
    cache = three_entries("unified")
    admit(cache, "c", chain("s", "t", "v", "w", "x"))
    cache.evict()
    assert cache.stats() == {
        "layout": "unified",
        "block_tokens": 4,
        "hits": 2,
        "misses": 2,
        "hit_tokens": 24,
        "retained": 3,
        "evictions": 1,
        "entries": 2,
        "blocks": 6,
        "cached_tokens": 8,
    }


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError, match="block_tokens must be >= 1"):
        PrefixCache(0)
    with pytest.raises(ValueError, match="block_tokens must be >= 1"):
        BlockHasher(0)
    with pytest.raises(ValueError, match="unknown KV layout"):
        PrefixCache(4, "paged")
    with pytest.raises(ValueError, match="seq_ids must be >= 1"):
        PrefixCache(4, seq_ids=0)

    cache = PrefixCache(B)
    entry(cache, "kept", chain("s"))
    admit(cache, "running", chain("t"))
    for taken in ("kept", "running"):
        with pytest.raises(ValueError, match="already in the prefix cache"):
            admit(cache, taken, chain("u"))
    assert (lengths(cache.entries), lengths(cache.running)) == ({"kept": 1}, {"running": 0})
