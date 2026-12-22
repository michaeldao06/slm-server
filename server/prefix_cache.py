"""Prefix cache: which KV cells an earlier sequence left behind that a new one
can start from.

Pure bookkeeping on the standard library, like the scheduler that drives it:
no model, no llama.cpp, no clock and no randomness. docs/phase6-design.md is
the long version; this is what the code needs.

A sequence's tokens are cut into blocks of block_tokens. A block's key is a
hash of its tokens and of the key before it, so one key names a whole prefix
and two sequences share key i exactly when their first (i + 1) * block_tokens
tokens are equal. Only whole blocks are cached.

The cache is an index from key to Block. A block lists its holders: the
sequences whose cells for that prefix are in the context. A holder is either
running (it owns a scheduler slot; the block is then pinned and cannot be
evicted) or an entry, a retired sequence the cache has kept. A holder always
holds a whole path from the first block, and a block leaves the index when
its last holder lets go: that is the refcount.

    here                 llama.cpp, for the real binding
    -------------------  ----------------------------------------------------
    holder               a seq id whose cells cover the block's positions
    a hit ("share")      llama_memory_seq_cp() from a holder to the new seq id
    a hit ("move")       the new sequence takes over an entry's seq id
    entry                a seq id kept after its request has ended, cut down
                         to whole blocks with llama_memory_seq_rm()
    eviction ("trim")    llama_memory_seq_rm() of the entry's last block
    layout "unified"     kv_unified: one buffer, a cell carries the seq ids
                         that use it, so a shared block is one set of cells
    layout "streams"     one buffer per seq id: a shared block is a copy in
                         every holder's stream

One rule keeps it free of duplicates: an entry exists only while nobody else
holds its last block. So entries are exactly the blocks with no pins and no
children, one seq id each.

What the binding has to do comes out as operations (take_ops()). Done in
order, they never need more seq ids than the cache was given:

    ("share", seq, source, tokens)   seq starts with a copy of source's first
                                     tokens; source stays as it is
    ("move", seq, entry, tokens)     seq takes the entry's place: its seq id
                                     and its first tokens. The entry is gone
    ("retain", seq, tokens)          the retired seq stays, as an entry
    ("trim", entry, tokens)          the entry keeps its first tokens
    ("drop", entry)                  the entry is gone

Entries are named by the id of the sequence that left them. Not thread-safe.
"""

import hashlib
import struct
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field

LAYOUTS = ("unified", "streams")


class BlockHasher:
    """Keys for a token sequence as it grows: feed() takes the next tokens
    and returns the keys of the blocks they complete."""

    def __init__(self, block_tokens: int) -> None:
        if block_tokens < 1:
            raise ValueError(f"block_tokens must be >= 1, got {block_tokens}")
        self.block_tokens = block_tokens
        self._digest = b""  # of the last whole block
        self._pending: list[int] = []

    def feed(self, tokens: Iterable[int]) -> list[int]:
        keys = []
        for token in tokens:
            self._pending.append(token)
            if len(self._pending) == self.block_tokens:
                packed = struct.pack(f"<{self.block_tokens}q", *self._pending)
                self._digest = hashlib.blake2b(self._digest + packed, digest_size=16).digest()
                keys.append(int.from_bytes(self._digest, "big"))
                self._pending.clear()
        return keys


def block_hashes(tokens: Iterable[int], block_tokens: int) -> list[int]:
    """One key per whole block of the tokens. A trailing part of a block has none."""
    return BlockHasher(block_tokens).feed(tokens)


@dataclass(eq=False)
class Block:
    """A cached prefix that ends on a block boundary: tokens 0 to
    (index + 1) * block_tokens of every sequence in `holders`."""

    key: int
    parent: "Block | None"
    index: int
    holders: dict[Hashable, None] = field(default_factory=dict)  # ids, oldest first
    pins: int = 0  # how many of the holders are running
    children: int = 0  # blocks in the index that continue this one
    stamp: int = 0  # the cache's clock when a running sequence last let go of it


class PrefixCache:
    """The index of cached blocks, who holds them, and which to give up
    first. See the module docstring.

    layout says whether holders of a block share its cells ("unified") or
    have a copy each ("streams"). seq_ids is how many holders the context
    has room for, running and entries together (its n_seq_max); None means
    no limit.

    `saved` and `cached` are in tokens (cells). KVBudget adds them to what
    it has reserved for the running sequences.
    """

    def __init__(self, block_tokens: int = 32, layout: str = "unified", seq_ids: int | None = None) -> None:
        if block_tokens < 1:
            raise ValueError(f"block_tokens must be >= 1, got {block_tokens}")
        if layout not in LAYOUTS:
            raise ValueError(f"unknown KV layout {layout!r} (expected one of {LAYOUTS})")
        if seq_ids is not None and seq_ids < 1:
            raise ValueError(f"seq_ids must be >= 1, got {seq_ids}")
        self.block_tokens = block_tokens
        self.layout = layout
        self.seq_ids = seq_ids
        self.hits = 0  # admissions that started from cached blocks
        self.misses = 0  # admissions that could have and found none
        self.hit_tokens = 0
        self.retained = 0  # entries made
        self.evictions = 0  # blocks that left the index to make room, for cells or for a seq id
        self._blocks: dict[int, Block] = {}
        self._running: dict[Hashable, list[Block]] = {}
        self._entries: dict[Hashable, list[Block]] = {}
        self._clock = 0
        self._pinned = 0  # blocks with pins > 0
        self._running_blocks = 0  # blocks on running sequences' paths, counted once per sequence
        self._entry_blocks = 0  # the same for entries
        self._ops: list[tuple] = []

    # --- what the budget reads ---

    @property
    def saved(self) -> int:
        """Tokens the running sequences need not be charged, because they
        hold them in blocks that are counted once however many share them."""
        if self.layout == "streams":
            return 0
        return self.block_tokens * (self._running_blocks - self._pinned)

    @property
    def cached(self) -> int:
        """Tokens only entries hold. Every one of them can be evicted."""
        if self.layout == "streams":
            return self.block_tokens * self._entry_blocks
        return self.block_tokens * (len(self._blocks) - self._pinned)

    @property
    def blocks(self) -> tuple[Block, ...]:
        return tuple(self._blocks.values())

    @property
    def running(self) -> dict[Hashable, tuple[Block, ...]]:
        """The path of every running sequence."""
        return {seq_id: tuple(path) for seq_id, path in self._running.items()}

    @property
    def entries(self) -> dict[Hashable, tuple[Block, ...]]:
        """The path of every entry, oldest entry first."""
        return {entry_id: tuple(path) for entry_id, path in self._entries.items()}

    def holds(self, seq_id: Hashable) -> bool:
        """Whether the id names a running sequence or an entry."""
        return seq_id in self._running or seq_id in self._entries

    def saving(self, keys: Sequence[int], limit: int) -> int:
        """Tokens of its worst case that a sequence starting with these keys
        would not be charged if it were admitted now. Changes nothing."""
        if self.layout == "streams":
            return 0
        return self.block_tokens * sum(1 for block in self._match(keys, limit) if block.pins)

    def take_ops(self) -> tuple[tuple, ...]:
        """The operations since the last call, in order."""
        ops, self._ops = tuple(self._ops), []
        return ops

    def stats(self) -> dict:
        return {
            "layout": self.layout,
            "block_tokens": self.block_tokens,
            "hits": self.hits,
            "misses": self.misses,
            "hit_tokens": self.hit_tokens,
            "retained": self.retained,
            "evictions": self.evictions,
            "entries": len(self._entries),
            "blocks": len(self._blocks),
            "cached_tokens": self.cached,
        }

    # --- what the budget does ---

    def acquire(self, seq_id: Hashable, keys: Sequence[int], limit: int) -> int:
        """A sequence is admitted: it becomes a holder of the cached blocks
        its keys begin with, at most `limit` of them. Returns that hit in
        tokens.

        If the hit reaches the end of an entry, the sequence takes the
        entry's place ("move"). Otherwise it gets a copy ("share"), and if
        the context has no seq id left for it, the entry whose own blocks
        were used longest ago gives up its id first. If that entry is the
        one the hit comes from, that is a move too."""
        if self.holds(seq_id):
            raise ValueError(f"sequence id {seq_id!r} is already in the prefix cache")
        if self.seq_ids is not None and len(self._running) >= self.seq_ids:
            raise ValueError(f"all {self.seq_ids} seq ids are held by running sequences")
        path = self._match(keys, limit)
        if limit >= 1 and keys:
            if path:
                self.hits += 1
                self.hit_tokens += len(path) * self.block_tokens
            else:
                self.misses += 1
        source = None
        moved = False
        if path:
            source = next(iter(path[-1].holders))
            moved = path[-1].pins == 0 and path[-1].children == 0  # then `source` is the entry that ends here
        self._running[seq_id] = path
        for block in path:
            self._pin(block, seq_id)
        if moved:
            self._drop(source, report=False)
        elif self.seq_ids is not None and len(self._running) + len(self._entries) > self.seq_ids:
            victim = self._coldest_entry()
            moved = bool(path) and victim == source
            before = len(self._blocks)
            self._drop(victim, report=not moved)  # listed before the share, which needs the id
            self.evictions += before - len(self._blocks)
        if path:
            self._ops.append(("move" if moved else "share", seq_id, source, len(path) * self.block_tokens))
        return len(path) * self.block_tokens

    def publish(self, seq_id: Hashable, keys: Sequence[int], blocks: int) -> None:
        """The running sequence now has its first `blocks` blocks in the
        context. Those it has a key for join its path, in order, for as long
        as they can: see the "same step" row of the layouts table."""
        path = self._running[seq_id]
        while len(path) < min(blocks, len(keys)):
            key = keys[len(path)]
            parent = path[-1] if path else None
            block = self._blocks.get(key)
            covered = None
            if block is None:
                block = Block(key, parent, len(path))
                self._blocks[key] = block
                if parent is not None:
                    parent.children += 1
            elif self.layout == "unified" or block.parent is not parent:
                # Other cells stand for this prefix in the index (or the keys are not a chain), so the
                # sequence's own stay private. The next call tries again: the others may be gone by then.
                break
            elif block.pins == 0 and block.children == 0:
                covered = next(iter(block.holders))  # the entry that ends here: this sequence has a copy now
            self._pin(block, seq_id)
            path.append(block)
            if covered is not None:
                self._drop(covered)

    def release(self, seq_id: Hashable, retain: bool = True) -> None:
        """The running sequence is retired. With `retain` it stays as an
        entry, unless someone else already holds its last block."""
        path = self._running.pop(seq_id)
        self._clock += 1
        for block in path:
            block.pins -= 1
            if block.pins == 0:
                self._pinned -= 1
            block.stamp = self._clock
        self._running_blocks -= len(path)
        if retain and path and path[-1].pins == 0 and path[-1].children == 0:
            self._entries[seq_id] = path
            self._entry_blocks += len(path)
            self.retained += 1
            self._ops.append(("retain", seq_id, len(path) * self.block_tokens))
        else:
            self._unhold(seq_id, path)

    def evict(self) -> bool:
        """Take the last block off the least recently used entry. False if
        there is no entry to take from."""
        if not self._entries:
            return False
        entry_id = self._least_recently_used()
        path = self._entries[entry_id]
        last = path.pop()
        self._entry_blocks -= 1
        self._unhold(entry_id, [last])
        self.evictions += 1
        if path and path[-1].pins == 0 and path[-1].children == 0:
            if self._ops and self._ops[-1][:2] == ("trim", entry_id):
                self._ops.pop()
            self._ops.append(("trim", entry_id, len(path) * self.block_tokens))
        else:
            self._drop(entry_id)  # nothing is left, or someone else holds what is left to its end
        return True

    def clear(self, report: bool = True) -> None:
        """Drop every entry. Blocks that running sequences hold stay. With
        report=False the context has lost its cells already: no operation is
        listed for the entries, and those still waiting to be taken are
        withdrawn, because there is nothing left to do them to."""
        for entry_id in list(self._entries):
            self._drop(entry_id)
        if not report:
            self._ops.clear()

    # --- internals ---

    def _match(self, keys: Sequence[int], limit: int) -> list[Block]:
        """The cached blocks the keys begin with, at most `limit`."""
        path: list[Block] = []
        for key in keys[: max(limit, 0)]:
            block = self._blocks.get(key)
            if block is None or block.parent is not (path[-1] if path else None):
                break
            path.append(block)
        return path

    def _pin(self, block: Block, seq_id: Hashable) -> None:
        if block.pins == 0:
            self._pinned += 1
        block.pins += 1
        block.holders[seq_id] = None
        self._running_blocks += 1

    def _least_recently_used(self) -> Hashable:
        """The entry to take a block from: the one whose last block was used longest ago."""
        return min(self._entries, key=lambda entry_id: self._entries[entry_id][-1].stamp)

    def _coldest_entry(self) -> Hashable:
        """The entry to give up whole, for its seq id: the one whose own
        blocks, those nobody else holds, were used longest ago. What it
        shares with others stays, however cold its tail is."""

        def own(entry_id: Hashable) -> int:
            return next(block.stamp for block in self._entries[entry_id] if len(block.holders) == 1)

        return min(self._entries, key=own)

    def _drop(self, entry_id: Hashable, report: bool = True) -> None:
        path = self._entries.pop(entry_id)
        self._entry_blocks -= len(path)
        self._unhold(entry_id, path)
        if report:
            if self._ops and self._ops[-1][:2] == ("trim", entry_id):
                self._ops.pop()
            self._ops.append(("drop", entry_id))

    def _unhold(self, holder: Hashable, path: list[Block]) -> None:
        """The holder lets go of its path; blocks nobody holds leave the index."""
        for block in path:
            del block.holders[holder]
        for block in reversed(path):
            if block.holders:
                break  # and so does everything before it
            self._forget(block)

    def _forget(self, block: Block) -> None:
        del self._blocks[block.key]
        if block.parent is not None:
            block.parent.children -= 1
