"""The engine with the prefix cache, and the real BatchedLlama, over a stand-in for llama.cpp's memory.

tests/test_prefix_engine.py replaces BatchedLlama by a toy whose share() and move() happen at once and
which shows a wrong cell only through the reply. Here BatchedLlama itself runs (its positions, share,
trim, move, clear and the failure path of decode) on a fake llama_cpp module that keeps the KV cache the
way docs/phase6-design.md measured it: with a stream per sequence, seq_cp records the cells at once and
copies the data at the start of the next llama_decode(), in the order asked; in the shared buffer a
cell carries the set of seq ids that hold it. Every cell remembers the tokens it was computed from, so
every decode checks that the sequence attends to exactly its own tokens, 0 to p-1.

The harness is the cold review's (docs/phase6-design.md, "Cold review of the engine"), which wrote it to
look for wrong or stale cells and found none.
"""

import asyncio
import logging
import random
import struct
import zlib

import numpy as np
import pytest

from server.config import Config
from server.engine import BatchedEngine, BatchedLlama, GenParams
from server.kv import MIB
from server.prefix_cache import block_hashes
from server.scheduler import QueueFull

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


EOG = 0
BLOCK = 4
REQUEST_CTX = 64
PART = 6  # N_BATCH for these tests: prompts go in over several llama_decode() calls


def model_next(prefix: tuple) -> int:
    """The fake model: the token that follows a history, sometimes the end of the turn."""
    h = zlib.crc32(struct.pack(f"<{len(prefix)}q", *prefix))
    return EOG if len(prefix) > 6 and h % 13 == 0 else 1 + h % 96


class Injected(Exception):
    pass


class FakeBatch:
    def __init__(self, n):
        self.n_tokens = 0
        self.token = [0] * n
        self.pos = [0] * n
        self.n_seq_id = [0] * n
        self.seq_id = [[0] for _ in range(n)]
        self.logits = [False] * n


class FakeLib:
    """What BatchedLlama calls of llama_cpp once a context is loaded."""

    LLAMA_DEFAULT_SEED = 0

    def __init__(self, n_seq_max, n_ctx, unified):
        self.unified = unified
        if unified:
            self.cells = [[None, set(), None] for _ in range(n_ctx)]  # position, seq ids, (token, history)
        else:
            cells = n_ctx // n_seq_max
            self.meta = [[None] * cells for _ in range(n_seq_max)]  # the position each cell of a stream holds
            self.data = [[None] * cells for _ in range(n_seq_max)]
            self.pending = []  # stream copies asked for and not yet performed
        self.violations = []
        self.rows = {}
        self.decodes = 0
        self.before_decode = lambda entries: None  # may return a status to refuse with
        self.check_cell = lambda seq, pos, token, history: None
        self.armed = {}  # function -> "raise" or "false", for its next call
        self.log = []

    def _fault(self, name):
        kind = self.armed.pop(name, None)
        if kind == "raise":
            self.log.append(("fault", name))
            raise Injected(name)
        return kind

    def llama_memory_seq_rm(self, memory, seq, p0, p1):
        if self._fault("seq_rm") == "false" and p0 > 0:
            return False
        lo, hi = max(p0, 0), float("inf") if p1 < 0 else p1
        if self.unified:
            for cell in self.cells:
                if seq in cell[1] and lo <= cell[0] < hi:
                    cell[1].discard(seq)
                    if not cell[1]:
                        cell[0] = None
        else:
            meta = self.meta[seq]
            for i, pos in enumerate(meta):
                if pos is not None and lo <= pos < hi:
                    meta[i] = None
        return True

    def llama_memory_seq_cp(self, memory, src, dst, p0, p1):
        self._fault("seq_cp")
        self.log.append(("cp", src, dst))
        if self.unified:
            lo, hi = max(p0, 0), float("inf") if p1 < 0 else p1
            for cell in self.cells:
                if src in cell[1] and lo <= cell[0] < hi:
                    cell[1].add(dst)
        else:
            assert src != dst and p0 <= 0 and p1 < 0, "seq_cp() is only supported for full KV buffers"
            self.meta[dst] = list(self.meta[src])
            self.pending.append((src, dst))

    def _copied(self, data):
        for src, dst in self.pending:
            data[dst] = list(data[src])
        return data

    def view(self, seq) -> dict:
        """Position -> data of the cells the seq id holds, as the next llama_decode() will see them."""
        if self.unified:
            out = {}
            for cell in self.cells:
                if seq in cell[1]:
                    out[("twice", cell[0], id(cell)) if cell[0] in out else cell[0]] = cell[2]
            return out
        data = self._copied([list(stream) for stream in self.data]) if self.pending else self.data
        return {pos: data[seq][i] for i, pos in enumerate(self.meta[seq]) if pos is not None}

    def tokens_held(self, seq) -> tuple[list, str | None]:
        """The tokens under the seq id in position order, and what is wrong with its cells, if anything."""
        view = self.view(seq)
        tokens = []
        for at, pos in enumerate(sorted(view, key=lambda p: (isinstance(p, tuple), p))):
            if pos != at:
                return tokens, f"seq id {seq}: its positions are not 0..n-1"
            cell = view[pos]
            if cell is None or cell[1] != tuple(tokens):
                return tokens, f"seq id {seq}: the cell at {pos} was computed from other tokens, or holds nothing"
            tokens.append(cell[0])
        return tokens, None

    def cells_in_use(self) -> int:
        if self.unified:
            return sum(1 for cell in self.cells if cell[1])
        return sum(1 for meta in self.meta for pos in meta if pos is not None)

    def llama_decode(self, ctx, batch):
        self.decodes += 1
        entries = [(batch.seq_id[i][0], batch.pos[i], batch.token[i], batch.logits[i]) for i in range(batch.n_tokens)]
        refuse = self.before_decode(entries)
        if refuse == -1:
            return -1  # refused before the queued copies are performed
        per_seq: dict[int, list] = {}
        for i, (seq, pos, token, want) in enumerate(entries):
            per_seq.setdefault(seq, []).append((i, pos, token, want))
        for seq, items in per_seq.items():  # llama.cpp checks that a batch continues what the memory holds
            held = [pos for pos in (self.view(seq) if self.unified else self.meta[seq]) if isinstance(pos, int)]
            first = items[0][1]
            if (held and first != max(held) + 1) or [pos for _, pos, _, _ in items] != list(range(first, first + len(items))):
                self.log.append(("positions refused", seq))
                return -1
        if not self.unified:
            self._copied(self.data)
            self.pending = []
        if refuse == 1:
            return 1
        if self.unified:
            if sum(1 for cell in self.cells if not cell[1]) < len(entries):
                return 1
        elif any(self.meta[seq].count(None) < len(items) for seq, items in per_seq.items()):
            return 1
        self.rows = {}
        for seq, items in per_seq.items():
            tokens, problem = self.tokens_held(seq)
            if problem:
                self.violations.append(f"decode {self.decodes} over bad cells: {problem}")
                return 1
            if items[0][1] != len(tokens):
                self.violations.append(f"decode {self.decodes}: seq id {seq} is fed position {items[0][1]} but holds {len(tokens)} cells")
            for i, pos, token, want in items:
                problem = self.check_cell(seq, pos, token, tuple(tokens))
                if problem:
                    self.violations.append(f"decode {self.decodes}: {problem}")
                cell = (token, tuple(tokens))
                if self.unified:
                    free = next(c for c in self.cells if not c[1])
                    free[0], free[1], free[2] = pos, {seq}, cell
                else:
                    at = self.meta[seq].index(None)
                    self.meta[seq][at], self.data[seq][at] = pos, cell
                tokens.append(token)
                if want:
                    self.rows[i] = model_next(tuple(tokens))
        return 0

    def llama_get_logits_ith(self, ctx, i):
        return np.array([self.rows[i]], dtype=np.int64)

    def llama_sampler_chain_default_params(self):
        return None

    def llama_sampler_chain_init(self, params):
        return object()

    def llama_sampler_init_greedy(self):
        return None

    def llama_sampler_chain_add(self, chain, sampler):
        pass

    def llama_sampler_free(self, sampler):
        pass

    def llama_sampler_sample(self, sampler, ctx, row):
        self._fault("sample")
        return self.rows[row]

    def llama_vocab_is_eog(self, vocab, token):
        return token == EOG


class FakeBatchedLlama(BatchedLlama):
    """BatchedLlama as it is, loaded with FakeLib instead of a model."""

    def __init__(self, slots, entries, unified, n_batch):
        n_seq_max = slots + entries + 1
        streams = n_seq_max - (1 if unified else 0)
        config = Config(n_ctx=REQUEST_CTX * streams)
        super().__init__(config, n_seq_max, kv_unified=unified, n_batch=n_batch, request_ctx=REQUEST_CTX)

    def load(self):
        self._lib = FakeLib(self.n_seq_max, self._config.n_ctx, self.kv_unified)
        self._as_array = lambda row, shape: row
        self._ctx = self._memory = self._vocab = object()
        self._n_vocab = 1
        self._batch = FakeBatch(self.n_batch)
        self.n_ctx = self._config.n_ctx
        self.n_ctx_seq = self.n_ctx if self.kv_unified else self.n_ctx // self.n_seq_max
        self.kv_bytes_per_token = MIB

    def close(self):
        pass

    def tokenize(self, messages):
        return list(messages)

    def piece(self, token, special=False):
        return f"{token} ".encode()


def truth(generation, n) -> list:
    """The first n tokens of what the request holds when it runs alone: its prompt, then the model's tokens."""
    while len(generation.truth) < n:
        generation.truth.append(model_next(tuple(generation.truth)))
    return generation.truth


def books(engine, llm) -> list[str]:
    """Where the context, BatchedLlama's positions, the engine's table and the cache's books disagree."""
    cache, lib, out = engine._cache, llm._lib, []
    if set(engine._kept) != set(cache.entries):
        out.append("the engine's entries are not the cache's")
    for entry, path in cache.entries.items():
        seq_id = engine._kept.get(entry)
        if seq_id is None:
            continue
        tokens, problem = lib.tokens_held(seq_id)
        if problem:
            out.append(f"entry: {problem}")
        if len(tokens) != len(path) * BLOCK or llm._n_past[seq_id] != len(tokens):
            out.append(f"entry at seq id {seq_id} holds {len(tokens)} cells, BatchedLlama says {llm._n_past[seq_id]}, the cache {len(path) * BLOCK}")
        elif block_hashes(tokens, BLOCK) != [block.key for block in path]:
            out.append(f"entry at seq id {seq_id}: its cells are not the tokens its keys name")
        if tokens != truth(entry, len(tokens))[: len(tokens)]:
            out.append(f"entry at seq id {seq_id}: its cells are not its request's tokens")
    for generation, path in cache.running.items():
        seq = generation.seq
        if seq.lost:
            continue
        if generation.seq_id is None:
            out.append("a running sequence of the cache has no seq id")
            continue
        tokens, problem = lib.tokens_held(generation.seq_id)
        planned = seq.prefilled + max(seq.generated - 1, 0)
        if problem:
            out.append(f"running: {problem}")
        if len(tokens) != planned or llm._n_past[generation.seq_id] != len(tokens):
            out.append(f"running at seq id {generation.seq_id} holds {len(tokens)} cells, the plan says {planned}")
        if block_hashes(tokens[: len(path) * BLOCK], BLOCK) != [block.key for block in path]:
            out.append(f"running at seq id {generation.seq_id}: its indexed blocks are not in its cells")
        if tokens != truth(generation, len(tokens))[: len(tokens)]:
            out.append(f"running at seq id {generation.seq_id}: its cells are not its tokens")
    if [generation.seq_id for generation in engine._seqs] != list(range(len(engine._seqs))):
        out.append("the running requests do not hold the seq ids 0..n-1")
    in_use = set(engine._kept.values()) | set(range(len(engine._seqs)))
    if len(in_use) != len(engine._kept) + len(engine._seqs):
        out.append("two holders are on one seq id")
    for seq_id in range(llm.n_seq_max):
        if seq_id not in in_use and (lib.view(seq_id) or llm._n_past[seq_id]):
            out.append(f"seq id {seq_id} is nobody's but holds cells")
    budget = engine._scheduler.budget
    if lib.cells_in_use() > budget.used + budget.cached or budget.used + budget.cached > budget.capacity:
        out.append(f"{lib.cells_in_use()} cells in use, the budget says {budget.used} + {budget.cached} of {budget.capacity}")
    return out


class Work:
    """A seeded workload: prompts that begin alike, continue replies and repeat, cancellations between and
    during decodes, arrivals during decodes, and faults: llama_decode() refusing a batch before or after
    the queued copies, exceptions from seq_cp, seq_rm and the sampler, seq_rm returning false."""

    def __init__(self, seed, unified, chunk, slots, entries, budget, faults):
        self.rng = random.Random(seed)
        self.faults = faults
        self.llm = FakeBatchedLlama(slots, entries, unified, n_batch=max(PART, chunk + slots))
        self.engine = BatchedEngine(
            self.llm, "fake", REQUEST_CTX, manual=True, prefill_chunk=chunk, max_seqs=slots, prefix_cache=True,
            block_tokens=BLOCK, kv_budget_mb=budget, max_waiting=2 * slots,
        )  # fmt: skip
        self.engine.load()
        self.lib = self.llm._lib
        self.lib.check_cell = self.check_cell
        self.systems = [self.fresh(self.rng.randint(5, 14)) for _ in range(3)]
        self.requests = []
        self.done = []
        self.counts = dict.fromkeys(("refused", "raised", "cancelled in a decode", "arrived in a decode", "copies left queued"), 0)

    def check_cell(self, seq, pos, token, history):
        seqs = self.engine._seqs
        if seq >= len(seqs) or seqs[seq].seq_id != seq:
            return f"seq id {seq} is decoded but no running request holds it"
        want = truth(seqs[seq], pos + 1)
        if list(history) != want[:pos]:
            return f"wrong cells under seq id {seq}: {list(history)[:12]} where the request's tokens are {want[:pos][:12]}"
        if token != want[pos]:
            return f"seq id {seq} is fed {token} at {pos}, its token there is {want[pos]}"

    def fresh(self, n):
        return [self.rng.randint(1, 96) for _ in range(n)]

    def prompt(self):
        kind = self.rng.random()
        if kind < 0.45:
            return self.rng.choice(self.systems) + self.fresh(self.rng.randint(1, 9))
        if kind < 0.75 and self.done:
            prompt, reply = self.rng.choice(self.done)
            return prompt + reply + self.fresh(self.rng.randint(1, 5))
        if kind < 0.85 and self.done:
            return list(self.rng.choice(self.done)[0])
        if kind < 0.9 and self.requests:  # the beginning of something that may still be running
            other = self.rng.choice(self.requests)
            return list(other.truth[: self.rng.randint(1, len(other.truth))]) + self.fresh(self.rng.randint(0, 3))
        return self.fresh(self.rng.randint(1, 20))

    def start(self):
        prompt, max_new = self.prompt(), self.rng.randint(1, 12)
        if len(prompt) + max_new > self.engine.n_ctx:
            return
        stop = [f"{self.rng.randint(1, 96)} "] if self.rng.random() < 0.1 else []
        try:
            generation = self.engine.start(prompt, GenParams(max_tokens=max_new, temperature=0.0, stop=stop))
        except QueueFull:
            return
        generation.truth = list(prompt)
        generation.max_new = max_new
        self.requests.append(generation)

    def live(self):
        return [generation for generation in self.requests if not generation.finished.done()]

    async def step(self) -> list[str]:
        rng, lib = self.rng, self.lib
        for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
            self.start()
        if self.live() and rng.random() < 0.15:
            rng.choice(self.live()).cancel()
        during: dict[int, list] = {}  # the tick's n-th llama_decode() -> what happens as it starts
        event = rng.random() if self.faults else 1.0
        if event < 0.06:
            during[rng.randint(1, 3)] = [("refuse", 1 if rng.random() < 0.7 else -1)]
        elif event < 0.09:
            lib.armed["sample"] = "raise"
        elif event < 0.11:
            lib.armed["seq_cp"] = "raise"
        elif event < 0.13:
            lib.armed["seq_rm"] = rng.choice(("raise", "false"))
        if rng.random() < 0.25:
            during.setdefault(rng.randint(1, 4), []).append(("cancel", None))
        if rng.random() < 0.15:
            during.setdefault(rng.randint(1, 4), []).append(("arrive", None))
        first = lib.decodes

        def before_decode(entries):
            status = None
            for what, arg in during.get(lib.decodes - first, ()):
                if what == "refuse":
                    self.counts["refused"] += 1
                    status = arg
                elif what == "cancel" and self.live():
                    rng.choice(self.live()).cancel()
                    self.counts["cancelled in a decode"] += 1
                elif what == "arrive":
                    self.start()
                    self.counts["arrived in a decode"] += 1
            return status

        lib.before_decode = before_decode
        seen = len(lib.log)
        self.engine.tick()
        lib.before_decode = lambda entries: None
        lib.armed.clear()
        self.counts["raised"] += sum(1 for entry in lib.log[seen:] if entry[0] == "fault")
        self.counts["copies left queued"] += bool(not lib.unified and lib.pending)
        for _ in range(3):
            await asyncio.sleep(0)
        problems = list(lib.violations) + books(self.engine, self.llm)
        problems += [f"llama.cpp would refuse the positions of seq id {entry[1]}" for entry in lib.log[seen:] if entry[0] == "positions refused"]
        for generation in self.requests:
            if generation.finished.done() and not hasattr(generation, "outcome"):
                problems += await self.outcome(generation)
        return problems

    async def outcome(self, generation) -> list[str]:
        """Read a request that has left the engine: what it generated must be what it generates alone."""
        generation.outcome = "error"
        text, result = [], None
        try:
            async for event in generation.events():
                if event[0] == "delta":
                    text.append(event[1])
                else:
                    result = event[1]
        except Exception:
            return []
        joined = "".join(text)
        whole = joined[: joined.rfind(" ") + 1]  # a stop sequence may cut into the last token's text
        tokens = [int(token) for token in whole.split()]
        prompt = len(generation.prompt)
        alone = truth(generation, prompt + len(tokens) + 1)
        if tokens != alone[prompt : prompt + len(tokens)] or not f"{alone[prompt + len(tokens)]} ".startswith(joined[len(whole) :]):
            return [f"a reply differs from the request alone: {joined!r} against {alone[prompt:]}"]
        if result is None:
            generation.outcome = "cancelled"
            return []
        generation.outcome = "hit" if result.cached_tokens else "miss"
        if not generation.params.stop and EOG not in alone[: prompt + len(tokens)]:
            full = truth(generation, prompt + generation.max_new)[prompt : prompt + generation.max_new]
            full = full[: full.index(EOG)] if EOG in full else full
            if tokens != full:
                return [f"a reply is not all the request generates alone: {tokens} against {full}"]
            self.done.append((list(generation.prompt), tokens))
        return []


async def run(seed, unified, chunk, faults) -> Work:
    rng = random.Random(7000 + seed)
    slots, entries = rng.randint(1, 4), rng.randint(1, 3)
    work = Work(seed, unified, chunk, slots, entries, rng.choice((None, None, 60, 120)), faults)
    where = f"seed {seed}, unified {unified}, chunk {chunk}, {slots} slots, {entries} entries"
    for tick in range(220):
        problems = await work.step()
        assert not problems, f"{where}, tick {tick}: {problems[:4]}"
    work.faults = False
    for tick in range(480):  # nothing new and no faults: what is there finishes
        if not work.live():
            break
        work.engine.tick()
        for _ in range(3):
            await asyncio.sleep(0)
        problems = list(work.lib.violations) + books(work.engine, work.llm)
        assert not problems, f"{where}, draining: {problems[:4]}"
    assert not work.live(), f"{where}: {len(work.live())} requests never finished"
    return work


@pytest.fixture
def engine_errors(monkeypatch):
    monkeypatch.setattr("server.engine.N_BATCH", PART)
    errors = []
    handler = logging.Handler(logging.ERROR)
    handler.emit = errors.append
    logger = logging.getLogger("slm.engine")
    logger.addHandler(handler)
    monkeypatch.setattr(logger, "propagate", False)
    yield errors
    logger.removeHandler(handler)


@pytest.mark.parametrize("unified", [False, True])
@pytest.mark.parametrize("chunk", [0, 3, 5])
async def test_no_decode_ever_runs_over_cells_that_are_not_the_requests_own_tokens(engine_errors, unified, chunk):
    counts: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    copies = 0
    for seed in range(25):
        work = await run(seed, unified, chunk, faults=True)
        for name, n in work.counts.items():
            counts[name] = counts.get(name, 0) + n
        for generation in work.requests:
            outcome = getattr(generation, "outcome", "unread")
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        copies += sum(1 for entry in work.lib.log if entry[0] == "cp")
    # The workloads did what they are for.
    assert outcomes["hit"] > 150 and outcomes["miss"] > 150 and outcomes["cancelled"] > 300 and outcomes["error"] > 100
    assert counts["refused"] > 50 and counts["raised"] > 50
    assert counts["cancelled in a decode"] > 100 and counts["arrived in a decode"] > 100
    assert copies > 1000
    assert unified or not chunk or counts["copies left queued"]  # a tick that ended with stream copies not yet performed


@pytest.mark.parametrize("unified", [False, True])
async def test_without_faults_the_engine_never_fails_a_step(engine_errors, unified):
    for chunk in (0, 5):
        for seed in range(100, 110):
            await run(seed, unified, chunk, faults=False)
    assert not engine_errors


async def test_a_request_without_prompt_tokens_is_refused_and_costs_nobody_else_a_step(engine_errors):
    # Not reachable through the API, whose chat template always gives tokens. It used to fail the whole step.
    llm = FakeBatchedLlama(2, 1, False, n_batch=PART)
    engine = BatchedEngine(llm, "fake", REQUEST_CTX, manual=True, max_seqs=2, prefix_cache=True, block_tokens=BLOCK)
    engine.load()
    running = engine.start([5, 6, 7], GenParams(max_tokens=4, temperature=0.0))
    engine.tick()
    empty = engine.start([], GenParams(max_tokens=4, temperature=0.0))
    for _ in range(6):
        engine.tick()
        await asyncio.sleep(0)
    with pytest.raises(ValueError, match="no prompt tokens"):
        async for _ in empty.events():
            pass
    events = [event async for event in running.events()]
    assert events[-1][1].completion_tokens == 4 and not engine_errors
