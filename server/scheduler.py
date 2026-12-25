"""Step-driven scheduler for continuous batching.

Pure bookkeeping on the standard library: no model, no llama.cpp, no clock and
no randomness, so a schedule is a deterministic function of the calls made
and can be tested to the exact step. The engine loop of Phases 4-5 drives it.

Time is counted in steps. One step() plans one llama_decode() call: who
leaves the batch, who joins it, and who gets a token out of it.

    here                     llama.cpp, for the real binding
    -----------------------  --------------------------------------------------
    step                     one llama_decode(ctx, batch)
    slot, 0..max_seqs-1      a llama_seq_id; max_seqs is the context's n_seq_max
    admitting a sequence     prefill: its prompt tokens enter the batch under
                             the slot's seq id, and the logits of the last one
                             give its first output token in the same step
    advancing a sequence     its previous token enters the batch under its seq
                             id with logits requested; one token is sampled
    retiring a sequence      llama_memory_seq_rm(mem, slot, -1, -1): its KV
                             cells are dropped and the seq id can be reused,
                             unless the prefix cache keeps them (server/kv.py)
    KVBudget capacity        KV-cache cells, one per token held in context

Each step() does three things, always in this order:

1. Retire. Sequences that finished in the previous step, or were cancelled
   since, give back their slot and their KV reservation.
2. Admit. While a slot is free AND the KV budget allows, the sequence at the
   head of the FIFO queue takes the lowest free slot.
3. Advance. Every running sequence, including any admitted a moment ago,
   produces one token. One that reaches max_new_tokens becomes FINISHED.

The KV budget (KVBudget in server/kv.py) admits a sequence only if its worst
case fits. With a prefix cache behind it, a sequence whose prompt begins like
an earlier one starts with those tokens already in the context
(Seq.cached_tokens), a retired sequence's cells may be kept, and the step
reports what the cache did in StepResult.cache.

The queue can be bounded (max_waiting). A sequence submitted to a full queue
is not queued: submit() raises QueueFull, which is the rejection the caller
passes on.

Retiring first means the slot of a sequence that finished in step t is
already producing tokens for the next sequence in step t+1. A step in which
nothing advances needs no llama_decode().

Head-of-line blocking. Admission is strictly first-come-first-served and
never skips the head of the queue: if the head does not fit the KV budget,
nothing behind it is admitted either, even when a slot is free and a smaller
sequence further back would fit. That idle capacity is the price of FCFS;
letting small sequences jump ahead could starve a large one indefinitely.

Prefill. By default it is pause-the-world: a joining sequence's prompt is
decoded in its own llama_decode() calls before the shared one, so a step with
admissions costs more than one decode of wall time. The scheduler counts it
as one step either way.

With prefill_chunk=N it is chunked instead: a step carries at most N prompt
tokens, in the same llama_decode() as the running sequences' tokens. The
budget goes to the sequence whose prompt is part-way in, then to the head of
the queue, which is admitted only if at least one token of budget is left
for it. So at most one sequence is part-way through its prompt at any time,
every sequence that holds a slot is in every step's llama_decode(), and a
sequence gets its first token in the step that carries the last of its
prompt.

Not thread-safe: one thread, the engine loop, owns the scheduler.
"""

import enum
import math
from collections import deque
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field

from .kv import KVBudget


class QueueFull(Exception):
    """submit() found the wait queue full. The sequence was not queued."""


class SeqState(enum.Enum):
    WAITING = "waiting"  # queued; holds no slot and no KV
    RUNNING = "running"  # owns a slot; gets one token per step once its prompt is in
    FINISHED = "finished"  # produced its last token
    CANCELLED = "cancelled"  # abandoned before finishing


@dataclass(eq=False)
class Seq:
    """One request's generation as the scheduler sees it: sizes and progress,
    never tokens.

    Steps are numbered from 1. submitted_step is how many steps had already
    run when the sequence was queued (0 before the first step). finished_step
    is the step of its last token and stays None for a cancelled sequence.
    slot is kept after retirement as a record of where the sequence ran.

    generated is the number of steps the sequence has been advanced, one
    sampled token each. If the last of them was an end-of-turn token, that is
    one more than the completion tokens the API reports.

    prefilled is how many of its prompt tokens are in the context after the
    steps so far: all of them from its admission on, unless prefill is
    chunked. It starts at cached_tokens, the tokens the prefix cache had for
    it when it was admitted, which no step has to carry.

    block_keys are the keys of its whole token blocks, prompt first
    (prefix_cache.BlockHasher); they only matter under a budget with a
    prefix cache. The engine may append the keys of blocks that generated
    tokens complete, from the same BlockHasher that was fed the prompt. lost
    is the engine's report that the sequence's cells are gone or incomplete,
    so nothing of it may be kept.
    """

    id: Hashable
    prompt_tokens: int
    max_new_tokens: int
    block_keys: Sequence[int] = ()
    state: SeqState = field(default=SeqState.WAITING, init=False)
    slot: int | None = field(default=None, init=False)
    generated: int = field(default=0, init=False)
    prefilled: int = field(default=0, init=False)
    cached_tokens: int = field(default=0, init=False)
    lost: bool = field(default=False, init=False)
    submitted_step: int | None = field(default=None, init=False)
    admitted_step: int | None = field(default=None, init=False)
    finished_step: int | None = field(default=None, init=False)
    retired_step: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0:
            raise ValueError(f"prompt_tokens must be >= 0, got {self.prompt_tokens}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")


@dataclass(frozen=True)
class StepResult:
    """What one step did, as (sequence id, slot) pairs. `retired` and
    `advanced` are in slot order, `admitted` in queue order.

    `advanced` is every sequence that gets a token from this step's
    llama_decode(): those also in `admitted` by decoding their prompt, the
    rest by decoding their previous token. `finished` lists the ids that
    reached max_new_tokens in this step.

    `prefilled` is empty unless prefill is chunked. Then it is (sequence id,
    slot, prompt tokens) for each sequence whose prompt tokens this step's
    llama_decode() carries, oldest first, and a sequence is in `advanced`
    only from the step that carries the last of its prompt.

    `cache` is what the prefix cache did in this step, in order, for the
    engine to do to the context before the step's llama_decode(): see
    server/prefix_cache.py. Empty without a cache."""

    step: int
    retired: tuple[tuple[Hashable, int], ...]
    admitted: tuple[tuple[Hashable, int], ...]
    advanced: tuple[tuple[Hashable, int], ...]
    finished: tuple[Hashable, ...]
    prefilled: tuple[tuple[Hashable, int, int], ...] = ()
    cache: tuple[tuple, ...] = ()


def _advance(seq: Seq, step: int) -> bool:
    """Give a running sequence one token. True if it was its last."""
    seq.generated += 1
    if seq.generated < seq.max_new_tokens:
        return False
    seq.state = SeqState.FINISHED
    seq.finished_step = step
    return True


class Scheduler:
    """Continuous batching: a FIFO queue in front of max_seqs slots, with
    sequences admitted and retired at every step. See the module docstring
    for the step order and the mapping to llama.cpp.

    With static=True, admission waits until no slot is held and then takes a
    whole batch, which makes the same loop do static batching: who is
    admitted and who advances at each step is run_static_batching()'s. The
    one difference is that a finished sequence gives its slot back at the
    next step instead of when its batch ends; nothing can use the slot
    before then either way.

    prefill_chunk is the most prompt tokens one step may carry; 0 means a
    prompt is decoded whole in the step that admits its sequence. See
    "Prefill" in the module docstring. Not available with static=True.

    max_waiting is the most sequences the queue may hold; None is no bound.
    Sequences submitted between two steps all wait for the next one, so the
    bound has to leave room for a burst: BatchedEngine adds max_seqs to its own.
    `rejected` counts the submissions the bound turned away."""

    def __init__(
        self,
        max_seqs: int,
        budget: KVBudget | None = None,
        static: bool = False,
        prefill_chunk: int = 0,
        max_waiting: int | None = None,
    ) -> None:
        if max_seqs < 1:
            raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")
        if prefill_chunk < 0:
            raise ValueError(f"prefill_chunk must be >= 0, got {prefill_chunk}")
        if static and prefill_chunk:
            raise ValueError("static batching has no chunked prefill")
        if max_waiting is not None and max_waiting < 1:
            raise ValueError(f"max_waiting must be >= 1, got {max_waiting}")
        self.max_seqs = max_seqs
        self.static = static
        self.prefill_chunk = prefill_chunk
        self.max_waiting = max_waiting
        self.budget = budget if budget is not None else KVBudget(math.inf)
        cache = self.budget.cache
        if cache is not None and cache.seq_ids is not None and cache.seq_ids < max_seqs:
            raise ValueError(f"the prefix cache has {cache.seq_ids} seq ids, fewer than max_seqs={max_seqs}")
        self.rejected = 0
        self.step_count = 0
        self._queue: deque[Seq] = deque()
        self._slots: list[Seq | None] = [None] * max_seqs
        self._tracked: dict[Hashable, Seq] = {}  # waiting, or holding a slot
        self._joining: Seq | None = None  # chunked prefill: the sequence whose prompt is part-way in

    @property
    def waiting(self) -> tuple[Seq, ...]:
        """Queued sequences, head first."""
        return tuple(self._queue)

    @property
    def running(self) -> tuple[Seq, ...]:
        """Sequences that will be in the next step's llama_decode(), in slot
        order. Each gets a token from it, except one whose prompt is still
        part-way in."""
        return tuple(s for s in self._slots if s is not None and s.state is SeqState.RUNNING)

    @property
    def free_slots(self) -> int:
        """Slots holding nothing. A finished or cancelled sequence keeps its
        slot until the next step retires it."""
        return self._slots.count(None)

    @property
    def idle(self) -> bool:
        """Nothing queued and no slot held: step() would do nothing."""
        return not self._tracked

    def submit(self, seq: Seq) -> Seq:
        """Queue a new sequence. It can be admitted from the next step on.

        Raises ValueError for a sequence that could never be queued (a
        duplicate, or larger than the whole budget) and QueueFull when the
        queue is at max_waiting; either way the sequence is left untouched."""
        if seq.submitted_step is not None:
            raise ValueError(f"sequence {seq.id!r} has already been submitted")
        if seq.id in self._tracked:
            raise ValueError(f"sequence id {seq.id!r} is already in the scheduler")
        if not self.budget.can_ever_admit(seq):
            raise ValueError(
                f"sequence {seq.id!r} needs {seq.prompt_tokens + seq.max_new_tokens} tokens of KV cache "
                f"but the budget is {self.budget.capacity}: it could never be admitted"
            )
        self.budget.check(seq)
        if self.max_waiting is not None and len(self._queue) >= self.max_waiting:
            self.rejected += 1
            raise QueueFull(f"{len(self._queue)} sequences are waiting already (max_waiting={self.max_waiting})")
        seq.submitted_step = self.step_count
        self._tracked[seq.id] = seq
        self._queue.append(seq)
        return seq

    def cancel(self, seq_id: Hashable, lost: bool = False) -> bool:
        """Abandon a sequence. A waiting one leaves the queue at once; a
        running one stops advancing and gives up its slot at the next step.
        False if there was nothing to cancel: it had already finished, been
        cancelled or retired, or was never submitted.

        lost=True is the engine's report that the context does not hold what
        the steps so far planned for the sequence: llama.cpp refused its
        batch, or its prefill was cut short. The prefix cache then keeps
        nothing of it. That also holds for a sequence that had already
        finished, for which the return value is still False."""
        seq = self._tracked.get(seq_id)
        if seq is None:
            return False
        if lost and seq.state is not SeqState.WAITING:
            seq.lost = True
        if seq.state in (SeqState.FINISHED, SeqState.CANCELLED):
            return False
        if seq.state is SeqState.WAITING:
            self._queue.remove(seq)
            del self._tracked[seq_id]
        seq.state = SeqState.CANCELLED
        return True

    def finish(self, seq_id: Hashable) -> bool:
        """The engine's report that a sequence ended on its own in the step
        just run (end-of-turn token or a stop sequence), before
        max_new_tokens. It gives up its slot at the next step. False if it
        had already finished or been cancelled.

        Raises KeyError for an id the scheduler does not hold and ValueError
        for a sequence still waiting; either means a bug in the caller."""
        seq = self._tracked[seq_id]
        if seq.state is SeqState.WAITING:
            raise ValueError(f"sequence {seq_id!r} has not been admitted, so it cannot finish")
        if seq.state is not SeqState.RUNNING:
            return False
        seq.state = SeqState.FINISHED
        seq.finished_step = self.step_count
        return True

    def context_lost(self) -> None:
        """The engine's report that it has emptied the context. Every
        sequence holding a slot is cancelled as lost, and the prefix cache
        forgets what it had retained."""
        for seq in self._slots:
            if seq is not None:
                self.cancel(seq.id, lost=True)
        self.budget.forget()

    def step(self) -> StepResult:
        """Retire, admit, advance. See the module docstring."""
        self.step_count += 1
        step = self.step_count

        retired = []
        retiring = []
        for slot, seq in enumerate(self._slots):
            if seq is not None and seq.state is not SeqState.RUNNING:
                seq.retired_step = step
                self._slots[slot] = None
                del self._tracked[seq.id]
                retiring.append(seq)
                retired.append((seq.id, slot))
                if seq is self._joining:
                    self._joining = None
        # Lost sequences let go first: an intact one that retires beside them is then kept if it can be.
        for seq in sorted(retiring, key=lambda seq: not seq.lost):
            self.budget.release(seq, retain=not seq.lost)

        chunked = self.prefill_chunk > 0
        room = self.prefill_chunk  # prompt tokens this step can still carry
        prefilled = []

        def prefill(seq: Seq) -> None:
            nonlocal room
            tokens = min(seq.prompt_tokens - seq.prefilled, room)
            seq.prefilled += tokens
            room -= tokens
            if tokens:
                prefilled.append((seq.id, seq.slot, tokens))
            self._joining = seq if seq.prefilled < seq.prompt_tokens else None

        if self._joining is not None:
            prefill(self._joining)

        admitted = []
        batch_open = not self.static or all(seq is None for seq in self._slots)
        while batch_open and self._queue and None in self._slots and (room or not chunked):
            head = self._queue[0]
            if not self.budget.can_admit(head):
                break  # head-of-line blocking: nothing behind the head may jump it
            self._queue.popleft()
            slot = self._slots.index(None)
            head.state = SeqState.RUNNING
            head.slot = slot
            head.admitted_step = step
            self._slots[slot] = head
            head.cached_tokens = head.prefilled = self.budget.admit(head)
            admitted.append((head.id, slot))
            if chunked:
                prefill(head)
            else:
                head.prefilled = head.prompt_tokens

        advanced = []
        finished = []
        for slot, seq in enumerate(self._slots):
            if seq is None:
                continue
            if seq is not self._joining:
                advanced.append((seq.id, slot))
                if _advance(seq, step):
                    finished.append(seq.id)
            self.budget.charge(seq)

        return StepResult(
            step,
            tuple(retired),
            tuple(admitted),
            tuple(advanced),
            tuple(finished),
            tuple(prefilled),
            self.budget.take_ops(),
        )

    def run(self) -> list[StepResult]:
        """Step until idle and return every step taken. For simulation; a
        server calls step() from its engine loop instead."""
        results = []
        while not self.idle:
            result = self.step()
            if not (result.retired or result.admitted or result.advanced or result.prefilled):
                raise RuntimeError(f"scheduler is stuck at step {result.step}: work is pending but nothing can move")
            results.append(result)
        return results


def run_static_batching(sequences: Iterable[Seq], batch_size: int) -> list[StepResult]:
    """Reference to compare continuous batching against.

    Takes up to batch_size sequences in FIFO order, steps them until ALL have
    finished, and only then retires the whole batch and admits the next. A
    sequence that finishes early keeps its slot, idle, until the longest in
    its batch is done, and the sequences queued behind wait for that too.

    Same step accounting as Scheduler. No KV budget and no cancellation; every
    sequence is taken as queued before the first step and runs to its
    max_new_tokens.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    queue = deque(sequences)
    for seq in queue:
        if seq.submitted_step is not None:
            raise ValueError(f"sequence {seq.id!r} has already been submitted")
        seq.submitted_step = 0

    results = []
    batch: list[Seq] = []
    step = 0
    while queue or batch:
        step += 1

        retired = []
        if batch and all(seq.state is SeqState.FINISHED for seq in batch):
            for seq in batch:
                seq.retired_step = step
                retired.append((seq.id, seq.slot))
            batch = []

        admitted = []
        if not batch:
            while queue and len(batch) < batch_size:
                seq = queue.popleft()
                seq.state = SeqState.RUNNING
                seq.slot = len(batch)
                seq.admitted_step = step
                batch.append(seq)
                admitted.append((seq.id, seq.slot))

        advanced = []
        finished = []
        for seq in batch:
            if seq.state is SeqState.RUNNING:
                advanced.append((seq.id, seq.slot))
                if _advance(seq, step):
                    finished.append(seq.id)

        results.append(StepResult(step, tuple(retired), tuple(admitted), tuple(advanced), tuple(finished)))
    return results
