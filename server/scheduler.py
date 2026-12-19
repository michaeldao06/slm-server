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
                             cells are dropped and the seq id can be reused
    KVBudget capacity        KV-cache cells, one per token held in context

Each step() does three things, always in this order:

1. Retire. Sequences that finished in the previous step, or were cancelled
   since, give back their slot and their KV reservation.
2. Admit. While a slot is free AND the KV budget allows, the sequence at the
   head of the FIFO queue takes the lowest free slot.
3. Advance. Every running sequence, including any admitted a moment ago,
   produces one token. One that reaches max_new_tokens becomes FINISHED.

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
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field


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

    prefilled is how many of its prompt tokens the steps so far have carried:
    all of them from its admission on, unless prefill is chunked.
    """

    id: Hashable
    prompt_tokens: int
    max_new_tokens: int
    state: SeqState = field(default=SeqState.WAITING, init=False)
    slot: int | None = field(default=None, init=False)
    generated: int = field(default=0, init=False)
    prefilled: int = field(default=0, init=False)
    submitted_step: int | None = field(default=None, init=False)
    admitted_step: int | None = field(default=None, init=False)
    finished_step: int | None = field(default=None, init=False)
    retired_step: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0:
            raise ValueError(f"prompt_tokens must be >= 0, got {self.prompt_tokens}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")


class KVBudget:
    """How many tokens of KV cache the admitted sequences may hold between
    them, and what each one is charged.

    "worst_case": a sequence reserves prompt_tokens + max_new_tokens when it
    is admitted, the most it can ever hold. Admission is conservative and the
    total can never pass the capacity.

    "current": a sequence is charged what it holds right now, prompt_tokens +
    generated. More sequences get in, but each keeps growing after admission,
    so the total can pass the capacity. Nothing here prevents that: peak_used
    records it, and what the engine does about it is Phase 6's decision. In
    llama.cpp, running out of cells is llama_decode() returning 1 ("could not
    find a KV slot for the batch").

    A sampled token is counted as held at once, though llama.cpp only gives
    it a cell when it is decoded, in the sequence's next step. So a running
    sequence's charge is the cells it will hold after the next
    llama_decode(), which is what an admission has to fit beside, and its
    real peak is one cell under its worst-case reservation.

    How llama.cpp shares n_ctx between sequences depends on the context's
    kv_unified setting (see llama_n_ctx_seq), so the binding has to choose a
    capacity the context can really hold.
    """

    POLICIES = ("worst_case", "current")

    def __init__(self, capacity: float, policy: str = "worst_case") -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1 token, got {capacity}")
        if policy not in self.POLICIES:
            raise ValueError(f"unknown reserve policy {policy!r} (expected one of {self.POLICIES})")
        self.capacity = capacity
        self.policy = policy
        self.used = 0
        self.peak_used = 0
        self._held: dict[Hashable, int] = {}

    def charge_for(self, seq: Seq) -> int:
        """Tokens the policy charges this sequence at its current progress."""
        if self.policy == "worst_case":
            return seq.prompt_tokens + seq.max_new_tokens
        return seq.prompt_tokens + seq.generated

    def can_ever_admit(self, seq: Seq) -> bool:
        """Whether the sequence could run to max_new_tokens alone in an empty budget."""
        return seq.prompt_tokens + seq.max_new_tokens <= self.capacity

    def can_admit(self, seq: Seq) -> bool:
        return self.used + self.charge_for(seq) <= self.capacity

    def charge(self, seq: Seq) -> None:
        """Set what the sequence holds to the policy's charge for its current progress."""
        charge = self.charge_for(seq)
        self.used += charge - self._held.get(seq.id, 0)
        self._held[seq.id] = charge
        self.peak_used = max(self.peak_used, self.used)

    def release(self, seq: Seq) -> None:
        self.used -= self._held.pop(seq.id)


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
    only from the step that carries the last of its prompt."""

    step: int
    retired: tuple[tuple[Hashable, int], ...]
    admitted: tuple[tuple[Hashable, int], ...]
    advanced: tuple[tuple[Hashable, int], ...]
    finished: tuple[Hashable, ...]
    prefilled: tuple[tuple[Hashable, int, int], ...] = ()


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
    "Prefill" in the module docstring. Not available with static=True."""

    def __init__(
        self, max_seqs: int, budget: KVBudget | None = None, static: bool = False, prefill_chunk: int = 0
    ) -> None:
        if max_seqs < 1:
            raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")
        if prefill_chunk < 0:
            raise ValueError(f"prefill_chunk must be >= 0, got {prefill_chunk}")
        if static and prefill_chunk:
            raise ValueError("static batching has no chunked prefill")
        self.max_seqs = max_seqs
        self.static = static
        self.prefill_chunk = prefill_chunk
        self.budget = budget if budget is not None else KVBudget(math.inf)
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
        """Queue a new sequence. It can be admitted from the next step on."""
        if seq.submitted_step is not None:
            raise ValueError(f"sequence {seq.id!r} has already been submitted")
        if seq.id in self._tracked:
            raise ValueError(f"sequence id {seq.id!r} is already in the scheduler")
        if not self.budget.can_ever_admit(seq):
            raise ValueError(
                f"sequence {seq.id!r} needs {seq.prompt_tokens + seq.max_new_tokens} tokens of KV cache "
                f"but the budget is {self.budget.capacity}: it could never be admitted"
            )
        seq.submitted_step = self.step_count
        self._tracked[seq.id] = seq
        self._queue.append(seq)
        return seq

    def cancel(self, seq_id: Hashable) -> bool:
        """Abandon a sequence. A waiting one leaves the queue at once; a
        running one stops advancing and gives up its slot at the next step.
        False if there was nothing to cancel: it had already finished, been
        cancelled or retired, or was never submitted."""
        seq = self._tracked.get(seq_id)
        if seq is None or seq.state in (SeqState.FINISHED, SeqState.CANCELLED):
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

    def step(self) -> StepResult:
        """Retire, admit, advance. See the module docstring."""
        self.step_count += 1
        step = self.step_count

        retired = []
        for slot, seq in enumerate(self._slots):
            if seq is not None and seq.state is not SeqState.RUNNING:
                seq.retired_step = step
                self._slots[slot] = None
                del self._tracked[seq.id]
                self.budget.release(seq)
                retired.append((seq.id, slot))
                if seq is self._joining:
                    self._joining = None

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
            self.budget.charge(head)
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

        return StepResult(step, tuple(retired), tuple(admitted), tuple(advanced), tuple(finished), tuple(prefilled))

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
