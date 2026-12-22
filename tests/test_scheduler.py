import ast
import os
import random
import subprocess
import sys
from collections import deque
from pathlib import Path

import pytest

from server import scheduler
from server.scheduler import KVBudget, QueueFull, Scheduler, Seq, SeqState, StepResult, run_static_batching

WAITING, RUNNING, FINISHED, CANCELLED = SeqState.WAITING, SeqState.RUNNING, SeqState.FINISHED, SeqState.CANCELLED


def seqs(*lengths: int) -> list[Seq]:
    """Sequences "a", "b", "c", ... with no prompt, running for the given number of tokens."""
    return [Seq("abcdefgh"[i], 0, n) for i, n in enumerate(lengths)]


def scheduler_with(sequences: list[Seq], max_seqs: int, budget: KVBudget | None = None) -> Scheduler:
    sched = Scheduler(max_seqs, budget)
    for seq in sequences:
        sched.submit(seq)
    return sched


def states(*sequences: Seq) -> list[SeqState]:
    return [s.state for s in sequences]


# --- exact schedule for [5, 3, 8] on two slots ---


def test_admit_and_retire_steps_for_5_3_8_on_two_slots():
    a, b, c = seqs(5, 3, 8)
    trace = scheduler_with([a, b, c], max_seqs=2).run()

    assert [s.admitted_step for s in (a, b, c)] == [1, 1, 4]
    assert [s.finished_step for s in (a, b, c)] == [5, 3, 11]
    assert [s.retired_step for s in (a, b, c)] == [6, 4, 12]
    assert [s.slot for s in (a, b, c)] == [0, 1, 1]
    assert [s.generated for s in (a, b, c)] == [5, 3, 8]
    assert states(a, b, c) == [FINISHED] * 3

    both = (("a", 0), ("b", 1))
    a_and_c = (("a", 0), ("c", 1))
    only_c = (("c", 1),)
    assert trace == [
        StepResult(1, retired=(), admitted=both, advanced=both, finished=()),
        StepResult(2, (), (), both, ()),
        StepResult(3, (), (), both, ("b",)),
        StepResult(4, retired=(("b", 1),), admitted=(("c", 1),), advanced=a_and_c, finished=()),
        StepResult(5, (), (), a_and_c, ("a",)),
        StepResult(6, retired=(("a", 0),), admitted=(), advanced=only_c, finished=()),
        StepResult(7, (), (), only_c, ()),
        StepResult(8, (), (), only_c, ()),
        StepResult(9, (), (), only_c, ()),
        StepResult(10, (), (), only_c, ()),
        StepResult(11, (), (), only_c, ("c",)),
        StepResult(12, retired=(("c", 1),), admitted=(), advanced=(), finished=()),
    ]


def test_a_finished_sequence_holds_its_slot_until_the_next_step():
    a, b, c = seqs(5, 3, 8)
    sched = scheduler_with([a, b, c], max_seqs=2)
    assert states(a, b, c) == [WAITING, WAITING, WAITING]
    assert sched.waiting == (a, b, c) and sched.running == () and sched.free_slots == 2

    sched.step()
    assert states(a, b, c) == [RUNNING, RUNNING, WAITING]
    assert sched.waiting == (c,) and sched.running == (a, b) and sched.free_slots == 0

    sched.step()
    sched.step()
    assert states(a, b, c) == [RUNNING, FINISHED, WAITING]
    assert sched.running == (a,) and sched.free_slots == 0
    assert b.retired_step is None

    sched.step()
    assert states(a, b, c) == [RUNNING, FINISHED, RUNNING]
    assert sched.waiting == () and sched.running == (a, c)
    assert (b.retired_step, c.admitted_step, c.slot, c.generated) == (4, 4, 1, 1)


def test_freed_slots_are_reused_lowest_first():
    a, b, c, d, e = seqs(1, 1, 5, 2, 2)
    sched = scheduler_with([a, b, c, d, e], max_seqs=3)
    sched.step()
    assert [s.slot for s in (a, b, c)] == [0, 1, 2]
    assert sched.step() == StepResult(
        2,
        retired=(("a", 0), ("b", 1)),
        admitted=(("d", 0), ("e", 1)),
        advanced=(("d", 0), ("e", 1), ("c", 2)),
        finished=(),
    )


def test_a_sequence_submitted_mid_run_joins_at_the_next_step():
    (a,) = seqs(10)
    sched = scheduler_with([a], max_seqs=2)
    sched.step()
    sched.step()
    b = sched.submit(Seq("b", 0, 3))
    assert b.submitted_step == 2
    assert sched.step().admitted == (("b", 1),)
    sched.run()
    assert (b.admitted_step, b.finished_step, b.retired_step) == (3, 5, 6)
    assert (a.finished_step, a.retired_step) == (10, 11)


def test_stepping_an_idle_scheduler_does_nothing():
    sched = Scheduler(max_seqs=2)
    assert sched.idle
    assert sched.run() == []
    assert sched.step() == StepResult(1, (), (), (), ())
    (a,) = seqs(1)
    sched.submit(a)
    assert not sched.idle
    assert a.submitted_step == 1
    assert sched.run() == [StepResult(2, (), (("a", 0),), (("a", 0),), ("a",)), StepResult(3, (("a", 0),), (), (), ())]
    assert sched.idle


# --- continuous vs. static batching ---


def test_continuous_beats_static_on_short_sequences_for_100_5_5_5():
    static = seqs(100, 5, 5, 5)
    static_trace = run_static_batching(static, batch_size=2)
    continuous = seqs(100, 5, 5, 5)
    continuous_trace = scheduler_with(continuous, max_seqs=2).run()

    # Static: the two queued short sequences wait for the 100-token one to end its batch.
    assert [s.admitted_step for s in static] == [1, 1, 101, 101]
    assert [s.finished_step for s in static] == [100, 5, 105, 105]
    assert [s.retired_step for s in static] == [101, 101, 106, 106]

    # Continuous: each takes the slot the previous short sequence just left.
    assert [s.admitted_step for s in continuous] == [1, 1, 6, 11]
    assert [s.finished_step for s in continuous] == [100, 5, 10, 15]
    assert [s.retired_step for s in continuous] == [101, 6, 11, 16]

    assert [s.slot for s in static] == [0, 1, 0, 1]
    assert [s.slot for s in continuous] == [0, 1, 1, 1]
    assert all(c.finished_step <= s.finished_step for c, s in zip(continuous, static))
    assert sum(s.finished_step for s in continuous[1:]) / 3 == 10
    assert sum(s.finished_step for s in static[1:]) / 3 == pytest.approx(71.67, abs=0.01)
    assert max(s.finished_step for s in continuous) == 100
    assert max(s.finished_step for s in static) == 105
    assert (len(continuous_trace), len(static_trace)) == (101, 106)


def test_static_batching_leaves_a_finished_slot_idle():
    a, b, c = seqs(4, 1, 1)
    trace = run_static_batching([a, b, c], batch_size=2)
    assert trace == [
        StepResult(1, (), (("a", 0), ("b", 1)), (("a", 0), ("b", 1)), ("b",)),
        StepResult(2, (), (), (("a", 0),), ()),
        StepResult(3, (), (), (("a", 0),), ()),
        StepResult(4, (), (), (("a", 0),), ("a",)),
        StepResult(5, (("a", 0), ("b", 1)), (("c", 0),), (("c", 0),), ("c",)),
        StepResult(6, (("c", 0),), (), (), ()),
    ]
    assert states(a, b, c) == [FINISHED] * 3
    assert [s.submitted_step for s in (a, b, c)] == [0, 0, 0]


@pytest.mark.parametrize("lengths", [(5, 3, 8), (100, 5, 5, 5), (1, 1, 1), (7,)])
def test_one_slot_is_sequential_under_either_policy(lengths):
    static = run_static_batching(seqs(*lengths), batch_size=1)
    continuous = scheduler_with(seqs(*lengths), max_seqs=1).run()
    assert static == continuous
    assert len(static) == sum(lengths) + 1


@pytest.mark.parametrize("slots", [1, 2, 3, 4, 8])
def test_equal_lengths_give_static_and_continuous_the_same_schedule(slots):
    static = run_static_batching(seqs(6, 6, 6, 6, 6, 6, 6), batch_size=slots)
    continuous = scheduler_with(seqs(6, 6, 6, 6, 6, 6, 6), max_seqs=slots).run()
    assert static == continuous


# --- static batching on the scheduler itself ---


def static_scheduler_with(sequences: list[Seq], max_seqs: int) -> Scheduler:
    sched = Scheduler(max_seqs, static=True)
    for seq in sequences:
        sched.submit(seq)
    return sched


@pytest.mark.parametrize(
    "lengths, slots",
    [((5, 3, 8), 2), ((100, 5, 5, 5), 2), ((4, 1, 1), 2), ((2, 9, 3, 1, 7, 7, 2), 3), ((6, 6, 6, 6, 6), 2), ((3,), 4)],
)
def test_static_flag_admits_and_advances_exactly_like_the_static_reference(lengths, slots):
    reference = run_static_batching(seqs(*lengths), batch_size=slots)
    sequences = seqs(*lengths)
    trace = static_scheduler_with(sequences, slots).run()
    assert [(r.step, r.admitted, r.advanced, r.finished) for r in trace] == [
        (r.step, r.admitted, r.advanced, r.finished) for r in reference
    ]
    # The one difference: a slot is given back the step after its sequence finishes, not when the batch ends.
    assert all(s.retired_step == s.finished_step + 1 for s in sequences)


def test_static_flag_admits_nothing_while_any_slot_is_held():
    a, b, c, d = seqs(100, 5, 5, 5)
    sched = static_scheduler_with([a, b, c, d], max_seqs=2)
    for _ in range(6):
        sched.step()
    assert (b.retired_step, sched.free_slots, sched.waiting) == (6, 1, (c, d))  # a free slot, and nobody takes it
    sched.run()
    assert [s.admitted_step for s in (a, b, c, d)] == [1, 1, 101, 101]
    assert [s.finished_step for s in (a, b, c, d)] == [100, 5, 105, 105]


def test_static_flag_makes_a_sequence_submitted_mid_batch_wait_for_the_batch_to_end():
    a, b = seqs(10, 2)
    sched = static_scheduler_with([a], max_seqs=2)
    sched.step()
    sched.submit(b)
    assert sched.step().admitted == ()
    sched.run()
    assert (a.retired_step, b.admitted_step, b.slot) == (11, 11, 0)


def test_static_flag_starts_the_next_batch_once_cancellation_or_early_finish_empties_this_one():
    a, b, c = seqs(50, 50, 4)
    sched = static_scheduler_with([a, b, c], max_seqs=2)
    sched.step()
    sched.cancel("a")
    assert sched.step().admitted == ()  # b still holds its slot
    sched.finish("b")
    assert sched.step() == StepResult(3, retired=(("b", 1),), admitted=(("c", 0),), advanced=(("c", 0),), finished=())


# --- cancellation and early finish ---


def test_cancelling_a_running_sequence_frees_its_slot_at_the_next_step():
    a, b, c = seqs(10, 10, 10)
    sched = scheduler_with([a, b, c], max_seqs=2)
    for _ in range(3):
        sched.step()

    assert sched.cancel("a") is True
    assert a.state is CANCELLED
    assert sched.running == (b,)
    assert sched.free_slots == 0  # still held until the next step
    assert c.state is WAITING

    result = sched.step()
    assert result == StepResult(
        4, retired=(("a", 0),), admitted=(("c", 0),), advanced=(("c", 0), ("b", 1)), finished=()
    )
    assert (a.generated, a.retired_step, a.finished_step) == (3, 4, None)
    assert (c.state, c.admitted_step, c.slot, c.generated) == (RUNNING, 4, 0, 1)

    sched.run()
    assert (b.finished_step, c.finished_step) == (10, 13)
    assert a.generated == 3


def test_cancelling_a_waiting_sequence_removes_it_from_the_queue():
    a, b, c = seqs(4, 4, 4)
    sched = scheduler_with([a, b, c], max_seqs=1)
    sched.step()
    assert sched.cancel("b") is True
    assert b.state is CANCELLED
    assert sched.waiting == (c,)

    sched.run()
    assert (b.admitted_step, b.slot, b.retired_step, b.generated) == (None, None, None, 0)
    assert (c.admitted_step, c.finished_step) == (5, 8)


def test_cancel_reports_whether_there_was_anything_to_cancel():
    a, b = seqs(2, 5)
    sched = scheduler_with([a, b], max_seqs=2)
    assert sched.cancel("never-submitted") is False
    sched.step()
    sched.step()
    assert a.state is FINISHED
    assert sched.cancel("a") is False  # finished, awaiting retirement
    assert a.state is FINISHED
    assert sched.cancel("b") is True
    assert sched.cancel("b") is False
    sched.step()
    assert sched.idle
    assert sched.cancel("a") is False  # retired and forgotten
    assert sched.cancel("b") is False


def test_finish_reported_by_the_engine_frees_the_slot_at_the_next_step():
    a, b = seqs(10, 10)
    sched = scheduler_with([a, b], max_seqs=1)
    sched.step()
    sched.step()

    assert sched.finish("a") is True  # e.g. the model produced its end-of-turn token in step 2
    assert (a.state, a.finished_step, a.generated) == (FINISHED, 2, 2)
    assert sched.finish("a") is False
    with pytest.raises(ValueError, match="not been admitted"):
        sched.finish("b")
    with pytest.raises(KeyError):
        sched.finish("unknown")

    assert sched.step() == StepResult(3, retired=(("a", 0),), admitted=(("b", 0),), advanced=(("b", 0),), finished=())
    assert a.retired_step == 3


def test_finish_does_not_override_a_cancellation():
    (a,) = seqs(10)
    sched = scheduler_with([a], max_seqs=1)
    sched.step()
    sched.cancel("a")
    assert sched.finish("a") is False
    assert (a.state, a.finished_step) == (CANCELLED, None)


# --- KV budget ---


def test_worst_case_blocks_what_current_admits():
    def run(policy):
        budget = KVBudget(capacity=100, policy=policy)
        a, b = Seq("a", 20, 40), Seq("b", 20, 40)
        sched = scheduler_with([a, b], max_seqs=2, budget=budget)
        first = sched.step()
        used_after_first_step = budget.used
        sched.run()
        return a, b, first, used_after_first_step, budget

    # worst_case: a reserves 20 + 40 = 60, and b's 60 does not fit in the remaining 40.
    a, b, first, used, budget = run("worst_case")
    assert first.admitted == (("a", 0),)
    assert used == 60
    assert (a.finished_step, a.retired_step) == (40, 41)
    assert b.admitted_step == 41  # only once a has been retired, though a slot was free all along
    assert budget.peak_used == 60 <= budget.capacity

    # current: each is charged its 20-token prompt plus what it has generated.
    a, b, first, used, budget = run("current")
    assert first.admitted == (("a", 0), ("b", 1))
    assert used == 2 * (20 + 1)
    assert (a.finished_step, b.finished_step) == (40, 40)
    assert budget.peak_used == 2 * (20 + 40) > budget.capacity  # the price: it overcommits

    assert budget.used == 0


def test_current_policy_charge_follows_generation():
    budget = KVBudget(capacity=1000, policy="current")
    a, b = Seq("a", 30, 5), Seq("b", 10, 2)
    sched = scheduler_with([a, b], max_seqs=2, budget=budget)
    used = []
    for _ in range(6):
        sched.step()
        used.append(budget.used)
    # b finishes at step 2 and is retired at step 3; a finishes at 5 and is retired at 6.
    assert used == [42, 44, 33, 34, 35, 0]
    assert budget.peak_used == 44
    assert sched.idle


def test_worst_case_reservation_is_released_on_retirement_and_on_cancel():
    budget = KVBudget(capacity=100, policy="worst_case")
    a, b, c = Seq("a", 10, 30), Seq("b", 10, 30), Seq("c", 10, 30)
    sched = scheduler_with([a, b, c], max_seqs=3, budget=budget)
    sched.step()
    assert budget.used == 80 and c.state is WAITING

    sched.cancel("a")
    assert budget.used == 80  # a's cells are still in the cache until it is retired
    assert sched.step().admitted == (("c", 0),)
    assert budget.used == 80

    sched.cancel("c")  # cancel c, then let b finish early
    sched.finish("b")
    sched.step()
    assert budget.used == 0 and sched.idle


def test_fcfs_never_skips_the_head_of_the_queue():
    budget = KVBudget(capacity=100, policy="worst_case")
    big1, big2, small = Seq("big1", 10, 50), Seq("big2", 10, 50), Seq("small", 5, 5)
    sched = scheduler_with([big1, big2, small], max_seqs=3, budget=budget)

    for step in range(1, 51):
        result = sched.step()
        assert result.admitted == ((("big1", 0),) if step == 1 else ())
        # small needs 10 tokens and 40 are free, with two slots open, but big2 is ahead of it.
        assert sched.waiting == (big2, small)
        assert sched.free_slots == 2
        assert budget.used == 60

    assert sched.step().admitted == (("big2", 0), ("small", 1))
    assert (big2.admitted_step, small.admitted_step) == (51, 51)

    # Without a budget in the way, all three would have started at step 1.
    unblocked = [Seq("big1", 10, 50), Seq("big2", 10, 50), Seq("small", 5, 5)]
    assert scheduler_with(unblocked, max_seqs=3).step().admitted == (("big1", 0), ("big2", 1), ("small", 2))


@pytest.mark.parametrize(
    "policy, capacity, admitted",
    [("worst_case", 50, ["a", "b"]), ("worst_case", 49, ["a"]), ("current", 40, ["a", "b"]), ("current", 39, ["a"])],
)
def test_admission_may_fill_the_budget_exactly_but_not_pass_it(policy, capacity, admitted):
    budget = KVBudget(capacity, policy)
    sched = scheduler_with([Seq("a", 20, 5), Seq("b", 20, 5)], max_seqs=2, budget=budget)
    assert [seq_id for seq_id, _ in sched.step().admitted] == admitted


@pytest.mark.parametrize("policy", KVBudget.POLICIES)
def test_submit_rejects_a_sequence_that_could_never_be_admitted(policy):
    sched = Scheduler(max_seqs=2, budget=KVBudget(capacity=100, policy=policy))
    with pytest.raises(ValueError, match="could never be admitted"):
        sched.submit(Seq("too-big", 60, 41))
    assert sched.idle
    assert sched.submit(Seq("fits-exactly", 60, 40)).state is WAITING


def test_run_raises_instead_of_spinning_when_nothing_can_move():
    class NeverAdmits(KVBudget):
        def can_admit(self, seq):
            return False

    sched = scheduler_with(seqs(3), max_seqs=1, budget=NeverAdmits(capacity=10))
    with pytest.raises(RuntimeError, match="stuck at step 1"):
        sched.run()


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        Seq("x", -1, 1)
    with pytest.raises(ValueError):
        Seq("x", 0, 0)
    with pytest.raises(ValueError):
        Scheduler(max_seqs=0)
    with pytest.raises(ValueError):
        KVBudget(capacity=0)
    with pytest.raises(ValueError, match="unknown reserve policy"):
        KVBudget(capacity=10, policy="optimistic")
    with pytest.raises(ValueError):
        run_static_batching(seqs(1), batch_size=0)
    with pytest.raises(ValueError, match="prefill_chunk must be >= 0"):
        Scheduler(max_seqs=1, prefill_chunk=-1)
    with pytest.raises(ValueError, match="static batching has no chunked prefill"):
        Scheduler(max_seqs=1, static=True, prefill_chunk=8)

    sched = Scheduler(max_seqs=1)
    a = sched.submit(Seq("a", 0, 1))
    with pytest.raises(ValueError, match="already been submitted"):
        sched.submit(a)
    with pytest.raises(ValueError, match="already in the scheduler"):
        sched.submit(Seq("a", 0, 1))
    with pytest.raises(ValueError, match="already been submitted"):
        run_static_batching([a], batch_size=1)


def test_scheduler_module_imports_only_the_standard_library():
    """The scheduler, and the KV budget and prefix cache it is built on: between them, nothing but
    the standard library and each other."""
    package = Path(scheduler.__file__).parent
    imported, modules, todo = set(), set(), ["scheduler"]
    while todo:
        name = todo.pop()
        if name in modules:
            continue
        modules.add(name)
        for node in ast.walk(ast.parse((package / f"{name}.py").read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                todo.append(node.module)  # a module of this package: it is held to the same rule
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, "relative import"
                imported.add(node.module.split(".")[0])
    assert modules == {"scheduler", "kv", "prefix_cache"}
    assert imported and imported <= sys.stdlib_module_names


# --- the bounded queue ---


def test_a_full_queue_rejects_the_submission_and_keeps_what_it_holds():
    sched = Scheduler(max_seqs=1, max_waiting=2)
    a, b, c = seqs(3, 3, 3)
    sched.submit(a)
    sched.submit(b)
    with pytest.raises(QueueFull, match=r"2 sequences are waiting already \(max_waiting=2\)"):
        sched.submit(c)
    assert (sched.rejected, sched.waiting) == (1, (a, b))
    assert (c.state, c.submitted_step) == (WAITING, None)  # untouched, so it can be offered again

    assert sched.step().admitted == (("a", 0),)  # one place in the queue is free again
    assert sched.submit(c) is c
    assert (c.submitted_step, sched.waiting, sched.rejected) == (1, (b, c), 1)
    d = Seq("d", 0, 3)
    with pytest.raises(QueueFull):
        sched.submit(d)
    sched.cancel("b")  # a waiting sequence that leaves makes room too
    assert sched.submit(d) is d and sched.waiting == (c, d)
    assert sched.rejected == 2

    trace = sched.run()
    assert [seq_id for result in trace for seq_id, _ in result.admitted] == ["c", "d"]
    assert states(a, b, c, d) == [FINISHED, CANCELLED, FINISHED, FINISHED]


def test_the_queue_bound_counts_sequences_that_the_next_step_would_admit():
    sched = Scheduler(max_seqs=4, max_waiting=2)  # idle, with four free slots
    a, b, c = seqs(1, 1, 1)
    sched.submit(a)
    sched.submit(b)
    with pytest.raises(QueueFull):
        sched.submit(c)
    assert sched.step().admitted == (("a", 0), ("b", 1))


def test_a_sequence_that_could_never_run_is_a_value_error_even_when_the_queue_is_full():
    sched = Scheduler(max_seqs=1, budget=KVBudget(capacity=10), max_waiting=1)
    sched.submit(Seq("a", 0, 5))
    with pytest.raises(ValueError, match="could never be admitted"):
        sched.submit(Seq("too-big", 6, 5))
    with pytest.raises(ValueError, match="already in the scheduler"):
        sched.submit(Seq("a", 0, 5))
    assert sched.rejected == 0  # neither was turned away for load
    with pytest.raises(QueueFull):
        sched.submit(Seq("b", 0, 5))
    assert sched.rejected == 1


def test_without_a_bound_the_queue_takes_everything():
    sched = Scheduler(max_seqs=1)
    for i in range(500):
        sched.submit(Seq(i, 0, 1))
    assert (len(sched.waiting), sched.rejected, sched.max_waiting) == (500, 0, None)
    with pytest.raises(ValueError, match="max_waiting must be >= 1"):
        Scheduler(max_seqs=1, max_waiting=0)


# --- determinism and invariants on a scripted workload ---


def drive(
    policy: str, seed: int = 7, check=None, prefill_chunk: int = 0
) -> tuple[Scheduler, list[Seq], list[StepResult]]:
    """A busy scripted workload: 60 sequences with string ids arriving over
    80 steps onto 4 slots under a tight KV budget, with seeded random
    cancellations and early finishes. Only the script uses randomness."""
    rng = random.Random(seed)
    sched = Scheduler(max_seqs=4, budget=KVBudget(capacity=150, policy=policy), prefill_chunk=prefill_chunk)
    sequences = [Seq(f"req-{i}", rng.randint(1, 60), rng.randint(1, 40)) for i in range(60)]
    arrivals = deque(zip(sorted(rng.randint(0, 80) for _ in sequences), sequences))
    trace = []
    while arrivals or not sched.idle:
        while arrivals and arrivals[0][0] <= sched.step_count:
            sched.submit(arrivals.popleft()[1])
        live = sched.waiting + sched.running
        if live and rng.random() < 0.2:
            sched.cancel(rng.choice(live).id)
        started = [s for s in sched.running if s.generated]  # only a sequence that has a token can end its turn
        if started and rng.random() < 0.2:
            sched.finish(rng.choice(started).id)
        pending = not sched.idle
        trace.append(sched.step())
        moved = trace[-1].retired or trace[-1].admitted or trace[-1].advanced or trace[-1].prefilled
        assert moved or not pending, f"stuck at step {sched.step_count}"
        if check:
            check(sched, sequences, trace[-1])
    return sched, sequences, trace


def render(sequences: list[Seq], trace: list[StepResult]) -> str:
    lines = [repr(result) for result in trace]
    for s in sequences:
        steps = (s.submitted_step, s.admitted_step, s.finished_step, s.retired_step)
        lines.append(repr((s.id, s.state.value, s.slot, s.generated, *steps)))
    return "\n".join(lines)


@pytest.mark.parametrize("policy", KVBudget.POLICIES)
def test_the_same_calls_always_produce_the_same_schedule(policy):
    _, first_seqs, first_trace = drive(policy)
    _, second_seqs, second_trace = drive(policy)
    assert first_trace == second_trace
    assert render(first_seqs, first_trace) == render(second_seqs, second_trace)
    assert len(first_trace) > 100
    assert drive(policy, seed=8)[2] != first_trace  # a different script gives a different schedule


@pytest.mark.parametrize("policy", KVBudget.POLICIES)
def test_schedule_does_not_depend_on_string_hash_order(policy):
    """Sets and dicts keyed by string ids iterate differently under different
    hash seeds; a schedule must not."""
    root = Path(__file__).resolve().parent.parent
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(root)}
        done = subprocess.run(
            [sys.executable, __file__, policy], env=env, capture_output=True, text=True, check=True, timeout=60
        )
        outputs.append(done.stdout)
    _, sequences, trace = drive(policy)
    assert outputs[0] == outputs[1] == render(sequences, trace) + "\n"


@pytest.mark.parametrize("policy", KVBudget.POLICIES)
@pytest.mark.parametrize("seed", range(5))
def test_invariants_hold_at_every_step(policy, seed):
    def check(sched, sequences, result):
        holding = [s for s in sequences if s.admitted_step is not None and s.retired_step is None]
        assert len(holding) <= sched.max_seqs
        assert len({s.slot for s in holding}) == len(holding)
        assert sched.free_slots == sched.max_seqs - len(holding)
        # Whatever holds a slot after a step was advanced in it, and the batch is in slot order.
        assert [(s.id, s.slot) for s in sorted(holding, key=lambda s: s.slot)] == list(result.advanced)
        for s in holding:
            assert 1 <= s.generated <= s.max_new_tokens
            if s.state is RUNNING:
                assert s.generated == result.step - s.admitted_step + 1
        budget = sched.budget
        if policy == "worst_case":
            assert budget.used == sum(s.prompt_tokens + s.max_new_tokens for s in holding)
            assert budget.used <= budget.capacity
        else:
            assert budget.used == sum(s.prompt_tokens + s.generated for s in holding)

    sched, sequences, trace = drive(policy, seed, check)

    assert sched.idle and sched.budget.used == 0 and sched.free_slots == sched.max_seqs
    assert all(s.state in (FINISHED, CANCELLED) for s in sequences)
    assert {FINISHED, CANCELLED} == {s.state for s in sequences}

    # FCFS: sequences are admitted in the order they were submitted.
    admitted_order = [seq_id for result in trace for seq_id, _ in result.admitted]
    assert admitted_order == [s.id for s in sequences if s.admitted_step is not None]

    for s in sequences:
        if s.state is FINISHED:
            assert s.retired_step == s.finished_step + 1
            assert s.generated == s.finished_step - s.admitted_step + 1
        elif s.admitted_step is None:
            assert (s.slot, s.generated, s.retired_step) == (None, 0, None)
        else:
            assert s.retired_step is not None and s.finished_step is None
    if policy == "worst_case":
        assert sched.budget.peak_used <= sched.budget.capacity


# --- chunked prefill ---


def test_a_prompt_goes_in_chunk_by_chunk_and_the_first_token_comes_with_the_last_chunk():
    sched = Scheduler(max_seqs=2, prefill_chunk=4)
    a = sched.submit(Seq("a", 10, 3))
    trace = sched.run()
    assert [r.prefilled for r in trace] == [(("a", 0, 4),), (("a", 0, 4),), (("a", 0, 2),), (), (), ()]
    assert [r.advanced for r in trace] == [(), (), (("a", 0),), (("a", 0),), (("a", 0),), ()]
    assert trace[0].admitted == (("a", 0),) and trace[2].finished == () and trace[4].finished == ("a",)
    assert (a.admitted_step, a.finished_step, a.retired_step, a.prefilled, a.generated) == (1, 5, 6, 10, 3)


def test_running_sequences_get_a_token_in_every_step_of_a_joiners_prefill():
    sched = Scheduler(max_seqs=2, prefill_chunk=4)
    a = sched.submit(Seq("a", 3, 20))
    sched.step()
    b = sched.submit(Seq("b", 10, 2))
    trace = [sched.step() for _ in range(3)]
    assert [r.advanced for r in trace] == [(("a", 0),), (("a", 0),), (("a", 0), ("b", 1))]
    assert [r.prefilled for r in trace] == [(("b", 1, 4),), (("b", 1, 4),), (("b", 1, 2),)]
    assert (a.generated, b.generated) == (4, 1)

    whole = Scheduler(max_seqs=2)  # without a chunk the joiner is in `advanced` from its first step
    whole.submit(Seq("a", 3, 20))
    whole.step()
    whole.submit(Seq("b", 10, 2))
    assert whole.step() == StepResult(2, (), (("b", 1),), (("a", 0), ("b", 1)), ())


def test_what_one_joiner_leaves_of_a_steps_chunk_goes_to_the_next_in_the_queue():
    sched = Scheduler(max_seqs=3, prefill_chunk=5)
    a, b, c = (sched.submit(Seq(name, prompt, 9)) for name, prompt in (("a", 3), ("b", 4), ("c", 6)))
    first = sched.step()
    assert first.prefilled == (("a", 0, 3), ("b", 1, 2))
    assert first.admitted == (("a", 0), ("b", 1)) and first.advanced == (("a", 0),)
    # c stays in the queue although a slot is free: this step's chunk is used up
    assert (sched.waiting, sched.free_slots, c.state) == ((c,), 1, WAITING)
    second = sched.step()
    assert second.prefilled == (("b", 1, 2), ("c", 2, 3))
    assert second.admitted == (("c", 2),) and second.advanced == (("a", 0), ("b", 1))
    third = sched.step()
    assert third.prefilled == (("c", 2, 3),) and third.advanced == (("a", 0), ("b", 1), ("c", 2))
    assert (a.generated, b.generated, c.generated) == (3, 2, 1)


def test_cancelling_a_sequence_part_way_through_its_prompt_frees_the_slot_and_the_chunk_at_the_next_step():
    sched = Scheduler(max_seqs=1, prefill_chunk=4)
    a = sched.submit(Seq("a", 100, 5))
    b = sched.submit(Seq("b", 6, 5))
    sched.step()
    sched.step()
    assert (a.prefilled, a.generated, b.state) == (8, 0, WAITING)
    assert sched.cancel("a")
    result = sched.step()
    assert result.retired == (("a", 0),) and result.admitted == (("b", 0),)
    assert result.prefilled == (("b", 0, 4),) and result.advanced == ()
    assert (a.state, a.retired_step, a.prefilled) == (CANCELLED, 3, 8)
    assert sched.step().advanced == (("b", 0),)


def test_a_sequence_without_a_prompt_needs_no_chunk_but_still_a_step_with_room():
    sched = Scheduler(max_seqs=3, prefill_chunk=4)
    a, b, c = sched.submit(Seq("a", 4, 2)), sched.submit(Seq("b", 0, 2)), sched.submit(Seq("c", 0, 2))
    first = sched.step()
    assert first.admitted == (("a", 0),) and first.prefilled == (("a", 0, 4),) and first.advanced == (("a", 0),)
    second = sched.step()
    assert second.admitted == (("b", 1), ("c", 2)) and second.prefilled == ()
    assert second.advanced == (("a", 0), ("b", 1), ("c", 2))


def test_the_kv_budget_still_blocks_the_head_when_prefill_is_chunked():
    sched = Scheduler(max_seqs=2, budget=KVBudget(capacity=20), prefill_chunk=4)
    a, b = sched.submit(Seq("a", 6, 6)), sched.submit(Seq("b", 6, 6))  # 12 tokens each, worst case
    trace = sched.run()
    assert a.retired_step == b.admitted_step == 8  # 2 steps of prompt, 6 tokens, then retired
    assert all(len(r.prefilled) <= 1 for r in trace)
    assert sched.budget.peak_used == 12


@pytest.mark.parametrize("chunk", [1, 7, 16, 1000])
@pytest.mark.parametrize("policy", KVBudget.POLICIES)
@pytest.mark.parametrize("seed", range(3))
def test_invariants_hold_at_every_step_with_chunked_prefill(policy, seed, chunk):
    def check(sched, sequences, result):
        holding = [s for s in sequences if s.admitted_step is not None and s.retired_step is None]
        assert len(holding) <= sched.max_seqs
        assert sched.free_slots == sched.max_seqs - len(holding)
        # A step carries at most the chunk, and gives it out oldest first.
        assert sum(tokens for _, _, tokens in result.prefilled) <= chunk
        assert all(tokens > 0 for _, _, tokens in result.prefilled)
        order = {s.id: s.admitted_step for s in sequences}
        assert [order[i] for i, _, _ in result.prefilled] == sorted(order[i] for i, _, _ in result.prefilled)
        # At most one sequence is part-way through its prompt, and nothing was admitted behind it.
        joining = [s for s in holding if s.prefilled < s.prompt_tokens]
        assert len(joining) <= 1
        if joining:
            assert sum(tokens for _, _, tokens in result.prefilled) == chunk
            assert joining[0].generated == 0 and joining[0].admitted_step == max(order[s.id] for s in holding)
        # Whatever holds a slot after a step was in its llama_decode(): with a token out, a chunk in, or both.
        fed = {i for i, _, _ in result.prefilled}
        assert {s.id for s in holding} == {i for i, _ in result.advanced} | fed
        assert [(s.id, s.slot) for s in sorted(holding, key=lambda s: s.slot) if s not in joining] == list(result.advanced)
        for s in holding:
            assert s.prefilled <= s.prompt_tokens and s.generated <= s.max_new_tokens
            if s.generated == 1 and s.id in {i for i, _ in result.advanced} and s.prompt_tokens:
                assert s.id in fed  # the first token comes from the step that carries the last of the prompt
        if policy == "worst_case":
            assert sched.budget.used == sum(s.prompt_tokens + s.max_new_tokens for s in holding) <= sched.budget.capacity

    sched, sequences, trace = drive(policy, seed, check, prefill_chunk=chunk)

    assert sched.idle and sched.budget.used == 0 and sched.free_slots == sched.max_seqs
    assert {FINISHED, CANCELLED} == {s.state for s in sequences}
    admitted_order = [seq_id for result in trace for seq_id, _ in result.admitted]
    assert admitted_order == [s.id for s in sequences if s.admitted_step is not None]
    carried = {s.id: 0 for s in sequences}
    for result in trace:
        for seq_id, _, tokens in result.prefilled:
            carried[seq_id] += tokens
    for s in sequences:
        assert carried[s.id] == s.prefilled
        if s.state is FINISHED:
            assert s.prefilled == s.prompt_tokens and s.retired_step == s.finished_step + 1
            # ceil(prompt / chunk) steps at the least before the first token
            assert s.finished_step - s.admitted_step + 1 >= s.generated + max(-(-s.prompt_tokens // chunk) - 1, 0)
    assert any(len(result.prefilled) > 1 for result in trace) or chunk == 1
    assert drive(policy, seed, prefill_chunk=chunk)[2] == trace  # and it is deterministic


if __name__ == "__main__":
    _, _sequences, _trace = drive(sys.argv[1])
    print(render(_sequences, _trace))
