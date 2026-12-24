"""bench.quiet, on a fake machine and on canned command output."""

import threading

import pytest

from bench import quiet
from bench.quiet import NotQuiet, Proc, busy, cpu_seconds, wait_until_quiet, watching

OWN = 100


class FakeMachine:
    """One other process that uses a whole core while `hog_until` has not passed. Time only moves in sleep()."""

    def __init__(self, hog_until: float = 0.0, ac: bool = True, gpu: int = 0) -> None:
        self.hog_until, self.ac, self.gpu = hog_until, ac, gpu
        self.now = 0.0
        self.cpu = 0.0

    def processes(self):
        return {OWN: Proc(1, 0.0, "python", "python -m bench.gpu_night"), 7: Proc(1, self.cpu, "/x/hog", "/x/hog --hard")}

    def footprints(self):
        return {}

    def power(self):
        return [] if self.ac else ["not on AC power"]

    def memory(self):
        return {"pressure": "normal", "free_percent": 50, "swap_used_mb": 0.0, "swapouts_pages": 0}

    def gpu_percent(self):
        return self.gpu

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.cpu += max(0.0, min(seconds, self.hog_until - self.now))
        self.now += seconds


def proc(command, cpu_s=0.0, ppid=1, executable=None):
    return Proc(ppid, cpu_s, executable or command.split()[0], command)


def kinds(before, after, footprints=None, seconds=10.0):
    return [(kind, pid) for kind, pid, _ in busy(before, after, seconds, OWN, footprints)]


def test_ps_times():
    assert cpu_seconds("0:01.25") == 1.25
    assert cpu_seconds("1237:19.97") == 1237 * 60 + 19.97
    assert cpu_seconds("2:03:04") == 7384
    assert cpu_seconds("1-00:00:01") == 86401


def test_cpu_counts_from_a_quarter_of_a_core_over_the_window():
    before = {1: proc("a", 100.0), 2: proc("b", 100.0)}
    after = {1: proc("a", 102.4), 2: proc("b", 102.5), 3: proc("new", 9.0)}
    assert kinds(before, after) == [("cpu", 2), ("cpu", 3)]


def test_the_runner_and_what_it_started_are_not_counted():
    after = {
        OWN: proc("python -m bench.gpu_night", 10.0),
        101: proc("python -m server", 10.0, ppid=OWN),
        102: proc("llama-server -m x", 10.0, ppid=101),
    }
    assert kinds({}, after, {101: 4 * 2**30}) == []


def test_the_shell_that_started_the_runner_is_not_taken_for_a_test_run_but_its_cpu_counts():
    command = "zsh -c 'pytest -q && python -m bench.gpu_night'"
    after = {OWN: proc("python -m bench.gpu_night", ppid=50), 50: proc(command, 9.0, ppid=40), 40: proc("caffeinate -is x")}
    assert kinds({50: proc(command, 9.0)}, after) == []
    assert kinds({50: proc(command, 0.0)}, after) == [("cpu", 50)]


def test_the_reason_shows_the_part_of_a_long_command_that_matched():
    command = "zsh -c " + "cd /somewhere; " * 20 + "python -m pytest -q"
    [(_, _, what)] = busy({1: proc(command)}, {1: proc(command)}, 10.0, OWN)
    assert "python -m pytest -q" in what and len(what) < 130


def test_another_projects_python_counts_by_its_memory_and_other_programs_do_not():
    after = {
        1: proc("/usr/bin/Python train.py", executable="/opt/Python.app/Contents/MacOS/Python"),
        2: proc("python small.py"),
        3: proc("/Applications/My Browser.app/x", executable="/Applications/My Browser.app/x"),
    }
    footprints = {1: 600 * 2**20, 2: 400 * 2**20, 3: 3 * 2**30}
    assert kinds({}, after, footprints) == [("python", 1)]


@pytest.mark.parametrize(
    "command",
    [
        "python -m pytest -q",
        "/x/.venv/bin/python3.14 -m server",
        "python /x/bin/uvicorn app:app",
        "/opt/homebrew/bin/llama-server -m q.gguf",
        "/usr/local/bin/ollama runner --model x",
    ],
)
def test_tests_servers_and_llama_processes_count_while_idle(command):
    assert kinds({1: proc(command)}, {1: proc(command)}) == [("process", 1)]


def test_an_idle_ollama_daemon_does_not_count():
    assert kinds({1: proc("ollama serve")}, {1: proc("ollama serve")}) == []


def test_reads_ps_top_and_the_memory_commands(monkeypatch):
    answers = {
        ("ps", "-axo", "pid=,comm="): "  389 /System/Win Server\n 4146 claude\n",
        ("ps", "-axo", "pid=,ppid=,time=,command="): "  389     1 2247:31.00 /System/Win Server -daemon\n 4146  3822   0:06.33 claude\n",
        ("top", "-l", "1", "-stats", "pid,mem"): "PhysMem: 17G used\n\nPID    MEM\n389    1460M+\n4146   316K-\n1*     2G\n",
        ("sysctl", "-n", "kern.memorystatus_vm_pressure_level"): "2\n",
        ("memory_pressure", "-Q"): "System-wide memory free percentage: 45%\n",
        ("sysctl", "-n", "vm.swapusage"): "total = 9216.00M  used = 8581.75M  free = 634.25M  (encrypted)\n",
        ("vm_stat",): "Swapins:    22866755.\nSwapouts:    26406026.\n",
        ("pmset", "-g", "batt"): "Now drawing from 'Battery Power'\n",
        ("pmset", "-g"): " lowpowermode         1\n",
    }
    monkeypatch.setattr(quiet, "_out", lambda *args: answers[args])
    machine = quiet.Machine()
    assert machine.processes()[389] == Proc(1, 2247 * 60 + 31.0, "/System/Win Server", "/System/Win Server -daemon")
    assert machine.footprints() == {389: 1460 * 2**20, 4146: 316 * 2**10, 1: 2 * 2**30}
    assert machine.memory() == {"pressure": "warn", "free_percent": 45, "swap_used_mb": 8581.75, "swapouts_pages": 26406026}
    assert machine.power() == ["not on AC power", "Low Power Mode is on"]


def test_waits_until_the_other_work_stops():
    machine, said = FakeMachine(hog_until=200.0), []
    assert wait_until_quiet(machine, OWN, 600, 30, said.append) == [0, 0, 0]
    assert machine.now >= 230  # the hog's 200 s and the 30 s of quiet after it
    assert said and "using 100% of a core" in said[0]
    assert len(said) <= 4  # not a line for every look


@pytest.mark.parametrize(
    "machine, why",
    [
        (FakeMachine(hog_until=1e9), "7 hog is using 100% of a core"),
        (FakeMachine(ac=False), "not on AC power"),
        (FakeMachine(gpu=80), "GPU 80% busy"),
    ],
)
def test_gives_up_with_the_reason(machine, why):
    with pytest.raises(NotQuiet, match=why):
        wait_until_quiet(machine, OWN, 600, 30, lambda text: None)


class Scripted(FakeMachine):
    """For watching(): a second of time passes at every look, and in the looks named in `hot` the
    hog uses all of it."""

    def __init__(self, looks: int, hot: set[int], ac_lost_at: int | None = None) -> None:
        super().__init__()
        self.looks, self.hot, self.ac_lost_at = looks, hot, ac_lost_at
        self.look = 0
        self.seen_enough = threading.Event()

    def processes(self):
        self.look += 1
        self.now += 1.0
        self.cpu += 1.0 if self.look in self.hot else 0.0
        self.ac = self.ac_lost_at is None or self.look < self.ac_lost_at
        if self.look >= self.looks:
            self.seen_enough.set()
        return super().processes()


@pytest.mark.parametrize(
    "hot, disturbed",
    [(set(), False), ({3}, False), ({3, 5}, False), ({3, 4}, True)],
)
def test_cpu_use_during_a_run_counts_only_once_it_lasts(monkeypatch, hot, disturbed):
    monkeypatch.setattr(quiet, "WINDOW_S", 0.001)
    machine = Scripted(looks=8, hot=hot)
    with watching(machine, OWN, lambda text: None) as disturbances:
        assert machine.seen_enough.wait(5)
    assert disturbances == (["7 hog is using 100% of a core"] if disturbed else [])


def drawing(machine):
    """The fake machine's hog under the window server's name."""

    class Drawing(machine):
        def processes(self):
            return {**super().processes(), 7: Proc(1, self.cpu, "/x/WindowServer", "/x/WindowServer -daemon")}

    return Drawing


def test_the_window_servers_cpu_counts_before_a_run_but_not_during_one(monkeypatch):
    with pytest.raises(NotQuiet, match="WindowServer is using 100%"):
        wait_until_quiet(drawing(FakeMachine)(hog_until=1e9), OWN, 60, 5, lambda text: None)
    monkeypatch.setattr(quiet, "WINDOW_S", 0.001)
    machine = drawing(Scripted)(looks=6, hot={3, 4, 5})
    with watching(machine, OWN, lambda text: None) as disturbances:
        assert machine.seen_enough.wait(5)
    assert disturbances == []


def test_a_large_python_process_that_appeared_during_a_run_is_found_after_it():
    class Loaded(FakeMachine):
        def processes(self):
            return {**super().processes(), 8: Proc(1, 0.0, "/x/python3", "python3 train.py")}

        def footprints(self):
            return {8: 2 * 2**30}

    with watching(Loaded(), OWN, lambda text: None) as disturbances:
        pass
    assert disturbances == ["8 python3 holds 2.0 GiB: python3 train.py"]


def test_a_watch_that_fails_leaves_the_run_disturbed():
    class Broken(FakeMachine):
        def power(self):
            raise BlockingIOError("no more processes")

    with watching(Broken(), OWN, lambda text: None) as disturbances:
        pass
    assert disturbances == ["the watch over the run failed: BlockingIOError: no more processes"]


def test_losing_ac_during_a_run_counts_at_once(monkeypatch):
    monkeypatch.setattr(quiet, "WINDOW_S", 0.001)
    machine, said = Scripted(looks=6, hot=set(), ac_lost_at=3), []
    with watching(machine, OWN, said.append) as disturbances:
        assert machine.seen_enough.wait(5)
    assert disturbances == ["not on AC power"] and said == ["during the run: not on AC power"]
