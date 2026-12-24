"""Whether this Mac is quiet enough to time something on.

Not quiet: battery power, Low Power Mode, a busy GPU, or, in any process that is
not `own` or descended from it, one of
  - CPU_BUSY_PERCENT of one core or more,
  - a Python process with a memory footprint of PYTHON_BIG_BYTES or more,
  - a test run, a server or a llama.cpp process, whatever it is using.
The shells and wrappers that started `own` are waiting for it, so their command lines do not count.
"""

import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass

from .chunked_prefill import BUSY, GPU_IDLE_PERCENT, _out, gpu_percent

CPU_BUSY_PERCENT = 25.0
PYTHON_BIG_BYTES = 500 * 2**20
WINDOW_S = 5.0  # CPU use is averaged over this long
LLAMA = {"llama-server", "llama-cli", "llama-bench", "ollama_llama_server"}
UNITS = {"B": 1, "K": 2**10, "M": 2**20, "G": 2**30}
PRESSURE = {"1": "normal", "2": "warn", "4": "critical"}


class NotQuiet(RuntimeError):
    pass


@dataclass(frozen=True)
class Proc:
    ppid: int
    cpu_s: float
    executable: str
    command: str


def cpu_seconds(text: str) -> float:
    """ps's TIME column: [[days-]hours:]minutes:seconds.hundredths."""
    days, _, rest = text.rpartition("-")
    seconds = 0.0
    for part in rest.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds + 86400 * int(days or 0)


class Machine:
    """What the checks read from the system. Tests give a fake with the same methods."""

    def processes(self) -> dict[int, Proc]:
        # Two calls: the executable's path can hold spaces, so it cannot be cut out of the command line.
        rows = [line.split(None, 1) for line in _out("ps", "-axo", "pid=,comm=").splitlines()]
        executables = {int(row[0]): row[1] for row in rows if len(row) == 2}
        found = {}
        for line in _out("ps", "-axo", "pid=,ppid=,time=,command=").splitlines():
            if len(row := line.split(None, 3)) == 4:
                pid = int(row[0])
                found[pid] = Proc(int(row[1]), cpu_seconds(row[2]), executables.get(pid, row[3].split()[0]), row[3])
        return found

    def footprints(self) -> dict[int, int]:
        """Bytes per process, compressed and swapped pages included (ps's RSS leaves those out)."""
        out = _out("top", "-l", "1", "-stats", "pid,mem")
        return {int(pid): int(n) * UNITS[unit] for pid, n, unit in re.findall(r"^(\d+)\*?\s+(\d+)([BKMG])[+-]?\s*$", out, re.M)}

    def power(self) -> list[str]:
        found = []
        if "AC Power" not in _out("pmset", "-g", "batt"):
            found.append("not on AC power")
        if not re.search(r"lowpowermode\s+0", _out("pmset", "-g")):
            found.append("Low Power Mode is on")
        return found

    def memory(self) -> dict:
        level = _out("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
        free = re.search(r"free percentage: (\d+)%", _out("memory_pressure", "-Q"))
        swap = re.search(r"used = ([\d.]+)M", _out("sysctl", "-n", "vm.swapusage"))
        swapouts = re.search(r"Swapouts:\s+(\d+)", _out("vm_stat"))
        return {
            "pressure": PRESSURE.get(level, "unknown"),
            "free_percent": int(free[1]) if free else None,
            "swap_used_mb": float(swap[1]) if swap else None,
            "swapouts_pages": int(swapouts[1]) if swapouts else None,
        }

    def gpu_percent(self) -> int:
        return gpu_percent()

    def clock(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def family(processes: dict[int, Proc], root: int) -> set[int]:
    """root and every process descended from it."""
    found = {root}
    while more := {pid for pid, p in processes.items() if p.ppid in found} - found:
        found |= more
    return found


def ancestors(processes: dict[int, Proc], pid: int) -> set[int]:
    found: set[int] = set()
    while pid in processes and (pid := processes[pid].ppid) not in found:
        found.add(pid)
    return found


def busy(
    before: dict[int, Proc], after: dict[int, Proc], seconds: float, own: int, footprints: dict[int, int] | None = None
) -> list[tuple[str, int, str]]:
    """(kind, pid, what) for each process outside own's family that disturbs a measurement, given
    two looks at the processes `seconds` apart."""
    mine, waiting = family(after, own), ancestors(after, own)
    found = []
    for pid, p in after.items():
        if pid in mine:
            continue
        name = os.path.basename(p.executable)
        percent = 100 * (p.cpu_s - (before[pid].cpu_s if pid in before else 0.0)) / max(seconds, 1e-9)
        size = (footprints or {}).get(pid, 0)
        test_or_server = None if pid in waiting else BUSY.search(p.command)
        if test_or_server or name in LLAMA or (name == "ollama" and p.command.split()[1:2] == ["runner"]):
            start = max(0, test_or_server.start() - 60) if test_or_server else 0  # a shell's command line can be long
            found.append(("process", pid, f"{pid} is running: {p.command[start : start + 100]}"))
        elif percent >= CPU_BUSY_PERCENT:
            found.append(("cpu", pid, f"{pid} {name} is using {percent:.0f}% of a core"))
        elif name.lower().startswith("python") and size >= PYTHON_BIG_BYTES:
            found.append(("python", pid, f"{pid} {name} holds {size / 2**30:.1f} GiB: {p.command[:100]}"))
    return found


def problems(machine: Machine, own: int) -> list[str]:
    """What is wrong now, after watching the processes for WINDOW_S."""
    before, start = machine.processes(), machine.clock()
    machine.sleep(WINDOW_S)
    after, seconds = machine.processes(), machine.clock() - start
    return machine.power() + [what for _, _, what in busy(before, after, seconds, own, machine.footprints())]


def wait_until_quiet(machine: Machine, own: int, limit_s: float, hold_s: float, say) -> list[int]:
    """Three GPU readings, a second apart, once nothing has been wrong for hold_s. Raises NotQuiet
    with what was last wrong if that does not happen within limit_s."""
    deadline = machine.clock() + limit_s
    said = None
    while True:
        until = machine.clock() + hold_s
        found = problems(machine, own)
        while not found and machine.clock() < until:
            found = problems(machine, own)
        if not found:
            gpu = []
            for _ in range(3):
                gpu.append(machine.gpu_percent())
                machine.sleep(1)
            if max(gpu) <= GPU_IDLE_PERCENT:
                return gpu
            found = [f"GPU {max(gpu)}% busy"]
        what = "; ".join(found[:4]) + (f"; and {len(found) - 4} more" if len(found) > 4 else "")
        if machine.clock() >= deadline:
            raise NotQuiet(what)
        if said is None or machine.clock() - said >= 60:
            say(f"waiting: {what}")
            said = machine.clock()
        machine.sleep(10)


@contextmanager
def watching(machine: Machine, own: int, say):
    """Yields a list that fills with what disturbs the block while it runs. CPU use counts once a
    process has been over the limit for two windows in a row, so that a short spike of a system
    process does not throw a run away, and the window server's not at all: the run's own GPU work
    may be what keeps it busy. Memory footprints are read once, after the block, because reading
    them takes a second of CPU."""
    seen: dict = {}
    done = threading.Event()
    disturbances: list[str] = []

    def note(key, what: str) -> None:
        if key not in seen:
            seen[key] = what
            disturbances.append(what)
            say(f"during the run: {what}")

    def watch() -> None:
        before, start = machine.processes(), machine.clock()
        hot: set[int] = set()
        last = False
        while not last:
            last = done.wait(WINDOW_S)
            after, now = machine.processes(), machine.clock()
            found = busy(before, after, now - start, own, machine.footprints() if last else None)
            found = [f for f in found if f[0] != "cpu" or os.path.basename(after[f[1]].executable) != "WindowServer"]
            for what in machine.power():
                note(what, what)
            for kind, pid, what in found:
                # The last look is shorter than a window, too short to say anything about CPU use.
                if kind != "cpu" or (pid in hot and not last):
                    note((kind, pid), what)
            hot = {pid for kind, pid, _ in found if kind == "cpu"}
            before, start = after, now

    def watch_or_say_why_not() -> None:
        try:
            watch()
        except Exception as exc:  # a run nobody watched is not known to be undisturbed
            note("watch", f"the watch over the run failed: {type(exc).__name__}: {exc}")

    thread = threading.Thread(target=watch_or_say_why_not, daemon=True)
    thread.start()
    try:
        yield disturbances
    finally:
        done.set()
        thread.join()
