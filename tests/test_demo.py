"""demo.sh on the mock engine: it puts a load on its server and leaves none behind."""

import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# demo.sh under a shell that outlives it, to see how it leaves the terminal: 99 if echo or line editing
# is still off, else demo.sh's own exit status.
THEN_CHECK_TERMINAL = (
    'trap : INT; ./demo.sh; code=$?; '
    'case " $(stty -a | tr "\\n;" "  ") " in *" -echo "* | *" -icanon "*) exit 99 ;; esac; exit $code'
)

pytestmark = pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("curl")), reason="demo.sh needs bash and curl"
)


@pytest.fixture
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def listening(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def under_load(port: int, scheduler: str) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1) as reply:
            metrics = json.load(reply)
    except OSError:
        return False
    return metrics["server"]["config"]["scheduler"] == scheduler and metrics["requests_total"] > 0


def wait_until(condition, terminal: int | None = None) -> None:
    """`terminal` is the pty's other end: its output has to be read, or the script blocks on writing it."""
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        if terminal is not None and select.select([terminal], [], [], 0)[0]:
            with suppress(OSError):
                os.read(terminal, 4096)
        time.sleep(0.05)


@contextmanager
def demo(port: int, tmp_path: Path, *args: str, command: tuple[str, ...] = ("./demo.sh",), **streams):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLM_", "DEMO_"))}
    env |= {"SLM_ENGINE": "mock", "SLM_PORT": str(port), "DEMO_NO_OPEN": "1"}
    env |= {"PYTHON": sys.executable, "TMPDIR": str(tmp_path)}
    process = subprocess.Popen(
        [*command, *args],
        cwd=REPO,
        env=env,
        start_new_session=True,  # so that its process group holds it and its children, and nothing else
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),  # bash cannot trap an ignored signal
        **streams,
    )
    try:
        yield process
    finally:
        with suppress(ProcessLookupError):  # nothing is left, which is the point
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def test_demo_runs_a_load_and_takes_its_server_with_it(port, tmp_path):
    with open(tmp_path / "out", "w") as out:
        with demo(port, tmp_path, "sequential", stdin=subprocess.DEVNULL, stdout=out, stderr=out) as process:
            wait_until(lambda: under_load(port, "sequential"))
            process.send_signal(signal.SIGTERM)  # the script alone, not its children
            assert process.wait(timeout=20) == 143
            assert not listening(port)


def test_demo_switches_modes_and_ctrl_c_restores_the_terminal(port, tmp_path):
    master, terminal = os.openpty()
    streams = dict(stdin=terminal, stdout=terminal, stderr=terminal)
    try:
        with demo(port, tmp_path, command=("bash", "-c", THEN_CHECK_TERMINAL), **streams) as process:
            wait_until(lambda: under_load(port, "continuous"), master)
            os.write(master, b"s")
            wait_until(lambda: under_load(port, "sequential"), master)
            os.killpg(process.pid, signal.SIGINT)  # what Ctrl-C sends
            wait_until(lambda: process.poll() is not None, master)
            assert process.returncode == 130
            assert not listening(port)
    finally:
        os.close(master)
        os.close(terminal)


def test_demo_leaves_a_port_that_is_taken_alone(port, tmp_path):
    with socket.socket() as other:
        other.bind(("127.0.0.1", port))
        other.listen()
        with demo(port, tmp_path, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as process:
            assert process.wait(timeout=20) == 1
            assert "already listening" in process.stderr.read()
