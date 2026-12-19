from types import SimpleNamespace

import pytest

from server import metrics as metrics_module
from server.metrics import Metrics


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(metrics_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def test_recent_deltas_are_bounded_without_polling(clock):
    m = Metrics("mock", "mock")
    for _ in range(1000):  # 100 s at 10 deltas/s, and nobody asks for /metrics
        clock[0] += 0.1
        m.record_delta()
    assert len(m._recent) <= Metrics.WINDOW_S * 10 + 1

    assert m.snapshot()["tok_s_10s"] == pytest.approx(10.0, abs=0.2)


def test_window_rate_after_a_pause(clock):
    m = Metrics("mock", "mock")
    for _ in range(50):
        m.record_delta()
    assert m.snapshot()["tok_s_10s"] == pytest.approx(5.0)

    clock[0] += Metrics.WINDOW_S + 1
    assert m.snapshot()["tok_s_10s"] == 0
    m.record_delta()
    assert len(m._recent) == 1
