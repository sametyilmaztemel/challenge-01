"""Event-level evaluation helpers (ADR-0015): episodes, gaps, splice geometry; default FSM persistence (ADR-0016)."""

import numpy as np
import pytest

pytest.importorskip("scipy")  # training.validate_monitor -> training.prepare_data

from training.event_eval import FS, STRIDE, XFADE_S, _episodes, _longest_gap, splice  # noqa: E402


def test_episodes_and_gaps():
    t = np.arange(10) * 0.1
    st = ["NORMAL", "ANOMALY", "ANOMALY", "NORMAL", "NORMAL", "ANOMALY", "NORMAL", "NORMAL", "NORMAL", "NORMAL"]
    assert _episodes(t, st) == [(0.1, 0.2), (0.5, 0.5)]
    gap, censored = _longest_gap(t, st, 0.0)
    # open gap at the end: 0.6 .. last window (0.9) + one stride
    assert censored and gap == pytest.approx(0.9 + STRIDE / FS - 0.6)
    gap, censored = _longest_gap(t[:6], st[:6], 0.0)
    assert not censored and gap == pytest.approx(0.2)  # 0.3 -> next ANOMALY at 0.5


def test_splice_geometry_is_continuous():
    th = np.arange(1000) / FS
    xh = np.zeros((1000, 6))
    tf = np.arange(2000) / FS
    xf = np.ones((2000, 6))
    t, x, ts = splice(th, xh, tf, xf)
    nx = int(round(XFADE_S * FS))
    assert np.allclose(np.diff(t), 1 / FS)
    assert len(x) == 600 + (2000 - 400) - nx
    assert ts == pytest.approx((600 - nx) / FS)
    i = int(round(ts * FS))
    assert x[i - 1, 0] == 0.0 and x[i + nx, 0] == 1.0 and 0 < x[i + nx // 2, 0] < 1  # linear fade


def test_default_alarm_persistence_is_adr_0016():
    from tiny_aero.events import EventConfig

    assert EventConfig().enter_count == 6 and EventConfig().exit_count == 3


def test_adr15_configuration_is_pinned():
    """ADR-0015 results were produced with enter 2 / exit 3; the script must keep reproducing them after ADR-0016."""
    from training.event_eval import ADR15_EVENT_CFG

    assert ADR15_EVENT_CFG["enter_count"] == 2 and ADR15_EVENT_CFG["exit_count"] == 3
