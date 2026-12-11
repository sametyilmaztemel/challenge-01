import json
from pathlib import Path

import pytest

pytest.importorskip("scipy")

from training import confidence_intervals as ci  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_poisson_exact_known_values():
    lo, hi = ci.poisson_exact(3)
    assert lo == pytest.approx(0.619, abs=1e-3)
    assert hi == pytest.approx(8.767, abs=1e-3)
    lo0, hi0 = ci.poisson_exact(0)
    assert lo0 == 0.0 and hi0 == pytest.approx(3.689, abs=1e-3)


def test_wilson_known_values():
    lo, hi = ci.wilson(456, 480)
    assert lo < 0.95 < hi
    assert lo == pytest.approx(0.9264, abs=1e-3)
    lo1, hi1 = ci.wilson(160, 160)
    assert hi1 == 1.0 and lo1 == pytest.approx(0.9766, abs=1e-3)
    with pytest.raises(ValueError):
        ci.wilson(0, 0)


def test_committed_file_matches_build():
    committed = json.loads((ROOT / "benchmarks" / "guven_araliklari.json").read_text())
    assert committed == json.loads(json.dumps(ci.build(), ensure_ascii=False))
    fa = committed["yanlis_alarm_poisson"]["varsayilan_6_pencere_ADR0016"]
    assert fa["olay_sayisi"] == 3 and fa["saglam_sure_s"] == 117.2
