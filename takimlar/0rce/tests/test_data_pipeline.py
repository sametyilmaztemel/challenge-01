"""Data pipeline tests: impact injection physics/determinism, segmenting, test-set leakage audit."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from training.prepare_data import biquad_lowpass, contiguous_segments, inject_impact, lfilter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_impact_injection_deterministic_and_bounded():
    x = np.zeros((128, 6), np.float32)
    x[:, 2] = -9.8
    y1, p1 = inject_impact(x, np.random.default_rng(5), 100.0)
    y2, p2 = inject_impact(x, np.random.default_rng(5), 100.0)
    assert np.array_equal(y1, y2) and p1 == p2
    peak = np.abs(y1[:, :3] - x[:, :3]).max()
    assert 0.05 * 9.8 < peak < 8.5 * 9.8  # filtered peak never exceeds the injected amplitude
    assert np.isfinite(y1).all()


def test_biquad_dc_gain_and_attenuation():
    b, a = biquad_lowpass(20.0, 1000.0)
    step = lfilter(b, a, np.ones(2000))
    assert abs(step[-1] - 1.0) < 1e-6
    t = np.arange(4000) / 1000.0
    hi = lfilter(b, a, np.sin(2 * np.pi * 200 * t))
    assert np.abs(hi[1000:]).max() < 0.02


def test_contiguous_segments():
    t = np.array([0, 0.01, 0.02, 0.5, 0.51, 2.0])
    segs = contiguous_segments(t, 0.05)
    assert [(s.start, s.stop) for s in segs] == [(0, 3), (3, 5), (5, 6)]


def test_committed_test_set_has_no_train_flights():
    """Leakage audit on the committed test set: every sample's group must be a test-split flight."""
    ts = ROOT / "test-seti"
    if not (ts / "etiketler.csv").is_file():
        pytest.skip("test set not exported yet")
    cfg = json.loads((ROOT / "training/configs/dataset.json").read_text())
    test_flights = {f.lower().replace("_", "-") for f in cfg["split"]["test"]}
    other = {f.lower().replace("_", "-") for s in ("train", "val") for f in cfg["split"][s]}
    with open(ts / "etiketler.csv", encoding="utf-8") as f:
        groups = {r["grup"] for r in csv.DictReader(f)}
    assert groups <= test_flights and not groups & other
    names = sorted(p.name for p in (ts / "ornekler").glob("*.csv"))
    assert len(names) <= 500


# ---------------------------------------------------------------- raw-file verification (REP-02)
def test_raw_manifest_covers_all_flights():
    import json

    from training.prepare_data import FLIGHTS, RAW_MANIFEST

    m = json.loads(RAW_MANIFEST.read_text(encoding="utf-8"))
    names = [e["name"] for e in m["files"]]
    assert sorted(names) == sorted(f"{f}.mat" for f in FLIGHTS)
    for e in m["files"]:
        assert len(e["md5"]) == 32 and len(e["sha256"]) == 64 and e["bytes"] > 0


def test_verify_raw_files_detects_mismatch(tmp_path):
    import hashlib
    import json

    import pytest

    from training.prepare_data import verify_raw_files

    data = b"not a real mat file"
    (tmp_path / "A.mat").write_bytes(data)
    man = tmp_path / "files.json"
    entry = {"name": "A.mat", "bytes": len(data), "md5": hashlib.md5(data).hexdigest(),
             "sha256": hashlib.sha256(data).hexdigest()}
    man.write_text(json.dumps({"files": [entry]}))
    verify_raw_files(tmp_path, ["A"], man)  # passes
    (tmp_path / "A.mat").write_bytes(data + b"!")
    with pytest.raises(SystemExit, match="mismatch"):
        verify_raw_files(tmp_path, ["A"], man)
    with pytest.raises(SystemExit, match="missing"):
        verify_raw_files(tmp_path / "nope", ["A"], man)
