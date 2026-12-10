"""Board-day tooling: device_update (head-only adaptation of the 3-output model) and the live rest summary."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from tiny_aero.io_csv import write_imu_csv  # noqa: E402
from training.device_update import update  # noqa: E402
from training.severity import SeverityNet, export_multi  # noqa: E402
from training.tinymotionnet import TinyMotionNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["normal", "abnormal_vibration", "impact_or_shock"]
FS, W = 375.0, 128


def _fixture(tmp_path: Path):
    torch.manual_seed(0)
    cfg = {"n_classes": 3, "widths": (8, 16, 32), "pool": True}
    base = TinyMotionNet(**cfg).eval()
    ck = {"model_cfg": cfg, "state_dict": base.state_dict(), "classes": CLASSES, "sample_rate_hz": FS, "window": W,
          "norm_mean": [0.0] * 6, "norm_std": [1.0] * 6, "accel_dc_removal": True}
    torch.save(ck, tmp_path / "base.pt")
    net = SeverityNet(base, "mlp32").eval()
    torch.save({"head_kind": "mlp32", "severity_head": net.severity_head.state_dict()}, tmp_path / "head.pt")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    export_multi(net, model_dir / "tinymotionnet.onnx", W)
    import hashlib

    digest = hashlib.sha256((model_dir / "tinymotionnet.onnx").read_bytes()).hexdigest()
    man = {"model_version": "test-v2", "onnx_file": "tinymotionnet.onnx", "onnx_sha256": digest, "classes": CLASSES,
           "sample_rate_hz": FS, "window": W, "input_name": "imu", "unknown_threshold": 0.5,
           "tidl_artifacts_dir": "tidl", "calibration": {"temperature": 0.7},
           "extra": {"tidl": {"onnx_sha256": digest}}}
    (model_dir / "manifest.json").write_text(json.dumps(man))
    (model_dir / "ood.json").write_text(json.dumps({"format": "x", "onnx_sha256": digest}))
    rec = tmp_path / "rec"
    rec.mkdir()
    for i, (lab, amp) in enumerate([("normal", 0.1), ("normal", 0.15), ("abnormal_vibration", 3.0),
                                    ("abnormal_vibration", 2.5)]):
        rng = np.random.default_rng(i)
        n = int(4 * FS)
        t = np.arange(n) / FS
        x = rng.normal(0, 0.03, (n, 6))
        x[:, 2] += 9.80665
        x[:, 0] += amp * np.sin(2 * np.pi * 50 * t)
        x[:, 3] += 0.02 * amp * np.sin(2 * np.pi * 50 * t)
        write_imu_csv(rec / f"{lab}_{i}.csv", t, x)
        (rec / f"{lab}_{i}.json").write_text(json.dumps({"label": lab}))
    return model_dir, rec


def test_device_update_keeps_trunk_and_severity(tmp_path):
    model_dir, rec = _fixture(tmp_path)
    out = tmp_path / "cand"
    res = update(rec, out, tmp_path / "base.pt", tmp_path / "head.pt", model_dir, tmp_path / "no-data",
                 epochs=40, rehearsal_per_class=0)
    assert res["windows"] > 0 and res["class_counts"][2] == 0
    c = res["checks"]
    assert c["onnx_vs_torch_logits_max_abs"] < 1e-4
    assert c["severity_vs_deployed_max_abs"] < 1e-5 and c["embedding_vs_deployed_max_abs"] < 1e-5
    assert res["leave_one_recording_out"] is not None
    assert res["uav_forgetting"] is None  # no UAV data dir given: reported as missing, not invented
    man = json.loads((out / "manifest.json").read_text())
    assert man["model_version"] == "test-v2-ftdev"
    assert man["tidl_artifacts_dir"] is None and "tidl" not in man["extra"]  # must be recompiled
    assert man["calibration"] is None  # temperature belonged to the old head
    assert man["onnx_sha256"] == res["onnx_sha256"]
    ood = json.loads((out / "ood.json").read_text())
    assert ood["onnx_sha256"] == res["onnx_sha256"] and ood["inherited_from_onnx_sha256"]
    calib = np.load(out / "calib.npy")
    assert calib.shape[1:] == (6, 1, W) and np.isfinite(calib).all()
    # the deployed directory itself is untouched
    assert json.loads((model_dir / "manifest.json").read_text())["model_version"] == "test-v2"


def test_device_update_refuses_to_overwrite_model_dir(tmp_path):
    model_dir, rec = _fixture(tmp_path)
    with pytest.raises(SystemExit):
        update(rec, model_dir, tmp_path / "base.pt", tmp_path / "head.pt", model_dir, tmp_path / "no-data",
               epochs=1, rehearsal_per_class=0)
    with pytest.raises(SystemExit):
        update(rec, tmp_path / "c2", tmp_path / "base.pt", tmp_path / "head.pt", model_dir, tmp_path / "no-data",
               epochs=1, rehearsal_per_class=0, rehearsal_weight=1.0)


def _write_log(p: Path, source: str, labels):
    with open(p, "w") as f:
        for i, lab in enumerate(labels):
            f.write(json.dumps({"kind": "window", "source": source, "predicted": lab, "t_mono": i}) + "\n")
        f.write(json.dumps({"kind": "event", "state": "NORMAL"}) + "\n")
        f.write(json.dumps({"kind": "summary", "samples": 7500, "elapsed_s": 20.0, "infer_mean_ms": 1.0}) + "\n")


@pytest.mark.parametrize("source,labels,code", [
    ("icm20948-spi", ["idle"] * 50 + ["normal"] * 5, 0),
    ("icm20948-spi", ["idle"] * 10 + ["impact_or_shock"] * 10, 3),  # too many alarms at rest
    ("replay:x.csv", ["idle"] * 20, 3),  # not the live sensor
])
def test_live_summary(tmp_path, source, labels, code):
    log, out = tmp_path / "l.jsonl", tmp_path / "o.json"
    _write_log(log, source, labels)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "live_summary.py"), str(log), str(out)],
                       capture_output=True, text=True)
    assert r.returncode == code, r.stdout + r.stderr
    d = json.loads(out.read_text())
    assert d["pencere"] == len(labels) and d["olculen_hiz_hz"] == pytest.approx(375.0)


@pytest.mark.parametrize("script", ["board_day.sh", "demo.sh"])
def test_shell_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / script)]).returncode == 0
