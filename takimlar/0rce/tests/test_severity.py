import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from training.severity import (  # noqa: E402
    OUTPUT_NAMES,
    SEVERITY_CLASSES,
    SeverityNet,
    export_multi,
    logits_identity,
    real_severity_split,
    severity_label,
    severity_labels,
)
from training.export_onnx import export  # noqa: E402
from training.tinymotionnet import TinyMotionNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = Path("~/code/tiny-aero-data/model_candidates/severity_v1").expanduser()


def test_label_mapping_from_flight_ids():
    assert SEVERITY_CLASSES == ["yok", "hafif", "agir"]
    assert severity_label("NO_FAULT1") == 0
    assert severity_label("NO_FAULT6") == 0
    assert severity_label("FAULT_M4_5") == 1
    assert severity_label("FAULT_M3_10") == 2
    assert severity_labels(["FAULT_M1_5", "FAULT_M6_10", "NO_FAULT2"]).tolist() == [1, 2, 0]
    for bad in ("FAULT_M1_7", "FAULT_M1", "foo", "FAULT_M1_50"):
        with pytest.raises(ValueError):
            severity_label(bad)


def test_real_split_drops_impact_windows():
    x = np.zeros((4, 128, 6), np.float32)
    y = np.array([0, 1, 2, 1])
    g = np.array(["NO_FAULT4", "FAULT_M3_5", "FAULT_M3_5", "FAULT_M3_10"])
    xs, ys, gs = real_severity_split(x, y, g)
    assert len(xs) == 3 and ys.tolist() == [0, 1, 2] and gs.tolist() == ["NO_FAULT4", "FAULT_M3_5", "FAULT_M3_10"]


def _toy_base(seed=0):
    torch.manual_seed(seed)
    m = TinyMotionNet(3, widths=(8, 16, 32))
    for blk in m.features:  # non-trivial BN statistics so that folding is exercised
        blk.bn.running_mean.uniform_(-0.5, 0.5)
        blk.bn.running_var.uniform_(0.5, 2.0)
    return m.eval()


def test_trunk_and_head_frozen_and_eval():
    net = SeverityNet(_toy_base(), "mlp32")
    net.train()
    assert not any(p.requires_grad for p in net.features.parameters())
    assert not any(p.requires_grad for p in net.head.parameters())
    assert all(p.requires_grad for p in net.severity_head.parameters())
    assert not net.features.training and net.severity_head.training


def test_multi_output_export_and_logits_identity_helper(tmp_path):
    base = _toy_base(1)
    single = tmp_path / "single.onnx"
    multi = tmp_path / "multi.onnx"
    ref = TinyMotionNet(3, widths=(8, 16, 32))
    ref.load_state_dict(base.state_dict())
    export(ref, single)  # folds BN in place on ref (the deployed single-output path)
    net = SeverityNet(_toy_base(1), "linear")
    export_multi(net, multi)
    sess = ort.InferenceSession(str(multi), providers=["CPUExecutionProvider"])
    outs = sess.get_outputs()
    assert [o.name for o in outs] == OUTPUT_NAMES
    assert [list(o.shape) for o in outs] == [[1, 3], [1, 3], [1, 32]]
    xs = np.random.default_rng(0).normal(size=(16, 6, 1, 128)).astype(np.float32)
    assert logits_identity(single, multi, xs) == 0.0
    with torch.no_grad():
        _, sev, emb = net.eval()(torch.from_numpy(xs))
    got = [sess.run(OUTPUT_NAMES[1:], {"imu": xs[i:i + 1]}) for i in range(len(xs))]
    assert np.abs(np.concatenate([g[0] for g in got]) - sev.numpy()).max() < 1e-4
    assert np.abs(np.concatenate([g[1] for g in got]) - emb.numpy()).max() < 1e-4


def test_logits_identity_detects_difference(tmp_path):
    a, b = tmp_path / "a.onnx", tmp_path / "b.onnx"
    export(_toy_base(1), a)
    export(_toy_base(2), b)
    xs = np.random.default_rng(1).normal(size=(4, 6, 1, 128)).astype(np.float32)
    assert logits_identity(a, b, xs) > 0.0


@pytest.mark.skipif(not (CANDIDATE / "tinymotionnet.onnx").exists(), reason="severity candidate not built")
def test_candidate_has_three_outputs_and_manifest():
    onnx_path = CANDIDATE / "tinymotionnet.onnx"
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].name == "imu" and list(sess.get_inputs()[0].shape) == [1, 6, 1, 128]
    assert [(o.name, list(o.shape)) for o in sess.get_outputs()] == [
        ("logits", [1, 3]), ("severity_logits", [1, 3]), ("embedding", [1, 96])]
    man = json.loads((CANDIDATE / "manifest.json").read_text())
    import hashlib

    assert man["onnx_sha256"] == hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    assert man["extra"]["outputs"] == OUTPUT_NAMES
    assert man["extra"]["severity"]["classes"] == SEVERITY_CLASSES
    assert "tidl" not in man["extra"]
    deployed = ROOT / "model" / "tinymotionnet.onnx"
    if deployed.exists():
        xs = np.random.default_rng(2).normal(size=(32, 6, 1, 128)).astype(np.float32)
        assert logits_identity(onnx_path, deployed, xs) == 0.0
