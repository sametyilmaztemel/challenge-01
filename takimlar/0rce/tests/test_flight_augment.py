"""ADR-0021 flight-level augmentations and per-flight AdaBN."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training import flight_augment as fa  # noqa: E402
from training.train import augment_batch  # noqa: E402

FS = 375.0


def _sine(f=30.0, B=4, W=128):
    t = np.arange(W) / FS
    x = np.zeros((B, W, 6), np.float32)
    x[..., :] = np.sin(2 * np.pi * f * t)[None, :, None]
    return x


def test_group_gain_independent_per_group_and_bounded():
    x = np.ones((50, 16, 6), np.float32)
    y = fa.group_gain(x, np.random.default_rng(0))
    ga, gg = y[:, 0, 0], y[:, 0, 3]
    assert np.all((ga >= 0.75) & (ga <= 1.25)) and np.all((gg >= 0.75) & (gg <= 1.25))
    assert np.allclose(y[..., :3], ga[:, None, None]) and np.allclose(y[..., 3:], gg[:, None, None])
    assert not np.allclose(ga, gg)
    assert np.all(x == 1)  # input not modified


def test_time_scale_identity_and_frequency_shift():
    x = _sine()
    assert np.allclose(fa.time_scale(x, np.random.default_rng(0), p=0.0), x)
    y = fa.time_scale(x, np.random.default_rng(0), p=1.0, lo=1.1, hi=1.1)
    W = x.shape[1]
    c = (W - 1) // 2
    assert np.isclose(y[0, c, 0], x[0, c, 0], atol=0.05)  # centre fixed
    fx = np.argmax(np.abs(np.fft.rfft(x[0, :, 0])))
    fy = np.argmax(np.abs(np.fft.rfft(y[0, :, 0])))
    assert fy >= fx  # compression raises the dominant frequency


def test_band_noise_in_band_and_relative_level():
    x = _sine(f=10.0, B=64)
    rng = np.random.default_rng(1)
    y = fa.band_noise(x, rng, FS, p=1.0, f_lo=40.0, f_hi=40.0, bw=10.0, rel_max=0.15)
    n = y - x
    spec = np.abs(np.fft.rfft(n, axis=1)) ** 2
    freqs = np.fft.rfftfreq(x.shape[1], 1 / FS)
    inband = np.abs(freqs - 40.0) <= 5.0
    assert spec[:, inband].sum() / spec.sum() > 0.999
    rms = np.sqrt((n ** 2).mean(1))
    assert np.all(rms <= 0.15 * x.std(1) + 1e-5)
    assert np.allclose(fa.band_noise(x, rng, FS, p=0.0), x)


def test_augment_batch_default_unchanged():
    """Without the ADR-0021 keys the augmentation (and RNG consumption) is exactly as before."""
    x = np.random.default_rng(3).normal(size=(8, 32, 6)).astype(np.float32)
    cfg = {"rotate": 1.0, "rotate_mode": "yaw_flip", "scale": 0.1, "noise": 0.02}
    r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    a = augment_batch(x, r1, cfg)
    b = augment_batch(x, r2, cfg, fs=FS)
    assert np.array_equal(a, b) and r1.random() == r2.random()
    full = {**cfg, "group_gain": [0.75, 1.25], "time_scale": {"p": 0.5, "lo": 0.9, "hi": 1.1},
            "band_noise": {"p": 0.5, "f_lo": 2.0, "f_hi": 45.0, "bw": 10.0, "rel_max": 0.15}}
    c = augment_batch(x, np.random.default_rng(5), full, fs=FS)
    assert c.shape == x.shape and c.dtype == np.float32 and np.isfinite(c).all()


def test_adabn_uses_target_stats_and_leaves_model_unchanged():
    from training.tinymotionnet import TinyMotionNet

    torch.manual_seed(0)
    m = TinyMotionNet(n_classes=3, widths=(4, 8, 8))
    m.eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}

    def to_input(xb):
        return torch.from_numpy(np.ascontiguousarray(np.transpose(xb, (0, 2, 1))[:, :, None, :]).astype(np.float32))

    rng = np.random.default_rng(0)
    xs = (rng.normal(size=(64, 32, 6)) * 5 + 3).astype(np.float32)
    p = fa.adabn_proba(m, xs, xs[:10], to_input, bs=16)
    assert p.shape == (10, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k
    with torch.no_grad():
        p0 = torch.softmax(m(to_input(xs[:10])), 1).numpy()
    assert not np.allclose(p, p0, atol=1e-4)  # shifted target data -> adapted statistics change the output
    assert np.allclose(p, fa.adabn_proba(m, xs, xs[:10], to_input, bs=16))  # deterministic
