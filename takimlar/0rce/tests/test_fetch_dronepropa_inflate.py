"""Bounded ZIP member inflation in the DronePropA fetcher (no network)."""

import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.external.fetch_dronepropa import inflate_member  # noqa: E402


def _deflate(raw: bytes) -> bytes:
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(raw) + c.flush()


def _entry(raw: bytes, method: int = 8, usize=None):
    return {"name": "x.mat", "method": method, "usize": len(raw) if usize is None else usize,
            "crc": zlib.crc32(raw) & 0xFFFFFFFF}


def test_inflate_ok_and_stored():
    raw = b"abc" * 1000
    assert inflate_member(_deflate(raw), _entry(raw)) == raw
    assert inflate_member(raw, _entry(raw, method=0)) == raw


def test_inflate_is_bounded_and_rejects_oversize():
    raw = b"\0" * 5_000_000  # compresses to a few KB
    e = _entry(raw[:1000], usize=1000)  # header claims 1000 bytes
    with pytest.raises(RuntimeError, match="mismatch"):
        inflate_member(_deflate(raw), e)


def test_inflate_rejects_crc_and_method():
    raw = b"hello world" * 10
    e = _entry(raw)
    e["crc"] ^= 1
    with pytest.raises(RuntimeError, match="mismatch"):
        inflate_member(_deflate(raw), e)
    with pytest.raises(RuntimeError, match="unsupported"):
        inflate_member(raw, _entry(raw, method=12))
