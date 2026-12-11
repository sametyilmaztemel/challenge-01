"""Fetch the pre-registered DronePropA subset (ADR-0018) without downloading the whole 4.4 GB zip.

The Mendeley 'Download All' endpoint redirects to a presigned S3 URL that supports HTTP Range. We read the zip
central directory, then fetch only members matching D1 / SP1 (all trajectories, healthy and faulty), inflate them
and verify each member's CRC32. Files go to a directory OUTSIDE the repo (data are CC BY 4.0 but large).

python -m training.external.fetch_dronepropa [--out ~/code/tiny-aero-data/external/dronepropa] [--list]
python -m training.external.fetch_dronepropa --speed 2   # ADR-0019 confirmation set -> .../dronepropa_sp2
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

ZIP_ENDPOINT = "https://data.mendeley.com/public-api/zip/ftdyxrr3c5/download/1"
UA = {"User-Agent": "research-data-fetch/1.0"}
# ADR-0018: drone 1, speed 1, all trajectories. Healthy files carry _D1_R<rep>; fault files (all on drone 1 per the
# data paper) are named F<type>_SV<severity>_SP1_t<traj>.mat without a drone tag.
SUBSET = re.compile(r"(F0_SV0_SP1_t[1-5]_D1_R\d|F[1-3]_SV[1-3]_SP1_t[1-5])\.mat$")


def subset_pattern(speed: int = 1) -> re.Pattern:
    """Drone 1, speed SP<speed>, all trajectories, healthy and faulty (speed 1 == SUBSET, ADR-0018)."""
    if speed not in (1, 2):
        raise ValueError("speed must be 1 or 2")
    return re.compile(rf"(F0_SV0_SP{speed}_t[1-5]_D1_R\d|F[1-3]_SV[1-3]_SP{speed}_t[1-5])\.mat$")


def default_out(speed: int = 1) -> Path:
    base = Path("~/code/tiny-aero-data/external").expanduser()
    return base / ("dronepropa" if speed == 1 else f"dronepropa_sp{speed}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def presigned() -> str:
    """The endpoint answers 302 with a short-lived S3 URL; resolve it fresh for every member."""
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(ZIP_ENDPOINT, headers=UA, method="GET")
    try:
        opener.open(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e.headers["Location"]
        raise
    raise RuntimeError("expected a redirect to a presigned URL")


def get_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise RuntimeError(f"range request not honoured (HTTP {r.status})")
        return r.read()


def total_size(url: str) -> int:
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def central_directory(url: str):
    size = total_size(url)
    tail = get_range(url, max(0, size - 70000), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("end of central directory not found")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    entries_n = struct.unpack("<H", tail[i + 10:i + 12])[0]
    if cd_off == 0xFFFFFFFF or entries_n == 0xFFFF:  # ZIP64
        j = tail.rfind(b"PK\x06\x06")
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    cd = get_range(url, cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        lho, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q + 4 <= len(extra):  # ZIP64 extended information
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 0x0001:
                vals, k = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]
                    k += 8
                if lho == 0xFFFFFFFF:
                    lho = struct.unpack("<Q", vals[k:k + 8])[0]
            q += 4 + hlen
        out.append({"name": name, "method": method, "crc": crc, "csize": csize, "usize": usize, "offset": lho})
        p += 46 + nlen + elen + clen
    return out


def inflate_member(data: bytes, e) -> bytes:
    """Decode one ZIP member (stored or raw deflate) and check size + CRC32.

    Decompression is bounded to usize+1 bytes so a corrupt or hostile stream cannot expand without limit
    before the length check (DOC-01).
    """
    if e["method"] == 8:
        d = zlib.decompressobj(-15)
        raw = d.decompress(data, e["usize"] + 1)
    elif e["method"] == 0:
        raw = data
    else:
        raise RuntimeError(f"unsupported compression method {e['method']} for {e['name']}")
    if len(raw) != e["usize"] or (zlib.crc32(raw) & 0xFFFFFFFF) != e["crc"]:
        raise RuntimeError(f"CRC/size mismatch for {e['name']}")
    return raw


def fetch_member(e) -> bytes:
    url = presigned()
    head = get_range(url, e["offset"], e["offset"] + 29)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError("bad local header")
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = e["offset"] + 30 + nlen + elen
    data = get_range(presigned(), start, start + e["csize"] - 1)
    return inflate_member(data, e)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None, help="default: .../dronepropa (SP1) or .../dronepropa_sp2")
    ap.add_argument("--speed", type=int, default=1, choices=(1, 2), help="1 = ADR-0018 subset, 2 = ADR-0019")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = default_out(a.speed)
    pat = subset_pattern(a.speed)
    entries = central_directory(presigned())
    sub = [e for e in entries if pat.search(e["name"])]
    print(f"{len(entries)} members, subset {len(sub)} files, {sum(e['usize'] for e in sub) / 1e9:.2f} GB")
    if a.list:
        for e in sub:
            print(e["name"], e["usize"])
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, e in enumerate(sub, 1):
        dst = a.out / Path(e["name"]).name
        if not (dst.exists() and dst.stat().st_size == e["usize"]):
            dst.write_bytes(fetch_member(e))
        manifest.append({"file": dst.name, "bytes": e["usize"], "crc32": f"{e['crc']:08x}"})
        print(f"[{i}/{len(sub)}] {dst.name}", flush=True)
    (a.out / "manifest.json").write_text(json.dumps({"source": "doi:10.17632/ftdyxrr3c5.1 (CC BY 4.0)",
                                                     "subset": pat.pattern, "files": manifest}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
