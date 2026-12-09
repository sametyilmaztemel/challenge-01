"""Safe CSV I/O for IMU windows and recordings.

Window/recording CSV format (UTF-8, '.' decimal separator, header required):

    t,ax,ay,az,gx,gy,gz
    0.000,0.12,-0.03,9.79,0.001,-0.002,0.000
    ...

t: seconds (monotonic, relative), a*: m/s^2, g*: rad/s.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .contracts import CHANNELS

HEADER = ("t",) + CHANNELS
MAX_CSV_BYTES = 64 * 1024 * 1024  # refuse absurdly large inputs


class CsvFormatError(ValueError):
    pass


def read_imu_csv(path: Path, max_rows: int = 2_000_000) -> Tuple[np.ndarray, np.ndarray]:
    """Return (t[N], x[N,6]) as float32/float64. Raises CsvFormatError on any malformed input."""
    path = Path(path)
    if not path.is_file():
        raise CsvFormatError(f"not a file: {path}")
    if path.stat().st_size > MAX_CSV_BYTES:
        raise CsvFormatError(f"file too large: {path}")
    ts: List[float] = []
    rows: List[List[float]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise CsvFormatError(f"empty file: {path}") from None
        header = [h.strip() for h in header]
        if tuple(header) != HEADER:
            raise CsvFormatError(f"{path.name}: header must be {','.join(HEADER)}, got {','.join(header)}")
        for lineno, row in enumerate(reader, start=2):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != len(HEADER):
                raise CsvFormatError(f"{path.name}:{lineno}: expected {len(HEADER)} columns, got {len(row)}")
            try:
                vals = [float(c) for c in row]
            except ValueError:
                raise CsvFormatError(f"{path.name}:{lineno}: non-numeric value") from None
            ts.append(vals[0])
            rows.append(vals[1:])
            if len(rows) > max_rows:
                raise CsvFormatError(f"{path.name}: more than {max_rows} rows")
    if not rows:
        raise CsvFormatError(f"{path.name}: no data rows")
    return np.asarray(ts, dtype=np.float64), np.asarray(rows, dtype=np.float32)


def write_imu_csv(path: Path, t: np.ndarray, x: np.ndarray, decimals: int = 6) -> None:
    if x.ndim != 2 or x.shape[1] != len(CHANNELS) or len(t) != len(x):
        raise ValueError("x must be [N,6] and t must be [N]")
    fmt = "{:.%df}" % decimals
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for ti, row in zip(t, x):
            if not (math.isfinite(float(ti)) and np.all(np.isfinite(row))):
                raise ValueError("refusing to write non-finite values")
            w.writerow([fmt.format(float(ti))] + [fmt.format(float(v)) for v in row])
