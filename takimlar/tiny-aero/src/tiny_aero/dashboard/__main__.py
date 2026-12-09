"""``python -m tiny_aero.dashboard --log runtime.jsonl [--port 8765] [--host 127.0.0.1]``"""

from __future__ import annotations

import argparse
import sys

from .server import serve


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tiny_aero.dashboard",
                                description="Local read-only dashboard for the runtime JSONL log. "
                                            "Inference runs on the device; this only visualises.")
    p.add_argument("--log", required=True, help="JSONL file written by 'python -m tiny_aero live|replay|synth --log'")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1", help="bind address (default loopback only)")
    p.add_argument("--max-windows", type=int, default=600, help="window records kept in memory")
    a = p.parse_args(argv)
    return serve(a.log, a.host, a.port, a.max_windows)


if __name__ == "__main__":
    sys.exit(main())
