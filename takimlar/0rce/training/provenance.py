"""Code-version provenance for result JSONs (REP-01 / REP-02).

    from training.provenance import provenance
    result["provenance"] = provenance()

`git_commit` is `git describe --always --dirty --abbrev=40`: the full commit hash, with a `-dirty` suffix when
the working tree had uncommitted changes at run time (so a number cannot silently come from unreviewed code).
`onnx_sha256` is the SHA256 of the jury model in model/ at run time.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def git_commit() -> str:
    """Full commit hash, suffixed with '-dirty' if the tree has uncommitted changes; 'unknown' without git."""
    return _git("describe", "--always", "--dirty", "--abbrev=40") or "unknown"


def git_describe() -> str:
    """Human-readable `git describe --always --dirty` (tag-based if tags exist)."""
    return _git("describe", "--always", "--dirty") or "unknown"


def onnx_sha256(path: Optional[Path] = None) -> Optional[str]:
    p = Path(path) if path is not None else ROOT / "model" / "tinymotionnet.onnx"
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def provenance(onnx_path: Optional[Path] = None) -> Dict[str, Optional[str]]:
    c = git_commit()
    return {"git_commit": c, "git_dirty": c.endswith("-dirty") if c != "unknown" else None,
            "git_describe": git_describe(), "onnx_sha256": onnx_sha256(onnx_path)}
