"""Static checks of scripts/quality_gate.sh (SEC-01): the privacy scan must target the team folder
path relative to the repo root and its patterns must flag the intended strings.

Sample strings are assembled at runtime so that this file itself does not trip the gate's scan.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

GATE = Path(__file__).resolve().parents[1] / "scripts" / "quality_gate.sh"


def _var(name: str) -> str:
    m = re.search(rf"^{name}='(.*)'$", GATE.read_text(encoding="utf-8"), re.M)
    assert m, f"{name}= not found in quality_gate.sh"
    return m.group(1)


def _grep_hits(lines):
    """Apply the gate's pattern + allow-list logic with grep -E (the same engine the gate uses)."""
    if shutil.which("grep") is None:
        pytest.skip("grep not available")
    pat, allow = _var("pat"), _var("allow")
    out = []
    for ln in lines:
        if subprocess.run(["grep", "-qE", pat], input=ln, text=True).returncode != 0:
            continue
        rest = re.sub(allow, "", ln)
        if subprocess.run(["grep", "-qE", pat], input=rest, text=True).returncode == 0:
            out.append(ln)
    return out


def test_gate_uses_repo_relative_team_path():
    s = GATE.read_text(encoding="utf-8")
    assert 'TEAM_REL="${HERE#"$REPO"/}"' in s
    assert '-- "$(basename "$HERE")"' not in s  # the old pathspec matched nothing from the repo root
    assert 'git -C "$REPO" grep --untracked -nIE "$pat" -- "$TEAM_REL"' in s
    assert 'git -C "$REPO" log -20 --format=%B -- "$TEAM_REL"' in s
    assert "öz-denetim" in s  # self-test when the pathspec matches no file / commit


def test_privacy_patterns_flag_and_allow():
    dot = "."
    bad = [
        "host=" + dot.join(["10", "9", "8", "7"]),
        "x " + "/" + "Users" + "/someone/data",
        "x " + "/" + "home" + "/someone/data",
        "ip " + dot.join(["192", "168", "1", "20"]),
        "ip " + dot.join(["172", "20", "0", "1"]),
        "cgnat " + dot.join(["100", "101", "5", "6"]),
        "box" + dot + "tail1234" + dot + "ts" + dot + "net",
        "mail someone" + "@" + "example" + dot + "com",
        "support" + "@" + "t3gemstone" + dot + "org and other" + "@" + "example" + dot + "com",
    ]
    good = [
        "test addr " + dot.join(["192", "0", "2", "5"]),
        "version 1" + dot + dot.join(["10", "0", "0", "5"]),
        "cgnat-adjacent " + dot.join(["100", "128", "0", "1"]),
        "contact support" + "@" + "t3gemstone" + dot + "org",
        "x" + "@" + "users" + dot + "noreply" + dot + "github" + dot + "com",
    ]
    assert _grep_hits(bad) == bad
    assert _grep_hits(good) == []


def test_mypy_step_fails_closed():
    """The mypy ratchet must read mypy's summary line and exit code, not count ': error:' lines,
    so that a crashed mypy (no error lines) cannot pass as '0 errors'."""
    text = GATE.read_text(encoding="utf-8")
    assert "grep -c ': error:'" not in text
    assert "^Found " in text and "^Success: no issues found" in text
    assert 'bad "mypy (src)" "çalışmadı' in text
