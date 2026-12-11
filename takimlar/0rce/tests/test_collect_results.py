"""training.collect_results: per-run code version is carried from run.json into the summary (REP-02)."""

from __future__ import annotations

import json

from training.collect_results import runs_summary


def _run(tmp_path, name, **extra):
    d = tmp_path / name
    d.mkdir()
    r = {"seed": 1, "val": {"macro_f1": 0.5, "balanced_accuracy": 0.5, "per_class": {"a": {"f1": 0.5}}},
         "config": {"model": "m"}, **extra}
    (d / "run.json").write_text(json.dumps(r))


def test_runs_summary_carries_run_commit(tmp_path):
    _run(tmp_path, "exp_s1", git_commit="abc123-dirty", git_sha="abc123")
    _run(tmp_path, "exp_s2", git_sha="def456")  # legacy run: only git_sha
    runs = runs_summary(tmp_path)["exp"]["runs"]
    by = {r["run"]: r for r in runs}
    assert by["exp_s1"]["git_commit"] == "abc123-dirty" and by["exp_s1"]["git_sha"] == "abc123"
    assert by["exp_s2"]["git_commit"] is None and by["exp_s2"]["git_sha"] == "def456"
