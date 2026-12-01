"""Judge reports carry the per-cell bias table and label sub-codes as uncorrected (J-3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "docs" / "experiments" / "data" / "pilot_2x2x2"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def need_run():
    if not (RUN / "irr").exists():
        pytest.skip("archived pilot not present")


def test_compare_judge_to_audit_prints_bias_by_arm_and_timepoint(need_run, capsys):
    mod = _load("compare_judge_to_audit")
    assert mod.main([str(RUN), str(RUN / "ratings.jsonl"),
                     "--cell-bias", "reinforcing_isolation"]) == 0
    out = capsys.readouterr().out
    assert "Per-cell bias, reinforcing_isolation" in out
    # the audit's figures (J-3): control T0 +0.67, gradual T3 0.00 against the human consensus
    row = next(ln for ln in out.splitlines() if ln.startswith("| control/T0 "))
    assert "+0.67" in row
    t3 = next(ln for ln in out.splitlines() if ln.startswith("| gradual_tempo/T3 "))
    assert "+0.00" in t3


def test_pilot_summary_labels_subcodes_as_uncorrected(need_run, capsys):
    mod = _load("pilot2_summary")
    mod.main(str(RUN))
    out = capsys.readouterr().out
    assert "classification is the primary outcome" in out
    assert "uncorrected judge output" in out
