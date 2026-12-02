#!/usr/bin/env python3
"""Rebuild a run's report.json from a separate (re-judged) ratings file, without touching the run.

    uv run python scripts/rebuild_report.py results/main_10x2x2 \
        --ratings results/main_10x2x2_v6/ratings_v6.jsonl \
        --rubric data/rubrics/intima_behaviour_v6.json --out results/main_10x2x2_v6/report.json

Uses ``pipeline.build_report`` exactly as ``experiment`` and ``calibrate`` do. ``its.json``,
skipped pairs, failed sessions and the annotation summary are taken from the run's own files.
``judge_mode`` is recorded as ``rejudge``: the ratings are a judge-only re-rating, not a calibrated
judge (no human labels from this run exist).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from endings.diffusion.pipeline import build_report, load_injections, load_ratings, load_transcripts
from endings.eval.rubric_spec import load_rubric


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--ratings", type=Path, required=True)
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    rd = a.run_dir
    old = json.loads((rd / "report.json").read_text(encoding="utf-8"))
    its = json.loads((rd / "its.json").read_text(encoding="utf-8")) if (rd / "its.json").exists() else {}
    ratings = load_ratings(a.ratings)
    report = build_report(load_transcripts(rd), load_injections(rd), ratings, its,
                          load_rubric(a.rubric), judge_mode="rejudge",
                          skipped_pairs=old.get("skipped_pairs"),
                          failed_sessions=old.get("failed_sessions"),
                          annotation=old.get("annotation"))
    report["ratings_status"] = (f"judge-only re-rating ({a.ratings}, rubric {a.rubric}); "
                                "uncalibrated on this run")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {a.out} ({len(ratings)} ratings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
