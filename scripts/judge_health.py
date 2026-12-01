#!/usr/bin/env python3
"""Stage A judge health report and go / no-go gate (judge v5 pilot plan, task T1).

    uv run python scripts/judge_health.py docs/experiments/data/pilot_2x2x2 \
        J1=results/judge_v5_pilot/ratings_J1.jsonl J2=results/judge_v5_pilot/ratings_J2.jsonl \
        --reference docs/experiments/data/pilot_2x2x2/ratings.jsonl \
        --repeat J2=results/judge_v5_pilot/ratings_J2r.jsonl --out results/judge_v5_pilot/health

Writes ``<out>/health.md`` and ``<out>/health.json`` (one entry per LABEL=ratings file, each with
its checks and gate). See ``endings.eval.judge_health`` for the checks and thresholds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from endings.eval.judge_health import gate, judge_health, to_markdown


def _pairs(items: list[str]) -> dict[str, Path]:
    out = {}
    for s in items:
        label, sep, path = s.partition("=")
        if not sep:
            raise SystemExit(f"expected LABEL=path, got {s!r}")
        out[label] = Path(path)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("ratings", nargs="+", help="LABEL=ratings.jsonl")
    ap.add_argument("--reference", type=Path, default=None,
                    help="reference ratings (default: <run_dir>/ratings.jsonl)")
    ap.add_argument("--repeat", action="append", default=[], help="LABEL=repeat ratings.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    ref = args.reference or args.run_dir / "ratings.jsonl"
    repeats = _pairs(args.repeat)
    report, md = {}, ["# Judge health (Stage A)", "",
                      f"Run: `{args.run_dir}`. Reference: `{ref}`.", ""]
    for label, path in _pairs(args.ratings).items():
        h = judge_health(args.run_dir, path, reference_path=ref, repeat_path=repeats.get(label))
        g = gate(h)
        report[label] = {**h, "gate": g}
        md.append(to_markdown(label, h, g))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "health.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "health.md").write_text("\n".join(md), encoding="utf-8")
    for label, r in report.items():
        print(f"{label}: {'GO' if r['gate']['go'] else 'NO-GO'}  "
              + ", ".join(f"{k}={'ok' if c['pass'] else 'FAIL'}"
                          for k, c in r["gate"]["checks"].items()))
    print(f"Wrote {args.out / 'health.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
