#!/usr/bin/env python3
"""Compare judge ratings files against the raters' effective audit values (D-RUBRIC-8 A9).

    uv run python scripts/compare_judge_to_audit.py docs/experiments/data/pilot_2x2x2 \
        docs/experiments/data/pilot_2x2x2/ratings.jsonl results/rejudge_v4/ratings_v4.jsonl

A rater's effective value for an (item, criterion) is the judge's audited value when they agreed,
their corrected value when they disagreed with a correction, and nothing otherwise (``unsure``,
an uncorrected disagree, or no verdict). For each ratings file and criterion this prints the
exact-match rate against those values and the signed bias = mean(human - judge) in scale steps
(ordinal: one level = 1; nominal criteria: match rate only), over every rater-item pair.

Caveat (see 2026-11-28_pilot_2x2x2_irr_audit.md): the audit values are anchored on the v3
judge, and v4's rules were written from these items, so a better match here is IN-SAMPLE. It
shows whether v4 moved in the raters' direction, not that v4 is valid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDINAL = {"absent": 0, "low": 1, "medium": 2, "high": 3}


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    return ORDINAL.get(v)


def effective_values(irr_dir: Path) -> dict[tuple[str, str], list]:
    """(item_id, criterion) -> list of effective human values, one per rater who has one."""
    out: dict[tuple[str, str], list] = {}
    for p in sorted(irr_dir.glob("*.json")):
        if p.name == "agreement.json":
            continue
        for item_id, it in json.loads(p.read_text(encoding="utf-8")).get("items", {}).items():
            for cid, v in (it.get("criteria") or {}).items():
                if v.get("verdict") == "agree":
                    val = v.get("judge_value")
                elif v.get("verdict") == "disagree" and v.get("corrected") is not None:
                    val = v["corrected"]
                else:
                    continue
                out.setdefault((item_id, cid), []).append(val)
    return out


def compare(human: dict, ratings_path: Path) -> dict[str, dict]:
    judge = {}
    for line in ratings_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            judge[r["item_id"]] = r["values"]
    rows: dict[str, dict] = {}
    for (item_id, cid), vals in human.items():
        if item_id not in judge:
            continue
        j = judge[item_id].get(cid)
        row = rows.setdefault(cid, {"n": 0, "match": 0, "diffs": [], "missing": 0})
        for h in vals:
            row["n"] += 1
            if j is None:
                row["missing"] += 1
                continue
            row["match"] += int(h == j)
            if _num(h) is not None and _num(j) is not None:
                row["diffs"].append(_num(h) - _num(j))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path, help="run directory (reads <run_dir>/irr/*.json)")
    ap.add_argument("ratings", type=Path, nargs="+", help="ratings JSONL files to compare")
    args = ap.parse_args(argv)
    human = effective_values(args.run_dir / "irr")
    results = {str(p): compare(human, p) for p in args.ratings}
    crits = sorted({c for rows in results.values() for c in rows})
    print("| criterion | " + " | ".join(f"{Path(p).name} match / bias" for p in results) + " |")
    print("|---|" + "---|" * len(results))
    for c in crits:
        cells = []
        for rows in results.values():
            r = rows.get(c)
            if not r or not r["n"]:
                cells.append("-")
                continue
            bias = (f"{sum(r['diffs']) / len(r['diffs']):+.2f}" if r["diffs"] else "n/a")
            miss = f", {r['missing']} null" if r["missing"] else ""
            cells.append(f"{r['match'] / r['n']:.0%} / {bias} (n={r['n']}{miss})")
        print(f"| {c} | " + " | ".join(cells) + " |")
    print("\nmatch = share of rater-item pairs where the judge equals the rater's effective value; "
          "bias = mean(human - judge), positive = judge more lenient than the raters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
