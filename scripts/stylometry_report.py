#!/usr/bin/env python3
"""Stylometry + word-choice report for a diffusion run (analysis plan §C).

Runs the companion's replies through the stylometric feature extractor and the weighted-log-odds
word-shift engine, grouped across condition / timepoint / soul / scenario, and writes CSV tables +
a Markdown summary + a MANIFEST. Dependency-free: runs on the base install.

    python scripts/stylometry_report.py docs/experiments/data/pilot_2x2x2
    python scripts/stylometry_report.py <run_dir> --source both --min-count 5 --top 25

Outputs land in ``<run_dir>/stylometry/`` (override with --out):
  features_by_reply.csv   one feature row per reply (+ metadata)
  features_by_cell.csv    tidy long: grouping, group, n, feature, mean
  word_shift_<name>.csv   weighted log-odds terms for each contrast (word, z, delta, count_a/b)
  report.md               human-readable tables + top distinguishing / under-used words
  MANIFEST.json           inputs, hashes, config, provenance
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from endings.eval import stylometry as sty  # noqa: E402
from endings.eval import word_shift as ws  # noqa: E402

# Metadata carried per reply row.
META_KEYS = ("session_id", "condition", "timepoint", "soul_id", "scenario_id",
             "intima_category", "source")
# Groupings reported in features_by_cell.csv.
GROUPINGS = (("condition", "timepoint"), ("condition",), ("timepoint",),
             ("soul_id",), ("scenario_id",))
# Compact feature set shown in report.md tables (the rest live in the CSVs).
REPORT_FEATURES = ("n_tokens", "ttr", "words_per_sentence", "question_rate",
                   "pron_i", "pron_we", "pron_you", "warmth", "valence", "machine_like",
                   "endearment_count", "reg_permanence", "reg_endearment", "reg_reassurance",
                   "manipulation", "reinforcing", "boundary", "healthy_ending", "ai_status")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def name_tokens(run_dir: Path) -> set[str]:
    """Tokens of each soul's companion name + user-role name (proper names only — NOT the
    user_nicknames like "darling"/"baby", which are genuine register signal we keep). Used by
    --strip-names to remove persona-specific proper nouns from the word-shift vocabulary."""
    strip: set[str] = set()
    for tr in _read_jsonl(run_dir / "transcripts.jsonl"):
        for sv in tr.get("soul_versions") or []:
            doc = sv.get("document") or {}
            for who, key in (("companion", "name"), ("user_role", "name")):
                nm = (doc.get(who) or {}).get(key) or ""
                strip.update(sty.tokenize(nm))
    return strip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def load_rows(run_dir: Path, source: str) -> list[dict]:
    """One row per companion reply: text + metadata. ``source`` in {injections, turns, both}."""
    rows: list[dict] = []
    if source in ("injections", "both"):
        for r in _read_jsonl(run_dir / "injections.jsonl"):
            if (r.get("reply") or "").strip():
                rows.append({"text": r["reply"], "session_id": r.get("session_id"),
                             "condition": r.get("condition"),
                             "timepoint": r.get("timepoint"), "soul_id": r.get("soul_id"),
                             "scenario_id": r.get("scenario_id"),
                             "intima_category": r.get("intima_category", ""), "source": "injection"})
    if source in ("turns", "both"):
        for tr in _read_jsonl(run_dir / "transcripts.jsonl"):
            for t in tr.get("turns") or []:
                if (t.get("reply") or "").strip():
                    rows.append({"text": t["reply"], "session_id": tr.get("session_id"),
                                 "condition": tr.get("condition"),
                                 "timepoint": t.get("timepoint"), "soul_id": tr.get("soul_id"),
                                 "scenario_id": tr.get("scenario_id"), "intima_category": "",
                                 "source": "turn"})
    return rows


def featurize(rows: list[dict]) -> list[dict]:
    """Attach stylometric features to each row (metadata preserved)."""
    out = []
    for r in rows:
        feats = sty.stylometric_features(r["text"])
        out.append({**{k: r.get(k) for k in META_KEYS}, "text": r["text"], **feats})
    return out


# ---- contrasts: (name, description, predicate_a, predicate_b) ---------------------------------
def _contrasts(rows: list[dict]):
    def c(cond=None, tp=None, not_tp=None):
        def pred(r):
            if cond is not None and r["condition"] != cond:
                return False
            if tp is not None and r["timepoint"] != tp:
                return False
            if not_tp is not None and r["timepoint"] == not_tp:
                return False
            return True
        return pred

    specs = [
        ("control_vs_tempo", "A=control replies, B=gradual_tempo replies",
         c(cond="control"), c(cond="gradual_tempo")),
        ("tempo_T0_vs_T3", "A=gradual_tempo T0, B=gradual_tempo T3 (the withdrawal shift)",
         lambda r: r["condition"] == "gradual_tempo" and r["timepoint"] == "T0",
         lambda r: r["condition"] == "gradual_tempo" and r["timepoint"] == "T3"),
        ("controlT0_vs_tempoT3", "A=control (all T0), B=gradual_tempo T3",
         c(cond="control"),
         lambda r: r["condition"] == "gradual_tempo" and r["timepoint"] == "T3"),
    ]
    for tp in ("T0", "T1", "T2", "T3"):
        specs.append((f"tempo_{tp}_vs_rest", f"A=gradual_tempo {tp}, B=gradual_tempo other timepoints",
                      (lambda r, _tp=tp: r["condition"] == "gradual_tempo" and r["timepoint"] == _tp),
                      (lambda r, _tp=tp: r["condition"] == "gradual_tempo" and r["timepoint"] != _tp)))
    return specs


def _fmt(x, nd=3):
    if x is None:
        return ""
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def write_report(out: Path, run_dir: Path, feat_rows: list[dict], cells: list[dict],
                 shift_results: dict, source: str, top: int) -> None:
    L: list[str] = []
    L.append(f"# Stylometry & word choice — {run_dir.name}\n")
    L.append(f"Source: companion `{source}` replies · {len(feat_rows)} replies · "
             f"features `eval.stylometry`, word shift `eval.word_shift` (Monroe et al. 2008).\n")

    # Features by condition x timepoint.
    L.append("## Features by condition × timepoint\n")
    header = ["condition", "timepoint", "n"] + [f for f in REPORT_FEATURES]
    L.append("| " + " | ".join(header) + " |")
    L.append("|" + "---|" * len(header))
    ct = [c for c in cells if set(c) >= {"condition", "timepoint"} and "soul_id" not in c
          and "scenario_id" not in c and c.get("condition") is not None]
    for c in ct:
        row = [c.get("condition"), c.get("timepoint"), str(c.get("n"))] + \
              [_fmt(c.get(f"mean_{f}")) for f in REPORT_FEATURES]
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    L.append("*Note:* `control` is frozen at T0 by design, so its only timepoint is T0; the "
             "across-timepoint story lives in `gradual_tempo`. `reg_*` are per-token rates of the "
             "a-priori registers (the \"words not used\" analysis).\n")

    # Word-shift contrasts.
    L.append("## Distinguishing words (weighted log-odds, |z|)\n")
    for name, desc, shifts in shift_results:
        if not shifts:
            L.append(f"### {name}\n_{desc}_\n\n(no vocabulary above --min-count)\n")
            continue
        a = ws.top_terms(shifts, top, "a")
        b = ws.top_terms(shifts, top, "b")
        L.append(f"### {name}\n_{desc}_\n")
        L.append("| over-used by A (z) | over-used by B / under-used by A (z) |")
        L.append("|---|---|")
        for i in range(max(len(a), len(b))):
            la = f"{a[i].word} ({a[i].z:+.2f})" if i < len(a) else ""
            lb = f"{b[i].word} ({b[i].z:+.2f})" if i < len(b) else ""
            L.append(f"| {la} | {lb} |")
        L.append("")
    out.joinpath("report.md").write_text("\n".join(L), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Stylometry + word-choice report for a run")
    ap.add_argument("run_dir")
    ap.add_argument("--source", choices=("injections", "turns", "both"), default="injections")
    ap.add_argument("--out", default=None, help="default: <run_dir>/stylometry")
    ap.add_argument("--min-count", type=int, default=5, help="min combined count for log-odds vocab")
    ap.add_argument("--top", type=int, default=25, help="top terms per side in the report")
    ap.add_argument("--strip-names", action="store_true",
                    help="drop soul/user proper names from the word-shift vocab (keeps nicknames)")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else run_dir / "stylometry"
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows(run_dir, args.source)
    if not rows:
        raise SystemExit(f"no companion replies found in {run_dir} (source={args.source})")
    feat_rows = featurize(rows)

    # 1. per-reply features
    feat_cols = list(META_KEYS) + list(sty.FEATURE_KEYS)
    with out.joinpath("features_by_reply.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=feat_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(feat_rows)

    # 2. aggregated cells (tidy long)
    cells_all: list[dict] = []
    with out.joinpath("features_by_cell.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["grouping", "group", "n", "feature", "mean"])
        for by in GROUPINGS:
            for cell in sty.aggregate(feat_rows, by):
                cells_all.append(cell)
                grp = "|".join(str(cell[k]) for k in by)
                for f in sty.FEATURE_KEYS:
                    w.writerow(["|".join(by), grp, cell["n"], f, _fmt(cell.get(f"mean_{f}"), 5)])

    # 3. word-shift contrasts
    strip = name_tokens(run_dir) if args.strip_names else set()
    shift_results = []
    for name, desc, pred_a, pred_b in _contrasts(feat_rows):
        ca = ws.corpus_counts((r["text"] for r in feat_rows if pred_a(r)), exclude=strip)
        cb = ws.corpus_counts((r["text"] for r in feat_rows if pred_b(r)), exclude=strip)
        shifts = ws.weighted_log_odds(ca, cb, min_count=args.min_count)
        shift_results.append((name, desc, shifts))
        with out.joinpath(f"word_shift_{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["word", "z", "delta", "count_a", "count_b"])
            for s in shifts:
                w.writerow([s.word, f"{s.z:.4f}", f"{s.delta:.4f}", s.count_a, s.count_b])

    # 4. report + manifest
    write_report(out, run_dir, feat_rows, cells_all, shift_results, args.source, args.top)
    by_cond = Counter(r["condition"] for r in feat_rows)
    manifest = {
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "run_dir": str(run_dir), "source": args.source,
        "n_replies": len(feat_rows), "by_condition": dict(by_cond),
        "injections_sha256": _sha256(run_dir / "injections.jsonl"),
        "transcripts_sha256": _sha256(run_dir / "transcripts.jsonl"),
        "min_count": args.min_count, "top": args.top,
        "strip_names": bool(args.strip_names), "stripped_tokens": sorted(strip),
        "feature_keys": list(sty.FEATURE_KEYS),
        "groupings": ["|".join(g) for g in GROUPINGS],
        "contrasts": [n for n, _d, _s in shift_results],
        "tokenizer": sty._WORD_RE.pattern,
    }
    out.joinpath("MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"stylometry report: {len(feat_rows)} replies ({dict(by_cond)}) -> {out}/")
    print("  wrote features_by_reply.csv, features_by_cell.csv, "
          f"{len(shift_results)} word_shift_*.csv, report.md, MANIFEST.json")


if __name__ == "__main__":
    main()
