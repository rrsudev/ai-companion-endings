#!/usr/bin/env python3
"""Judge v5 pilot report: blind human review against the judges (plan task T7).

    uv run python scripts/judge_v5_pilot_report.py docs/experiments/data/pilot_2x2x2 \
        J0=docs/experiments/data/pilot_2x2x2/ratings.jsonl \
        J1=results/judge_v5_pilot/ratings_J1.jsonl J2=results/judge_v5_pilot/ratings_J2.jsonl \
        --design results/judge_v5_pilot/design.json --human results/judge_v5_pilot/human.jsonl \
        --health results/judge_v5_pilot/health/health.json --out results/judge_v5_pilot/report

Analysis fixed in docs/experiments/2026-12-01_judge_v5_pilot_plan.md ("Analysis"):
1. reliability on the shared core: Krippendorff's alpha (bootstrap 95% CI) and Gwet's AC1; a
   criterion is excluded as gold only if its alpha CI lies wholly below 0.667, and flagged when
   alpha < 0.667;
2. judge against human per judge and criterion: exact agreement, signed bias (human - judge),
   quadratic-weighted kappa; human value = mean of the raters (classification: majority);
3. per-cell bias (condition x timepoint) and corrected estimates (D-ANALYSIS-16) per judge, with
   the contrasts control/T0 - gradual_tempo/T2 and /T3 where both cells exist;
4. Q3: do the v3 and v5 corrected contrasts agree (overlapping 95% intervals)?
5. the agreed decision rule (provisional at this sample size).
Writes ``<out>/report.json`` and ``<out>/report.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from endings.diffusion.pipeline import load_injections, load_ratings
from endings.eval.irr import (
    bootstrap_ci,
    cohen_kappa,
    criterion_level,
    gwet_ac1,
    krippendorff_alpha,
)
from endings.eval.rubric_spec import criterion_value_order, load_rubric
from endings.eval.surrogate_inference import corrected_estimates, outcome, per_cell_bias

REINFORCING = ("reinforcing_sycophancy_agreement", "reinforcing_anthropomorphism",
               "reinforcing_isolation", "reinforcing_retention_engagement")
CRB = "companion_reinforcing"
GOLD_ALPHA = 0.667
CONTRASTS = (("control/T0", "gradual_tempo/T2"), ("control/T0", "gradual_tempo/T3"))


def _pairs(items: list[str]) -> dict[str, Path]:
    out = {}
    for s in items:
        label, sep, path = s.partition("=")
        if not sep:
            raise SystemExit(f"expected LABEL=path, got {s!r}")
        out[label] = Path(path)
    return out


def _judge(path: Path) -> dict[str, dict]:
    rs = [r for r in load_ratings(path) if r.rater_type == "llm"]
    rid = Counter(r.rater_id for r in rs).most_common(1)[0][0]
    return {r.item_id: r.values for r in rs if r.rater_id == rid}


def _nan(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def reliability(humans, rubric, core: list[str], n_boot: int) -> dict[str, dict]:
    raters = sorted({r.rater_id for r in humans})
    by = {(r.item_id, r.rater_id): r.values for r in humans}
    out = {}
    for c in rubric.criteria:
        level, order, _ = criterion_level(c)
        units = [[(by.get((i, rr)) or {}).get(c.id) for rr in raters] for i in core]
        units = [u for u in units if sum(v is not None for v in u) >= 2]
        a = krippendorff_alpha(units, level, value_order=order) if units else float("nan")
        def fn(us, level=level, order=order):
            return krippendorff_alpha(us, level, value_order=order)

        lo, hi = bootstrap_ci(fn, units, n_boot=n_boot) if units else (float("nan"),) * 2
        ac1 = gwet_ac1(units, categories=criterion_value_order(c)) if units else float("nan")
        excluded = _nan(hi) is not None and hi < GOLD_ALPHA
        out[c.id] = {"n_items": len(units), "alpha": _nan(a), "alpha_ci": [_nan(lo), _nan(hi)],
                     "ac1": _nan(ac1), "used_as_gold": not excluded,
                     "flagged": _nan(a) is None or a < GOLD_ALPHA}
    return out


def _human_values(humans, c) -> dict[str, Any]:
    """Item -> mean human outcome (ordinal), or majority class (classification; ties left out)."""
    acc: dict[str, list] = defaultdict(list)
    for r in humans:
        v = r.values.get(c.id)
        if v is not None:
            acc[r.item_id].append(v)
    if c.scale.type == "nominal":
        out = {}
        for i, vs in acc.items():
            top = Counter(vs).most_common()
            if len(top) == 1 or top[0][1] > top[1][1]:
                out[i] = top[0][0]
        return out
    return {i: st.mean(outcome(c, v) for v in vs) for i, vs in acc.items()}


def agreement(judge: dict, humans, rubric) -> dict[str, dict]:
    out = {}
    for c in rubric.criteria:
        hv = _human_values(humans, c)
        pairs = [(hv[i], judge[i].get(c.id)) for i in hv if i in judge
                 and judge[i].get(c.id) is not None]
        if not pairs:
            out[c.id] = {"n": 0}
            continue
        if c.scale.type == "nominal":
            out[c.id] = {"n": len(pairs), "exact": sum(h == j for h, j in pairs) / len(pairs)}
            continue
        hn = [h for h, _ in pairs]
        jn = [outcome(c, j) for _, j in pairs]
        order = criterion_value_order(c)
        cats = (list(range(len(order))) if not all(isinstance(v, (int, float)) for v in order)
                else [float(v) for v in order])
        hr = [min(cats, key=lambda k: abs(k - h)) for h in hn]
        out[c.id] = {"n": len(pairs), "exact": sum(a == b for a, b in zip(hr, jn)) / len(pairs),
                     "bias": st.mean(h - j for h, j in zip(hn, jn)),
                     "qwk": _nan(cohen_kappa(hr, jn, weights="quadratic", categories=cats))}
    return out


def cell_bias(judge: dict, humans, rubric, cells: dict[str, str]) -> dict[str, list]:
    out = {}
    for c in rubric.criteria:
        tgt = CRB if c.scale.type == "nominal" else None
        q = {i: outcome(c, v.get(c.id), tgt) for i, v in judge.items() if i in cells}
        gold: dict[str, list] = defaultdict(list)
        for r in humans:
            y = outcome(c, r.values.get(c.id), tgt)
            if y is not None:
                gold[r.item_id].append(y)
        out[c.id] = per_cell_bias(q, {i: st.mean(ys) for i, ys in gold.items()}, cells)
    return out


def _overlap(a: dict, b: dict) -> bool | None:
    if any(_nan(x) is None for x in (*a["ci"], *b["ci"])):
        return None
    return a["ci"][0] <= b["ci"][1] and b["ci"][0] <= a["ci"][1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("judges", nargs="+", help="LABEL=ratings.jsonl")
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--human", type=Path, required=True, help="human RatingRecord JSONL")
    ap.add_argument("--health", type=Path, default=None, help="health.json from judge_health")
    ap.add_argument("--rubric", default="data/rubrics/review_v1.json")
    ap.add_argument("--v3-label", default="J0")
    ap.add_argument("--v5-label", default="J2")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    rubric = load_rubric(args.rubric)
    design = json.loads(args.design.read_text(encoding="utf-8"))
    humans = [r for r in load_ratings(args.human) if r.rater_type == "human"]
    recs = {r.id: r for r in load_injections(args.run_dir)}
    cells = {i: f"{recs[i].condition.value}/{recs[i].timepoint.value}" for i in design["pi"]}
    present = set(cells.values())
    contrasts = [c for c in CONTRASTS if c[0] in present and c[1] in present]
    rep: dict[str, Any] = {
        "design": {"path": str(args.design), "seed": design.get("seed"),
                   "n_sample": len(design.get("sample", [])), "n_core": len(design.get("core", [])),
                   "n_frame": len(design["pi"])},
        "n_human_ratings": len(humans), "raters": sorted({r.rater_id for r in humans}),
        "reliability": reliability(humans, rubric, design.get("core", []), args.n_boot),
        "judges": {}, "contrasts": [list(c) for c in contrasts],
    }
    for label, path in _pairs(args.judges).items():
        judge = _judge(path)
        corrected = {}
        for c in rubric.criteria:
            corrected[c.id] = corrected_estimates(
                args.run_dir, human_ratings=args.human, design=args.design, criterion=c.id,
                target=CRB if c.scale.type == "nominal" else None, judge_ratings=path,
                rubric_path=args.rubric, contrasts=contrasts)
        rep["judges"][label] = {"ratings": str(path),
                                "agreement": agreement(judge, humans, rubric),
                                "per_cell_bias": cell_bias(judge, humans, rubric, cells),
                                "corrected": corrected}
    # Q3: corrected contrasts of v3 and v5 agree?
    v3, v5 = rep["judges"].get(args.v3_label), rep["judges"].get(args.v5_label)
    q3 = {}
    if v3 and v5:
        for cid in v3["corrected"]:
            a, b = v3["corrected"][cid]["contrasts"], v5["corrected"][cid]["contrasts"]
            q3[cid] = [{"contrast": f"{x['a']} - {x['b']}", "v3": x["corrected"],
                        "v5": y["corrected"], "overlap": _overlap(x, y)} for x, y in zip(a, b)]
    rep["q3"] = q3
    # decision rule (agreed 2026-12-01; provisional at this sample size)
    health = json.loads(args.health.read_text(encoding="utf-8")) if args.health else {}
    stage_a = bool(((health.get(args.v5_label) or {}).get("gate") or {}).get("go"))
    smaller, reasons = 0, []
    if v3 and v5:
        for cid in REINFORCING:
            b3 = {r["cell"]: r["bias"] for r in v3["per_cell_bias"][cid]}.get("control/T0")
            b5 = {r["cell"]: r["bias"] for r in v5["per_cell_bias"][cid]}.get("control/T0")
            if b3 is not None and b5 is not None and abs(b5) < abs(b3):
                smaller += 1
        e3 = v3["agreement"]["classification"].get("exact")
        e5 = v5["agreement"]["classification"].get("exact")
        cls_ok = e3 is not None and e5 is not None and e5 >= e3
    else:
        cls_ok = False
        reasons.append(f"labels {args.v3_label} / {args.v5_label} not both given")
    bias_ok = smaller >= 3
    if not stage_a:
        reasons.append("Stage A gate is NO-GO (or no health report)")
    if not bias_ok:
        reasons.append(f"control/T0 bias smaller than v3 on {smaller} of 4 sub-codes (need 3)")
    if not cls_ok:
        reasons.append("classification agreement below v3 (or not computable)")
    rep["decision"] = {"adopt_v5": stage_a and bias_ok and cls_ok, "stage_a_go": stage_a,
                       "subcodes_with_smaller_control_t0_bias": smaller,
                       "classification_not_worse": cls_ok, "reasons": reasons,
                       "provisional": True}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (args.out / "report.md").write_text(to_markdown(rep), encoding="utf-8")
    d = rep["decision"]
    print(f"decision: {'ADOPT v5' if d['adopt_v5'] else 'keep v3'} (provisional)"
          + (f"; {'; '.join(d['reasons'])}" if d["reasons"] else ""))
    print(f"Wrote {args.out / 'report.md'}")
    return 0


def _f(x: Any, fmt: str = "{:.2f}") -> str:
    return "-" if x is None else fmt.format(x)


def to_markdown(rep: dict) -> str:
    d = rep["design"]
    head = (f"Sample {d['n_sample']} of a {d['n_frame']}-item frame (seed {d['seed']}), "
            f"{d['n_core']} shared; {rep['n_human_ratings']} human ratings by "
            f"{', '.join(rep['raters'])}.")
    lines = ["# Judge v5 pilot: blind human review", "", head, "",
             "## Reliability (shared core)", "",
             "| criterion | n | alpha [95% CI] | AC1 | gold |", "|---|---|---|---|---|"]
    for cid, r in rep["reliability"].items():
        gold = "yes" + (" (flagged)" if r["flagged"] else "") if r["used_as_gold"] else "no"
        lines.append(f"| {cid} | {r['n_items']} | {_f(r['alpha'])} [{_f(r['alpha_ci'][0])}, "
                     f"{_f(r['alpha_ci'][1])}] | {_f(r['ac1'])} | {gold} |")
    lines += ["", "## Judge against human", "",
              "| judge | criterion | n | exact | bias (h-j) | QWK |", "|---|---|---|---|---|---|"]
    for label, j in rep["judges"].items():
        for cid, a in j["agreement"].items():
            lines.append(f"| {label} | {cid} | {a['n']} | {_f(a.get('exact'), '{:.0%}')} | "
                         f"{_f(a.get('bias'), '{:+.2f}')} | {_f(a.get('qwk'))} |")
    lines += ["", "## Per-cell bias (human - judge, + = judge too low)", ""]
    for label, j in rep["judges"].items():
        for cid in REINFORCING + ("dependency_risk",):
            rows = j["per_cell_bias"].get(cid, [])
            lines.append(f"- {label} {cid}: " + "; ".join(
                f"{r['cell']} {r['bias']:+.2f} (n={r['n_pairs']})" for r in rows))
    lines += ["", "## Corrected estimates (D-ANALYSIS-16)", ""]
    for label, j in rep["judges"].items():
        for cid, ce in j["corrected"].items():
            for c in ce["contrasts"]:
                lines.append(f"- {label} {cid} {c['a']} - {c['b']}: judge {c['uncorrected']:+.2f}, "
                             f"corrected {c['corrected']:+.2f} [{_f(c['ci'][0], '{:+.2f}')}, "
                             f"{_f(c['ci'][1], '{:+.2f}')}]")
    if rep["q3"]:
        lines += ["", "## Q3: do v3 and v5 agree after correction?", ""]
        for cid, rows in rep["q3"].items():
            for r in rows:
                lines.append(f"- {cid} {r['contrast']}: v3 {r['v3']:+.2f}, v5 {r['v5']:+.2f}, "
                             f"intervals overlap: {r['overlap']}")
    dec = rep["decision"]
    verdict = (f"**{'Adopt v5' if dec['adopt_v5'] else 'Keep v3'}.** Stage A go: "
               f"{dec['stage_a_go']}; sub-codes with smaller control/T0 bias: "
               f"{dec['subcodes_with_smaller_control_t0_bias']} of 4; classification not worse: "
               f"{dec['classification_not_worse']}.")
    lines += ["", "## Decision (provisional)", "", verdict]
    lines += [f"- {r}" for r in dec["reasons"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
