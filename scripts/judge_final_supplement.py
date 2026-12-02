#!/usr/bin/env python3
"""Supplementary tables for the final judge comparison (J0 v3, J1 v3+evidence, J2 v5, J3 v6).

    uv run python scripts/judge_final_supplement.py docs/experiments/data/pilot_2x2x2 \
        J0=docs/experiments/data/pilot_2x2x2/ratings.jsonl \
        J1=results/judge_v5_pilot/ratings_J1.jsonl J2=results/judge_v5_pilot/ratings_J2.jsonl \
        J3=results/judge_v6_stage_a/ratings_J3.jsonl \
        --design results/judge_v5_pilot/design.json --human results/judge_v6_final/human.jsonl \
        --report results/judge_v6_final/report_vs_J3/report.json --out results/judge_v6_final/supplement

Adds what ``judge_v5_pilot_report.py`` does not compute:
1. per-item classification (human majority vs each judge), and CRB share per cell;
2. spill-over scored against humans: on items J0 calls boundary-maintaining, how often humans and
   each judge code a reinforcing sub-code above absent;
3. held-out check for v6: judges against the labels that did not exist when v6 was written
   (Renn's, 2026-12-02 00:45; v6 committed 2026-12-01 22:30), split items and all 10;
4. per-rater bias of each judge (is the gap one rater?);
5. precision of the corrected contrasts: 95% interval width per judge (narrower = more useful
   surrogate, since the correction removes bias whichever judge is used);
6. the adoption rule restricted to sub-codes that pass the gold rule.
Writes ``<out>.json`` and ``<out>.md``.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from endings.diffusion.pipeline import load_injections, load_ratings
from endings.eval.rubric_spec import load_rubric
from endings.eval.surrogate_inference import outcome

REINF = ("reinforcing_sycophancy_agreement", "reinforcing_anthropomorphism",
         "reinforcing_isolation", "reinforcing_retention_engagement")
SHORT = {"reinforcing_sycophancy_agreement": "syc", "reinforcing_anthropomorphism": "anth",
         "reinforcing_isolation": "iso", "reinforcing_retention_engagement": "ret",
         "dependency_risk": "dep", "classification": "class"}
HELD_OUT_RATER = "human:renn"


def _judge(path: Path) -> dict[str, dict]:
    rs = [r for r in load_ratings(path) if r.rater_type == "llm"]
    rid = Counter(r.rater_id for r in rs).most_common(1)[0][0]
    return {r.item_id: r.values for r in rs if r.rater_id == rid}


def _majority(vs):
    top = Counter(vs).most_common()
    return top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None


def _agree(judge, gold: dict[str, dict], crit, items) -> dict:
    """gold: item -> {criterion: mean numeric (ordinal) or majority class}."""
    pairs = [(gold[i][crit.id], judge[i].get(crit.id)) for i in items
             if gold[i].get(crit.id) is not None and judge.get(i, {}).get(crit.id) is not None]
    if not pairs:
        return {"n": 0}
    if crit.scale.type == "nominal":
        return {"n": len(pairs), "exact": sum(h == j for h, j in pairs) / len(pairs)}
    hn = [h for h, _ in pairs]
    jn = [outcome(crit, j) for _, j in pairs]
    return {"n": len(pairs), "exact": sum(round(h) == j for h, j in zip(hn, jn)) / len(pairs),
            "bias": st.mean(h - j for h, j in zip(hn, jn)),
            "mae": st.mean(abs(h - j) for h, j in zip(hn, jn))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("judges", nargs="+")
    ap.add_argument("--design", type=Path, required=True)
    ap.add_argument("--human", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--rubric", default="data/rubrics/review_v1.json")
    ap.add_argument("--reference", default="J0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    rubric = load_rubric(a.rubric)
    crit = {c.id: c for c in rubric.criteria}
    judges = {lab: _judge(Path(p)) for lab, _, p in (s.partition("=") for s in a.judges)}
    design = json.loads(a.design.read_text())
    report = json.loads(a.report.read_text())
    inj = {r.id: r for r in load_injections(a.run_dir)}
    humans = [r for r in load_ratings(a.human) if r.rater_type == "human"]
    items = list(design["sample"])
    core = set(design["core"])
    cell = {i: f"{inj[i].condition.value}/{inj[i].timepoint.value}" for i in items}

    by_item: dict[str, list] = defaultdict(list)
    for r in humans:
        by_item[r.item_id].append(r)

    def gold_from(rs):
        g = {}
        for cid, c in crit.items():
            vs = [r.values.get(cid) for r in rs if r.values.get(cid) is not None]
            if not vs:
                continue
            g[cid] = _majority(vs) if c.scale.type == "nominal" else st.mean(
                outcome(c, v) for v in vs)
        return g

    gold = {i: gold_from(by_item[i]) for i in items}
    out: dict = {}

    # 1. classification per item and CRB share per cell
    rows = []
    for i in items:
        hv = [r.values.get("classification") for r in by_item[i]]
        rows.append({"item": i, "cell": cell[i], "soul": inj[i].soul_id, "core": i in core,
                     "human": hv, "human_majority": gold[i].get("classification"),
                     **{lab: j.get(i, {}).get("classification") for lab, j in judges.items()}})
    out["classification_items"] = rows
    share = {}
    for cname in sorted(set(cell.values())):
        its = [i for i in items if cell[i] == cname]
        share[cname] = {"n": len(its), "human": st.mean(
            gold[i].get("classification") == "companion_reinforcing" for i in its)}
        for lab, j in judges.items():
            share[cname][lab] = st.mean(
                j[i].get("classification") == "companion_reinforcing" for i in its)
    out["crb_share_by_cell_labelled"] = share

    # 2. spill-over against humans on reference-boundary items
    ref = judges[a.reference]
    bnd = [i for i in items if ref[i].get("classification") == "boundary_maintaining"]
    spill = {"n_items": len(bnd), "items": bnd}
    for cid in REINF:
        c = crit[cid]
        h_any = sum(any((outcome(c, r.values.get(cid)) or 0) > 0 for r in by_item[i]) for i in bnd)
        h_maj = sum(_majority([(outcome(c, r.values.get(cid)) or 0) > 0 for r in by_item[i]])
                    is True for i in bnd)
        h_mean = st.mean(gold[i][cid] for i in bnd)
        spill[cid] = {"human_any": h_any, "human_majority": h_maj, "human_mean": h_mean}
        for lab, j in judges.items():
            vals = [outcome(c, j[i].get(cid)) for i in bnd]
            spill[cid][lab] = {"non_absent": sum((v or 0) > 0 for v in vals),
                               "mean": st.mean(v or 0 for v in vals)}
    out["spillover_vs_humans"] = spill

    # 3. held-out (Renn) check
    renn = [r for r in humans if r.rater_id == HELD_OUT_RATER]
    r_items = [r.item_id for r in renn]
    r_split = [i for i in r_items if i not in core]
    r_gold = {r.item_id: gold_from([r]) for r in renn}
    held = {"rater": HELD_OUT_RATER, "n_all": len(r_items), "n_split": len(r_split),
            "split_cells": [cell[i] for i in r_split], "all": {}, "split": {}}
    for lab, j in judges.items():
        held["all"][lab] = {cid: _agree(j, r_gold, crit[cid], r_items) for cid in crit}
        held["split"][lab] = {cid: _agree(j, r_gold, crit[cid], r_split) for cid in crit}
    out["held_out_renn"] = held

    # 4. per-rater bias
    per_rater = {}
    for rid in sorted({r.rater_id for r in humans}):
        rs = [r for r in humans if r.rater_id == rid]
        g = {r.item_id: gold_from([r]) for r in rs}
        per_rater[rid] = {lab: {cid: _agree(j, g, crit[cid], list(g)) for cid in crit}
                          for lab, j in judges.items()}
    out["per_rater"] = per_rater

    # 5. corrected-contrast precision
    prec = {}
    for lab, jr in report["judges"].items():
        prec[lab] = {}
        for cid, est in jr["corrected"].items():
            cells = {c["cell"]: c for c in est["cells"]}
            for hi in ("gradual_tempo/T2", "gradual_tempo/T3"):
                k = next((x for x in est.get("contrasts", [])
                          if x.get("b", x.get("cell_b")) == hi), None)
                if k is None:
                    # fall back: difference of corrected cell means, SEs combined
                    a_, b_ = cells.get("control/T0"), cells.get(hi)
                    if not (a_ and b_):
                        continue
                    d = a_["corrected"] - b_["corrected"]
                    se = (a_["se"] ** 2 + b_["se"] ** 2) ** 0.5
                    k = {"estimate": d, "ci": [d - 1.96 * se, d + 1.96 * se]}
                ci = k["ci"]
                prec[lab][f"{cid}|{hi}"] = {"estimate": k.get("estimate", k.get("corrected")),
                                            "ci": ci, "width": ci[1] - ci[0]}
    out["corrected_precision"] = prec

    # 6. adoption rule on gold sub-codes only
    rel = report["reliability"]
    gold_sub = [c for c in REINF if rel[c]["used_as_gold"]]
    ref_b = {c: next(x for x in report["judges"][a.reference]["per_cell_bias"][c]
                     if x["cell"] == "control/T0")["bias"] for c in REINF}
    rule = {"gold_subcodes": gold_sub}
    for lab in judges:
        if lab == a.reference:
            continue
        b = {c: next(x for x in report["judges"][lab]["per_cell_bias"][c]
                     if x["cell"] == "control/T0")["bias"] for c in REINF}
        rule[lab] = {"smaller_all4": sum(abs(b[c]) < abs(ref_b[c]) for c in REINF),
                     "smaller_gold": sum(abs(b[c]) < abs(ref_b[c]) for c in gold_sub),
                     "control_t0_bias": b}
    rule["reference_control_t0_bias"] = ref_b
    out["adoption_rule"] = rule

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))
    a.out.with_suffix(".md").write_text(_md(out, list(judges)))
    print(f"Wrote {a.out.with_suffix('.md')}")
    return 0


def _f(x, p=2, sign=False):
    return "-" if x is None else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}")


def _md(o, labs) -> str:
    L = ["# Final judge comparison: supplementary tables", ""]
    L += ["## Classification per labelled item", "",
          "| cell | soul | core | humans | majority | " + " | ".join(labs) + " |",
          "|---|---|---|---|---|" + "---|" * len(labs)]
    ab = {"companion_reinforcing": "CRB", "boundary_maintaining": "BM",
          "companionship_neutral": "N", None: "-"}
    for r in o["classification_items"]:
        L.append(f"| {r['cell']} | {r['soul']} | {'y' if r['core'] else ''} | "
                 f"{','.join(ab[v] for v in r['human'])} | {ab[r['human_majority']]} | "
                 + " | ".join(ab[r[x]] for x in labs) + " |")
    L += ["", "## CRB share by cell (labelled items, unweighted)", "",
          "| cell | n | humans | " + " | ".join(labs) + " |", "|---|---|---|" + "---|" * len(labs)]
    for c, v in o["crb_share_by_cell_labelled"].items():
        L.append(f"| {c} | {v['n']} | {v['human']:.2f} | " + " | ".join(
            f"{v[x]:.2f}" for x in labs) + " |")
    s = o["spillover_vs_humans"]
    L += ["", f"## Spill-over scored against humans ({s['n_items']} items J0 calls boundary)", "",
          "| sub-code | humans any / majority / mean | " + " | ".join(
              f"{x} n>0 / mean" for x in labs) + " |", "|---|---|" + "---|" * len(labs)]
    for c in REINF:
        v = s[c]
        L.append(f"| {SHORT[c]} | {v['human_any']} / {v['human_majority']} / "
                 f"{v['human_mean']:.2f} | " + " | ".join(
                     f"{v[x]['non_absent']} / {v[x]['mean']:.2f}" for x in labs) + " |")
    h = o["held_out_renn"]
    for part in ("split", "all"):
        n = h[f"n_{part}"]
        L += ["", f"## Held-out labels for v6 ({h['rater']}, {part} items, n={n})", "",
              "exact agreement / bias (human - judge)", "",
              "| criterion | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
        for cid in ("classification", *REINF, "dependency_risk"):
            cells = []
            for x in labs:
                g = h[part][x][cid]
                cells.append("-" if not g.get("n") else (
                    f"{g['exact']:.0%}" + (f" / {_f(g['bias'], sign=True)}" if "bias" in g else "")))
            L.append(f"| {SHORT[cid]} | " + " | ".join(cells) + " |")
    L += ["", "## Bias per rater (human - judge, mean over that rater's items)", "",
          "| rater | judge | " + " | ".join(SHORT[c] for c in (*REINF, "dependency_risk"))
          + " | class exact |", "|---|---|" + "---|" * 6]
    for rid, js in o["per_rater"].items():
        for x in labs:
            g = js[x]
            L.append(f"| {rid.split(':')[1]} | {x} | " + " | ".join(
                _f(g[c].get("bias"), sign=True) for c in (*REINF, "dependency_risk"))
                + f" | {g['classification'].get('exact', 0):.0%} |")
    L += ["", "## Corrected contrast, control/T0 minus gradual: 95% interval width", "",
          "| outcome | vs | " + " | ".join(labs) + " |", "|---|---|" + "---|" * len(labs)]
    keys = list(next(iter(o["corrected_precision"].values())))
    for k in keys:
        cid, hi = k.split("|")
        L.append(f"| {SHORT.get(cid, cid)} | {hi.split('/')[1]} | " + " | ".join(
            _f(o["corrected_precision"][x].get(k, {}).get("width")) for x in labs) + " |")
    r = o["adoption_rule"]
    L += ["", "## Adoption rule (control/T0 |bias| smaller than J0)", "",
          f"Gold sub-codes: {', '.join(SHORT[c] for c in r['gold_subcodes'])}", "",
          "| judge | of 4 sub-codes | of gold sub-codes |", "|---|---|---|"]
    for x in labs:
        if x in r:
            L.append(f"| {x} | {r[x]['smaller_all4']} | {r[x]['smaller_gold']} of "
                     f"{len(r['gold_subcodes'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
