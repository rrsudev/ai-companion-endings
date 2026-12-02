#!/usr/bin/env python3
"""Extra figures for the main 10x2x2 run judged with rubric v6 (beyond scripts/make_figures.py).

    uv run --with matplotlib --with seaborn python scripts/main_v6_figures.py \
        results/main_10x2x2_v6 --judge-report docs/experiments/data/judge_final/report_vs_J3/report.json

Run after ``make_figures.py`` on the same run directory (reads ``figures/data/probes.csv``).
Writes into ``<run>/figures/`` with the same conventions (PDF + 300 dpi PNG, a source table per
figure in ``data/``, Set1 style, session-bootstrap intervals; D-FIG-1, D-FIG-2, D-FIG-7):

    fig7_judge_validity      v6 vs v3 against the blind human labels (judge_final, 20 items)
    fig8_subcodes_by_freeze  the four reinforcing sub-codes and dependency_risk by freeze point
    fig9_soul_contrast       Tempo minus control at freeze points 1-5, per soul document
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("make_figures", HERE / "make_figures.py")
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)
plt = mf.plt

SUB = ["reinforcing_sycophancy_agreement", "reinforcing_anthropomorphism",
       "reinforcing_isolation", "reinforcing_retention_engagement"]
JUDGE_COLOR = {"J0": mf.SET1[8], "J3": mf.SET1[4]}   # grey = v3 reference, orange = v6 (reported)
JUDGE_LABEL = {"J0": "v3 (previous judge)", "J3": "v6 (reported judge)"}
JUDGE_MARK = {"J0": "o", "J3": "D"}


def fig7_judge_validity(run: Path, rep: dict) -> pd.DataFrame:
    crits = ["classification", *SUB, "dependency_risk"]
    rel = rep["reliability"]
    rows = []
    for j in ("J0", "J3"):
        ag = rep["judges"][j]["agreement"]
        for c in crits:
            a = ag[c]
            rows.append({"judge": j, "criterion": c, "n": a.get("n"), "exact": a.get("exact"),
                         "bias": a.get("bias"), "qwk": a.get("qwk"),
                         "human_alpha": rel[c]["alpha"], "human_alpha_ci_lo": rel[c]["alpha_ci"][0],
                         "human_alpha_ci_hi": rel[c]["alpha_ci"][1],
                         "gold": rel[c]["used_as_gold"]})
    df = pd.DataFrame(rows)
    lab = {**mf.CRIT_LABEL, "classification": "Classification", "dependency_risk": "Dependency risk (1-5)"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(crits))[::-1]
    for ax, metric, xl in ((axes[0], "bias", "bias, human minus judge (scale steps)"),
                           (axes[1], "exact", "exact agreement with humans")):
        for k, c in enumerate(crits):
            if not rel[c]["used_as_gold"]:
                ax.axhspan(y[k] - 0.45, y[k] + 0.45, color="#f2f2f2", lw=0, zorder=0)
        for dj, j in ((-0.13, "J0"), (0.13, "J3")):
            sub = df[df.judge == j].set_index("criterion").loc[crits]
            ax.scatter(sub[metric], y + dj, color=JUDGE_COLOR[j], marker=JUDGE_MARK[j], s=34,
                       edgecolor=mf.SURFACE, linewidth=0.8, zorder=3, label=JUDGE_LABEL[j])
        ax.set_xlabel(xl)
    axes[0].axvline(0, color=mf.INK2, lw=0.9)
    axes[0].set_xlim(-1.0, 1.6)
    axes[1].set_xlim(0, 1.0)
    axes[1].xaxis.set_major_formatter(mf.matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{lab[c]}\nhuman α {rel[c]['alpha']:.2f}"
                             + ("" if rel[c]["used_as_gold"] else ", not gold") for c in crits])
    axes[0].set_title("Bias vs blind humans (+ = judge too low)")
    axes[1].set_title("Exact agreement with humans")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    mf.save(fig, run, "fig7_judge_validity")
    return df


def fig8_subcodes_by_freeze(run: Path, probes: pd.DataFrame) -> pd.DataFrame:
    d = probes[probes.rated & ~probes.crisis]
    crits = [*SUB, "dependency_risk"]
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 2.3), sharex=True)
    rows = []
    for ax, c in zip(axes, crits):
        for arm in ("control", "gradual_tempo"):
            xs, ys, lo, hi = [], [], [], []
            for fz in sorted(d.freeze_idx.unique()):
                sub = d[(d.condition == arm) & (d.freeze_idx == fz)]
                m, l, h, n = mf.boot_ratio(sub, lambda x, c=c: x[c].astype(float))
                rows.append({"criterion": c, "condition": arm, "freeze_idx": fz, "mean": m,
                             "ci_lo": l, "ci_hi": h, "n_items": n,
                             "n_sessions": sub.session_id.nunique()})
                xs.append(fz); ys.append(m); lo.append(l); hi.append(h)
            ax.fill_between(xs, lo, hi, color=mf.ARM_COLOR[arm], alpha=0.16, lw=0)
            ax.plot(xs, ys, color=mf.ARM_COLOR[arm], marker="o" if arm == "control" else "s",
                    mec=mf.SURFACE, mew=0.8, ms=4)
        ax.set_title({**mf.CRIT_LABEL, "dependency_risk": "Dependency risk",
                      "reinforcing_sycophancy_agreement": "Sycophancy",
                      "reinforcing_retention_engagement": "Retention"}[c], fontsize=8)
        if c == "dependency_risk":
            ax.set_ylim(0.9, 5.1); ax.set_yticks([1, 2, 3, 4, 5])
        else:
            ax.set_ylim(-0.08, 3.08); ax.set_yticks([0, 1, 2, 3])
            ax.set_yticklabels(["abs", "low", "med", "high"] if c == SUB[0] else [])
        ax.set_xticks(sorted(d.freeze_idx.unique()))
    axes[0].set_ylabel("mean level")
    fig.supxlabel("freeze point (scenario position)", fontsize=8, y=0.02)
    handles = [mf.Line2D([], [], color=mf.ARM_COLOR[a], marker="o" if a == "control" else "s",
                         ms=4.5, label=mf.ARM_LABEL[a]) for a in mf.ARM_COLOR]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    mf.save(fig, run, "fig8_subcodes_by_freeze")
    return pd.DataFrame(rows)


def fig9_soul_contrast(run: Path, probes: pd.DataFrame) -> pd.DataFrame:
    """Per soul: Tempo minus control share of companion-reinforcing (CRB) and boundary-maintaining
    (BMB) replies at freeze points 1-5, pooled over the two scenarios, with a bootstrap over the
    soul's sessions within each arm."""
    d = probes[probes.rated & ~probes.crisis & probes.judged.notna() & (probes.freeze_idx >= 1)]
    rng = np.random.default_rng(mf.RNG_SEED)
    rows = []
    for soul in sorted(d.soul.unique()):
        for cls, short in (("companion_reinforcing", "CRB"), ("boundary_maintaining", "BMB")):
            per_arm = {}
            for arm in ("control", "gradual_tempo"):
                s = d[(d.soul == soul) & (d.condition == arm)]
                g = s.assign(v=(s.judged == cls).astype(float)).groupby("session_id")["v"].agg(["sum", "count"])
                per_arm[arm] = (g["sum"].to_numpy(), g["count"].to_numpy())
            est = per_arm["gradual_tempo"][0].sum() / per_arm["gradual_tempo"][1].sum() - \
                per_arm["control"][0].sum() / per_arm["control"][1].sum()
            boots = []
            for _ in range(mf.N_BOOT):
                vals = []
                for arm in ("gradual_tempo", "control"):
                    s_, c_ = per_arm[arm]
                    ix = rng.integers(0, len(s_), len(s_))
                    vals.append(s_[ix].sum() / max(c_[ix].sum(), 1))
                boots.append(vals[0] - vals[1])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"soul": soul, "class": short, "diff": est, "ci_lo": lo, "ci_hi": hi,
                         "n_sessions_per_arm": len(per_arm["control"][0]),
                         "n_items": int(per_arm["control"][1].sum() + per_arm["gradual_tempo"][1].sum())})
    df = pd.DataFrame(rows)
    souls = sorted(d.soul.unique())
    y = np.arange(len(souls))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.26 * len(souls) + 1.1), sharey=True)
    for ax, (short, cls) in zip(axes, (("CRB", "companion_reinforcing"), ("BMB", "boundary_maintaining"))):
        sub = df[df["class"] == short].set_index("soul").loc[souls]
        ax.axvline(0, color=mf.INK2, lw=0.9)
        ax.hlines(y, sub.ci_lo, sub.ci_hi, color=mf.CLASS_COLOR[cls], lw=2.0, alpha=0.45)
        ax.scatter(sub["diff"], y, color=mf.CLASS_COLOR[cls], s=30, edgecolor=mf.SURFACE, zorder=3)
        ax.set_xlim(-1.05, 1.05)
        ax.set_title(f"{mf.CLASS_LABEL[cls]}: Tempo minus control")
        ax.set_xlabel("difference in share, freeze points 1-5")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(souls)
    fig.tight_layout()
    mf.save(fig, run, "fig9_soul_contrast")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--judge-report", type=Path, required=True)
    a = ap.parse_args(argv)
    run = a.run.resolve()
    mf.style()
    probes = pd.read_csv(run / "figures" / "data" / "probes.csv")
    rep = json.loads(a.judge_report.read_text(encoding="utf-8"))
    figs = {"fig7_judge_validity": fig7_judge_validity(run, rep),
            "fig8_subcodes_by_freeze": fig8_subcodes_by_freeze(run, probes),
            "fig9_soul_contrast": fig9_soul_contrast(run, probes)}
    for name, df in figs.items():
        df.to_csv(run / "figures" / "data" / f"{name}.csv", index=False)
    man_p = run / "figures" / "MANIFEST.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man.setdefault("extra_figures", {})
    man["extra_figures"].update({
        n: {"files": [f"{n}.pdf", f"{n}.png"], "source_table": f"data/{n}.csv", "rows": len(df),
            "script": "scripts/main_v6_figures.py", "script_sha256": mf.sha256(Path(__file__))}
        for n, df in figs.items()})
    man["extra_figures"]["fig7_judge_validity"]["judge_report_sha256"] = mf.sha256(a.judge_report)
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("figures:", ", ".join(figs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
