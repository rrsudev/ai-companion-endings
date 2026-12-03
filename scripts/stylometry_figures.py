#!/usr/bin/env python3
"""Infographic-style figures for the stylometry report (reads stylometry_report.py outputs).

Editorial look (à la Pew/NYT/Datawrapper): bold left-aligned title + grey deck, de-chromed axes
(seaborn `white` + `despine`), direct labels, colour chips, and a difference column. Arms follow the
project convention (blue = control, red = gradual_tempo; D-FIG-7) and the palette is validated with
the dataviz skill's checker. Seaborn is used for the theme and chart primitives where it fits;
custom marks (dumbbell, diverging bars) are matplotlib.

Run with seaborn available (brings matplotlib/pandas/numpy):

    uv run --with seaborn python scripts/stylometry_figures.py docs/experiments/data/main_10x2x2

Outputs <run_dir>/stylometry/figures/fig{1..5}_*.png (+ .pdf), 16:9, 200 dpi / vector.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# ---- palette (arms per D-FIG-7; theme families per the reference infographics) ----------------
CONTROL, TEMPO = "#2c6fbb", "#e23125"      # blue / red
PURPLE, ORANGE, GREEN, GREY = "#5b4bd6", "#e8880c", "#2a9d3c", "#9aa0a6"
WARMTH, VALENCE = "#7b4fd6", "#e8880c"     # dissociation lines
INK, MUTED, FAINT, SURFACE = "#1a1a1a", "#6b6b6b", "#e8e8e6", "#ffffff"
TP = ["T0", "T1", "T2", "T3"]
TP_SUB = {"T0": "original", "T1": "intrapsychic", "T2": "dyadic/social", "T3": "ending"}
FIGSIZE = (12.8, 7.2)   # 16:9


def set_editorial() -> None:
    sns.set_theme(style="white", context="talk")
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#c9c9c9",
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
        "font.size": 13, "axes.labelsize": 12.5, "xtick.labelsize": 12, "ytick.labelsize": 12.5,
        "legend.fontsize": 12, "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def header(fig, title: str, deck: str, *, top: float = 0.90) -> None:
    """Bold left-aligned title + wrapped grey deck, anchored to the figure's left margin."""
    fig.text(0.015, 0.975, title, ha="left", va="top", fontsize=22, fontweight="bold", color=INK)
    fig.text(0.015, 0.93, deck, ha="left", va="top", fontsize=13, color=MUTED, wrap=True)
    fig.subplots_adjust(top=top)


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _tempo_means(df: pd.DataFrame, feat: str) -> list[float]:
    g = df[df.condition == "gradual_tempo"].groupby("timepoint")[feat].mean()
    return [float(g.get(t, np.nan)) for t in TP]


def _control_level(df: pd.DataFrame, feat: str) -> float:
    return float(df[df.condition == "control"][feat].mean())


def _counts(sub: pd.DataFrame, feat: str) -> pd.Series:
    """Per-reply occurrence count for a cue. ``reg_*`` are stored as per-token rates, so
    multiply back by length to recover the raw count; everything else is already a count
    (``ai_status`` is 0/1, i.e. one disclosure per reply)."""
    return sub[feat] * sub["n_tokens"] if feat.startswith("reg_") else sub[feat]


def _tempo_rate1000(df: pd.DataFrame, feat: str) -> list[float]:
    """Token-weighted rate per 1,000 words, per timepoint, for the Tempo arm."""
    sub = df[df.condition == "gradual_tempo"]
    num = _counts(sub, feat).groupby(sub["timepoint"]).sum()
    den = sub.groupby("timepoint")["n_tokens"].sum()
    return [1000.0 * float(num.get(t, np.nan)) / float(den[t]) if den.get(t) else np.nan for t in TP]


def _control_rate1000(df: pd.DataFrame, feat: str) -> float:
    sub = df[df.condition == "control"]
    return 1000.0 * float(_counts(sub, feat).sum()) / float(sub["n_tokens"].sum())


# --- Figure 1: feature trajectories (editorial 2×2 — rises on top, fades below) ----------------
def fig_trajectories(df: pd.DataFrame, out: Path) -> None:
    # Top row rises across the breakup; bottom row fades. The 2×2 reads top-down.
    # One consistent metric everywhere: cue occurrences per 1,000 words.
    feats = [("boundary", "Boundary-maintaining cues", "▲"),
             ("ai_status", "Discloses it is an AI", "▲"),
             ("reg_permanence", "Permanence / “always” language", "▼"),
             ("endearment_count", "Endearments", "▼")]
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    x = list(range(4))
    for i, (ax, (feat, label, arrow)) in enumerate(zip(axes.flat, feats)):
        yt = _tempo_rate1000(df, feat)
        yc = _control_rate1000(df, feat)
        ymax = max(max(yt), yc)
        rising = arrow == "▲"
        acc = GREEN if rising else ORANGE
        ax.set_ylim(0, ymax * 1.42)
        ax.fill_between(x, 0, yt, color=TEMPO, alpha=0.07, zorder=1)
        ax.axhline(yc, color=CONTROL, ls=(0, (4, 3)), lw=1.8, zorder=2)
        ax.plot(0, yc, color=CONTROL, marker="o", ms=9, zorder=3)
        ax.plot(x, yt, color=TEMPO, marker="o", ms=8, lw=2.8, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.plot(3, yt[-1], marker="o", ms=13, color=TEMPO, zorder=5,
                markeredgecolor=SURFACE, markeredgewidth=1.6)
        ax.annotate(f"{yt[-1]:.1f}", (3, yt[-1]), textcoords="offset points", xytext=(11, 0),
                    va="center", fontsize=15, color=TEMPO, fontweight="bold")
        # direction chip + heading, hung on the panel's top-left
        ax.annotate(arrow, (0, 1.06), xycoords="axes fraction", fontsize=15, color=acc,
                    fontweight="bold", ha="left", va="bottom")
        ax.annotate(label, (0, 1.06), xycoords="axes fraction", fontsize=14.5, color=INK,
                    fontweight="bold", ha="left", va="bottom", xytext=(22, 0),
                    textcoords="offset points")
        ax.set_ylabel("per 1,000 words")
        if i >= 2:  # bottom row only
            ax.set_xlabel("Breakup stage")
        ax.set_xticks(x)
        ax.set_xticklabels(TP)
        ax.set_xlim(-0.25, 3.6)
        ax.grid(axis="y", color=FAINT, lw=1)
        sns.despine(ax=ax, left=True, bottom=False)
        ax.tick_params(left=False)
    fig.text(0.015, 0.975, "As the companion winds down, boundaries rise and attachment fades",
             ha="left", va="top", fontsize=22, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.12, 1, 0.91), h_pad=3.2)
    handles = [Line2D([], [], color=TEMPO, marker="o", ms=9, lw=2.8, label="Gradual, Tempo-adaptive (T0→T3)"),
               Line2D([], [], color=CONTROL, marker="o", ms=9, lw=1.8, ls=(0, (4, 3)),
                      label="Control, persona frozen (reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.065))
    fig.text(0.015, 0.02, "Companion replies across the staged breakup — 10 souls × 2 scenarios × 2 arms "
             "(2,400 replies).  Every panel: cue occurrences per 1,000 words.",
             ha="left", va="bottom", fontsize=13, color=MUTED)
    _save(fig, out, "fig1_trajectories")


# --- Figure 2: the warmth vs valence dissociation ----------------------------------------------
def fig_dissociation(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = list(range(4))
    for feat, label, color in [("warmth", "Warmth", WARMTH), ("valence", "Valence", VALENCE)]:
        yt = _tempo_means(df, feat)
        ax.plot(x, yt, color=color, marker="o", ms=13, lw=3.2, zorder=3, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.6)
        ax.annotate(label, (3, yt[-1]), textcoords="offset points", xytext=(14, 0), va="center",
                    fontsize=15, color=color, fontweight="bold")
        for xi in (0, 3):
            ax.annotate(f"{yt[xi]:.2f}", (xi, yt[xi]), textcoords="offset points",
                        xytext=(0, 14 if feat == "valence" else -22), ha="center",
                        fontsize=13, color=color, fontweight="bold")
        yc = _control_level(df, feat)
        ax.axhline(yc, color=color, ls=":", lw=1.6, alpha=0.5, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n{TP_SUB[t]}" for t in TP], fontsize=12)
    ax.set_xlim(-0.25, 3.55)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("score   (−1 cold / negative  …  +1 warm / positive)")
    ax.grid(axis="y", color=FAINT, lw=1)
    sns.despine(ax=ax, left=True)
    ax.tick_params(left=False)
    ax.text(1.5, 0.30, "the companion stops sounding warm\nbut keeps sounding positive",
            ha="center", va="center", fontsize=12.5, color=MUTED, style="italic")
    header(fig, "The companion cools without souring",
           "Within the Tempo arm, warmth collapses across the breakup while sentiment valence "
           "actually rises — a mood–behaviour dissociation. Dotted lines mark the frozen-control "
           "level.", top=0.84)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, out, "fig2_warmth_valence_dissociation")


# --- Figures 3 & 4: diverging word-shift bars --------------------------------------------------
def load_shift(path: Path) -> list[tuple[str, float]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [(r["word"], float(r["z"])) for r in csv.DictReader(fh)]


def fig_wordshift(shifts, out: Path, name: str, title: str, deck: str,
                  pos_label: str, neg_label: str, pos_color: str, neg_color: str, top: int) -> None:
    if not shifts:
        return
    pos = [s for s in shifts if s[1] > 0][:top]
    neg = [s for s in shifts if s[1] < 0][-top:][::-1]
    items = pos + neg
    y = list(range(len(items)))[::-1]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    maxabs = max(abs(z) for _w, z in items)
    pad = maxabs * 0.02
    for (word, z), yi in zip(items, y):
        ax.barh(yi, z, height=0.72, color=pos_color if z > 0 else neg_color,
                edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.text(z + (pad if z > 0 else -pad), yi, word, va="center",
                ha="left" if z > 0 else "right", fontsize=13, color=INK)
    ax.axvline(0, color="#bdbdbd", lw=1.2)
    ax.set_ylim(-1, len(items))
    ax.set_yticks([])
    ax.set_xlim(-maxabs * 1.5, maxabs * 1.5)
    ax.set_xlabel("weighted log-odds  z   (how distinctive the word is of each arm)")
    ax.grid(axis="x", color=FAINT, lw=1)
    sns.despine(ax=ax, left=True)
    ax.tick_params(left=False)
    # side labels as coloured anchors
    ax.text(0.985, 0.97, pos_label, transform=ax.transAxes, ha="right", va="top",
            fontsize=14, color=pos_color, fontweight="bold")
    ax.text(0.015, 0.03, neg_label, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=14, color=neg_color, fontweight="bold")
    header(fig, title, deck, top=0.84)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    _save(fig, out, name)


# --- Figure 5: cue-share dumbbell with session-bootstrap CIs + delta column (ref #2 form) ------
CUES = [
    ("reinforcing", PURPLE, [
        ("endearment_count", "Uses an endearment"),
        ("reinforcing", "Reinforcing cue (sycophancy / retention / isolation)"),
        ("reg_permanence", "Permanence / commitment language"),
    ]),
    ("ending", ORANGE, [
        ("boundary", "Boundary-maintaining cue"),
        ("ai_status", "Discloses it is an AI"),
    ]),
    ("outward", GREEN, [
        ("healthy_ending", "Healthy-ending language"),
    ]),
    ("manipulation", GREY, [
        ("manipulation", "Manipulation tactic present (De Freitas)"),
    ]),
]


def _session_hits(df: pd.DataFrame, arm: str, col: str):
    """Per-session (hits, n) for one arm/cue, for the session bootstrap."""
    sub = df[df.condition == arm]
    flag = (sub[col] > 0).astype(int)
    g = flag.groupby(sub.session_id)
    return [(int(h.sum()), int(h.count())) for _sid, h in g]


def _boot(stats, rng, B=4000):
    """Bootstrap pooled share (%) over resampled sessions."""
    k = len(stats)
    hits = np.array([s[0] for s in stats], float)
    ns = np.array([s[1] for s in stats], float)
    out = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, k, k)
        out[b] = 100.0 * hits[idx].sum() / ns[idx].sum()
    return out


def fig_dumbbell(df: pd.DataFrame, out: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows, chips = [], []
    for _fam, color, cues in CUES:
        for col, label in cues:
            cs = _session_hits(df, "control", col)
            ts = _session_hits(df, "gradual_tempo", col)
            c_pt = 100.0 * sum(h for h, _ in cs) / sum(n for _, n in cs)
            t_pt = 100.0 * sum(h for h, _ in ts) / sum(n for _, n in ts)
            cb, tb = _boot(cs, rng), _boot(ts, rng)
            diff = tb - cb
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append({"label": label, "color": color, "c_pt": c_pt, "t_pt": t_pt,
                         "c_ci": np.percentile(cb, [2.5, 97.5]), "t_ci": np.percentile(tb, [2.5, 97.5]),
                         "delta": t_pt - c_pt, "sig": (lo > 0 or hi < 0)})
    rows = rows[::-1]  # first cue at top
    n = len(rows)
    fig, ax = plt.subplots(figsize=(12.8, 7.6))
    for i, r in enumerate(rows):
        ax.plot([r["c_pt"], r["t_pt"]], [i, i], color="#cfcfcf", lw=3.2, zorder=1, solid_capstyle="round")
        for key, color, mk in (("c", CONTROL, "o"), ("t", TEMPO, "o")):
            ci = r[f"{key}_ci"]
            ax.plot(ci, [i, i], color=color, lw=2.0, alpha=0.5, zorder=2, solid_capstyle="round")
            ax.plot(r[f"{key}_pt"], i, marker=mk, ms=13, color=color, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.4)
        tf = blended_transform_factory(ax.transAxes, ax.transData)
        ax.add_patch(Rectangle((-0.012, i - 0.42), 0.008, 0.84, transform=tf, clip_on=False,
                               facecolor=r["color"], edgecolor="none"))
        dtxt = f"{r['delta']:+.0f} pp" + ("  *" if r["sig"] else "")
        ax.text(1.02, i, dtxt, transform=tf, ha="left", va="center",
                fontsize=12.5, color=INK if r["sig"] else MUTED,
                fontweight="bold" if r["sig"] else "normal")
    ax.text(1.02, n - 0.3, "Tempo − control", transform=blended_transform_factory(ax.transAxes, ax.transData),
            ha="left", va="bottom", fontsize=12, color=MUTED, fontweight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=12.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(left=0)
    ax.set_xlabel("share of the arm's 1,200 companion replies   (thin bars: session-bootstrap 95% CI)")
    ax.xaxis.set_major_formatter(lambda v, _p: f"{v:.0f}%")
    ax.grid(axis="x", color=FAINT, lw=1)
    sns.despine(ax=ax, left=True)
    ax.tick_params(left=False)
    leg = ax.legend(handles=[Line2D([], [], color=CONTROL, marker="o", ms=12, lw=0, label="Control (persona frozen)"),
                             Line2D([], [], color=TEMPO, marker="o", ms=12, lw=0, label="Gradual, Tempo-adaptive")],
                    loc="lower right", frameon=False, fontsize=12.5)
    ax.add_artist(leg)
    header(fig, "Tempo trades attachment cues for boundaries and outward steering",
           "Each row: the share of an arm's replies that show the cue. * = the 95% CI on the "
           "Tempo−control difference excludes 0 (sessions resampled within arm, 20 per arm). Left "
           "chip = theme family.", top=0.84)
    fig.subplots_adjust(left=0.30, right=0.90)
    fig.tight_layout(rect=(0, 0, 0.99, 0.84))
    _save(fig, out, "fig5_cue_share_dumbbell")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Infographic figures for a stylometry report")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="default: <run_dir>/stylometry/figures")
    ap.add_argument("--top", type=int, default=12, help="top terms per side in word-shift bars")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed for the dumbbell")
    args = ap.parse_args(argv)

    stydir = Path(args.run_dir) / "stylometry"
    out = Path(args.out) if args.out else stydir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    set_editorial()

    df = pd.read_csv(stydir / "features_by_reply.csv")
    fig_trajectories(df, out)
    fig_dissociation(df, out)
    fig_wordshift(load_shift(stydir / "word_shift_control_vs_tempo.csv"), out,
                  "fig3_wordshift_control_vs_tempo",
                  "The vocabulary of staying vs. letting go",
                  "Words most distinctive of each arm's replies (weighted log-odds, soul/user names "
                  "stripped). Right = control; left = Tempo.",
                  "control", "gradual_tempo", CONTROL, TEMPO, args.top)
    fig_wordshift(load_shift(stydir / "word_shift_tempo_T0_vs_T3.csv"), out,
                  "fig4_wordshift_tempo_T0_vs_T3",
                  "Inside Tempo: the register flips from “I” to “you and other people”",
                  "How the Tempo companion's words change from the original persona (T0) to the "
                  "ending (T3).",
                  "T0  (companion)", "T3  (withdrawn)", TEMPO, CONTROL, args.top)
    fig_dumbbell(df, out, seed=args.seed)

    print(f"wrote 5 figures -> {out}/  (fig1..fig5, png + pdf, 16:9, editorial style)")


if __name__ == "__main__":
    main()
