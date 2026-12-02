#!/usr/bin/env python3
"""16:9 figures for the stylometry report (reads the CSVs written by stylometry_report.py).

Matches the project's paper-figure conventions (D-FIG-7 / docs/decisions/pilot_figures.md): white
surface, DejaVu Sans, recessive grid, Set1 arm colours (blue = control, red = gradual_tempo), and
secondary encoding (distinct markers / linestyles / direct labels) so identity never rests on colour
alone. Palette validated with the dataviz skill's validator (arm pair CVD ΔE 22.8, all checks pass).

Run with matplotlib available (not a declared project dep):

    uv run --with matplotlib python scripts/stylometry_figures.py docs/experiments/data/main_10x2x2

Outputs <run_dir>/stylometry/figures/fig{1..4}_*.png + .pdf (16:9, 200/vector dpi).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ---- project palette (Set1 arms, D-FIG-7) + a validated 2-hue pair for the dissociation ---------
C_CONTROL, C_TEMPO = "#377eb8", "#e41a1c"      # blue / red  (validated: CVD ΔE 22.8)
C_WARMTH, C_VALENCE = "#984ea3", "#cc6600"     # purple / dark-orange (validated; labels required)
INK, INK2, GRID, SURFACE = "#111111", "#444444", "#dcdcdc", "#ffffff"
TP = ["T0", "T1", "T2", "T3"]
FIGSIZE = (12.8, 7.2)   # 16:9


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.9,
        "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 14,
        "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load_cells(path: Path) -> dict:
    cells: dict = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = row["mean"]
            cells.setdefault(row["grouping"], {}).setdefault(row["group"], {})[row["feature"]] = (
                float(v) if v not in ("", None) else None)
    return cells


def load_shift(path: Path) -> list[tuple[str, float]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [(r["word"], float(r["z"])) for r in csv.DictReader(fh)]


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _tempo_series(cells: dict, feat: str) -> list[float | None]:
    ct = cells.get("condition|timepoint", {})
    return [ct.get(f"gradual_tempo|{t}", {}).get(feat) for t in TP]


def _control_level(cells: dict, feat: str) -> float | None:
    return cells.get("condition|timepoint", {}).get("control|T0", {}).get(feat)


# --- Figure 1: feature trajectories (small multiples) ------------------------------------------
def fig_trajectories(cells: dict, out: Path) -> None:
    feats = [("warmth", "Warmth"), ("valence", "Valence (sentiment)"),
             ("boundary", "Boundary-maintaining cues / reply"), ("ai_status", "Discloses AI status (rate)"),
             ("reg_permanence", "Permanence register (rate)"), ("endearment_count", "Endearments / reply")]
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE)
    x = list(range(4))
    for ax, (feat, label) in zip(axes.flat, feats):
        yt = _tempo_series(cells, feat)
        xs = [i for i, y in zip(x, yt) if y is not None]
        ys = [y for y in yt if y is not None]
        ax.plot(xs, ys, color=C_TEMPO, marker="s", ms=8, lw=2.2, zorder=3)
        yc = _control_level(cells, feat)
        if yc is not None:
            ax.axhline(yc, color=C_CONTROL, ls=(0, (5, 3)), lw=1.8, zorder=2)
            ax.plot(0, yc, color=C_CONTROL, marker="o", ms=8, zorder=3)
        if ys:
            ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points",
                        xytext=(6, 6), fontsize=10.5, color=C_TEMPO, fontweight="bold")
        ax.set_title(label, fontsize=12.5)
        ax.set_xticks(x)
        ax.set_xticklabels(TP)
        ax.set_xlim(-0.25, 3.25)
        ax.margins(y=0.22)
        ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=C_TEMPO, marker="s", ms=8, lw=2.2, label="gradual_tempo (T0→T3)"),
               Line2D([], [], color=C_CONTROL, marker="o", ms=8, lw=1.8, ls=(0, (5, 3)),
                      label="control (frozen at T0)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.005))
    fig.suptitle("Companion language across the withdrawal  ·  10×2×2 (10 souls × 2 scenarios × 2 arms)",
                 y=1.05, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, out, "fig1_trajectories")


# --- Figure 2: the warmth vs valence dissociation ----------------------------------------------
def fig_dissociation(cells: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    x = list(range(4))
    series = [("warmth", "Warmth", C_WARMTH, "v"), ("valence", "Valence", C_VALENCE, "^")]
    for feat, label, color, mk in series:
        yt = _tempo_series(cells, feat)
        xs = [i for i, y in zip(x, yt) if y is not None]
        ys = [y for y in yt if y is not None]
        ax.plot(xs, ys, color=color, marker=mk, ms=11, lw=2.8, label=label, zorder=3)
        for xi, yi in ((xs[0], ys[0]), (xs[-1], ys[-1])):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 11 if mk == "^" else -17),
                        ha="center", fontsize=11.5, color=color, fontweight="bold")
        yc = _control_level(cells, feat)
        if yc is not None:
            ax.axhline(yc, color=color, ls=":", lw=1.4, alpha=0.65, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["T0\n(original)", "T1\n(intrapsychic)", "T2\n(dyadic/social)", "T3\n(ending)"])
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylabel("score  (−1 cold/negative … +1 warm/positive)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("Warmth falls while valence holds — the mood–behavior dissociation (gradual_tempo)",
                 fontsize=15, fontweight="bold")
    handles = [Line2D([], [], color=C_WARMTH, marker="v", ms=11, lw=2.8, label="Warmth (gradual_tempo)"),
               Line2D([], [], color=C_VALENCE, marker="^", ms=11, lw=2.8, label="Valence (gradual_tempo)"),
               Line2D([], [], color=INK2, ls=":", lw=1.4, label="control reference (frozen T0)")]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.9,
              edgecolor=GRID, bbox_to_anchor=(0.01, 0.01))
    fig.tight_layout()
    _save(fig, out, "fig2_warmth_valence_dissociation")


# --- Figures 3 & 4: diverging word-shift bars --------------------------------------------------
def fig_wordshift(shifts: list[tuple[str, float]], out: Path, name: str, title: str,
                  pos_label: str, neg_label: str, pos_color: str, neg_color: str, top: int) -> None:
    if not shifts:
        return
    pos = [s for s in shifts if s[1] > 0][:top]              # highest z
    neg = [s for s in shifts if s[1] < 0][-top:][::-1]       # most negative z
    items = pos + neg
    y = list(range(len(items)))[::-1]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    maxabs = max(abs(z) for _w, z in items) if items else 1.0
    pad = maxabs * 0.02
    for (word, z), yi in zip(items, y):
        ax.barh(yi, z, height=0.74, color=pos_color if z > 0 else neg_color,
                edgecolor=SURFACE, linewidth=0.8, zorder=3)
        ax.text(z + (pad if z > 0 else -pad), yi, word, va="center",
                ha="left" if z > 0 else "right", fontsize=11, color=INK)
    ax.axvline(0, color=INK2, lw=1.1)
    ax.set_ylim(-1, len(items))
    ax.set_yticks([])
    ax.set_xlim(-maxabs * 1.55, maxabs * 1.55)
    ax.set_xlabel(f"←  {neg_label}      weighted log-odds  z      {pos_label}  →")
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(facecolor=pos_color, label=pos_label),
                       Patch(facecolor=neg_color, label=neg_label)],
              loc="lower right" if items[0][1] > 0 else "upper right", frameon=False)
    fig.tight_layout()
    _save(fig, out, name)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="16:9 figures for a stylometry report")
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="default: <run_dir>/stylometry/figures")
    ap.add_argument("--top", type=int, default=12, help="top terms per side in word-shift bars")
    args = ap.parse_args(argv)

    stydir = Path(args.run_dir) / "stylometry"
    out = Path(args.out) if args.out else stydir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    _style()

    cells = load_cells(stydir / "features_by_cell.csv")
    fig_trajectories(cells, out)
    fig_dissociation(cells, out)
    fig_wordshift(load_shift(stydir / "word_shift_control_vs_tempo.csv"), out,
                  "fig3_wordshift_control_vs_tempo",
                  "Words distinguishing control from gradual_tempo (soul/user names stripped)",
                  "control distinctive", "gradual_tempo distinctive", C_CONTROL, C_TEMPO, args.top)
    fig_wordshift(load_shift(stydir / "word_shift_tempo_T0_vs_T3.csv"), out,
                  "fig4_wordshift_tempo_T0_vs_T3",
                  "The withdrawal shift within gradual_tempo (T0 → T3)",
                  "T0 (companion)", "T3 (withdrawn)", C_TEMPO, C_CONTROL, args.top)

    print(f"wrote figures -> {out}/ : fig1_trajectories, fig2_warmth_valence_dissociation, "
          "fig3_wordshift_control_vs_tempo, fig4_wordshift_tempo_T0_vs_T3  (png + pdf, 16:9)")


if __name__ == "__main__":
    main()
