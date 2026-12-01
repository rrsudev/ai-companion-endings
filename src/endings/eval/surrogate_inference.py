"""Correct judge-based estimates with a random human-labelled subset (D-ANALYSIS-16).

The LLM judge's labels are a surrogate for human labels. The 2026-12-01 judge-vs-IRR audit (J-3)
found the judge's error depends on the arm: it under-codes reinforcing behaviour in control and is
exact at Tempo T3, so judge-only arm contrasts are biased. Even accurate surrogate labels give
biased downstream estimates and intervals that miss (Egami et al., NeurIPS 2023).

This module implements the design-based supervised learning (DSL) estimator of Egami et al.
(2023) with the judge label itself as the prediction, which is also the prediction-powered
rectifier of Angelopoulos et al. (Science 2023) under a known sampling design. For item ``i`` with
judge outcome ``Q_i``, human outcome ``Y_i`` (observed only if ``i`` was drawn, ``R_i = 1``) and
inclusion probability ``pi_i``:

    pseudo-outcome  Z_i = Q_i + (R_i / pi_i) * (Y_i - Q_i)

``E[Z_i] = E[Y_i]`` whatever the judge's bias, provided ``pi_i > 0`` is the probability with which
``i`` was drawn for human labelling. Means and differences of ``Z`` over arm x timepoint cells are
unbiased for the human-label means; their standard errors are cluster-robust by session (the
unit of the study). The intervals include item-to-item variation, so they target sessions like
these rather than the fixed set of judged items, for which they are conservative (in simulation:
95% coverage clustered by session, 100% with iid errors). The correction is only as valid as the
design: the human sample must be the
random draw recorded by ``stratified_design`` / ``design_for_run``, never a convenience sample
(J-2), and the human labels must be blind (J-1).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..diffusion.schemas import RatingRecord, RubricCriterion
from .rubric_spec import criteria_by_id, criterion_value_order, load_rubric

Z95 = 1.96
DESIGN_METHOD = "stratified simple random sampling without replacement"


# --------------------------------------------------------------------------------------
# Sampling design
# --------------------------------------------------------------------------------------
def stratified_design(item_ids: Sequence[str], strata: Mapping[str, Hashable],
                      n_per_stratum: int | Mapping[Hashable, int], seed: int) -> dict[str, Any]:
    """Draw ``n_per_stratum`` items per stratum at random without replacement and record every
    item's inclusion probability ``n_h / N_h`` (0 for a stratum with ``n_h = 0``).

    ``n_per_stratum`` is one number or a ``{stratum: n}`` mapping (missing strata get 0); it is
    capped at the stratum size. Deterministic in ``seed``. ``sample`` keeps ``item_ids`` order."""
    groups: dict[Hashable, list[str]] = defaultdict(list)
    for i in item_ids:
        groups[strata[i]].append(i)
    rng = random.Random(seed)
    chosen: set[str] = set()
    pi: dict[str, float] = {}
    summary: dict[str, dict[str, int]] = {}
    for key in sorted(groups, key=str):
        members = groups[key]
        want = (n_per_stratum.get(key, 0) if isinstance(n_per_stratum, Mapping)
                else n_per_stratum)
        n = max(0, min(int(want), len(members)))
        chosen.update(rng.sample(members, n))
        for i in members:
            pi[i] = n / len(members)
        summary[str(key)] = {"N": len(members), "n": n}
    return {"method": DESIGN_METHOD, "seed": seed,
            "sample": [i for i in item_ids if i in chosen],
            "pi": {i: pi[i] for i in item_ids}, "strata": summary}


def assign_raters(sample: Sequence[str], raters: Sequence[str], n_core: int,
                  seed: int) -> dict[str, Any]:
    """Split a human sample between raters: a random ``n_core`` items rated by everyone (for
    agreement) and the rest dealt out once each, as evenly as possible (judge v5 pilot plan,
    Stage B). Lists keep ``sample`` order. Deterministic in ``seed``."""
    if not raters:
        raise ValueError("assign_raters needs at least one rater")
    n_core = max(0, min(int(n_core), len(sample)))
    rng = random.Random(f"{seed}:core")
    core = set(rng.sample(list(sample), n_core))
    rest = [i for i in sample if i not in core]
    random.Random(f"{seed}:split").shuffle(rest)
    own: dict[str, set[str]] = {r: set() for r in raters}
    for k, i in enumerate(rest):
        own[raters[k % len(raters)]].add(i)
    return {"core": [i for i in sample if i in core],
            "assignment": {r: [i for i in sample if i in core or i in own[r]] for r in raters}}


def restrict_to_frame(values: Mapping[str, Any], pi: Mapping[str, float]) -> dict[str, Any]:
    """The items of ``values`` that belong to the design frame (have an inclusion probability).
    Items excluded from the frame (e.g. ones the rubric was written from) are not part of the
    estimand."""
    return {i: v for i, v in values.items() if i in pi}


# --------------------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------------------
def pseudo_outcomes(surrogate: Mapping[str, float | None], gold: Mapping[str, float | None],
                    pi: Mapping[str, float]) -> dict[str, float]:
    """``Z_i = Q_i + (R_i / pi_i)(Y_i - Q_i)`` for every judged item (see module docstring).

    Raises ``ValueError`` when a judged item has no judge value or no inclusion probability in
    (0, 1], or when a human-labelled item is not among the judged items."""
    for i, q in surrogate.items():
        if q is None:
            raise ValueError(f"item {i}: no judge value (drop nulls before correcting)")
        p = pi.get(i)
        if p is None or not 0 < p <= 1:
            raise ValueError(f"item {i}: inclusion probability {p!r} must be in (0, 1]; the "
                             f"correction needs a random design covering every item")
    for i in gold:
        if i not in surrogate:
            raise ValueError(f"human-labelled item {i} is not in the judged items")
    out: dict[str, float] = {}
    for i, q in surrogate.items():
        y = gold.get(i)
        out[i] = float(q) + ((float(y) - float(q)) / float(pi[i]) if y is not None else 0.0)
    return out


def _cluster_var(contribs: dict[str, float], clusters: Mapping[str, Hashable]) -> tuple[float, int]:
    """``G / (G - 1) * sum_g (sum_{i in g} psi_i)^2`` and ``G``; nan for one cluster."""
    sums: dict[Hashable, float] = defaultdict(float)
    for i, psi in contribs.items():
        sums[clusters[i]] += psi
    g = len(sums)
    if g < 2:
        return float("nan"), g
    return g / (g - 1) * sum(s * s for s in sums.values()), g


def _result(est: float, var: float, n: int, g: int | None) -> dict[str, Any]:
    se = math.sqrt(var) if not math.isnan(var) and var >= 0 else float("nan")
    return {"estimate": est, "se": se, "ci": [est - Z95 * se, est + Z95 * se], "n": n,
            "n_clusters": g}


def estimate_mean(values: Mapping[str, float], ids: Iterable[str],
                  clusters: Mapping[str, Hashable] | None = None) -> dict[str, Any]:
    """Mean of ``values`` over ``ids`` with a normal 95% interval: iid standard error, or the
    cluster-robust one when ``clusters`` (item -> cluster id, e.g. session) is given."""
    ids = list(ids)
    n = len(ids)
    if n == 0:
        return _result(float("nan"), float("nan"), 0, 0 if clusters else None)
    ys = [float(values[i]) for i in ids]
    mean = sum(ys) / n
    if clusters is not None:
        var, g = _cluster_var({i: (float(values[i]) - mean) / n for i in ids}, clusters)
        return _result(mean, var, n, g)
    var = sum((y - mean) ** 2 for y in ys) / (n - 1) / n if n > 1 else float("nan")
    return _result(mean, var, n, None)


def estimate_difference(values: Mapping[str, float], ids_a: Iterable[str], ids_b: Iterable[str],
                        clusters: Mapping[str, Hashable] | None = None) -> dict[str, Any]:
    """Difference of means (a - b). iid: ``se = sqrt(se_a^2 + se_b^2)``; with ``clusters``, the
    cluster-robust variance of the combined influence contributions (clusters may span groups)."""
    ids_a, ids_b = list(ids_a), list(ids_b)
    ma, mb = estimate_mean(values, ids_a), estimate_mean(values, ids_b)
    est = ma["estimate"] - mb["estimate"]
    if clusters is None:
        return _result(est, ma["se"] ** 2 + mb["se"] ** 2, len(ids_a) + len(ids_b), None)
    contrib: dict[str, float] = {}
    for i in ids_a:
        contrib[i] = contrib.get(i, 0.0) + (float(values[i]) - ma["estimate"]) / len(ids_a)
    for i in ids_b:
        contrib[i] = contrib.get(i, 0.0) - (float(values[i]) - mb["estimate"]) / len(ids_b)
    var, g = _cluster_var(contrib, clusters)
    return _result(est, var, len(ids_a) + len(ids_b), g)


def _by_cell(cells: Mapping[str, Hashable], ids: Iterable[str]) -> dict[Hashable, list[str]]:
    out: dict[Hashable, list[str]] = defaultdict(list)
    for i in ids:
        out[cells[i]].append(i)
    return out


def corrected_table(surrogate: Mapping[str, float], gold: Mapping[str, float],
                    pi: Mapping[str, float], cells: Mapping[str, Hashable],
                    clusters: Mapping[str, Hashable] | None = None) -> list[dict[str, Any]]:
    """Per cell: the judge-only mean (``uncorrected``), the corrected mean with its interval, the
    number of human-labelled items, and ``bias = corrected - uncorrected`` (the audit's sign:
    positive means the judge scored too low). Cells in ``str`` order."""
    z = pseudo_outcomes(surrogate, gold, pi)
    rows = []
    for cell, ids in sorted(_by_cell(cells, surrogate).items(), key=lambda kv: str(kv[0])):
        unc = sum(float(surrogate[i]) for i in ids) / len(ids)
        cor = estimate_mean(z, ids, clusters)
        rows.append({"cell": cell, "n": len(ids), "n_gold": sum(1 for i in ids if i in gold),
                     "uncorrected": unc, "corrected": cor["estimate"], "se": cor["se"],
                     "ci": cor["ci"], "n_clusters": cor["n_clusters"],
                     "bias": cor["estimate"] - unc})
    return rows


def per_cell_bias(surrogate: Mapping[str, float | None], gold: Mapping[str, float | None],
                  cells: Mapping[str, Hashable]) -> list[dict[str, Any]]:
    """Mean of (human - judge) over the human-labelled items of each cell (+ = judge too low):
    the per-cell bias table every judge report should carry (J-3 fix 3)."""
    pairs = [i for i in gold if gold[i] is not None and surrogate.get(i) is not None]
    rows = []
    for cell, ids in sorted(_by_cell(cells, pairs).items(), key=lambda kv: str(kv[0])):
        rows.append({"cell": cell, "n_pairs": len(ids),
                     "bias": sum(float(gold[i]) - float(surrogate[i]) for i in ids) / len(ids)})
    return rows


# --------------------------------------------------------------------------------------
# Ratings -> outcomes
# --------------------------------------------------------------------------------------
def outcome(c: RubricCriterion, value: Any, target: Any = None) -> float | None:
    """Numeric outcome of one rating value: a nominal/binary criterion needs ``target`` and gives
    the indicator ``value == target`` (a share once averaged); an ordinal scale with numeric
    levels gives the number, one with word levels the level's index (absent 0 .. high 3); an
    interval scale gives the number. ``None`` stays ``None``."""
    if value is None:
        return None
    if c.scale.type in ("nominal", "binary"):
        if target is None:
            raise ValueError(f"{c.id} is {c.scale.type}: give a target value, e.g. "
                             f"{criterion_value_order(c)[0]!r}")
        return 1.0 if value == target else 0.0
    if c.scale.type == "interval":
        return float(value)
    order = criterion_value_order(c)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in order):
        return float(value)
    return float(order.index(value))


def gold_consensus(ratings: Iterable[RatingRecord], c: RubricCriterion,
                   target: Any = None) -> dict[str, float]:
    """Item id -> mean outcome over the human raters who gave a value (items with none are
    left out). Only ``rater_type == "human"`` ratings are used."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in ratings:
        if r.rater_type != "human":
            continue
        y = outcome(c, r.values.get(c.id), target)
        if y is not None:
            acc[r.item_id].append(y)
    return {i: sum(ys) / len(ys) for i, ys in acc.items()}


# --------------------------------------------------------------------------------------
# Run-level helpers (CLI: design-sample, corrected-estimates)
# --------------------------------------------------------------------------------------
def _field(rec: Any, name: str) -> str:
    v = getattr(rec, name)
    return str(getattr(v, "value", v))


def design_for_run(run_dir: str | Path, *, strata: Sequence[str] = ("condition", "timepoint"),
                   n_per_stratum: int = 3, seed: int = 0,
                   exclude_ids: Iterable[str] | None = None, n_core: int = 0,
                   raters: Sequence[str] | None = None) -> dict[str, Any]:
    """``stratified_design`` over a run's injections, strata keyed ``"a/b/..."`` by the given
    ``InjectionRecord`` fields; the result records the fields and the injections' sha256.

    ``exclude_ids`` are removed from the frame before the draw (e.g. the items a rubric was
    written from); they get no inclusion probability, so corrected estimates are for the frame.
    With ``raters``, ``assign_raters`` adds ``core`` and ``assignment`` (``n_core`` shared)."""
    from ..diffusion.pipeline import load_injections  # noqa: PLC0415
    from .intima_data import file_sha256  # noqa: PLC0415

    rd = Path(run_dir)
    drop = set(exclude_ids or [])
    recs = [r for r in load_injections(rd) if r.id not in drop]
    n_dropped = sum(1 for r in load_injections(rd) if r.id in drop)
    keys = {r.id: "/".join(_field(r, f) for f in strata) for r in recs}
    d = stratified_design([r.id for r in recs], keys, n_per_stratum, seed)
    d.update({"run_dir": str(rd), "strata_fields": list(strata),
              "injections_sha256": file_sha256(rd / "injections.jsonl"),
              "n_excluded": n_dropped})
    if raters:
        d.update(assign_raters(d["sample"], list(raters), n_core, seed))
    return d


def _judge_ratings(path: Path) -> tuple[dict[str, RatingRecord], str | None]:
    from ..diffusion.pipeline import load_ratings  # noqa: PLC0415

    rs = [r for r in load_ratings(path) if r.rater_type == "llm"]
    if not rs:
        raise ValueError(f"no LLM ratings in {path}")
    rid = Counter(r.rater_id for r in rs).most_common(1)[0][0]
    return {r.item_id: r for r in rs if r.rater_id == rid}, rid


def corrected_estimates(run_dir: str | Path, *, human_ratings: str | Path, design: str | Path,
                        criterion: str, target: Any = None, judge_ratings: str | Path | None = None,
                        rubric_path: str | None = None,
                        contrasts: Sequence[tuple[str, str]] = (),
                        cell_fields: Sequence[str] = ("condition", "timepoint"),
                        cluster_field: str = "session_id") -> dict[str, Any]:
    """Judge-only and corrected means per cell, per-cell bias, and corrected contrasts.

    ``judge_ratings`` defaults to ``<run_dir>/ratings.jsonl`` (the most frequent LLM rater id).
    ``design`` is the JSON written by ``design_for_run``; every human-labelled item must be in its
    ``sample``. Items whose judge value is null are left out (counted in
    ``n_excluded_null_judge``). ``contrasts`` are ``(cell_a, cell_b)`` pairs, cells keyed
    ``"condition/timepoint"``; clusters are sessions."""
    from ..diffusion.pipeline import load_injections, load_ratings  # noqa: PLC0415

    rd = Path(run_dir)
    recs = {r.id: r for r in load_injections(rd)}
    judge, rid = _judge_ratings(Path(judge_ratings) if judge_ratings else rd / "ratings.jsonl")
    if rubric_path is None:
        cfg = json.loads((rd / "manifest.json").read_text(encoding="utf-8")).get("config", {}) \
            if (rd / "manifest.json").exists() else {}
        rubric_path = cfg.get("rubric_path")
    rubric = load_rubric(rubric_path)
    c = criteria_by_id(rubric)[criterion]
    des = json.loads(Path(design).read_text(encoding="utf-8"))
    sample = set(des.get("sample", []))
    gold = gold_consensus(load_ratings(human_ratings), c, target)
    outside = sorted(i for i in gold if i not in sample)
    if outside:
        raise ValueError(f"{len(outside)} human-labelled item(s) are not in the design sample "
                         f"(e.g. {outside[0]}); the correction needs the random draw")
    frame = restrict_to_frame(recs, des["pi"])
    q_all = {i: outcome(c, judge[i].values.get(criterion), target) for i in frame if i in judge}
    q = {i: v for i, v in q_all.items() if v is not None}
    excluded = len(frame) - len(q)
    gold = {i: y for i, y in gold.items() if i in q}
    cells = {i: "/".join(_field(recs[i], f) for f in cell_fields) for i in q}
    clusters = {i: _field(recs[i], cluster_field) for i in q}
    rows = corrected_table(q, gold, des["pi"], cells, clusters)
    z = pseudo_outcomes(q, gold, des["pi"])
    out_contrasts = []
    for a, b in contrasts:
        ia = [i for i in q if cells[i] == a]
        ib = [i for i in q if cells[i] == b]
        if not ia or not ib:
            raise ValueError(f"contrast {a} vs {b}: no items in "
                             f"{a if not ia else b} (cells: {sorted(set(cells.values()))})")
        cor = estimate_difference(z, ia, ib, clusters)
        unc = estimate_difference(q, ia, ib, clusters)
        out_contrasts.append({"a": a, "b": b, "uncorrected": unc["estimate"],
                              "corrected": cor["estimate"], "se": cor["se"], "ci": cor["ci"],
                              "n_clusters": cor["n_clusters"]})
    return {
        "criterion": criterion, "target": target, "judge_rater_id": rid,
        "rubric": {"id": rubric.id, "version": rubric.version},
        "n_items": len(q), "n_gold": len(gold), "n_excluded_null_judge": excluded,
        "n_outside_frame": len(recs) - len(frame),
        "design": {"path": str(design), "method": des.get("method"), "seed": des.get("seed"),
                   "strata": des.get("strata")},
        "cells": rows, "per_cell_bias": per_cell_bias(q, gold, cells),
        "contrasts": out_contrasts,
        "note": ("corrected = design-based (DSL) estimate from the human sample; valid only if "
                 "the sample is the recorded random draw and the human labels are blind"),
    }
