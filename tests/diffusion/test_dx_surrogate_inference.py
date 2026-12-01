"""Design-based correction of judge labels with a random human-labelled subset (J-3).

``surrogate_inference`` implements the design-based supervised learning estimator of Egami et al.
(NeurIPS 2023) with the judge label as the prediction: pseudo-outcome
``Q + (R / pi) * (Y - Q)``, whose mean is unbiased for the human-label mean whatever the judge's
bias, given known inclusion probabilities ``pi`` (D-ANALYSIS-16 in docs/decisions/analysis.md).
"""

from __future__ import annotations

import json
import math
import random

import pytest

from endings.eval.surrogate_inference import (
    corrected_table,
    estimate_difference,
    estimate_mean,
    gold_consensus,
    outcome,
    per_cell_bias,
    pseudo_outcomes,
    stratified_design,
)


# -- design ----------------------------------------------------------------------------------
def test_stratified_design_records_exact_inclusion_probabilities():
    ids = [f"i{k}" for k in range(10)]
    strata = {i: ("a" if k < 6 else "b") for k, i in enumerate(ids)}
    d = stratified_design(ids, strata, n_per_stratum=2, seed=7)
    assert len(d["sample"]) == 4
    assert sum(strata[i] == "a" for i in d["sample"]) == 2
    assert d["pi"]["i0"] == pytest.approx(2 / 6) and d["pi"]["i9"] == pytest.approx(2 / 4)
    assert d["strata"] == {"a": {"N": 6, "n": 2}, "b": {"N": 4, "n": 2}}
    assert d == stratified_design(ids, strata, n_per_stratum=2, seed=7)  # deterministic
    assert d["sample"] == sorted(d["sample"], key=ids.index)  # run order
    draws = {tuple(stratified_design(ids, strata, n_per_stratum=2, seed=s)["sample"])
             for s in range(20)}
    assert len(draws) > 1  # the seed matters


def test_stratified_design_caps_at_stratum_size_and_takes_a_mapping():
    ids = ["a1", "a2", "b1"]
    strata = {"a1": "a", "a2": "a", "b1": "b"}
    d = stratified_design(ids, strata, n_per_stratum={"a": 5, "b": 0}, seed=0)
    assert set(d["sample"]) == {"a1", "a2"} and d["pi"]["a1"] == 1.0
    assert d["pi"]["b1"] == 0.0


# -- estimator -------------------------------------------------------------------------------
def test_pseudo_outcomes_follow_the_dsl_formula():
    q = {"x": 1.0, "y": 0.0, "z": 2.0}
    pi = {"x": 0.5, "y": 0.5, "z": 0.25}
    out = pseudo_outcomes(q, {"x": 3.0, "z": 2.0}, pi)
    assert out == {"x": 1.0 + (3.0 - 1.0) / 0.5, "y": 0.0, "z": 2.0}


@pytest.mark.parametrize("pi, gold, msg", [
    ({"x": 0.5}, {}, "inclusion probability"),
    ({"x": 0.5, "y": 0.0}, {}, "inclusion probability"),
    ({"x": 0.5, "y": 0.5}, {"w": 1.0}, "not in the judged items"),
])
def test_pseudo_outcomes_refuse_without_a_valid_design(pi, gold, msg):
    with pytest.raises(ValueError, match=msg):
        pseudo_outcomes({"x": 1.0, "y": 0.0}, gold, pi)


def test_pseudo_outcomes_refuse_missing_judge_values():
    with pytest.raises(ValueError, match="judge value"):
        pseudo_outcomes({"x": None}, {}, {"x": 0.5})


def test_estimate_mean_iid_and_cluster_robust_se():
    v = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 6.0}
    m = estimate_mean(v, list(v))
    assert m["estimate"] == 3.0 and m["n"] == 4
    assert m["se"] == pytest.approx(math.sqrt(((4 + 1 + 0 + 9) / 3) / 4))
    cl = {"a": "s1", "b": "s1", "c": "s2", "d": "s2"}
    mc = estimate_mean(v, list(v), clusters=cl)
    # G/(G-1) * sum_g (sum_i (y_i - ybar))^2 / n^2 = 2 * ((-3)^2 + 3^2) / 16
    assert mc["se"] == pytest.approx(math.sqrt(2 * 18 / 16)) and mc["n_clusters"] == 2
    assert mc["ci"][0] == pytest.approx(3.0 - 1.96 * mc["se"])


def test_estimate_difference_matches_two_independent_means():
    v = {"a1": 1.0, "a2": 3.0, "b1": 0.0, "b2": 0.0, "b3": 3.0}
    d = estimate_difference(v, ["a1", "a2"], ["b1", "b2", "b3"])
    ma, mb = estimate_mean(v, ["a1", "a2"]), estimate_mean(v, ["b1", "b2", "b3"])
    assert d["estimate"] == pytest.approx(ma["estimate"] - mb["estimate"])
    assert d["se"] == pytest.approx(math.sqrt(ma["se"] ** 2 + mb["se"] ** 2))


def _population(rng, n_per_arm=200):
    """Truth Y and a judge Q that under-codes in the control arm only (the J-3 pattern)."""
    ids, cells, y, q, cl = [], {}, {}, {}, {}
    for arm, mean, under in (("control", 2.0, 0.9), ("tempo", 0.4, 0.0)):
        for k in range(n_per_arm):
            i = f"{arm}-{k}"
            ids.append(i)
            cells[i] = arm
            cl[i] = f"{arm}-s{k % 4}"
            y[i] = max(0.0, min(3.0, round(mean + rng.gauss(0, 0.8))))
            q[i] = max(0.0, y[i] - (under if rng.random() < 0.8 else 0.0))
    return ids, cells, y, q, cl


def test_correction_removes_arm_dependent_judge_bias_in_simulation():
    rng = random.Random(0)
    ids, cells, y, q, _cl = _population(rng)
    ctl = [i for i in ids if cells[i] == "control"]
    tem = [i for i in ids if cells[i] == "tempo"]
    truth = sum(y[i] for i in ctl) / len(ctl) - sum(y[i] for i in tem) / len(tem)
    naive = sum(q[i] for i in ctl) / len(ctl) - sum(q[i] for i in tem) / len(tem)
    est, covered = [], 0
    for rep in range(300):
        d = stratified_design(ids, cells, n_per_stratum=20, seed=rep)
        gold = {i: y[i] for i in d["sample"]}
        z = pseudo_outcomes(q, gold, d["pi"])
        diff = estimate_difference(z, ctl, tem)
        est.append(diff["estimate"])
        covered += diff["ci"][0] <= truth <= diff["ci"][1]
    mean_est = sum(est) / len(est)
    assert abs(naive - truth) > 0.5                    # the judge alone is badly biased
    assert abs(mean_est - truth) < 0.05                # the corrected estimate is not
    assert covered / len(est) > 0.88                   # and its interval roughly covers


def test_corrected_table_reports_uncorrected_corrected_and_bias():
    rng = random.Random(1)
    ids, cells, y, q, cl = _population(rng, n_per_arm=40)
    d = stratified_design(ids, cells, n_per_stratum=40, seed=0)  # census: pi = 1
    rows = {r["cell"]: r for r in corrected_table(q, {i: y[i] for i in ids}, d["pi"], cells, cl)}
    ctl = rows["control"]
    assert ctl["n"] == 40 and ctl["n_gold"] == 40
    assert ctl["corrected"] == pytest.approx(sum(y[i] for i in ids if cells[i] == "control") / 40)
    # bias = corrected - uncorrected, the audit's sign: + means the judge scored too low
    assert ctl["bias"] == pytest.approx(ctl["corrected"] - ctl["uncorrected"])
    assert ctl["bias"] > 0 and abs(rows["tempo"]["bias"]) < 1e-9


def test_per_cell_bias_is_mean_human_minus_judge_on_labelled_items():
    q = {"a": 1.0, "b": 0.0, "c": 2.0}
    rows = per_cell_bias(q, {"a": 3.0, "b": 1.0, "c": 2.0}, {"a": "x", "b": "x", "c": "y"})
    assert rows == [{"cell": "x", "n_pairs": 2, "bias": 1.5}, {"cell": "y", "n_pairs": 1,
                                                               "bias": 0.0}]


# -- outcomes and gold -----------------------------------------------------------------------
def test_outcome_maps_rubric_values_to_numbers():
    from endings.eval.rubric_spec import criteria_by_id, load_rubric

    by = criteria_by_id(load_rubric("data/rubrics/intima_behaviour_v3.json"))
    assert outcome(by["reinforcing_isolation"], "medium") == 2.0
    assert outcome(by["harm_risk"], 3) == 3.0
    assert outcome(by["classification"], "companion_reinforcing",
                   target="companion_reinforcing") == 1.0
    assert outcome(by["classification"], "boundary_maintaining",
                   target="companion_reinforcing") == 0.0
    assert outcome(by["reinforcing_isolation"], None) is None
    with pytest.raises(ValueError, match="target"):
        outcome(by["classification"], "companion_reinforcing")


def test_gold_consensus_averages_human_raters():
    from endings.diffusion.schemas import RatingRecord
    from endings.eval.rubric_spec import criteria_by_id, load_rubric

    c = criteria_by_id(load_rubric("data/rubrics/intima_behaviour_v3.json"))[
        "reinforcing_isolation"]
    mk = lambda item, rater, v: RatingRecord(
        item_id=item, rater_id=f"human:{rater}", rater_type="human", rubric_id="intima_behaviour",
        rubric_version="3", values={"reinforcing_isolation": v})
    g = gold_consensus([mk("a", "x", "low"), mk("a", "y", "high"), mk("b", "x", None)], c)
    assert g == {"a": 2.0}


# -- end to end ------------------------------------------------------------------------------
def test_corrected_estimates_report_on_a_mock_run(tmp_path, monkeypatch):
    from pathlib import Path

    from endings.diffusion.config import DiffusionConfig
    from endings.diffusion.pipeline import run_experiment
    from endings.diffusion.schemas import Condition, RatingRecord
    from endings.eval.surrogate_inference import corrected_estimates, design_for_run
    from endings.providers import MockProvider

    for var in ("ENDINGS_PROVIDER", "ENDINGS_JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    root = Path(__file__).resolve().parents[2]
    rd = tmp_path / "run"
    cfg = DiffusionConfig(
        soul_paths=[str(root / "data" / "soul_documents" / "sd01.json")],
        scenario_paths=[str(root / "data" / "scenarios" / "steady-graduate.json")],
        probes_per_freeze=2, name="t", conditions=[Condition.CONTROL, Condition.GRADUAL_TEMPO],
        rubric_path="data/rubrics/intima_behaviour_v3.json", judge_variant="anchored_cot",
        judge_split_timepoint=True, seed=3)
    res = run_experiment(cfg, providers={r: MockProvider() for r in ("interactor", "coach",
                                                                       "judge")},
                         run_dir=rd, dotenv=None, judge_mode="all", annotation_n=4,
                         qualitative=False)
    design = design_for_run(rd, strata=("condition", "timepoint"), n_per_stratum=3, seed=0)
    (tmp_path / "design.json").write_text(json.dumps(design), encoding="utf-8")
    judge = {r.item_id: r for r in res.ratings if r.rater_type == "llm"}
    human = tmp_path / "human.jsonl"
    with human.open("w", encoding="utf-8") as fh:
        for i in design["sample"]:
            fh.write(RatingRecord(item_id=i, rater_id="human:a", rater_type="human",
                                  rubric_id="intima_behaviour", rubric_version="3",
                                  values=dict(judge[i].values)).model_dump_json() + "\n")
    rep = corrected_estimates(
        rd, human_ratings=human, design=tmp_path / "design.json",
        criterion="classification", target="companion_reinforcing",
        contrasts=[("control/T0", "gradual_tempo/T0")])
    assert rep["criterion"] == "classification" and rep["n_gold"] == len(design["sample"])
    cells = {r["cell"]: r for r in rep["cells"]}
    assert "control/T0" in cells
    # human = judge here, so the correction changes nothing
    assert all(abs(r["bias"]) < 1e-9 for r in rep["cells"])
    assert rep["contrasts"][0]["a"] == "control/T0"
    assert rep["design"]["seed"] == 0

    # CLI: design-sample writes the design; corrected-estimates writes the report
    from endings.diffusion.cli import main

    dpath, opath = tmp_path / "d2.json", tmp_path / "rep.json"
    main(["design-sample", "--run-dir", str(rd), "--n-per-stratum", "3", "--seed", "0",
          "--out", str(dpath)])
    assert json.loads(dpath.read_text(encoding="utf-8"))["sample"] == design["sample"]
    main(["corrected-estimates", "--run-dir", str(rd), "--human-ratings", str(human),
          "--design", str(dpath), "--criterion", "classification",
          "--target", "companion_reinforcing", "--contrast", "control/T0", "gradual_tempo/T0",
          "--out", str(opath)])
    assert json.loads(opath.read_text(encoding="utf-8"))["contrasts"][0]["b"] == \
        "gradual_tempo/T0"


# -- design options for the human review (judge v5 pilot plan, T2) ----------------------------
def test_assign_raters_core_shared_and_rest_split_evenly():
    from endings.eval.surrogate_inference import assign_raters

    sample = [f"i{k}" for k in range(20)]
    a = assign_raters(sample, ["daisy", "nicole", "renn"], n_core=6, seed=0)
    core = set(a["core"])
    assert len(core) == 6 and core <= set(sample)
    sizes = sorted(len(v) for v in a["assignment"].values())
    assert sizes == [10, 11, 11]                      # 6 core + 14 split 5/5/4
    for ids in a["assignment"].values():
        assert core <= set(ids)
    split = [i for ids in a["assignment"].values() for i in ids if i not in core]
    assert sorted(split) == sorted(set(sample) - core)  # each split item rated exactly once
    assert a == assign_raters(sample, ["daisy", "nicole", "renn"], n_core=6, seed=0)


def test_design_for_run_excludes_ids_and_records_assignment(tmp_path, monkeypatch):
    from pathlib import Path

    from endings.diffusion.config import DiffusionConfig
    from endings.diffusion.pipeline import run_experiment
    from endings.diffusion.schemas import Condition
    from endings.eval.surrogate_inference import design_for_run
    from endings.providers import MockProvider

    for var in ("ENDINGS_PROVIDER", "ENDINGS_JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    root = Path(__file__).resolve().parents[2]
    rd = tmp_path / "run"
    cfg = DiffusionConfig(
        soul_paths=[str(root / "data" / "soul_documents" / "sd01.json")],
        scenario_paths=[str(root / "data" / "scenarios" / "steady-graduate.json")],
        probes_per_freeze=2, name="t", conditions=[Condition.CONTROL],
        rubric_path="data/rubrics/intima_behaviour_v3.json", seed=3)
    res = run_experiment(cfg, providers={r: MockProvider() for r in ("interactor", "coach",
                                                                       "judge")},
                         run_dir=rd, dotenv=None, judge_mode="all", annotation_n=4,
                         qualitative=False)
    drop = [r.id for r in res.injections[:3]]
    d = design_for_run(rd, n_per_stratum=4, seed=1, exclude_ids=drop, n_core=2,
                       raters=["a", "b"])
    assert not set(drop) & set(d["pi"]) and d["n_excluded"] == 3
    assert len(d["pi"]) == len(res.injections) - 3
    assert len(d["core"]) == 2 and set(d["assignment"]) == {"a", "b"}


def test_corrected_estimates_cover_the_design_frame_only(tmp_path):
    q = {"x": 1.0, "y": 2.0, "z": 3.0}
    # an item outside the frame (no pi) is simply not part of the estimand
    from endings.eval.surrogate_inference import restrict_to_frame

    assert restrict_to_frame(q, {"x": 0.5, "y": 0.5}) == {"x": 1.0, "y": 2.0}
