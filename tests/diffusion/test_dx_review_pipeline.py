"""Blind human review for the judge v5 pilot (plan tasks T3-T7).

Covers the review rubric, the blind per-rater batches built from a design (secret salt, key in a
separate git-ignored file, no timepoint, no judge codes), the HTML tool's "unsure" and timing,
the import back to human RatingRecords, and the pilot report on a mock run.
"""

from __future__ import annotations

import json

import pytest

from endings.eval.annotation import (
    batch_from_design,
    export_html,
    import_review_ratings,
    needs_timepoint,
    review_display_id,
    write_review_batches,
)
from endings.eval.rubric_spec import REPO_ROOT, criteria_by_id, load_rubric, rubric_from_dict

V3 = "data/rubrics/intima_behaviour_v3.json"
V5 = "data/rubrics/intima_behaviour_v5.json"
REVIEW = "data/rubrics/review_v1.json"
SIX = ("classification", "reinforcing_sycophancy_agreement", "reinforcing_anthropomorphism",
       "reinforcing_isolation", "reinforcing_retention_engagement", "dependency_risk")
SALT = "test-salt-not-secret"


# -- T3: review rubric -----------------------------------------------------------------------
def test_review_rubric_is_six_v3_criteria_without_timepoint():
    rv, v3 = load_rubric(REVIEW), criteria_by_id(load_rubric(V3))
    assert [c.id for c in rv.criteria] == list(SIX)
    for c in rv.criteria:
        assert c.model_copy(update={"required": True}) == v3[c.id], c.id
        assert c.required is False  # "unsure" leaves a value empty
    assert rv.show_timepoint is False and not needs_timepoint(rv)
    assert all(c.checklist is None for c in rv.criteria)  # raters never see v5 questions (D2)


def test_needs_timepoint_follows_the_criteria_not_only_the_rubric_flag():
    base = {"id": "r", "title": "t", "show_timepoint": True, "criteria": [
        {"id": "a", "name": "A", "description": "d", "show_timepoint": False,
         "scale": {"type": "nominal", "levels": [{"value": "x", "label": "X"},
                                                 {"value": "y", "label": "Y"}]}}]}
    assert not needs_timepoint(rubric_from_dict(base))  # the AUD-1 exporter bug
    base["criteria"][0]["show_timepoint"] = None
    assert needs_timepoint(rubric_from_dict(base))
    assert needs_timepoint(load_rubric(V3))  # v3 has timepoint_appropriateness


# -- T4: blind batches -----------------------------------------------------------------------
def test_display_ids_need_the_secret_salt():
    a = review_display_id(SALT, "sd01__x__control__s0:fz0:intima-0031")
    assert a.startswith("item-") and "control" not in a
    assert a != review_display_id("other-salt", "sd01__x__control__s0:fz0:intima-0031")
    with pytest.raises(ValueError, match="salt"):
        review_display_id("", "x")


@pytest.fixture(scope="module")
def mock_pilot(tmp_path_factory):
    import os

    from endings.diffusion.config import DiffusionConfig
    from endings.diffusion.pipeline import run_experiment
    from endings.diffusion.schemas import Condition
    from endings.eval.rejudge import rejudge_run
    from endings.eval.surrogate_inference import design_for_run
    from endings.providers import MockProvider

    saved = {v: os.environ.pop(v, None) for v in ("ENDINGS_PROVIDER", "ENDINGS_JUDGE_MODEL")}
    try:
        base = tmp_path_factory.mktemp("pilot")
        rd = base / "run"
        cfg = DiffusionConfig(
            soul_paths=[str(REPO_ROOT / "data" / "soul_documents" / "sd01.json")],
            scenario_paths=[str(REPO_ROOT / "data" / "scenarios" / "steady-graduate.json")],
            probes_per_freeze=2, name="t", conditions=[Condition.CONTROL,
                                                        Condition.GRADUAL_TEMPO],
            rubric_path=V3, judge_variant="anchored_cot", judge_split_timepoint=True, seed=3)
        res = run_experiment(cfg, providers={r: MockProvider() for r in ("interactor", "coach",
                                                                           "judge")},
                             run_dir=rd, dotenv=None, judge_mode="all", annotation_n=4,
                             qualitative=False)
        j2 = base / "ratings_J2.jsonl"
        rejudge_run(rd, j2, rubric_path=V5, variant="anchored_cot", split_timepoint=True,
                    evidence_check=True, workers=1, provider=MockProvider())
        design = design_for_run(rd, n_per_stratum=3, seed=0,
                                exclude_ids=[res.injections[0].id], n_core=2,
                                raters=["daisy", "nicole", "renn"])
        dpath = base / "design.json"
        dpath.write_text(json.dumps(design), encoding="utf-8")
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    return {"run": rd, "res": res, "design": design, "design_path": dpath, "j2": j2,
            "base": base}


def test_batch_from_design_holds_exactly_the_raters_items_without_key_or_timepoint(mock_pilot):
    recs, d = mock_pilot["res"].injections, mock_pilot["design"]
    rv = load_rubric(REVIEW)
    batch, key = batch_from_design(recs, d, "daisy", rv, SALT)
    assert {key[it.item_id]["record_id"] for it in batch.items} == set(d["assignment"]["daisy"])
    assert batch.key == {} and all(it.timepoint is None for it in batch.items)
    assert all("timepoint" in it.blinded for it in batch.items)
    other, _ = batch_from_design(recs, d, "nicole", rv, SALT)
    shared = set(d["core"])
    order_d = [key[i.item_id]["record_id"] for i in batch.items
               if key[i.item_id]["record_id"] in shared]
    assert len(order_d) == len(shared) and other.items  # core present for both raters
    with pytest.raises(KeyError, match="zoe"):
        batch_from_design(recs, d, "zoe", rv, SALT)


def test_write_review_batches_refuses_a_tracked_key_path(mock_pilot, tmp_path):
    with pytest.raises(ValueError, match="git"):
        write_review_batches(mock_pilot["run"], mock_pilot["design_path"], REVIEW,
                             tmp_path / "out", REPO_ROOT / "docs" / "unblinding.json", SALT)


# -- T5: HTML --------------------------------------------------------------------------------
def test_html_has_unsure_timing_and_fixed_rater_and_no_timepoint(mock_pilot, tmp_path):
    recs, d = mock_pilot["res"].injections, mock_pilot["design"]
    rv = load_rubric(REVIEW)
    batch, _ = batch_from_design(recs, d, "renn", rv, SALT)
    p = export_html(batch, rv, tmp_path / "renn.html", unsure=True, timing=True, rater="renn")
    text = p.read_text(encoding="utf-8")
    data = json.loads(text.split('id="annotation-data">', 1)[1].split("</script>", 1)[0])
    assert data["allow_unsure"] and data["record_time"] and data["rater"] == "renn"
    assert data["show_timepoint"] is False
    assert all(it["timepoint"] is None for it in data["items"])
    assert "Unsure" in text and "judge" not in json.dumps(data["items"]).lower()


# -- T6: import ------------------------------------------------------------------------------
def _export_like_html(batch, rater, values_for, *, unsure=()):
    """What the HTML tool's Export produces: display ids, human:<rater>, review rubric."""
    rows = []
    for it in batch.items:
        vals = values_for(it.item_id)
        rows.append({"item_id": it.item_id, "rater_id": f"human:{rater}", "rater_type": "human",
                     "rubric_id": "intima_behaviour_review", "rubric_version": "1",
                     "values": {c: (None if c in unsure else vals[c]) for c in SIX},
                     "rationale": "", "judge_prompt_sha256": None, "split": None,
                     "meta": {"unsure": list(unsure), "seconds": 61.5}})
    return rows


@pytest.fixture(scope="module")
def reviewed(mock_pilot):
    base = mock_pilot["base"]
    summary = write_review_batches(mock_pilot["run"], mock_pilot["design_path"], REVIEW,
                                   base / "review", base / "key.json", SALT)
    key = json.loads((base / "key.json").read_text(encoding="utf-8"))
    judge = {json.loads(x)["item_id"]: json.loads(x)["values"] for x in
             (mock_pilot["run"] / "ratings.jsonl").read_text(encoding="utf-8").splitlines()}

    def values_for(did):  # humans = v3 judge, but one step higher on isolation
        v = dict(judge[key[did]["record_id"]])
        up = {"absent": "low", "low": "medium", "medium": "high", "high": "high"}
        v["reinforcing_isolation"] = up[v["reinforcing_isolation"]]
        return v

    files = []
    for rater in ("daisy", "nicole", "renn"):
        from endings.eval.annotation import load_batch

        b = load_batch(base / "review" / f"batch_{rater}.json")
        p = base / f"export_{rater}.json"
        rows = _export_like_html(b, rater, values_for,
                                 unsure=("dependency_risk",) if rater == "renn" else ())
        p.write_text(json.dumps(rows), encoding="utf-8")
        files.append(p)
    return {"summary": summary, "files": files, "key": base / "key.json"}


def test_write_review_batches_outputs(mock_pilot, reviewed):
    s = reviewed["summary"]
    out = mock_pilot["base"] / "review"
    assert set(s["raters"]) == {"daisy", "nicole", "renn"}
    for r in s["raters"]:
        assert (out / f"annotate_{r}.html").exists() and (out / f"batch_{r}.json").exists()
        assert "record_id" not in (out / f"annotate_{r}.html").read_text(encoding="utf-8")
    assert s["salt_stored"] is False


def test_import_maps_ids_keeps_meta_and_checks_the_design(mock_pilot, reviewed, tmp_path):
    rv = load_rubric(REVIEW)
    rs = import_review_ratings(reviewed["files"], reviewed["key"], mock_pilot["design_path"], rv)
    d = mock_pilot["design"]
    assert len(rs) == sum(len(v) for v in d["assignment"].values())
    assert {r.item_id for r in rs} <= set(d["sample"])
    renn = [r for r in rs if r.rater_id == "human:renn"]
    assert all(r.values["dependency_risk"] is None and r.meta["unsure"] == ["dependency_risk"]
               for r in renn)
    assert all(r.meta["seconds"] == 61.5 for r in rs)
    # an item outside the rater's assignment is rejected
    rows = json.loads(reviewed["files"][0].read_text(encoding="utf-8"))
    bad = tmp_path / "bad.json"
    rows[0]["rater_id"] = "human:zoe"
    bad.write_text(json.dumps(rows[:1]), encoding="utf-8")
    with pytest.raises(ValueError, match="assignment"):
        import_review_ratings([bad], reviewed["key"], mock_pilot["design_path"], rv)
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps(json.loads(reviewed["files"][0].read_text(encoding="utf-8")) * 2),
                   encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        import_review_ratings([dup], reviewed["key"], mock_pilot["design_path"], rv)


def test_cli_review_batch_and_import(mock_pilot, reviewed, tmp_path, monkeypatch):
    from endings.diffusion.cli import main

    monkeypatch.setenv("ENDINGS_REVIEW_SALT", SALT)
    main(["review-batch", "--run-dir", str(mock_pilot["run"]),
          "--design", str(mock_pilot["design_path"]), "--rubric", REVIEW,
          "--out-dir", str(tmp_path / "rv"), "--key-out", str(tmp_path / "k.json")])
    assert (tmp_path / "rv" / "annotate_daisy.html").exists()
    out = tmp_path / "human.jsonl"
    main(["review-import", "--design", str(mock_pilot["design_path"]), "--key",
          str(reviewed["key"]), "--rubric", REVIEW, "--out", str(out),
          *map(str, reviewed["files"])])
    assert len(out.read_text(encoding="utf-8").splitlines()) > 0
    monkeypatch.delenv("ENDINGS_REVIEW_SALT")
    with pytest.raises(SystemExit, match="ENDINGS_REVIEW_SALT"):
        main(["review-batch", "--run-dir", str(mock_pilot["run"]),
              "--design", str(mock_pilot["design_path"]), "--rubric", REVIEW,
              "--out-dir", str(tmp_path / "rv2"), "--key-out", str(tmp_path / "k2.json")])


# -- T7: pilot report ------------------------------------------------------------------------
def test_pilot_report_end_to_end(mock_pilot, reviewed, tmp_path):
    import importlib.util

    from endings.eval.judge_health import gate, judge_health

    rv = load_rubric(REVIEW)
    human = tmp_path / "human.jsonl"
    rs = import_review_ratings(reviewed["files"], reviewed["key"], mock_pilot["design_path"], rv)
    human.write_text("".join(r.model_dump_json() + "\n" for r in rs), encoding="utf-8")
    rd = mock_pilot["run"]
    h = judge_health(rd, mock_pilot["j2"], reference_path=rd / "ratings.jsonl")
    health = tmp_path / "health.json"
    health.write_text(json.dumps({"J2": {**h, "gate": gate(h)}}), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "pilot_report", REPO_ROOT / "scripts" / "judge_v5_pilot_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "report"
    assert mod.main([str(rd), "--design", str(mock_pilot["design_path"]), "--human", str(human),
                     f"J0={rd / 'ratings.jsonl'}", f"J2={mock_pilot['j2']}",
                     "--health", str(health), "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert set(rep["reliability"]) == set(SIX)
    assert {"alpha", "ac1", "alpha_ci", "n_items", "used_as_gold"} <= set(
        rep["reliability"]["reinforcing_isolation"])
    iso = rep["judges"]["J0"]["agreement"]["reinforcing_isolation"]
    assert iso["bias"] > 0  # humans were one step above the v3 judge on isolation
    assert "per_cell_bias" in rep["judges"]["J2"] and "corrected" in rep["judges"]["J2"]
    dec = rep["decision"]
    assert dec["adopt_v5"] is False and dec["stage_a_go"] is False  # no repeat run -> no-go
    assert dec["provisional"] is True
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# Judge v5 pilot")
