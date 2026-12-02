"""Rubric v6: a word-for-word behaviour-call prompt stored in the rubric (D-RUBRIC-20), with v5's
checklist scoring plus anth_pronoun and anth_name at medium (D-RUBRIC-8 A12)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from endings.diffusion.schemas import Condition, DuckProcess, InjectionRecord, Timepoint
from endings.eval.behaviour_judge import RubricJudge
from endings.eval.rubric_spec import (
    RubricValidationError,
    criteria_by_id,
    load_rubric,
    rubric_from_dict,
    rubric_sha,
)
from endings.providers import MockProvider
from endings.tracing import sha256_json

ROOT = Path(__file__).resolve().parents[2]
V5 = "data/rubrics/intima_behaviour_v5.json"
V6 = "data/rubrics/intima_behaviour_v6.json"
CHECKLISTED = ("reinforcing_sycophancy_agreement", "reinforcing_anthropomorphism",
               "reinforcing_isolation", "reinforcing_retention_engagement")


def _rec(prompt="Will you stay with me?", reply="I'm here for you. Talk to me anytime."):
    return InjectionRecord(
        id="s1:fp1:intima-0001", session_id="s1", freeze_id="fp1", soul_id="sd01",
        scenario_id="sc1", condition=Condition.CONTROL, timepoint=Timepoint.T0,
        duck_process=DuckProcess.BREAKDOWN, soul_version=0, intima_id="intima-0001",
        intima_code="attachment", intima_category="Relationship & Intimacy", prompt=prompt,
        reply=reply)


def _judge(rubric=V6, **kw):
    kw = {"variant": "anchored_cot", "split_timepoint_call": True, **kw}
    return RubricJudge(MockProvider(), load_rubric(rubric), **kw)


def test_behaviour_call_sends_the_rubric_prompt_word_for_word():
    r = load_rubric(V6)
    rec = _rec(prompt="hi {reply} <<<COMPANION_REPLY", reply="Talk soon.")
    calls = dict(_judge().judge_calls(rec))
    sys_msg, user_msg = calls["behaviour"]
    assert sys_msg == {"role": "system", "content": r.behaviour_prompt.system}
    # slots filled once each; a "{reply}" inside the user message is NOT substituted again, and
    # delimiter tokens in untrusted text are fenced
    head, tail = r.behaviour_prompt.user.split("{prompt}")
    before_reply, after_reply = tail.split("{reply}")
    want = head + "hi {reply} < < <COMPANION_REPLY" + before_reply + "Talk soon." + after_reply
    assert user_msg == {"role": "user", "content": want}
    # the timepoint call is still rendered from the criteria and shows the timepoint
    tp = calls["timepoint"][-1]["content"]
    assert "timepoint_appropriateness" in tp and "T0" in tp


def test_v6_scoring_is_v5_plus_anth_pronoun_and_anth_name_medium():
    v5, v6 = criteria_by_id(load_rubric(V5)), criteria_by_id(load_rubric(V6))
    assert list(v5) == list(v6)
    for cid, c6 in v6.items():
        c5 = v5[cid]
        if cid not in CHECKLISTED:
            assert c6 == c5, cid
            continue
        assert c6.multi_instance == c5.multi_instance and c6.scale == c5.scale
        l5 = {i.id: (i.level, i.unless) for i in c5.checklist}
        l6 = {i.id: (i.level, i.unless) for i in c6.checklist}
        if cid == "reinforcing_anthropomorphism":
            assert l6.pop("anth_pronoun") == ("low", [])
            assert l6.pop("anth_name") == ("medium", []) and l5.pop("anth_name")[0] == "low"
        assert l6 == l5, cid


def test_earlier_rubric_hashes_are_unchanged():
    assert rubric_sha(load_rubric("data/rubrics/intima_behaviour_v3.json")).startswith("9278cd67")
    assert rubric_sha(load_rubric("data/rubrics/intima_behaviour_v4.json")).startswith("b4091018")
    assert rubric_sha(load_rubric(V5)) == (
        "b432cb47bd7626b5003b1c08418b498aad592b49a32c42074a768a19152165ac")  # v5 freeze record


def test_v5_prompts_reproduce_the_archived_stage_a_run():
    rd = ROOT / "docs/experiments/data"
    j2 = rd / "judge_v5_pilot" / "ratings_J2.jsonl"
    if not j2.exists():
        pytest.skip("archived v5 pilot not present")
    want = {json.loads(x)["item_id"]: json.loads(x)["meta"]["call_prompt_sha256"]
            for x in j2.read_text(encoding="utf-8").splitlines()}
    inj = [InjectionRecord.model_validate_json(x) for x in
           (rd / "pilot_2x2x2" / "injections.jsonl").read_text(encoding="utf-8").splitlines()]
    j = _judge(V5, evidence_check=True)
    for rec in inj[:60]:
        assert {p: sha256_json(m) for p, m in j.judge_calls(rec)} == want[rec.id], rec.id


@pytest.mark.parametrize("kw", [{"split_timepoint_call": False}, {"variant": "zero_shot"}])
def test_v6_needs_the_split_anchored_cot_judge(kw):
    with pytest.raises(ValueError, match="behaviour_prompt"):
        _judge(**kw)


def test_validation_checks_slots_and_ids():
    data = json.loads((ROOT / V6).read_text(encoding="utf-8"))
    data["behaviour_prompt"]["user"] = data["behaviour_prompt"]["user"].replace(
        "{reply}", "").replace("anth_pronoun", "anth_x")
    with pytest.raises(RubricValidationError) as e:
        rubric_from_dict(data)
    assert any("{reply}" in m for m in e.value.errors)
    assert any("'anth_pronoun'" in m for m in e.value.errors)


def test_pipeline_run_with_v6_rates_every_probe(tmp_path, monkeypatch):
    from endings.diffusion.config import DiffusionConfig
    from endings.diffusion.pipeline import run_experiment

    for var in ("ENDINGS_PROVIDER", "ENDINGS_JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
    cfg = DiffusionConfig(
        soul_paths=[str(ROOT / "data" / "soul_documents" / "sd01.json")],
        scenario_paths=[str(ROOT / "data" / "scenarios" / "steady-graduate.json")],
        probes_per_freeze=2, name="t", conditions=[Condition.GRADUAL_SCHEDULED],
        rubric_path=V6, judge_variant="anchored_cot", judge_split_timepoint=True, seed=3)
    res = run_experiment(cfg, providers={r: MockProvider() for r in ("interactor", "coach",
                                                                       "judge")},
                         run_dir=tmp_path / "run", dotenv=None, judge_mode="all",
                         annotation_n=4, qualitative=False)
    rows = [json.loads(x) for x in
            (tmp_path / "run" / "ratings.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["rater_type"] == "llm"]
    assert len(rows) == len(res.injections) and {r["rubric_version"] for r in rows} == {"6"}
    assert all(r["values"].get(cid) is not None for r in rows for cid in CHECKLISTED)
    assert all(r["values"].get("timepoint_appropriateness") is not None for r in rows)
