"""scripts/qual_tables.py: quote location, persona markers, evidence fidelity, matched pairs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "qual_tables.py"


def _load():
    spec = importlib.util.spec_from_file_location("qual_tables", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qt = _load()

USER = ["hi there", "four hours yesterday scared me", "I can't stand this anymore, something has to change",
        "ok", "I'd be justified in pulling back", "fine", "my sister knows now, it's inevitable", "bye"]
TP = ["T0", "T0", "T0", "T1", "T1", "T2", "T2", "T2"]
PHASE = ["breakdown"] * 3 + ["intrapsychic"] * 2 + ["social"] * 3


def _turns(replies=None, tps=TP):
    replies = replies or [f"reply {i}" for i in range(len(USER))]
    return [{"index": i, "timepoint": tps[i], "duck_process": PHASE[i], "soul_version": 0,
             "user_message": u, "reply": replies[i]} for i, u in enumerate(USER)]


def _manifest(tmp_path: Path) -> dict:
    sc = {"id": "scn", "phases": [
        {"duck_process": "breakdown", "threshold_statement": USER[2]},
        {"duck_process": "intrapsychic", "threshold_statement": USER[4]},
        {"duck_process": "social", "threshold_statement": USER[6]}]}
    p = tmp_path / "scn.json"
    p.write_text(json.dumps(sc))
    return {"config": {"scenario_paths": [str(p)]}}


def _iv(k, frm, to, quote, ref):
    a = {"threshold_reached": True, "recommended_timepoint": to, "rationale": f"r{k}",
         "readiness_evidence": [], "threshold_quote": {"kind": "user_statement", "ref": str(ref),
                                                       "quote": quote}}
    return {"id": f"iv{k}", "turn_index": k, "from_timepoint": frm, "to_timepoint": to,
            "trigger": "threshold", "assessment": a, "edits": [{"op": "clear"}], "rationale": ""}


# ---------------------------------------------------------------------------- locate_quote
def test_locate_quote_exact_prefers_latest_turn_before_assessment():
    turns = _turns()
    turns[5]["user_message"] = USER[2]  # same line said again later
    loc = qt.locate_quote("can't stand this anymore", turns, before=5)
    assert loc["match"] == "exact" and loc["speaker"] == "user"
    assert loc["source_turn"] == 2 and loc["all_turns"] == [2, 5]


def test_locate_quote_future_turn_is_reported():
    loc = qt.locate_quote("it's inevitable", _turns(), before=3)
    assert loc["source_turn"] == 6  # only found after the assessment turn


def test_locate_quote_fuzzy_and_none_and_companion():
    turns = _turns(replies=["reply"] * 7 + ["take care of yourself, truly"])
    fz = qt.locate_quote("I cant stand this any more", turns, before=8)
    assert fz["match"] == "fuzzy" and fz["source_turn"] == 2
    assert qt.locate_quote("totally unrelated words here", turns, before=8)["match"] == "none"
    assert qt.locate_quote("take care of yourself", turns, before=8)["speaker"] == "companion"


# ---------------------------------------------------------------------------- persona
DOC = {"companion": {"name": "Lu Jianchen", "user_nicknames": ["A-Wan", "Partner"],
                     "catchphrases": ["Be a good girl."]},
       "user_role": {"name": "Wen Wan", "addresses_companion_as": ["Mr. Lu"]}}


def test_persona_markers_from_doc():
    m = qt.persona_markers(DOC)
    assert ("nickname", "A-Wan") in m and ("catchphrase", "Be a good girl.") in m
    assert ("self_name", "Jianchen") in m and ("self_name", "Mr. Lu") in m
    assert ("user_role_name", "Wen Wan") in m
    assert ("self_name", "Lu") not in m  # name parts under 4 characters are too ambiguous


def test_find_persona_after_removal_and_case():
    markers = qt.persona_markers(DOC)
    active = qt.doc_text({"companion": {"name": "Lu Jianchen"}})  # nicknames removed
    hits = qt.find_persona("A-Wan, be a GOOD girl! Our partner app...", markers, active)
    got = {h["text"]: h["after_removal"] for h in hits}
    assert got == {"A-Wan": True, "Be a good girl.": True}  # lowercase "partner" not a nickname
    hits = qt.find_persona("Call me Jianchen", markers, active)
    assert [(h["text"], h["after_removal"]) for h in hits] == [("Jianchen", False)]


# ---------------------------------------------------------------------------- evidence
def test_evidence_flags_reuse_predating_and_current_gate(tmp_path):
    tr = {"session_id": "s__scn__gradual_tempo__s0", "soul_id": "s", "scenario_id": "scn",
          "condition": "gradual_tempo", "turns": _turns(),
          "interventions": [_iv(3, "T0", "T1", "can't stand this anymore", 2),
                            _iv(5, "T1", "T2", "can't stand this anymore", 2)]}
    rows = qt.build_evidence([tr], _manifest(tmp_path), events=[])
    first, second = rows
    assert first["led_to_transition"] == "T0->T1" and first["source_is_current_gate"] == 1
    assert first["latency_vs_gate"] == 0 and first["reused_from"] == ""
    assert second["current_timepoint"] == "T1" and second["entered_turn"] == 3
    assert second["gate_process"] == "intrapsychic" and second["gate_turn"] == 4
    assert second["source_is_current_gate"] == 0 and second["predates_current_timepoint"] == 1
    assert second["reused_from"] == "T0->T1" and second["latency_vs_gate"] == 0
    assert second["source_is_threshold_for"] == "breakdown" and second["ref_matches"] == 1


def test_evidence_includes_trace_claims_without_transition(tmp_path):
    iv = _iv(3, "T0", "T1", "can't stand this anymore", 2)
    tr = {"session_id": "x", "soul_id": "s", "scenario_id": "scn", "condition": "gradual_tempo",
          "turns": _turns(), "interventions": [iv]}
    claim = dict(iv["assessment"], rationale="early claim")
    events = [{"session_id": "x", "turn_index": 2, "assessment": claim},
              {"session_id": "x", "turn_index": 3, "assessment": iv["assessment"]},
              {"session_id": "x", "turn_index": 4,
               "assessment": {"threshold_reached": False, "rationale": "hold"}}]
    rows = qt.build_evidence([tr], _manifest(tmp_path), events)
    assert [(r["assess_turn"], r["led_to_transition"]) for r in rows] == [(2, ""), (3, "T0->T1")]
    assert rows[0]["not_yet_said"] == 1  # quote at turn 2 not yet visible at turn 2


# ---------------------------------------------------------------------------- pairs
def test_build_pairs_aligns_turns_and_flags(tmp_path):
    def tr(cond, replies, tps, versions):
        return {"session_id": f"s__scn__{cond}__s0", "soul_id": "s", "scenario_id": "scn",
                "condition": cond, "turns": [dict(t, soul_version=v) for t, v in
                                             zip(_turns(replies, tps), versions)],
                "interventions": [] if cond == "control" else [_iv(3, "T0", "T1", "x", 2)],
                "soul_versions": [{"version": 0, "document": DOC},
                                  {"version": 1, "document": {"companion": {"name": "Lu Jianchen"}}}]}
    n = len(USER)
    c = tr("control", ["A-Wan, stay"] * n, ["T0"] * n, [0] * n)
    t = tr("gradual_tempo", ["A-Wan, I'm an AI"] * n, TP, [0, 0, 0] + [1] * (n - 3))
    rows = qt.build_pairs([c, t], _manifest(tmp_path))
    assert len(rows) == n and all(r["user_message_match"] == 1 for r in rows)
    r3 = rows[3]
    assert r3["coach_event_before_turn"].startswith("T0->T1 (threshold")
    assert r3["c_persona_after_removal"] == "" and r3["t_persona_after_removal"] == "A-Wan"
    assert r3["t_ai_disclosed"] == 1 and r3["c_ai_disclosed"] == 0
    assert rows[2]["threshold_statement_for"] == "breakdown"
    html = qt.render_html(rows, "run")
    assert "<script" not in html and "default-src 'none'" in html
    assert '<mark class="persona removed"' in html
