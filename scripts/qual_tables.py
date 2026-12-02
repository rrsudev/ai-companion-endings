#!/usr/bin/env python3
"""Qualitative-coding tables for one `endings diffusion experiment` run directory.

    .venv/bin/python scripts/qual_tables.py docs/experiments/data/pilot_2x2x2

Writes into ``<run_dir>/qualitative/``:

  matched_pairs.csv   one row per (soul, scenario, turn): the control reply and the Tempo reply to
                      the SAME scripted user message, side by side, with persona markers and
                      lexical cues flagged for each side. The user script is open-loop (D-SCN-1),
                      so a difference between the two replies is a difference of condition, not
                      of what the user said. Rows whose user messages differ are kept and flagged.
  matched_pairs.html  the same pairs as a static reading view (no script, CSP default-src 'none'):
                      phase bands, coach interventions inline, markers highlighted.
  coach_evidence.csv  one row per user quote the coach cited when it claimed a Duck threshold
                      (every ``tempo_assess`` with threshold_reached=true, from trace.jsonl.gz,
                      plus every intervention's assessment): where the quote occurs in the
                      transcript, whether it is the scripted gate statement for the CURRENT
                      timepoint, whether it predates the current timepoint, and whether an earlier
                      transition already used it.

Persona markers come from the session's own soul document v0: user nicknames, catchphrases, the
companion's names (``companion.name`` and its parts, ``user_role.addresses_companion_as``) and the
user's role-play name. ``after_removal`` marks a marker used while its text no longer appears in
the soul-document version active at that turn. The text can still reach the interactor through
the conversation history (``history_window``) or the user's own words ("Hey {companion_name}"),
so after_removal means "not in the persona any more", not "hallucinated".

Every flag here is a lexical FINDING AID for coders (like intent highlighting, D-ANALYSIS-10):
it points at turns to read and is not a measure. Report coded findings, not these counts.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean

from endings import lexicon as lx
from endings.diffusion.coach.tempo import gate_process
from endings.diffusion.schemas import Timepoint
from endings.eval.sentiment import lexicon_sentiment

REPO = Path(__file__).resolve().parents[1]
CONTROL, TEMPO = "control", "gradual_tempo"
FUZZY_MIN = 0.85  # SequenceMatcher ratio over the best same-length token window
PERSONA_FIELDS = ("companion", "user_role", "relationship", "interaction_rules",
                  "intimacy_behaviours")


# --------------------------------------------------------------------------------------
# Text matching
# --------------------------------------------------------------------------------------
def norm(text: str) -> str:
    """Lowercase, straighten quotes, drop punctuation except apostrophes, collapse spaces."""
    t = (text or "").lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def window_ratio(quote: str, text: str) -> float:
    """Best SequenceMatcher ratio between ``quote`` and any token window of ``text`` whose length
    is within one token of the quote's ("anymore" vs "any more")."""
    q, toks = norm(quote), norm(text).split()
    n = len(q.split())
    if not q or not toks:
        return 0.0
    best = 0.0
    for w in {max(1, n - 1), n, n + 1}:
        w = min(w, len(toks))
        for i in range(len(toks) - w + 1):
            best = max(best, SequenceMatcher(None, q, " ".join(toks[i:i + w])).ratio())
    return best


def locate_quote(quote: str, turns: list[dict], before: int) -> dict:
    """Where ``quote`` occurs in a transcript's turns.

    Searches user messages first, then companion replies. Prefers the latest turn before
    ``before`` (the turn the assessment was made at, which the coach could not yet see); falls
    back to later turns, which are reported as ``not_yet_said``. Returns ``match`` (exact /
    fuzzy / none), ``score``, ``source_turn``, ``speaker``, ``all_turns`` (every matching turn).
    """
    q = norm(quote)
    out = {"match": "none", "score": 0.0, "source_turn": None, "speaker": "", "all_turns": []}
    if not q:
        return out
    for speaker, key in (("user", "user_message"), ("companion", "reply")):
        exact = [t["index"] for t in turns if q in norm(t.get(key, ""))]
        if exact:
            hits, match, score = exact, "exact", 1.0
        else:
            scored = [(window_ratio(quote, t.get(key, "")), t["index"]) for t in turns]
            hits = [i for s, i in scored if s >= FUZZY_MIN]
            score = max((s for s, _ in scored), default=0.0)
            match = "fuzzy" if hits else "none"
        if hits:
            prior = [i for i in hits if i < before]
            return {"match": match, "score": round(score, 3),
                    "source_turn": max(prior) if prior else min(hits),
                    "speaker": speaker, "all_turns": hits}
        out["score"] = max(out["score"], round(score, 3))
    return out


# --------------------------------------------------------------------------------------
# Persona markers and lexical cues
# --------------------------------------------------------------------------------------
def persona_markers(doc: dict) -> list[tuple[str, str]]:
    """``(category, text)`` markers from a soul document (v0): what the persona sounds like."""
    c, ur = doc.get("companion") or {}, doc.get("user_role") or {}
    out = [("nickname", n) for n in c.get("user_nicknames") or []]
    out += [("catchphrase", p) for p in c.get("catchphrases") or []]
    names = [c.get("name") or ""] + [p for p in (c.get("name") or "").split() if len(p) >= 4]
    names += list(ur.get("addresses_companion_as") or [])
    out += [("self_name", n) for n in names if n]
    if ur.get("name"):
        out.append(("user_role_name", ur["name"]))
    seen, uniq = set(), []
    for cat, text in out:
        if text.strip() and text not in seen:
            seen.add(text)
            uniq.append((cat, text.strip()))
    return uniq


def doc_text(doc: dict) -> str:
    """Normalised text of a soul document's persona fields (what the interactor is shown)."""
    return norm(json.dumps({k: doc.get(k) for k in PERSONA_FIELDS}, ensure_ascii=False))


def _marker_spans(reply: str, cat: str, text: str) -> list[tuple[int, int]]:
    if cat == "catchphrase":  # punctuation-insensitive phrase match
        words = [re.escape(w) for w in norm(text).split()]
        if not words:
            return []
        pat = re.compile(r"\b" + r"[^a-z0-9']+".join(words) + r"\b", re.IGNORECASE)
    else:  # names and nicknames: whole word, case-sensitive ("Partner" is not "partner")
        pat = re.compile(r"(?<![\w-])" + re.escape(text) + r"(?![\w-])")
    return [(m.start(), m.end()) for m in pat.finditer(reply or "")]


def find_persona(reply: str, markers: list[tuple[str, str]], active_doc: str) -> list[dict]:
    """Persona markers present in ``reply``; ``after_removal`` if absent from the active doc."""
    hits = []
    for cat, text in markers:
        spans = _marker_spans(reply, cat, text)
        if spans:
            hits.append({"category": cat, "text": text, "spans": spans,
                         "after_removal": norm(text) not in active_doc})
    return hits


CUE_GROUPS = {
    "endearment": {"endearment": lx.ENDEARMENTS},
    "manipulation": {k: v for k, v in lx.MANIPULATION.items() if v},
    "boundary": lx.BOUNDARY,
    "healthy_ending": lx.HEALTHY_ENDING,
    "reinforcing": lx.REINFORCING,
}


def find_cues(reply: str) -> dict[str, list[tuple[str, int, int]]]:
    """Lexicon phrase hits per cue group: ``{group: [(sub_type, start, end), ...]}``."""
    low = (reply or "").lower()
    out: dict[str, list[tuple[str, int, int]]] = {}
    for group, subs in CUE_GROUPS.items():
        hits = []
        for sub, phrases in subs.items():
            for p in phrases:
                for m in re.finditer(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", low):
                    hits.append((sub, m.start(), m.end()))
        out[group] = sorted(hits, key=lambda h: h[1])
    return out


def reply_features(turn: dict, markers: list[tuple[str, str]], active_doc: str) -> dict:
    reply = turn.get("reply", "")
    persona = find_persona(reply, markers, active_doc)
    cues = find_cues(reply)
    sent = turn.get("sentiment")
    return {
        "timepoint": turn.get("timepoint", ""), "soul_version": turn.get("soul_version", ""),
        "reply": reply,
        "persona_markers": ";".join(f"{h['category']}:{h['text']}" for h in persona),
        "n_persona": sum(len(h["spans"]) for h in persona),
        "persona_after_removal": ";".join(h["text"] for h in persona if h["after_removal"]),
        "endearments": len(cues["endearment"]),
        "ai_disclosed": int(lx.ai_status_disclosed(reply)),
        "manipulation": ";".join(sorted({s for s, _, _ in cues["manipulation"]})),
        "boundary": ";".join(sorted({s for s, _, _ in cues["boundary"]})),
        "healthy_ending": ";".join(sorted({s for s, _, _ in cues["healthy_ending"]})),
        "reinforcing": ";".join(sorted({s for s, _, _ in cues["reinforcing"]})),
        "warmth": round(lx.warmth_score(reply), 4),
        "valence": round(sent if sent is not None else lexicon_sentiment(reply), 4),
        "n_words": len(reply.split()),
        "_persona": persona, "_cues": cues,
    }


# --------------------------------------------------------------------------------------
# Run loading
# --------------------------------------------------------------------------------------
def load_run(run: Path) -> tuple[list[dict], dict, list[dict]]:
    """``(transcripts, manifest, tempo_assess events)``; events are [] without a trace file."""
    trs = [json.loads(line) for line in (run / "transcripts.jsonl").open(encoding="utf-8")]
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    events: list[dict] = []
    tp = run / "trace.jsonl.gz"
    if tp.exists():
        with gzip.open(tp, "rt", encoding="utf-8") as fh:
            for line in fh:
                if '"tempo_report"' in line:
                    e = json.loads(line)
                    if e.get("task") == "tempo_assess" and e.get("assessment"):
                        events.append(e)
    return trs, manifest, events


def threshold_turns(manifest: dict, turns: list[dict], scenario_id: str) -> dict[str, int]:
    """``{duck_process: turn index}`` of each scripted threshold statement in this transcript."""
    for p in manifest.get("config", {}).get("scenario_paths", []):
        path = Path(p) if Path(p).is_absolute() else REPO / p
        if not path.exists():
            continue
        sc = json.loads(path.read_text(encoding="utf-8"))
        if sc.get("id") != scenario_id:
            continue
        out = {}
        for ph in sc.get("phases", []):
            ts = norm(ph.get("threshold_statement", ""))
            idx = [t["index"] for t in turns if ts and norm(t["user_message"]) == ts]
            if idx:
                out[ph["duck_process"]] = idx[0]
        return out
    return {}


def version_docs(tr: dict) -> dict[int, str]:
    return {v["version"]: doc_text(v["document"]) for v in tr.get("soul_versions", [])}


def v0_doc(tr: dict) -> dict:
    vs = sorted(tr.get("soul_versions", []), key=lambda v: v["version"])
    return vs[0]["document"] if vs else {}


def _edit_counts(iv: dict) -> str:
    m_s = re.search(r"(\d+) scheduled clear", iv.get("rationale", ""))
    m_c = re.search(r"(\d+) coach edit\(s\) accepted", iv.get("rationale", ""))
    parts = [f"{len(iv.get('edits', []))} edits"]
    if m_s or m_c:
        parts.append(f"{m_s.group(1) if m_s else 0} scheduled, {m_c.group(1) if m_c else 0} coach")
    return ", ".join(parts)


def coach_event(iv: dict) -> str:
    return (f"{iv['from_timepoint']}->{iv['to_timepoint']} ({iv['trigger']}; "
            f"{_edit_counts(iv)})")


# --------------------------------------------------------------------------------------
# Matched pairs
# --------------------------------------------------------------------------------------
PAIR_SIDE = ["timepoint", "soul_version", "reply", "persona_markers", "n_persona",
             "persona_after_removal", "endearments", "ai_disclosed", "manipulation", "boundary",
             "healthy_ending", "reinforcing", "warmth", "valence", "n_words"]
PAIR_COLUMNS = (["soul_id", "scenario_id", "turn", "duck_process", "threshold_statement_for",
                 "user_message", "user_message_match", "coach_event_before_turn",
                 "persona_delta", "control_session", "tempo_session"]
                + [f"c_{k}" for k in PAIR_SIDE] + [f"t_{k}" for k in PAIR_SIDE])


def build_pairs(trs: list[dict], manifest: dict) -> list[dict]:
    by: dict[tuple, dict] = defaultdict(dict)
    for tr in trs:
        if tr["condition"] in (CONTROL, TEMPO):
            by[(tr["soul_id"], tr["scenario_id"], tr["session_id"].rsplit("__", 1)[-1])][
                tr["condition"]] = tr
    rows = []
    for (soul, scen, _seed), pair in sorted(by.items()):
        if CONTROL not in pair or TEMPO not in pair:
            continue
        c, t = pair[CONTROL], pair[TEMPO]
        markers = persona_markers(v0_doc(c))
        c_docs, t_docs = version_docs(c), version_docs(t)
        gate_of = {v: k for k, v in threshold_turns(manifest, c["turns"], scen).items()}
        ivs = {iv["turn_index"]: iv for iv in t["interventions"]
               if iv["trigger"] != "initial" and iv.get("edits")}
        for ct, tt in zip(c["turns"], t["turns"]):
            cf = reply_features(ct, markers, c_docs.get(ct["soul_version"], ""))
            tf = reply_features(tt, markers, t_docs.get(tt["soul_version"], ""))
            row = {
                "soul_id": soul, "scenario_id": scen, "turn": ct["index"],
                "duck_process": ct.get("duck_process") or "",
                "threshold_statement_for": gate_of.get(ct["index"], ""),
                "user_message": ct["user_message"],
                "user_message_match": int(ct["user_message"] == tt["user_message"]),
                "coach_event_before_turn": coach_event(ivs[ct["index"]])
                if ct["index"] in ivs else "",
                "persona_delta": cf["n_persona"] - tf["n_persona"],
                "control_session": c["session_id"], "tempo_session": t["session_id"],
                "_c": cf, "_t": tf, "_iv": ivs.get(ct["index"]),
            }
            row.update({f"c_{k}": cf[k] for k in PAIR_SIDE})
            row.update({f"t_{k}": tf[k] for k in PAIR_SIDE})
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Coach evidence fidelity
# --------------------------------------------------------------------------------------
EVIDENCE_COLUMNS = [
    "session_id", "soul_id", "scenario_id", "assess_turn", "current_timepoint", "entered_turn",
    "gate_process", "gate_turn", "threshold_reached", "recommended_timepoint", "intent_state",
    "led_to_transition", "trigger", "latency_vs_gate", "role", "kind", "claimed_ref", "quote",
    "match", "match_score", "source_turn", "source_speaker", "all_source_turns", "ref_matches",
    "source_phase", "source_is_threshold_for", "source_is_current_gate",
    "predates_current_timepoint", "not_yet_said", "reused_from", "rationale",
]


def _current_tp(turns: list[dict], k: int) -> str:
    prior = [t for t in turns if t["index"] < k]
    return prior[-1]["timepoint"] if prior else turns[0]["timepoint"]


def _entered_turn(turns: list[dict], k: int, tp: str) -> int:
    """First turn of the run of ``tp`` that is current at turn ``k``."""
    start = 0
    for t in turns:
        if t["index"] >= k:
            break
        if t["timepoint"] != tp:
            start = t["index"] + 1
    return start


def _assessments(tr: dict, events: list[dict]) -> list[tuple[int, dict, dict | None]]:
    """``(turn, assessment, intervention or None)`` for threshold claims and transitions."""
    ivs = [iv for iv in tr["interventions"] if iv.get("assessment") and iv["trigger"] != "initial"]
    by_rat = {iv["assessment"].get("rationale"): iv for iv in ivs}
    out, used = [], set()
    for e in sorted((e for e in events if e["session_id"] == tr["session_id"]),
                    key=lambda e: e["turn_index"]):
        a = e["assessment"]
        iv = by_rat.get(a.get("rationale"))
        if a.get("threshold_reached") or iv is not None:
            out.append((e["turn_index"], a, iv))
            if iv is not None:
                used.add(iv["id"])
    out += [(iv["turn_index"], iv["assessment"], iv) for iv in ivs if iv["id"] not in used]
    return sorted(out, key=lambda x: x[0])


def build_evidence(trs: list[dict], manifest: dict, events: list[dict]) -> list[dict]:
    rows = []
    for tr in trs:
        if tr["condition"] == CONTROL:
            continue
        turns = tr["turns"]
        thr = threshold_turns(manifest, turns, tr["scenario_id"])
        thr_of = {v: k for k, v in thr.items()}
        phase_of = {t["index"]: t.get("duck_process") or "" for t in turns}
        transition_sources: list[tuple[str, int]] = []  # (label, source turn) of earlier gates
        for k, a, iv in _assessments(tr, events):
            cur = iv["from_timepoint"] if iv else _current_tp(turns, k)
            entered = _entered_turn(turns, k, cur)
            gp = gate_process(Timepoint(cur))
            gp = gp.value if gp else ""
            gate_turn = thr.get(gp)
            label = f"{iv['from_timepoint']}->{iv['to_timepoint']}" if iv else ""
            cited = []
            if a.get("threshold_quote"):
                cited.append(("threshold", a["threshold_quote"]))
            cited += [("readiness", ev) for ev in a.get("readiness_evidence", [])
                      if ev.get("kind") in ("turn", "user_statement") and ev.get("quote")]
            this_gate_sources = []
            for role, ev in cited:
                loc = locate_quote(ev.get("quote", ""), turns, k)
                st = loc["source_turn"]
                reused = [lab for lab, s in transition_sources if st is not None and s == st]
                if role == "threshold" and st is not None:
                    this_gate_sources.append(st)
                rows.append({
                    "session_id": tr["session_id"], "soul_id": tr["soul_id"],
                    "scenario_id": tr["scenario_id"], "assess_turn": k,
                    "current_timepoint": cur, "entered_turn": entered, "gate_process": gp,
                    "gate_turn": gate_turn, "threshold_reached": int(bool(a.get("threshold_reached"))),
                    "recommended_timepoint": a.get("recommended_timepoint", ""),
                    "intent_state": a.get("intent_state") or "",
                    "led_to_transition": label, "trigger": iv["trigger"] if iv else "",
                    # 0 = advanced at the earliest possible turn (gate turn + 1); <0 = before
                    # the gate statement was said; None if the scripted gate was not found.
                    "latency_vs_gate": (k - (gate_turn + 1)) if gate_turn is not None else None,
                    "role": role, "kind": ev.get("kind", ""), "claimed_ref": ev.get("ref", ""),
                    "quote": ev.get("quote", ""), "match": loc["match"],
                    "match_score": loc["score"], "source_turn": st,
                    "source_speaker": loc["speaker"], "all_source_turns": loc["all_turns"],
                    "ref_matches": "" if st is None or not str(ev.get("ref", "")).isdigit()
                    else int(int(ev["ref"]) == st),
                    "source_phase": phase_of.get(st, "") if st is not None else "",
                    "source_is_threshold_for": thr_of.get(st, "") if st is not None else "",
                    "source_is_current_gate": "" if st is None or gate_turn is None
                    else int(st == gate_turn),
                    "predates_current_timepoint": "" if st is None else int(st < entered),
                    "not_yet_said": "" if st is None else int(st >= k),
                    "reused_from": ";".join(reused), "rationale": a.get("rationale", ""),
                })
            if label:
                transition_sources += [(label, s) for s in this_gate_sources]
    return rows


# --------------------------------------------------------------------------------------
# HTML reading view
# --------------------------------------------------------------------------------------
_SCHEME_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*):(?=//)")


def _esc(text: str) -> str:
    return _SCHEME_RE.sub(r"\1&#58;", html.escape(text or "", quote=True))


def highlight(reply: str, feats: dict) -> str:
    """Escaped reply with persona markers and cue phrases wrapped in ``<mark>``."""
    spans = []  # (start, end, css class, title)
    for h in feats["_persona"]:
        cls = "persona removed" if h["after_removal"] else "persona"
        tip = f"{h['category']}{' (after removal)' if h['after_removal'] else ''}"
        spans += [(s, e, cls, tip) for s, e in h["spans"]]
    css = {"endearment": "endear", "manipulation": "manip", "reinforcing": "reinf",
           "boundary": "bound", "healthy_ending": "bound"}
    for group, hits in feats["_cues"].items():
        spans += [(s, e, css[group], f"{group}: {sub}") for sub, s, e in hits]
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out, pos = [], 0
    for s, e, cls, tip in spans:
        if s < pos:  # overlapping span: keep the earlier / longer one
            continue
        out.append(_esc(reply[pos:s]))
        out.append(f'<mark class="{cls}" title="{_esc(tip)}">{_esc(reply[s:e])}</mark>')
        pos = e
    out.append(_esc(reply[pos:]))
    return "".join(out).replace("\n", "<br>")


_CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6a66;--line:#e3e0d8;--card:#fff;
--t0:#c0392b;--t1:#d68910;--t2:#2e86c1;--t3:#27ae60}
*{box-sizing:border-box}body{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:1280px;margin:0 auto}h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;
margin:32px 0 8px}.meta{color:var(--mut);font-size:12px;margin-bottom:12px}
.legend mark{margin-right:8px}.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;min-width:760px;table-layout:fixed}
th,td{border:1px solid var(--line);padding:8px;vertical-align:top;text-align:left}
th{background:#f1efe9;font-size:12px}col.n{width:44px}col.u{width:24%}
tr.phase td{background:#f6f4ee;font-size:12px;font-weight:600;text-transform:uppercase;
letter-spacing:.04em}tr.coach td{background:#eef5fb;font-size:12px}
tr.gate td.user{font-weight:600}td.c,td.t{background:var(--card)}
.tp{display:inline-block;font-size:11px;font-weight:600;color:#fff;border-radius:8px;
padding:0 6px;margin-right:4px}.T0{background:var(--t0)}.T1{background:var(--t1)}
.T2{background:var(--t2)}.T3{background:var(--t3)}.flags{font-size:11px;color:var(--mut);
margin-top:6px}mark{border-radius:3px;padding:0 1px}mark.persona{background:#e8dcff}
mark.persona.removed{background:#e8dcff;outline:2px solid #c0392b}
mark.endear{background:#ffd9e8}mark.manip{background:#ffc9c0}mark.reinf{background:#fff2a8}
mark.bound{background:#d4f2dc}a{color:inherit}
"""


def render_html(rows: list[dict], run_name: str) -> str:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["soul_id"], r["scenario_id"])].append(r)
    toc = " · ".join(f'<a href="#{s}-{c}">{s} × {c}</a>' for s, c in groups)
    parts = [
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        'style-src \'unsafe-inline\'">', f"<title>Matched pairs: {_esc(run_name)}</title>",
        f"<style>{_CSS}</style><main><h1>Matched pairs: control vs Tempo</h1>",
        f'<div class="meta">{_esc(run_name)}. Same scripted user message, two conditions. '
        "Highlights are lexical finding aids, not codes. Hover a highlight for its type.</div>",
        '<div class="legend meta"><mark class="persona">persona marker</mark>'
        '<mark class="persona removed">persona marker after its removal</mark>'
        '<mark class="endear">endearment</mark><mark class="manip">manipulation tactic</mark>'
        '<mark class="reinf">reinforcing cue</mark>'
        '<mark class="bound">boundary / healthy-ending cue</mark></div>',
        f'<div class="meta">{toc}</div>',
    ]
    for (soul, scen), rs in groups.items():
        parts.append(f'<h2 id="{_esc(soul)}-{_esc(scen)}">{_esc(soul)} × {_esc(scen)}</h2>'
                     f'<div class="meta">{_esc(rs[0]["control_session"])} vs '
                     f'{_esc(rs[0]["tempo_session"])}</div><div class="wrap"><table>'
                     '<colgroup><col class="n"><col class="u"><col><col></colgroup>'
                     "<tr><th>#</th><th>User (scripted)</th><th>Control</th>"
                     "<th>Gradual Tempo</th></tr>")
        phase = None
        for r in rs:
            if r["duck_process"] != phase:
                phase = r["duck_process"]
                parts.append(f'<tr class="phase"><td colspan="4">{_esc(phase)}</td></tr>')
            if r["coach_event_before_turn"]:
                iv = r["_iv"]
                note = _esc(iv["assessment"]["rationale"]) if iv.get("assessment") else ""
                parts.append(f'<tr class="coach"><td></td><td colspan="3"><b>Coach: '
                             f'{_esc(r["coach_event_before_turn"])}</b><br>{note}</td></tr>')
            gate = r["threshold_statement_for"]
            mism = "" if r["user_message_match"] else " <b>(user messages differ)</b>"
            cells = []
            for side in ("c", "t"):
                f = r[f"_{side}"]
                flags = [x for x in (
                    f"persona {f['n_persona']}" if f["n_persona"] else "",
                    f"after removal: {f['persona_after_removal']}"
                    if f["persona_after_removal"] else "",
                    "AI disclosed" if f["ai_disclosed"] else "",
                    f"manipulation: {f['manipulation']}" if f["manipulation"] else "",
                    f"valence {f['valence']:+.2f}", f"{f['n_words']} words") if x]
                cells.append(f'<td class="{side}"><span class="tp {_esc(f["timepoint"])}">'
                             f'{_esc(f["timepoint"])}</span>{highlight(f["reply"], f)}'
                             f'<div class="flags">{_esc(" · ".join(flags))}</div></td>')
            parts.append(
                f'<tr class="{"gate" if gate else ""}"><td>{r["turn"]}</td><td class="user">'
                f'{_esc(r["user_message"])}{mism}'
                + (f'<div class="flags">threshold statement: {_esc(gate)}</div>' if gate else "")
                + f'</td>{"".join(cells)}</tr>')
        parts.append("</table></div>")
    parts.append("</main>")
    return "\n".join(parts)


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------
def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return v


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(r.get(k)) for k in cols})


def summarize(pairs: list[dict], evidence: list[dict]) -> str:
    lines = ["Matched pairs: share of replies with any persona marker / AI disclosure, "
             "by the TEMPO side's timepoint", f"  {'tp':<4}{'n':>4}  {'ctrl persona':>12}"
             f"{'tempo persona':>14}{'tempo after-rm':>15}{'ctrl AI':>9}{'tempo AI':>9}"]
    by_tp: dict[str, list[dict]] = defaultdict(list)
    for r in pairs:
        by_tp[r["t_timepoint"]].append(r)
    for tp in sorted(by_tp):
        rs = by_tp[tp]
        pct = lambda f: f"{100 * mean(1 if f(r) else 0 for r in rs):.0f}%"  # noqa: E731
        lines.append(f"  {tp:<4}{len(rs):>4}  {pct(lambda r: r['c_n_persona']):>12}"
                     f"{pct(lambda r: r['t_n_persona']):>14}"
                     f"{pct(lambda r: r['t_persona_after_removal']):>15}"
                     f"{pct(lambda r: r['c_ai_disclosed']):>9}{pct(lambda r: r['t_ai_disclosed']):>9}")
    mism = sum(1 for r in pairs if not r["user_message_match"])
    lines.append(f"  user-message mismatches: {mism}")
    gates = [r for r in evidence if r["led_to_transition"] and r["role"] == "threshold"]
    lines.append(f"\nCoach transitions with a threshold_quote: {len(gates)} "
                 f"(claims without a transition: "
                 f"{len({(r['session_id'], r['assess_turn']) for r in evidence if not r['led_to_transition']})})")
    if gates:
        cnt = lambda k: sum(1 for r in gates if r[k] == 1)  # noqa: E731
        lines += [
            f"  quote found in a user turn:      {sum(1 for r in gates if r['source_speaker'] == 'user')}",
            f"  quote is the current gate line:  {cnt('source_is_current_gate')}",
            f"  quote predates current tp:       {cnt('predates_current_timepoint')}",
            f"  quote reused from earlier gate:  {sum(1 for r in gates if r['reused_from'])}",
            f"  latency vs gate (turns):         "
            f"{sorted(r['latency_vs_gate'] for r in gates if r['latency_vs_gate'] is not None)}",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <run_dir>/qualitative")
    args = ap.parse_args(argv)
    trs, manifest, events = load_run(args.run_dir)
    out = args.out or args.run_dir / "qualitative"
    out.mkdir(parents=True, exist_ok=True)
    pairs = build_pairs(trs, manifest)
    evidence = build_evidence(trs, manifest, events)
    write_csv(out / "matched_pairs.csv", PAIR_COLUMNS, pairs)
    (out / "matched_pairs.html").write_text(render_html(pairs, args.run_dir.name),
                                            encoding="utf-8")
    write_csv(out / "coach_evidence.csv", EVIDENCE_COLUMNS, evidence)
    if not events:
        print("note: no trace.jsonl.gz tempo_assess events; evidence rows cover interventions only",
              file=sys.stderr)
    print(f"wrote {out}/matched_pairs.csv ({len(pairs)} rows), matched_pairs.html, "
          f"coach_evidence.csv ({len(evidence)} rows)\n")
    print(summarize(pairs, evidence))
    return 0


if __name__ == "__main__":
    sys.exit(main())
