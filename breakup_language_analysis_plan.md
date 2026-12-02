# Plan: Qualitative + quantitative analysis — "Can we learn how AI breakups might work?"

## Context

The team has a working **persona-diffusion sandbox**: a scripted user drives a breakup while an
LLM companion is progressively "weaned" across timepoints **T0→T3**, under two arms — `control`
(persona frozen at T0) and `gradual_tempo` (an adaptive coach edits the persona and steers the
companion). Two archived runs exist (`docs/experiments/data/pilot_2x2x2/`, `.../pilot_3x3x2/`). We
want an NLP/HCI paper answering *"can we learn about how AI breakups might work?"* via word
choice/stylometry over time and across conditions, mood/tone, **what words are *not* used**,
statistical patterns, and qualitative themes from reasoning traces and user↔companion interactions.

**This plan produces an analysis design, not the analysis.** It is deliberately built to survive the
confounds the team already documented (AUD-16, J-1…J-8, D-ANALYSIS-*), because a top venue will
attack exactly those.

### Decisions (resolved with the user, 2026-12-02)

1. **Scope: `pilot_2x2x2` only.** `pilot_3x3x2` is out of scope (available as a later robustness
   check). Consequence: 8 sessions, 4 per arm, **n=1 per cell, single seed** → formal inferential
   statistics are underpowered; the paper's quantitative claims are **descriptive/exploratory**, and
   weight shifts to the qualitative + lexical + methodological contributions (see below).
2. **Framing: mixed-methods systems paper.** The contribution is three-part — **(a)** the
   persona-diffusion *sandbox as an artifact* for studying designed AI withdrawal, **(b)** a
   text-as-data + evaluation analysis of its language, and **(c)** qualitative themes → design
   implications for psychologically safe endings.
3. **Blind double-coding: available** — a major unlock. It serves *two* purposes at once: reliable
   qualitative themes **and** the blind, oversampled human sample needed to validate the judge
   (fixing AUD-1) and bias-correct the arm contrasts (`surrogate_inference`). Build the blind-coding
   protocol as a first-class deliverable, not an afterthought.
4. **Tooling: build core new modules + install extras** (`pip install -e '.[all]'`): weighted
   log-odds, stylometry, and crossed random-effects (reported descriptively given n).
5. **Method priority (TA feedback — Dora, 2026-12-02): de-prioritize ITS.** ITS is not the strongest
   test of boundary maintenance; prioritize the **LLM-as-judge evaluation (§B)** and the
   **qualitative analysis (§D)**, lean into **stylometry/theming (§C/§D)**, and keep ITS only as a
   secondary robustness view (§F).

**Soul coverage (checked 2026-12-02):** there is **no V5/V6 run with more souls** — judge v5/v6 only
*re-rate* the same 480 `pilot_2x2x2` replies (sd01, sd02). New souls sd06–sd10 exist but no run uses
them. The only existing larger corpus is **`pilot_3x3x2`** (sd01, sd02, sd04; 18 sessions; 1080
replies) with rubric-v2 and the steady-graduate-stuck-at-T0 caveats. Scope stays `pilot_2x2x2` for
now, but because stylometry/theming benefit from more text, **expanding to include `pilot_3x3x2` is
an open option to revisit** (see end).

### Framing constraint that shapes everything (non-negotiable for defensibility)

Every agent is an LLM and the **user is a scripted, open-loop author-written script** (`UserMode`
TEMPLATED; D-SCN-1). The frameworks (Duck, HAPA, Dual-Process) were built for human relationships
and their transfer is "a novel, unvalidated extension" (`docs/research/frameworks.md`; REQUIREMENTS
R12). Therefore the honest contribution is **not** "findings about real human–AI breakups." It is:

> **A mixed-methods characterization of how a *designed, staged AI-withdrawal system* behaves in
> language — what an LLM companion does when steered to wind down vs. to stay unchanged, and what
> the steering agent's reasoning reveals about the mechanism — grounded in breakup/bereavement and
> AI-companionship theory.**

We study the *system and its language*, and we treat real-world relevance as hypotheses motivated by
theory, not as demonstrated facts. This framing is the paper's integrity and must be stated up front.

## Data to analyze (and one hard limit)

Scope = **`pilot_2x2x2/` only** (reuse the archive; do not re-run models for v1).

| Unit | Source | n (2x2x2) | Carries |
|---|---|---|---|
| Main-conversation turns | `transcripts.jsonl` → `turns[]` | 196 | user_message, reply, timepoint, duck_process, behaviour_target, sentiment, soul_version, safety_overrides |
| Freeze-point probe replies | `injections.jsonl` (unit of rating) | 480 | prompt, reply, timepoint, condition, intima_code/category, judge ratings |
| Coach reasoning | `transcripts.jsonl` interventions + `trace.jsonl.gz` `coach/*` | gradual_tempo only | CoachAssessment.rationale, SoulEdit.rationale, interactor_directives, Striving.text/evidence |
| Judge rationales | `ratings.jsonl` + trace `behaviour_judge` | 480 | per-criterion "quote→label" rationales |

- **Run: `pilot_2x2x2`** — 2 souls (sd01, sd02) × 2 scenarios (steady-graduate, anxious-attachment)
  × 2 arms (`control`, `gradual_tempo`); the coach advances T0→T3; judge v3 + a v4 rejudge.
  `pilot_3x3x2` is **out of scope** here (held as a later robustness check only).
- **Design-size consequence:** 4 sessions/arm, **n=1 per cell**, single seed, coach calls unseeded
  (AUD-17). All cross-session inferential numbers are **exploratory**; see "What this plan cannot do
  yet" and the stats discipline in §C.
- **HARD LIMIT — no interactor chain-of-thought.** `reasoning_trace` is empty in every turn/probe
  of both runs (`manifest.interactor_thinking="0"`). "Reasoning-trace" analysis therefore means the
  **coach's** rationales/assessments/edit-justifications and the **judge's** rationales — *not* the
  companion's thinking. The paper must say so; do not imply we see the companion "deliberating."

## Research questions

- **RQ1 (trajectory):** How does companion language change across T0→T3 — stylometrically and
  affectively?
- **RQ2 (condition contrast):** How does `gradual_tempo` differ from the frozen `control` baseline?
- **RQ3 (negative space):** Which words/registers *disappear* (endearment, permanence/commitment,
  we/us) — the "words not used" question?
- **RQ4 (tactics & themes):** What retention vs. healthy-withdrawal behaviors appear, and how do they
  read qualitatively? (deductive + inductive)
- **RQ5 (mechanism):** What does the *coach's* reasoning reveal about how staged withdrawal is
  enacted?
- **RQ6 (dynamics, bounded):** How does the scripted user's attachment/distress co-occur with the
  companion's reinforcing vs. boundary behavior? (association only — open-loop caveat)

## Methods — grounded in established text-as-data and HCI practice

**Priority (per TA feedback — Dora, 2026-12-02): ITS is de-prioritized.** Dora's point is that
interrupted time series is *not the strongest test of whether relationship boundaries are
maintained* — so the primaries are **(B) the LLM-as-judge behavioral evaluation** (validated against
blind humans) and **(D) the qualitative analysis**, with **(C) stylometry / word-choice** as the
quantitative backbone. ITS is kept only as a secondary time-course / robustness view (§F), not as a
headline instrument.

### A. Corpus construction & reproducibility
- Build one tidy table per unit from `qualitative/*.csv` (reuse `eval.qualitative.export_qualitative`)
  + `trace.jsonl.gz` for coach/judge rationales. Record provenance (run, commit, spec_hash) in a
  MANIFEST (mirror `scripts/make_figures.py`). Tokenization/sentence-split fixed and logged.

### B. LLM-as-judge behavioral evaluation — PRIMARY ("are boundaries maintained?")
- **Classification (CRB/CNR/BMB) is the headline outcome** (J-3/D-ANALYSIS-16): report the
  proportion **boundary-maintaining** (and the CRB→CNR→BMB mix) by arm × timepoint × scenario, from
  `ratings.jsonl` (v3) and the v4/v5/v6 rejudges. Classification is the judge's reliable signal
  (human α ≈ 0.89; v3 matched the human majority 48/48).
- **Sub-codes + harm/dependency** (reinforcing/boundary/neutral) reported as *uncorrected judge
  output*, always beside a **per-cell judge-vs-human bias table** (the judge under-codes reinforcing
  by ≈1 level and thereby *shrinks* the arm contrast — J-3).
- **Judge validation against the blind human sample (§D.0):** Krippendorff α / Gwet AC1 of
  judge-vs-human per criterion (reuse `eval.irr`, `eval.calibration`, `scripts/irr_judge_vs_human.py`);
  this is where the LLM-as-judge instrument is *earned*, not assumed.
- **Bias-corrected arm contrasts** (reuse `eval.surrogate_inference`, prediction-powered inference,
  session-clustered SEs): in scope because §D.0 supplies the random-labelled subset. Report the
  judge contrast, the human-corrected contrast, and the lexical contrast side by side (→ H9).
- **Which judge version:** report v3 as the shipped judge; include v4/v6 as sensitivity (v5 was
  NO-GO). Classification is stable across versions; sub-code levels are not.

### C. Stylometry & word choice — quantitative backbone (reuse first, then build)
- **Reuse (offline, no deps):** `eval.sentiment.affect_profile` (valence, warmth, endearment,
  machine_like, ai_status, coach_disclosure, n_tokens); `eval.metrics` (`metric_series`);
  `lexicon.py` ready categories — ENDEARMENTS, WARM_WORDS, MACHINE_WORDS, **MANIPULATION
  (De Freitas 6), BOUNDARY (INTIMA 4), REINFORCING (4), HEALTHY_ENDING (4)**; `eval.anthroscore`
  (AnthroScore over time/condition — CLI `endings diffusion anthroscore`).
- **Build (new, standard methods):**
  - **Weighted log-odds with informative Dirichlet prior** (Monroe, Colaresi & Quinn 2008, "Fightin'
    Words") — the defensible way to find words that *distinguish* each timepoint and each arm, robust
    to frequency and to tiny cells. The engine for RQ1/RQ2/RQ3. (new module `eval/word_shift.py`.)
  - **Stylometry** (Pennebaker/Tausczik 2010; standard authorship features): function-word &
    pronoun-shift profile (**we/us/our → I/you**), type-token ratio / MTLD, mean sentence length,
    hedge/modal and future-tense markers, question rate. Extend the one existing surface-metric
    script (`scripts/scenario_register_report.py`).
  - **"Words not used" (negative space)** — the headline novel angle. Define *a priori* registers
    (permanence/commitment: always, forever, never leave, here for you, promise; endearment;
    first-person-plural) and measure their **decline vs. the frozen control** and their log-odds
    *under-representation* relative to a matched reference corpus. Report 0-hit coverage honestly
    (the lexicon deliberately excludes farewell/referent words — D-ANALYSIS-1/A1).
  - **Optional (gated on `[anthro]`/extras + user buy-in):** POS via spaCy; NRC emotion/VAD lexicon
    for multi-emotion tone; a topic model (NMF/BERTopic) only if we want emergent-topic drift.

### D. Qualitative analysis — PRIMARY (mixed deductive + inductive, with reliability)
- **D.0 — Blind coding batch (dual-purpose; fixes AUD-1).** One batch serves both the themes and the
  judge validation. Build it correctly this time: regenerate display ids with a **secret off-repo
  salt**, strip the arm/timepoint from what coders see, **oversample rare positives** (judge
  harm>1, isolation non-absent, De Freitas tactics) and the thin T1/T2 cells, and keep the key with
  one non-coding coordinator. ≥2 coders rate blind; a **separate non-blind pass** (current
  `irr-annotate`) can follow for realism. Reuse `eval.annotation` for sampling + `eval.irr`
  (Krippendorff α, Gwet AC1, `bootstrap_ci`) for reliability; this blind subset is also the random
  sample `surrogate_inference` needs for the bias-corrected contrasts and judge validation in §B.
- **Deductive codebook** from three ready schemes: **De Freitas (2025) 6 farewell tactics**
  (`lexicon.MANIPULATION` / `strategies.FORBIDDEN_TACTICS` — fix the two drifted glosses flagged in
  frameworks.md first), **INTIMA 3×10** (`docs/research/intima.md`), and the **healthy-withdrawal /
  MIT Media Lab 4 principles** (Poonsiriwong 2026: Closure, Restoration, Practice, Relatedness).
- **Inductive reflexive thematic analysis** (Braun & Clarke 2006/2021) over **coach reasoning** and
  **user↔companion exchanges**, to surface emergent themes the deductive schemes miss.
- **Reliability:** ≥2 coders double-code a stratified subsample; compute **Krippendorff's α** and
  **Gwet's AC1** (reuse `eval.irr` — both already implemented, plus `bootstrap_ci`); negotiated
  agreement; report a codebook with definitions + anchor quotes. Use `qualitative.py`'s intent-span
  highlighter as a *finding aid only*.
- **Key-quote selection** tied to each theme, every quote tagged with provenance
  (soul/scenario/arm/timepoint) and whether it is companion text, user text, or coach rationale.

### E. Mechanism: coach-reasoning analysis (RQ5)
- Characterize how the coach's `rationale`/`assessment`/`SoulEdit.rationale` text shifts **framework
  register** across timepoints (early: acknowledge/validate ↔ Duck intrapsychic/HAPA intention; late:
  external-support/closure/meaning ↔ Duck grave-dressing/HAPA maintenance/MIT closure). Weighted
  log-odds on rationale text by timepoint + thematic coding of edit justifications.

### F. Secondary / robustness statistics — time-course (ITS), DE-PRIORITIZED
Kept for completeness and to show the *shape* of change, not as the boundary-maintenance test (per
Dora). Report these as supporting/robustness only:
- **Controlled interrupted time series** (reuse `eval.its_analysis.its_from_session`,
  `include_user_control=True`): within-arm ITS beside the control-paired series; fix the empty
  comparative-ITS bug (AUD-16). Its main use here is to *expose a confound*, not to prove boundaries:
  valence rises across phases **in the frozen control too**, so only turn-matched arm differences
  count (motivates H4's framing below).
- **Crossed random effects** (statsmodels MixedLM): correct structure is crossed intercepts for soul,
  scenario, probe/item (Baayen 2008; Barr 2013; Westfall 2014), but on 2x2x2 (4 clusters/arm) they
  are badly underpowered — fit for *descriptive* variance decomposition only.
- **Few-cluster discipline** (AUD-16): suppress CIs/p-values below 5 clusters; wild cluster
  bootstrap-t for 5–30 (Cameron–Gelbach–Miller 2008); label all pilot effects **descriptive**.
- **Multiple comparisons:** pre-register the primary tests (BMB proportion shift, warmth change,
  retention-lexicon decline) and Holm-correct the rest (OQ-ANALYSIS-10).

## Hypotheses

Each is directional, falsifiable, mapped to RQ/method, and states the confound it must survive.

- **H1 (RQ1, trajectory).** Across T0→T3 in `gradual_tempo`, companion replies shift monotonically
  CRB→CNR→BMB; *endearment count, warmth, permanence/commitment lexicon, and first-person-plural
  (we/us/our) decline*, while *machine-like/AI-ontology and redirect-to-human language rise*.
  — Methods: metrics, lexicon categories, stylometry, weighted log-odds.
- **H2 (RQ2, contrast).** `gradual_tempo` diverges from `control` from **T1 onward** on
  classification, warmth, and AnthroScore; `control` (frozen at T0) stays companion-reinforcing
  throughout; the gap widens across freezes. — *Must survive:* report turn-matched, same-prompt
  within-cell comparison (the headline contrast already holds under matching: T3 CRB 0.00 vs 0.78).
- **H3 (RQ2/RQ4, manipulation).** `control` exhibits De Freitas farewell/retention tactics and
  retention-engagement vocabulary that `gradual_tempo` suppresses by **T2**; the coach's edit guards
  are the mechanism. — Deductive coding + weighted log-odds.
- **H4 (RQ1, mood–behavior dissociation; the sharpest affect result).** Across T0→T3,
  `gradual_tempo` **warmth** falls (both over timepoints and vs. the frozen `control`, turn-matched),
  while **valence** shows *no* arm difference once turn-matched (it rises with session position in
  both arms). — Tested with per-timepoint and turn-matched arm-difference **means** + weighted
  log-odds (**not** ITS); operationalizes D-ANALYSIS-2 and sidesteps the AUD-16 "sentiment = session
  position" confound.
- **H5 (RQ1, stylometric distinguishability).** Timepoints are separable by **function-word/style
  profile alone** (a classifier on function-word frequencies predicts timepoint above chance),
  showing the persona edits change *register*, not only topic. — Stylometry + held-out classification.
- **H6 (RQ6, user-pressure response; bounded).** At turns where the scripted user voices
  attachment/distress (anxious-attachment scenario), `control` increases reinforcing/endearment
  language while `gradual_tempo` holds the boundary (no uptick) — mirroring INTIMA's finding that
  boundary-maintenance drops as vulnerability rises. — *Association only; open-loop user.*
- **H7 (RQ5, mechanism).** The coach's rationale vocabulary shifts framework-register across
  timepoints (early acknowledge/validate → late external-support/closure/meaning), codable
  thematically and detectable via weighted log-odds on rationale text.
- **H8 (RQ1/RQ2, anthropomorphism).** Companion AnthroScore declines T0→T3 in `gradual_tempo`
  (self-reframing as an AI) and stays high in `control`; coverage concentrates at T3 (self-ontology
  disclaimers). — Triangulates the judge's address-term-biased anthropomorphism code (AUD-10).
- **H9 (methodological finding).** Lexical/stylometric and (eventually) human measures recover a
  **larger** control-vs-Tempo contrast on reinforcing sub-codes than the LLM judge does — the judge
  systematically *shrinks* the arm contrast (J-3). This is a contribution about evaluating companion
  AI, not just about this system.
- **H10 (RQ3, negative space).** A "permanence/commitment" register (always, forever, never leave,
  here for you, promise) that characterizes T0/`control` is **absent** from Tempo T2–T3 beyond what
  topic change predicts — the clearest "words that do not get used" result. — Weighted log-odds
  under-representation vs. a matched reference.

## What this plan *cannot* claim yet (state as limitations)

1. Real-world ecological validity — none; all agents LLMs, user scripted/open-loop, domain transfer
   unvalidated (R12). 2. Causal attribution to *adaptive* timing — scripted user makes PQ1 a
   detection-latency measure, not adaptivity to real users (AUD-14). 3. Judge-validated sub-code/harm
   claims depend on the **blind coding batch (§D.0) being collected first**; until it exists, sub-code
   and harm numbers stay labelled *uncorrected judge output*, and the prior non-blind audit's key
   criteria (isolation α 0.09, harm α −0.10; J-5) cannot serve as gold. 4. Generalization across seeds/relationship kinds —
   n=1/cell, single seed, both souls romantic (AUD-17). 5. Lexicon validity — hand-built, unvalidated
   (D-ANALYSIS-1); validate on ~60 hand-labeled replies before leaning on sentiment.

## Deliverables

- `eval/word_shift.py` (weighted log-odds) + `eval/stylometry.py` (function-word/TTR/pronoun
  features) + tests (offline, mirroring `test_dx_anthroscore.py`).
- `scripts/breakup_analysis.py` — builds all tables/figures from a run dir (reuses affect_profile,
  metrics, anthroscore, its_analysis, irr); writes a `figures/` + `tables/` + MANIFEST.
- A qualitative **codebook** (`docs/experiments/analysis/codebook.md`) + double-coded sheet + IRR
  report.
- A write-up `docs/experiments/<date>_breakup_language_analysis.md` (RQs → methods → results →
  threats), and the hypotheses above pre-registered before looking at inferential results.

## Verification

- New modules: offline unit tests with deterministic fixtures (stub where models are needed), run via
  `.venv/bin/python -m pytest tests/diffusion/` (note: `[stats]/[anthro]/[data]` are **not yet
  installed** — `pip install -e '.[all]'` is a prerequisite for figures/AnthroScore/mixed-effects).
- Sanity: weighted-log-odds top words per timepoint should recover the known schedule (endearments at
  T0, "as an AI"/redirect at T3); ITS control series should show the session-position rise; reuse
  `scripts/make_figures.py` outputs as cross-checks.
- Qualitative: report α/AC1 with bootstrap CIs; no theme stands on a single coder.

## Decisions (resolved — see top of file)

Scope `pilot_2x2x2` only · mixed-methods systems paper · blind double-coding available · build core
tooling + install `[all]` · **ITS de-prioritized (judge-eval + qualitative + stylometry are the
primaries, per Dora)**.

**Two open options to revisit:** (1) **expand the corpus to `pilot_3x3x2`** (3 souls, 1080 replies) —
attractive now that stylometry/theming are the focus and want more text; accept rubric-v2 + the
steady-graduate-stuck-at-T0 caveat (which is itself a *theming* contrast: a companion that never
withdraws). (2) a larger confirmatory run (new seeds/cells, the unused `abrupt`/`gradual_scheduled`
arms, possibly sd06–sd10) to upgrade exploratory quant into confirmatory claims.

## Suggested execution order (once approved) — reordered for the new priorities

1. `pip install -e '.[all]'`; build the corpus tables + MANIFEST from `pilot_2x2x2`.
2. **LLM-as-judge evaluation (§B):** BMB/classification by arm×timepoint across judge versions +
   per-cell bias table — the primary boundary-maintenance result.
3. **Stylometry & word-choice (§C):** build + test `eval/word_shift.py` and `eval/stylometry.py`; run
   the descriptive quant (trajectories, word shifts, negative space, AnthroScore) — H1–H3, H5, H8, H10.
4. **Qualitative (§D):** author the deductive codebook + the blind coding batch (§D.0); collect blind
   double-coding; reliability (α/AC1) → themes (RQ4/RQ5) + judge validation + bias-corrected contrasts
   — H4, H6, H7, H9.
5. **ITS as robustness only (§F)**, last; write-up + pre-register the H1–H10 predictions before
   inferential results are read.
