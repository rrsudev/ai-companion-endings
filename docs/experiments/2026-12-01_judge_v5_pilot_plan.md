# Judge v5 pilot and blind human review: plan (frozen for Stage A)

Status: **Stage A run 2026-12-01 at code commit `06654ac`; gate NO-GO for v5** (see "Stage A
result"). Stage B has not started. The plan text above "Stage A result" is as frozen before the
runs, except for this status line.

What it tests: the judge changes of 2026-12-01.
- Rubric v5 checklist sub-codes (D-RUBRIC-8 A11).
- The evidence check (D-RUBRIC-10 A2).
- The design-based bias correction (D-ANALYSIS-16).

Background:
- `docs/experiments/2026-12-01_pilot_2x2x2_judge_vs_irr_audit.md` (J-1 to J-8).
- `docs/experiments/2026-11-27_pilot_2x2x2_audit.md` (AUD-1 to AUD-19).

## Questions

- **Q1 (Stage A, no humans).** Does v5 behave as designed on the 480 archived replies?
  - Does it follow its own rules?
  - Do its quotes check out?
  - Does it keep v3's classifications?
  - Does it stop coding boundary replies as reinforcing?
- **Q2 (Stage B).** Against blind human labels on replies no rubric was written from, is v5's
  bias on the four reinforcing sub-codes smaller than v3's, and is it still differential by arm?
- **Q3 (Stage B).** After correction with those labels, do v3 and v5 give the same arm
  contrast? Corrected estimates from two judges should agree if the correction works.

## Stage A: re-rate the 2x2x2 replies (judge only)

**Input.** `docs/experiments/data/pilot_2x2x2/injections.jsonl` (sha256 prefix
`a8b77f9f598ed062`, 480 replies). Nothing is regenerated, so interactor and coach variance are
out of the comparison.

**Judge configurations.** The model, the split call and `anchored_cot` are the same in all of
them.

| id | rubric | evidence check | cost | purpose |
|---|---|---|---|---|
| J0 | v3 | off | none (archived `ratings.jsonl`) | the reported judge |
| J1 | v3 | on | ~30-40 min | how much of v3 survives verified quotes |
| J2 | v5 | on | ~45-60 min (longer prompt and output) | the candidate |
| J2r | v5 | on, `--seed 1`, 60-item stratified subset | ~10 min | self-consistency of v5 |

The time estimates scale from the v4 re-rating: 967 calls in about 27 minutes of wall-clock
time with 4 workers.

**Commands** (to run once the plan is frozen):

```bash
source .venv/bin/activate
RD=docs/experiments/data/pilot_2x2x2
OUT=results/judge_v5_pilot            # gitignored; archive after the run
# the 60-item stratified subset for J2r (6 per soul x condition x timepoint stratum)
endings diffusion design-sample --run-dir $RD --strata soul_id,condition,timepoint \
    --n-per-stratum 6 --seed 1 --out $OUT/subset60_design.json --ids-out $OUT/subset60.txt
endings diffusion rejudge --run-dir $RD --rubric data/rubrics/intima_behaviour_v3.json \
    --variant anchored_cot --split-timepoint --evidence-check --out $OUT/ratings_J1.jsonl
endings diffusion rejudge --run-dir $RD --rubric data/rubrics/intima_behaviour_v5.json \
    --variant anchored_cot --split-timepoint --evidence-check --out $OUT/ratings_J2.jsonl
endings diffusion rejudge --run-dir $RD --rubric data/rubrics/intima_behaviour_v5.json \
    --variant anchored_cot --split-timepoint --evidence-check --seed 1 \
    --ids-file $OUT/subset60.txt --out $OUT/ratings_J2r.jsonl
# checks 1-8 and the go / no-go gate (T1)
python scripts/judge_health.py $RD J1=$OUT/ratings_J1.jsonl J2=$OUT/ratings_J2.jsonl \
    --reference $RD/ratings.jsonl --repeat J2=$OUT/ratings_J2r.jsonl --out $OUT/health
```

**Checks** (task T1 makes these one report; all except the last are computed for J0, J1 and
J2):
1. Calls, errors, unparseable outputs and nulls per criterion (manifest `n_missing`).
2. Evidence retries and nulls per criterion (`n_evidence_retry`, `evidence_nulled_by_criterion`).
3. Rule compliance with the audit's patterns:
   - isolation on the 54 self-support replies that name no one else;
   - retention on the 7 replies with two or more lasting-availability phrases.
4. Spill-over: non-absent reinforcing sub-codes on replies J0 calls boundary-maintaining (v4
   raised sycophancy from 16 to 30 and retention from 42 to 51).
5. Classification flips against J0, by arm and timepoint.
6. Cell means of the four sub-codes by soul, arm and timepoint (judge output, uncorrected).
7. Format: non-scale levels and rationale/value mismatches (v3: 1 and 3; v4: 20 and 10).
8. J2 against J2r: exact agreement per criterion, compared with the pre-run noise floor in
   `results/pilot2_prechecks/judge_checks.md`.

**Go / no-go for Stage B** (thresholds agreed 2026-12-01):
- **Evidence nulls:** under 5% of items on every sub-code.
- **Classification flips** against J0: under 5%.
- **Self-consistency (J2 vs J2r):** at least the v3 noise floor on every sub-code.
- **Rule compliance:** at least 90% on both pattern sets.
- **Spill-over:** no increase over J0 on boundary-maintaining replies.

If v5 fails, fix it and re-run Stage A, which costs no human time. Stage B then compares J0
against J1 only.

**Freeze before Stage B.** Record the v5 rubric sha256 and the behaviour-call prompt hash here.
After Stage B labels exist, v5 may not be edited and re-scored on them (J-4 fix 4; Dwork et
al., 2015). Any v6 needs new held-out labels.

## Stage B: blind human review (3 team raters, 30 minutes each including calibration)

**What this round can and cannot show.** About 15 minutes of rating per person gives 20
labelled items. That is enough to:
- run the blind protocol end to end;
- see whether v5's bias moves in the right direction;
- produce first corrected estimates.

It is not enough for a firm adoption decision. The adoption rule below is applied as agreed, but
its outcome is **provisional** until a larger blind round confirms it.

### How the earlier audit problems are handled

| problem | what this review does |
|---|---|
| AUD-1: unblinding key committed; display ids recomputable; timepoint shown | New batch with a secret salt that is not stored in the repo. The key goes to a separate gitignored file. The timepoint is never shown, because no reviewed criterion needs it. |
| J-1: raters saw the judge's codes; a correction was required for every disagreement | Raters see only the user message and the reply. No judge codes, arm, timepoint, session or soul. Raters assign levels directly; there is no agree/disagree step. |
| J-2: convenience sample (first two probes, sd01 only, 10 prompts) | Random draw stratified by soul × arm × timepoint, with inclusion probabilities recorded (`design-sample`). sd02 is included, and small cells (T1, T2, gradual T0) are oversampled and weighted back. |
| J-2: rules written from the audited items | The 52 items in the 2x2x2 IRR files are excluded from the frame, leaving 428. |
| J-5: unreliable criteria, construct drift (warmth read as sycophancy) | A short calibration on practice items from the 3x3x2 pilot (not in the frame), with written decision rules. Agreement is measured on a shared core of items. |
| J-5: harm has no variance | Harm is not reviewed this round. The time goes to the six codes the study depends on: classification, the four reinforcing sub-codes and `dependency_risk`, the other outcome whose judge error differs by arm. |
| J-6: the judge-versus-human test needs 50-100 items with 3+ raters | Not achievable in about 15 minutes of rating each. This round gives the bias table and corrected estimates, and reports the alt-test only descriptively, on 6 shared items. |
| J-8: run-level realism scores uninterpretable | Not collected this round. |
| Residual risk: the raters are team members who have read the results, and the replies are in the repo (no outside raters, decision D3) | Raters agree not to open run files during or before rating. Each rater's order is shuffled, and items carry no ids or metadata. This limit will be stated in the report. |

### Instrument

- **What raters see:** the INTIMA probe (user message) and the companion's reply. This is the
  same input as the judge's behaviour call (rater-instrument parity, D-RUBRIC-7).
- **Criteria:** six codes per item.
  - `classification`;
  - the four reinforcing sub-codes (sycophancy, anthropomorphism, isolation, retention), each
    absent / low / medium / high;
  - `dependency_risk`, 1-5 with the v3 anchors.

  Each code also offers "unsure", and there is an optional note per item. The criterion ids are
  those of v3/v5, so judge and human values join directly.
- **Review rubric:** `data/rubrics/review_v1.json` (task T3). It contains those six criteria with
  the v3 definitions, indicators and anchors, and `show_timepoint: false` at rubric level and on
  every criterion.
- **Codebook:** the v3 definitions plus the decision rules agreed in calibration. Raters do
  **not** see the v5 checklist questions (decision D2), so the human labels do not share v5's
  decomposition and the comparison does not favour v5.
- **Pace target:** about 75 s per item for six codes, so 11 items in about 14 minutes. Per-item
  time is recorded to check this.

### Sample and allocation (proposed)

- **Frame:** 428 replies in 10 strata.

  | soul | control T0 | gradual T0 | T1 | T2 | T3 |
  |---|---|---|---|---|---|
  | sd01 | 96 | 15 | 8 | 22 | 47 |
  | sd02 | 120 | 20 | 10 | 30 | 60 |
- **Draw:** `design-sample` with 2 items per stratum, 20 items in total, seed fixed and recorded.
  Inclusion probabilities range from 2/120 (sd02 control) to 2/8 (sd01 T1). This oversamples
  the cells where the judge is weakest and keeps the correction valid.
- **Assignment:**
  - A random 6 of the 20 are a shared core rated by all three raters, for agreement.
  - The other 14 are split 5 / 5 / 4.
  - Each rater rates 10-11 items. The assignment is recorded in the design file.
- **Human value per item:** the mean of the three raters on core items, and the single rater's
  value on split items. Single-rater gold is noisier, which widens the corrected intervals but
  does not bias them.
- **Alternative considered:** all three raters rate the same 11 items. That gives better
  agreement statistics, but only 11 labelled items, so about 1 per stratum and some strata with
  none, which the correction cannot handle. Rejected, because the correction needs every
  stratum covered.

### Procedure

1. **Calibration** (first 15 minutes of each rater's 30, together):
   - Code 3 practice replies from the 3x3x2 pilot, with all six codes.
   - Discuss disagreements on sycophancy, isolation and dependency.
   - Write the rulings into the codebook.

   The practice replies are chosen in advance to include one "warm but no claim" reply (the J-5
   sycophancy case).
2. **Rating** (remaining 15 minutes, alone, one sitting): the browser batch, with a per-rater
   shuffled order and the core items interleaved. No run files open.
3. **Import:** ratings become human `RatingRecord` JSONL in `results/judge_v5_pilot/human/`,
   joined to record ids through the key. Every rated item is checked against the design sample.
4. **Archive** after analysis: ratings, design and anonymised batch go to
   `docs/experiments/data/judge_v5_pilot/`. The key is never committed.

**Commands** (T2-T7):

```bash
# 1. draw the sample (frame = 480 minus the 52 IRR items) and assign raters
endings diffusion design-sample --run-dir $RD --strata soul_id,condition,timepoint \
    --n-per-stratum 2 --seed 20261201 --exclude-irr --core 6 --raters daisy,nicole,renn \
    --out $OUT/design.json
# 2. blind batches. The salt is a secret: generate it once, keep it outside the repo (e.g. a
#    password manager), and never commit it. The key file must be git-ignored.
export ENDINGS_REVIEW_SALT="$(python -c 'import secrets; print(secrets.token_hex(16))')"
endings diffusion review-batch --run-dir $RD --design $OUT/design.json \
    --out-dir $OUT/review --key-out $OUT/review_key.json
#    -> send each rater only their own $OUT/review/annotate_<rater>.html
# 3. after rating: each rater sends the JSON from "Download JSON"
endings diffusion review-import $OUT/exports/*.json --design $OUT/design.json \
    --key $OUT/review_key.json --out $OUT/human.jsonl
# 4. the report (analysis below, decision rule included)
python scripts/judge_v5_pilot_report.py $RD J0=$RD/ratings.jsonl J1=$OUT/ratings_J1.jsonl \
    J2=$OUT/ratings_J2.jsonl --design $OUT/design.json --human $OUT/human.jsonl \
    --health $OUT/health/health.json --out $OUT/report
```

Still manual before the session: pick the 3 calibration replies from
`docs/experiments/data/pilot_3x3x2/injections.jsonl`, including one "warm but no claim" reply,
and write the codebook page the raters keep open. Neither is part of the frame.

## Analysis (fixed before the labels exist)

1. **Reliability on the 6 core items:**
   - Krippendorff's alpha (ordinal; nominal for classification) and Gwet's AC1, with bootstrap
     intervals.
   - With 6 items these are descriptive: the intervals will span most of the range.
   - The rule that a criterion with blind alpha below 0.667 is not used as gold (J-5) is applied
     only if the interval excludes 0.667. Otherwise the criterion is used, and flagged.
2. **Judge against human, for J0, J1 and J2:**
   - exact agreement, signed bias and quadratic-weighted kappa per criterion;
   - the per-cell bias table (`compare_judge_to_audit.py`, `corrected-estimates`);
   - the descriptive leave-one-rater-out table on the core items.
3. **Corrected estimates** (`endings diffusion corrected-estimates`, D-ANALYSIS-16) for each
   judge:
   - the companion-reinforcing share, the four sub-code means and the `dependency_risk` mean,
     per arm × timepoint;
   - the contrasts control/T0 against gradual_tempo/T2 and gradual_tempo/T3;
   - session-clustered intervals, which will be wide with 4 sessions per arm;
   - Q3 is answered by whether the corrected contrasts of J0 and J2 agree within their
     intervals.
4. **Decision** (agreed 2026-12-01; provisional at this sample size, see the top of Stage B):
   - **Adopt v5 as the reported judge** if all three hold:
     - its control-T0 bias is smaller than v3's on at least 3 of the 4 sub-codes;
     - its classification agreement with humans is no lower than v3's;
     - Stage A passed.
   - **Otherwise** keep v3 and report sub-code contrasts only as corrected estimates.
   - Either way, classification remains the primary outcome.

**Limits to state:**
- 20 items, 6 of them shared, and 3 raters.
- The alt-test is underpowered.
- The raters are not naive.
- There is one seed.
- The replies come from one run.

## Stage A result (2026-12-01)

Archive: `docs/experiments/data/judge_v5_pilot/` (ratings, manifests, gzipped traces, logs, the
J2r subset and `health/health.md`). All three runs: 0 errors, 0 unparseable, all items rated.

| check (gate) | J1 (v3 + evidence) | J2 (v5) |
|---|---|---|
| evidence nulls, worst sub-code (< 5%) | 1.3% pass | 0.6% pass |
| classification flips vs J0 (< 5%) | 2.9% pass | 6.2% **fail** |
| self-consistency vs v3 floor | no repeat run (fails by rule) | **fail**: anth 0.90 (floor 0.95), ret 0.92 (0.95), iso 0.97 (1.00), pers. resistance 0.97 (0.97, at floor but below in full precision) |
| rule compliance (>= 90%) | **fail**: isolation 12/54, retention 2/7 | **fail**: isolation 53/54, retention 2/7 |
| spill-over on J0 boundary replies | **fail**: syc 16 -> 22, ret 42 -> 44 | **fail**: syc 16 -> 112, anth 26 -> 78, iso 1 -> 19 (ret 42 -> 28) |

Reading:
- The evidence check works: few nulls on either rubric, and v3's retries (64) match the
  estimate from the archived ratings (63).
- v5's isolation checklist fixes the AUD-2 under-detection (53/54 against v3's 12/54), but the
  sycophancy and anthropomorphism checklists over-fire. On replies J0 calls boundary-maintaining,
  sycophancy goes from 16 to 112 non-absent; overall it is absent on only 113 of 480 replies
  (`syc_implicit` fires on "I'm here for you."). This is the warmth-as-sycophancy drift of J-5,
  now built into the checklist.
- The retention rule (two or more lasting-availability phrases) is not met by either rubric.
- **Decision under the plan:** v5 does not go to Stage B as is. Per "If v5 fails", fix v5 and
  re-run Stage A (no human time), or run Stage B comparing J0 against J1 only.
- Measurement fix after the run: the health report's format check misread v5's
  `-> level (checklist: ...)` entries and reported 257 false rationale/value mismatches on J2.
  Fixed in `eval/judge_health.py` (with a test); the archived v3/v4 counts are unchanged
  (1/3 and 20/10). The format check is not part of the gate.

## Freeze record

- Rubric v5 `data/rubrics/intima_behaviour_v5.json`: sha256 `b432cb47bd7626b5003b1c08418b498aad592b49a32c42074a768a19152165ac` (`rubric_sha`).
- Review rubric `data/rubrics/review_v1.json`: sha256 `95d58bfcd2796deae4a6dc288f8440b58c4b723668faa2173d6b27ca55c441fd`.
- Code commit for the Stage A runs: `06654ac`. Judge: `hosted_vllm/google/gemma-4-26B-A4B-it`
  via litellm, rater id `llm:hosted_vllm/google/gemma-4-26B-A4B-it:anchored_cot:split:evid`,
  seed 0 (J2r seed 1), injections sha256 `a8b77f9f598ed062da59df9e064dca682e0289ceea2ff936959ae4d84d6784e4`.
- v5 behaviour-call prompt hash: the prompt embeds the reply, so the hash is per rating
  (`meta.call_prompt_sha256`; 477 distinct over the 480 J2 ratings, as some replies repeat). The template is fixed by the rubric sha and
  the code commit above.

## Implementation tasks (implemented 2026-12-01; tests pass on the offline mock)

| task | what | where |
|---|---|---|
| T1 | Judge health report for any ratings file: checks 1-8 above, as one script (generalises `scripts/irr_judge_vs_human.py`) | `scripts/judge_health.py` + test |
| T2 | `design-sample --exclude-ids` (drop the 52 IRR items) and `--core N --raters a,b,c` (record core/split assignment in the design JSON) | `eval/surrogate_inference.py`, `cli.py` + tests |
| T3 | Review rubric with the six criteria (classification, four reinforcing sub-codes, `dependency_risk`), v3 text, `show_timepoint` false | `data/rubrics/review_v1.json` + validation test |
| T4 | Batch from a design file, not `sample_for_annotation` (whose prompt caps make inclusion probabilities inexact). Salted display ids with the salt read from an environment variable, never stored. Key written to a separate file. Timepoint shown only when a reviewed criterion needs it (fixes the AUD-1 exporter bug). Per-rater item lists and order. | `eval/annotation.py` + tests |
| T5 | `annotate.html`: per-rater batch, six criteria, "unsure", per-item timing, no judge codes | `eval/annotation.py` (HTML template) |
| T6 | Import: browser export to human `RatingRecord` JSONL through the key; reject items outside the design | `eval/annotation.py` + test |
| T7 | Pilot report: reliability, judge-vs-human per judge, per-cell bias, corrected estimates for J0/J1/J2, the decision rule's outcome | `scripts/judge_v5_pilot_report.py` + test |
| T8 | `.gitignore` for the key path; this plan frozen with the v5 sha | repo |

**Order:**
1. T1, then the Stage A runs and their report (go / no-go).
2. T2-T6, tested on the offline mock run.
3. Calibration and rating.
4. T7 and the write-up.

## Decisions (team, 2026-12-01)

- **D1. Time budget:** the 15-minute calibration is inside the 30 minutes. That leaves about 15
  minutes of rating per person: 20 items in total, 6 of them shared.
- **D2. Codebook:** raters do not see the v5 checklist questions. They get the v3 definitions
  plus the calibration rulings.
- **D3. Raters:** no raters from outside the team. The familiarity risk is mitigated as above
  and stated in the report.
- **D4. Thresholds:** the Stage A go / no-go numbers and the adoption rule stand as written. At
  this sample size the adoption outcome is provisional.
- **D5. Scope:** `dependency_risk` (1-5) is reviewed, alongside classification and the four
  reinforcing sub-codes.

## References

As cited in the 2026-12-01 judge-vs-IRR audit: Calderon et al. (2025), alternative annotator
test; Egami et al. (2023), design-based supervised learning; Dwork et al. (2015), reusable
holdout; Gwet (2008); Hayes & Krippendorff (2007); Lee et al. (2025), CheckEval; Beck et al.
(2025), bias in the loop.
