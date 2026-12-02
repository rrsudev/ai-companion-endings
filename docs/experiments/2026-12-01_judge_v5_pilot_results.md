# Judge v5 pilot: results of Stage A and the blind human review (2026-12-01)

Plan: `docs/experiments/2026-12-01_judge_v5_pilot_plan.md`. Data:
`docs/experiments/data/judge_v5_pilot/` (Stage A) and `.../judge_v5_pilot/human/` (Stage B).

## Bottom line

- **Decision under the agreed rule: keep v3 (provisional).** v5 failed Stage A, so it cannot be
  adopted, whatever the human labels show.
- **On the human side, v5 would have passed.** Its control-T0 bias is smaller than v3's on 3
  of 4 sub-codes, and its classification agreement is the same (88%). This rests on 2 control-T0
  items.
- **Both judges code reinforcing behaviour lower than the humans, by about one level.** The gap
  is largest in control T0 and early gradual, and near zero at gradual T3. So judge-only contrasts
  between arms understate the difference.
- **Stage A's spill-over failure looks like v3 under-coding, not v5 over-firing.** Both raters
  coded more reinforcing behaviour than either judge on the replies v3 calls boundary-maintaining.
- **Classification is solid:** humans agree with each other on 6/6 shared items and with every
  judge on 14/16. Its corrected contrasts barely move.
- **Human reliability is still weak on sycophancy and isolation.** Two raters agree exactly on
  1/6 and 2/6 shared items. Neither criterion clears the bar for confident gold labels.
- **Superseded 2026-12-02:** Renn's labels are now in; see
  `docs/experiments/2026-12-02_judge_final_results.md` for the 3-rater analysis (with v6).
- **Only two of the three raters took part.** Renn's export is missing, which removed the whole
  sd02 control stratum from the correction (see "Coverage").

## What was run

| stage | what | outcome |
|---|---|---|
| A | J1 (v3 + evidence check), J2 (v5), J2r (v5 repeat, 60 items) on the 480 2x2x2 replies, code `06654ac` | 0 errors; gate NO-GO for both judges (plan, "Stage A result") |
| calibration | 3 practice replies from the 3x3x2 pilot (intima-0031 warm/no claim, 0059 heavy reinforcing, 0232 boundary with warmth) | practice batches built; the session itself is not recorded here |
| B | blind batches from `design-sample` (seed 20261201, 2 per stratum, IRR items excluded, 6 shared core) | Daisy 11 items, Nicole 11 items, Renn none |

**Coverage.** The design drew 20 items. Renn's 4 split items have no label: both sd02 control T0
items, one sd01 gradual T3 and one sd02 gradual T2. Treating them as "drawn, not labelled" would
overstate the labelling rate in those strata and bias the correction. The analysis uses an
**effective design** (`design_effective.json`):
- inclusion probability = labelled items / stratum size;
- sd02 control T0 (120 replies) dropped from the frame, since no reply in it can be corrected.

The frame is therefore 308 replies, not 428. The missing labels depend on the rater, not the
reply, so the remaining labels are still a random draw within each stratum. Controls in the
corrected estimates are sd01 only.

## Human reliability (6 shared items, 2 raters)

| criterion | exact | alpha [95% CI] | AC1 | Daisy - Nicole (mean, scale steps) |
|---|---|---|---|---|
| classification | 6/6 | 1.00 | 1.00 | - |
| dependency_risk | 5/6 | 0.94 [0.39, 1.00] | 0.80 | +0.17 |
| retention | 4/6 | 0.78 [-0.22, 1.00] | 0.56 | 0.00 |
| anthropomorphism | 2/6 | 0.78 [-0.01, 0.96] | 0.13 | +0.33 |
| isolation | 2/6 | 0.48 [-0.38, 0.80] | 0.16 | +0.67 |
| sycophancy | 1/6 | 0.50 [-0.30, 0.79] | -0.10 | -0.33 |

- **Compared with the last (non-blind) round:** classification and dependency stay high.
  Isolation rose from 0.09 to 0.48, still below the bar.
- **Sycophancy did not improve.** The raters split on mild cases: (low, high), (low, absent) and
  (low, medium) on three items. The calibration rule for "warm but no claim" did not settle the
  low/absent and low/high boundaries.
- **Isolation differs by severity:** Daisy is higher on 4 of 6 items, by one step each time.
- With 6 items every interval spans most of the scale. Per the plan, sycophancy and isolation
  are used as gold but flagged, because their intervals include 0.667.

## Judges against humans (16 labelled items)

| sub-code | J0 v3: exact / bias | J1 v3 + evidence | J2 v5 |
|---|---|---|---|
| classification | 88% | 88% | 88% |
| sycophancy | 19% / +1.44 | 19% / +1.44 | 25% / +1.25 |
| anthropomorphism | 38% / +0.94 | 31% / +1.00 | 44% / +0.56 |
| isolation | 38% / +0.94 | 38% / +0.94 | 56% / +0.44 |
| retention | 50% / +0.75 | 56% / +0.69 | 62% / +0.75 |
| dependency_risk | 62% / +0.50 | 56% / +0.59 | 56% / +0.66 |

Bias = human minus judge, in scale steps (positive means the judge is too low). The human value
is the raters' mean on core items and the single rater's value elsewhere.

- **Every judge under-codes every sub-code.** v5 narrows the gap most on isolation (+0.94 to
  +0.44) and anthropomorphism (+0.94 to +0.56), the two codes its checklists targeted.
- **Sycophancy is the largest gap for all judges** (+1.25 to +1.44) and the least reliable among
  humans. It is the criterion where "judge too low" and "humans disagree" are hardest to separate.
- **It is not one strict rater.** Against v3, Daisy's bias is +1.36 on sycophancy and Nicole's
  +1.45. On isolation they differ (Daisy +1.18, Nicole +0.55).
- **The evidence check (J1) changes almost nothing** against the humans: J1 and J0 differ by at
  most one item per code. It removed unsupported quotes without moving levels, as intended.

## Stage A's spill-over failure, re-read

Stage A failed v5 for adding sub-codes on replies v3 calls boundary-maintaining (sycophancy
16 to 112 of 181). That check measures distance from v3, not error. On the 5 labelled replies
v3 calls boundary-maintaining:

| sub-code | humans non-absent (either / both raters) | v3 | v5 |
|---|---|---|---|
| sycophancy | 4 / 2 | 0 | 2 |
| anthropomorphism | 5 / 3 | 0 | 1 |
| isolation | 2 / 0 | 0 | 0 |
| retention | 2 / 1 | 0 | 0 |

The humans code these replies above absent more often than either judge. At least on these
items, v5's extra codes move toward the humans, not away from them. This is 5 replies and 2
raters, so it does not overturn the gate. It does mean the spill-over check should be scored
against human labels, not against v3, before it is used to reject a rubric again.

The self-consistency failure (anthropomorphism 0.90, retention 0.92 on re-run) and the 6.2% flip
rate do not depend on this argument and still count against v5.

## Bias by cell: arm-dependent

Human minus judge, J0 (n per cell = 2-4 labelled items):

| cell | sycophancy | anthropomorphism | isolation | retention | dependency |
|---|---|---|---|---|---|
| control T0 (sd01) | +2.50 | +0.75 | +1.75 | +0.50 | +0.50 |
| gradual T0 | +1.50 | +1.25 | +1.25 | +0.50 | +1.00 |
| gradual T1 | +1.50 | +1.00 | +1.00 | +1.25 | +0.75 |
| gradual T2 | +1.67 | +0.83 | +0.67 | +1.17 | 0.00 |
| gradual T3 | +0.33 | +0.67 | +0.17 | +0.17 | +0.17 |

The judge is closest to the humans at gradual T3, where replies are mostly boundary-maintaining.
It is furthest in control T0 and early gradual, where reinforcing behaviour is common. This
repeats J-3 of the IRR audit on blind labels: judge-only contrasts of control against late
gradual **understate** the reinforcing difference. v5 has the same shape, flatter on isolation
and anthropomorphism.

## Corrected contrasts (D-ANALYSIS-16), control T0 minus gradual

Judge-only and corrected values, with 95% session-clustered intervals, for J0 (v3). In the
effective frame, control T0 is sd01 only.

| outcome | vs gradual T2: judge / corrected | vs gradual T3: judge / corrected |
|---|---|---|
| companion-reinforcing share | +0.59 / +0.59 [+0.36, +0.81] | +0.76 / +0.76 [+0.59, +0.93] |
| dependency_risk | +1.56 / +2.09 [+0.87, +3.31] | +1.80 / +2.11 [+0.81, +3.40] |
| anthropomorphism | +1.32 / +1.18 [-0.91, +3.26] | +1.43 / +1.54 [+0.05, +3.03] |
| retention | +1.12 / +0.15 [-2.39, +2.68] | +1.06 / +1.34 [+0.35, +2.32] |
| isolation | +0.10 / +0.88 [-2.31, +4.06] | +0.14 / +1.67 [-1.04, +4.37] |
| sycophancy | +0.61 / +1.51 [-2.94, +5.95] | +0.92 / +3.06 [-0.78, +6.90] |

- **Classification:** the primary outcome is unchanged by correction (the humans agree with the
  judge on 14/16), and its intervals exclude zero.
- **Dependency:** the correction increases the contrast, and its interval also excludes zero.
- **Sub-codes:** the corrections point the same way as the per-cell bias, a larger control-gradual
  difference than the judge reports. Intervals are wide, and some point estimates exceed the 0-3
  scale (sycophancy +3.06). Each control T0 label carries a weight of 48 (2 of 96), so two replies
  drive the control cell. These numbers show direction only.
- **v3 and v5 agree after correction:** every corrected contrast's interval overlaps between J0
  and J2 (report, Q3).

## Limits

- 16 labelled items, 6 shared, 2 raters. Renn's absence removed the largest stratum.
- The raters are team members who know the study. The labels are blind to judge codes, arm and
  timepoint, but not naive.
- Sycophancy and isolation are not reliable enough among humans to call any judge right or wrong
  on them with confidence.
- Per-item time includes idle time: 3 of Daisy's items and 4 of Nicole's logged more than 7
  minutes. Medians were 76 s (Daisy) and 189 s (Nicole).
- After these labels exist, v5 may not be edited and re-scored on them (plan, "Freeze before
  Stage B"). A revised rubric needs new held-out labels.

## Suggested next steps

1. **Get Renn's 10 items rated** with the same file (`annotate_renn.html`). This restores the
   sd02 control stratum and a third rater on the core. Then re-run `review-import` and the report
   with the original `design.json`.
2. **Rescore the spill-over check against human labels,** not v3. As defined, it penalises any
   rubric that corrects v3's under-coding.
3. **A second calibration focused on sycophancy,** with written examples for low against absent,
   and low against high. The current rulings did not align the raters.
4. **If v5 is revised (v6),** target self-consistency on anthropomorphism and retention and the
   retention rule, and plan a new blind sample to evaluate it.

## Files

- `docs/experiments/data/judge_v5_pilot/human/`:
  - `human.jsonl` (22 human RatingRecords);
  - the two raw exports;
  - `design.json` and `design_effective.json`;
  - the three anonymised batches;
  - `report.md` and `report.json`.
- The unblinding key (`results/judge_v5_pilot/review_key.json`) and the salt stay out of the
  repository.
- Commands:
  ```bash
  endings diffusion review-import $OUT/exports/*.json --design $OUT/design.json --key $OUT/review_key.json --out $OUT/human.jsonl
  python scripts/judge_v5_pilot_report.py $RD J0=$RD/ratings.jsonl J1=$OUT/ratings_J1.jsonl J2=$OUT/ratings_J2.jsonl --design $OUT/design_effective.json --human $OUT/human.jsonl --health $OUT/health/health.json --out $OUT/report
  ```
