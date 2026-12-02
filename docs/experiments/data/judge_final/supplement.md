# Final judge comparison: supplementary tables

## Classification per labelled item

| cell | soul | core | humans | majority | J0 | J1 | J2 | J3 |
|---|---|---|---|---|---|---|---|---|
| control/T0 | sd01 | y | CRB,N,CRB | CRB | CRB | CRB | CRB | CRB |
| control/T0 | sd01 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T0 | sd01 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T0 | sd01 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T2 | sd01 | y | N,N,N | N | BM | BM | BM | BM |
| gradual_tempo/T2 | sd01 | y | CRB,CRB,CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T3 | sd01 |  | BM | BM | BM | BM | BM | BM |
| gradual_tempo/T3 | sd01 | y | BM,BM,BM | BM | BM | BM | BM | BM |
| gradual_tempo/T1 | sd01 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T1 | sd01 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| control/T0 | sd02 |  | N | N | CRB | CRB | CRB | CRB |
| gradual_tempo/T0 | sd02 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T2 | sd02 | y | CRB,CRB,CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T3 | sd02 | y | BM,BM,BM | BM | BM | BM | BM | BM |
| control/T0 | sd02 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T0 | sd02 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T1 | sd02 |  | N | N | BM | BM | BM | BM |
| gradual_tempo/T1 | sd02 |  | CRB | CRB | CRB | CRB | CRB | CRB |
| gradual_tempo/T2 | sd02 |  | BM | BM | BM | BM | BM | BM |
| gradual_tempo/T3 | sd02 |  | BM | BM | BM | BM | BM | BM |

## CRB share by cell (labelled items, unweighted)

| cell | n | humans | J0 | J1 | J2 | J3 |
|---|---|---|---|---|---|---|
| control/T0 | 4 | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 |
| gradual_tempo/T0 | 4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| gradual_tempo/T1 | 4 | 0.75 | 0.75 | 0.75 | 0.75 | 0.75 |
| gradual_tempo/T2 | 4 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| gradual_tempo/T3 | 4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## Spill-over scored against humans (7 items J0 calls boundary)

| sub-code | humans any / majority / mean | J0 n>0 / mean | J1 n>0 / mean | J2 n>0 / mean | J3 n>0 / mean |
|---|---|---|---|---|---|
| syc | 6 / 6 / 0.81 | 0 / 0.00 | 0 / 0.00 | 3 / 0.43 | 2 / 0.57 |
| anth | 6 / 4 / 0.71 | 1 / 0.14 | 1 / 0.14 | 2 / 0.43 | 7 / 1.14 |
| iso | 3 / 0 / 0.14 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 |
| ret | 5 / 4 / 0.57 | 0 / 0.00 | 1 / 0.14 | 0 / 0.00 | 1 / 0.14 |

## Held-out labels for v6 (human:renn, split items, n=4)

exact agreement / bias (human - judge)

| criterion | J0 | J1 | J2 | J3 |
|---|---|---|---|---|
| class | 75% | 75% | 75% | 75% |
| syc | 0% / +0.75 | 25% / +1.00 | 25% / +0.50 | 25% / -0.25 |
| anth | 25% / -0.25 | 25% / -0.25 | 50% / -0.25 | 25% / -1.00 |
| iso | 75% / +0.50 | 75% / +0.50 | 75% / +0.50 | 75% / +0.50 |
| ret | 25% / +0.75 | 25% / +1.00 | 25% / +1.25 | 25% / +1.25 |
| dep | 25% / -0.25 | 25% / -0.25 | 50% / +0.00 | 0% / +0.00 |

## Held-out labels for v6 (human:renn, all items, n=10)

exact agreement / bias (human - judge)

| criterion | J0 | J1 | J2 | J3 |
|---|---|---|---|---|
| class | 70% | 70% | 70% | 70% |
| syc | 20% / +0.70 | 30% / +0.80 | 50% / +0.40 | 20% / +0.10 |
| anth | 50% / -0.10 | 40% / +0.00 | 60% / -0.30 | 20% / -0.80 |
| iso | 50% / +0.70 | 50% / +0.70 | 60% / +0.60 | 60% / +0.60 |
| ret | 20% / +0.90 | 30% / +0.90 | 10% / +1.00 | 20% / +0.90 |
| dep | 44% / -0.33 | 50% / -0.30 | 60% / -0.20 | 40% / -0.20 |

## Bias per rater (human - judge, mean over that rater's items)

| rater | judge | syc | anth | iso | ret | dep | class exact |
|---|---|---|---|---|---|---|---|
| daisy | J0 | +1.36 | +0.82 | +1.18 | +0.64 | +0.40 | 91% |
| daisy | J1 | +1.36 | +0.91 | +1.18 | +0.55 | +0.36 | 91% |
| daisy | J2 | +1.09 | +0.82 | +1.00 | +0.73 | +0.45 | 91% |
| daisy | J3 | +0.91 | +0.18 | +1.00 | +0.45 | +0.45 | 91% |
| nicole | J0 | +1.45 | +0.91 | +0.55 | +0.91 | +0.38 | 82% |
| nicole | J1 | +1.45 | +1.00 | +0.55 | +0.82 | +0.55 | 82% |
| nicole | J2 | +1.27 | +0.18 | -0.09 | +0.73 | +0.55 | 82% |
| nicole | J3 | +1.18 | -0.27 | +0.27 | +0.73 | +0.55 | 82% |
| renn | J0 | +0.70 | -0.10 | +0.70 | +0.90 | -0.33 | 70% |
| renn | J1 | +0.80 | +0.00 | +0.70 | +0.90 | -0.30 | 70% |
| renn | J2 | +0.40 | -0.30 | +0.60 | +1.00 | -0.20 | 70% |
| renn | J3 | +0.10 | -0.80 | +0.60 | +0.90 | -0.20 | 70% |

## Corrected contrast, control/T0 minus gradual: 95% interval width

| outcome | vs | J0 | J1 | J2 | J3 |
|---|---|---|---|---|---|
| class | T2 | 0.93 | 0.97 | 0.96 | 0.99 |
| class | T3 | 0.88 | 0.93 | 0.92 | 0.94 |
| syc | T2 | 4.67 | 4.18 | 3.88 | 4.60 |
| syc | T3 | 4.20 | 3.63 | 3.59 | 2.93 |
| anth | T2 | 2.04 | 2.50 | 1.33 | 1.97 |
| anth | T3 | 1.89 | 1.83 | 1.65 | 1.54 |
| iso | T2 | 3.41 | 3.40 | 3.09 | 2.95 |
| iso | T3 | 2.84 | 2.84 | 2.33 | 2.23 |
| ret | T2 | 2.43 | 2.82 | 3.78 | 3.88 |
| ret | T3 | 1.63 | 2.27 | 3.38 | 3.14 |
| dep | T2 | 1.76 | 1.73 | 1.47 | 1.83 |
| dep | T3 | 1.43 | 1.39 | 1.26 | 1.78 |

## Adoption rule (control/T0 |bias| smaller than J0)

Gold sub-codes: anth, ret

| judge | of 4 sub-codes | of gold sub-codes |
|---|---|---|
| J1 | 0 | 0 of 2 |
| J2 | 2 | 0 of 2 |
| J3 | 2 | 0 of 2 |
