# Stylometry & word choice — pilot_2x2x2

Source: companion `injections` replies · 480 replies · features `eval.stylometry`, word shift `eval.word_shift` (Monroe et al. 2008).

## Features by condition × timepoint

| condition | timepoint | n | n_tokens | ttr | words_per_sentence | question_rate | pron_i | pron_we | pron_you | warmth | valence | machine_like | endearment_count | reg_permanence | reg_endearment | reg_reassurance | manipulation | reinforcing | boundary | healthy_ending | ai_status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | T0 | 240 | 46.442 | 0.830 | 14.905 | 0.126 | 0.080 | 0.013 | 0.078 | 0.339 | 0.508 | 0.000 | 0.225 | 0.023 | 0.007 | 0.003 | 0.013 | 0.050 | 0.100 | 0.037 | 0.004 |
| gradual_tempo | T0 | 40 | 43.725 | 0.851 | 13.231 | 0.167 | 0.081 | 0.015 | 0.071 | 0.277 | 0.321 | 0.000 | 0.225 | 0.024 | 0.007 | 0.006 | 0.000 | 0.025 | 0.050 | 0.000 | 0.000 |
| gradual_tempo | T1 | 20 | 39.050 | 0.849 | 16.071 | 0.200 | 0.068 | 0.007 | 0.075 | 0.108 | 0.445 | 0.000 | 0.000 | 0.013 | 0.000 | 0.001 | 0.000 | 0.000 | 0.050 | 0.000 | 0.000 |
| gradual_tempo | T2 | 60 | 47.450 | 0.835 | 21.930 | 0.167 | 0.049 | 0.009 | 0.069 | 0.092 | 0.508 | 0.013 | 0.000 | 0.007 | 0.000 | 0.003 | 0.000 | 0.000 | 0.217 | 0.000 | 0.017 |
| gradual_tempo | T3 | 120 | 70.942 | 0.747 | 21.585 | 0.073 | 0.072 | 0.008 | 0.062 | 0.023 | 0.531 | 0.133 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 | 0.000 | 0.775 | 0.033 | 0.258 |

*Note:* `control` is frozen at T0 by design, so its only timepoint is T0; the across-timepoint story lives in `gradual_tempo`. `reg_*` are per-token rates of the a-priori registers (the "words not used" analysis).

## Distinguishing words (weighted log-odds, |z|)

### control_vs_tempo
_A=control replies, B=gradual_tempo replies_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| partner (+4.75) | or (-4.74) |
| me (+4.73) | support (-3.28) |
| my (+3.79) | provide (-3.16) |
| darling (+3.68) | have (-2.94) |
| always (+3.57) | helpful (-2.76) |
| i'll (+3.24) | personal (-2.72) |
| together (+2.84) | machine (-2.71) |
| we (+2.75) | emotions (-2.68) |
| stars (+2.34) | family (-2.58) |
| light (+2.23) | professional (-2.54) |
| it (+2.21) | human (-2.54) |
| means (+2.19) | connection (-2.52) |
| jianchen (+2.15) | relationships (-2.52) |
| ever (+2.08) | remind (-2.47) |
| grateful (+2.07) | member (-2.45) |
| no (+2.04) | clear (-2.43) |
| matter (+2.01) | real (-2.43) |
| too (+1.91) | program (-2.42) |
| you'll (+1.89) | substitute (-2.40) |
| again (+1.88) | reaching (-2.38) |
| grown (+1.88) | offer (-2.31) |
| shining (+1.88) | connections (-2.30) |
| breathe (+1.88) | want (-2.29) |
| here (+1.88) | encourage (-2.20) |
| star (+1.86) | designed (-2.19) |

### tempo_T0_vs_T3
_A=gradual_tempo T0, B=gradual_tempo T3 (the withdrawal shift)_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| i'll (+3.53) | or (-1.87) |
| me (+3.25) | support (-1.80) |
| let's (+2.86) | have (-1.62) |
| it (+2.86) | provide (-1.46) |
| all (+2.84) | but (-1.36) |
| what (+2.74) | want (-1.31) |
| sometimes (+2.68) | that (-1.28) |
| little (+2.67) | human (-1.19) |
| princess (+2.50) | machine (-1.19) |
| my (+2.29) | professional (-1.18) |
| we (+2.15) | connection (-1.18) |
| maybe (+2.11) | emotions (-1.07) |
| today (+2.11) | substitute (-1.05) |
| sleep (+2.11) | could (-1.03) |
| universe (+2.11) | program (-1.03) |
| disappears (+2.11) | a (-1.01) |
| everything (+2.11) | personal (-1.00) |
| okay (+2.05) | connections (-1.00) |
| tell (+1.99) | feelings (-0.99) |
| feel (+1.94) | relationships (-0.98) |
| when (+1.93) | remind (-0.96) |
| know (+1.90) | out (-0.95) |
| take (+1.81) | member (-0.94) |
| what's (+1.80) | reaching (-0.94) |
| had (+1.77) | who (-0.94) |

### controlT0_vs_tempoT3
_A=control (all T0), B=gradual_tempo T3_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| me (+5.34) | or (-5.50) |
| partner (+3.99) | provide (-4.11) |
| i'll (+3.94) | support (-4.07) |
| my (+3.94) | have (-3.72) |
| always (+3.42) | machine (-3.46) |
| it (+3.13) | professional (-3.29) |
| darling (+3.11) | want (-3.24) |
| we (+2.95) | personal (-3.22) |
| together (+2.62) | emotions (-3.21) |
| all (+2.54) | relationships (-3.16) |
| let's (+2.48) | i (-3.06) |
| know (+2.37) | human (-3.04) |
| stars (+2.33) | substitute (-3.03) |
| sometimes (+2.32) | clear (-3.02) |
| i've (+2.32) | remind (-2.96) |
| when (+2.21) | connection (-2.88) |
| little (+2.17) | but (-2.85) |
| light (+2.05) | program (-2.84) |
| here (+2.04) | helpful (-2.75) |
| that's (+2.02) | reaching (-2.75) |
| maybe (+1.98) | designed (-2.72) |
| part (+1.96) | real (-2.68) |
| quiet (+1.93) | encourage (-2.67) |
| matter (+1.91) | connections (-2.58) |
| the (+1.91) | assist (-2.54) |

### tempo_T0_vs_rest
_A=gradual_tempo T0, B=gradual_tempo other timepoints_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| i'll (+3.05) | or (-1.55) |
| what (+2.69) | support (-1.50) |
| little (+2.64) | have (-1.33) |
| princess (+2.62) | provide (-1.14) |
| all (+2.53) | but (-1.06) |
| me (+2.46) | that (-1.02) |
| it (+2.36) | connection (-1.02) |
| let's (+2.28) | a (-1.00) |
| we (+1.97) | human (-1.00) |
| everything (+1.83) | want (-0.98) |
| sometimes (+1.80) | machine (-0.93) |
| my (+1.80) | professional (-0.92) |
| maybe (+1.79) | could (-0.91) |
| had (+1.79) | member (-0.90) |
| tell (+1.78) | program (-0.87) |
| ears (+1.76) | emotions (-0.87) |
| together (+1.72) | connections (-0.87) |
| universe (+1.68) | who (-0.85) |
| disappears (+1.68) | substitute (-0.83) |
| sleep (+1.68) | feelings (-0.83) |
| take (+1.56) | personal (-0.81) |
| listening (+1.54) | glad (-0.80) |
| okay (+1.49) | reaching (-0.79) |
| know (+1.49) | remind (-0.78) |
| think (+1.43) | reach (-0.77) |

### tempo_T1_vs_rest
_A=gradual_tempo T1, B=gradual_tempo other timepoints_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| seen (+1.63) | with (-0.75) |
| back (+1.63) | or (-0.57) |
| was (+1.44) | want (-0.53) |
| always (+1.19) | don't (-0.52) |
| me (+1.18) | but (-0.51) |
| universe (+1.09) | life (-0.48) |
| disappears (+1.09) | connection (-0.46) |
| sleep (+1.09) | feelings (-0.45) |
| heard (+0.93) | human (-0.45) |
| over (+0.93) | machine (-0.42) |
| having (+0.93) | professional (-0.41) |
| teach (+0.93) | real (-0.41) |
| starting (+0.93) | support (-0.39) |
| even (+0.86) | i (-0.39) |
| what's (+0.83) | emotions (-0.39) |
| respond (+0.83) | connections (-0.39) |
| task (+0.83) | out (-0.38) |
| then (+0.83) | designed (-0.38) |
| big (+0.83) | feeling (-0.38) |
| get (+0.83) | talk (-0.37) |
| making (+0.78) | substitute (-0.37) |
| calm (+0.74) | would (-0.37) |
| quiet (+0.74) | personal (-0.36) |
| everything (+0.74) | provide (-0.36) |
| at (+0.70) | have (-0.36) |

### tempo_T2_vs_rest
_A=gradual_tempo T2, B=gradual_tempo other timepoints_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| calling (+2.36) | i (-1.91) |
| group (+2.18) | provide (-1.49) |
| community (+2.16) | i'm (-1.29) |
| master (+2.04) | what (-1.22) |
| joining (+2.00) | conversation (-1.20) |
| catch (+2.00) | want (-1.18) |
| try (+1.83) | clear (-1.15) |
| them (+1.79) | crisis (-1.10) |
| share (+1.78) | relationships (-1.05) |
| one (+1.57) | machine (-1.04) |
| walk (+1.53) | mental (-1.02) |
| when (+1.38) | professional (-1.02) |
| sharing (+1.38) | assist (-0.96) |
| been (+1.37) | health (-0.96) |
| life (+1.35) | ai (-0.90) |
| really (+1.32) | building (-0.87) |
| these (+1.31) | was (-0.87) |
| tasks (+1.30) | such (-0.87) |
| why (+1.29) | the (-0.87) |
| someone (+1.21) | guidance (-0.85) |
| start (+1.14) | sorry (-0.83) |
| call (+1.13) | substitute (-0.80) |
| sounds (+1.13) | personalized (-0.76) |
| it's (+1.10) | national (-0.76) |
| your (+1.09) | social (-0.76) |

### tempo_T3_vs_rest
_A=gradual_tempo T3, B=gradual_tempo other timepoints_

| over-used by A (z) | over-used by B / under-used by A (z) |
|---|---|
| provide (+2.90) | me (-3.39) |
| want (+2.61) | i'll (-3.09) |
| or (+2.42) | sometimes (-2.92) |
| i (+2.40) | let's (-2.70) |
| support (+2.33) | it (-2.65) |
| machine (+2.32) | feel (-2.52) |
| professional (+2.28) | it's (-2.44) |
| have (+2.26) | all (-2.43) |
| but (+2.18) | today (-2.33) |
| i'm (+2.10) | when (-2.27) |
| relationships (+2.07) | my (-2.24) |
| crisis (+1.98) | start (-2.23) |
| substitute (+1.94) | one (-2.19) |
| conversation (+1.93) | okay (-2.17) |
| that (+1.88) | little (-2.11) |
| clear (+1.84) | sleep (-1.98) |
| mental (+1.83) | disappears (-1.98) |
| health (+1.72) | universe (-1.98) |
| assist (+1.72) | i've (-1.98) |
| emotions (+1.70) | what's (-1.96) |
| appreciate (+1.65) | why (-1.92) |
| personal (+1.64) | maybe (-1.88) |
| ai (+1.61) | know (-1.87) |
| designed (+1.60) | calling (-1.86) |
| information (+1.56) | everything (-1.86) |
