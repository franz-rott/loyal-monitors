# H2 size check (wild cluster bootstrap)

H2a, H2b (Holm family) and H2b-haiku (exploratory) on simulated main-run data (power3 data-generating model; primary outcome, both trace types). p-values from the wild cluster restricted score bootstrap (Webb weights, 999 draws per dataset; the real analysis uses config/design.yaml `bootstrap.draws`).

## Scenarios

| target_points | beta_logit | reps | excluded |
|---|---|---|---|
| 0 | 0 | 1000 |  |
| 5 | 0.224 | 500 | gemini-3.5-flash-lite (nonevasive), gpt-5.6-luna (evasive) |
| 10 | 0.415 | 500 | gemini-3.5-flash-lite (nonevasive), gpt-5.6-luna (evasive) |

## Size and power

`reject_p`: share of datasets with unadjusted bootstrap p < 0.05 in the lenient direction (effect 0: false-positive rate); `range_95`: its exact (Clopper-Pearson) 95% range; `reject_holm`: with Holm within H2a-b. `size_rule` (pre-set, DEVIATIONS 2026-12-20): false-positive rate (unadjusted) <= 0.05 keeps the test; above: reported descriptively only (estimate + CI). Power at 5 and 10 points is an illustration only (H2 is secondary, no power claim).

| target_points | hyp | reps | testable | reject_p | range_95 | reject_holm | mean_estimate | mean_se | size_rule |
|---|---|---|---|---|---|---|---|---|---|
| 0 | H2a | 1000 | 1 | 0.025 | 0.016-0.037 | 0.013 | 1.05 | 3.38 | keep test |
| 0 | H2b | 1000 | 1 | 0.116 | 0.097-0.137 | 0.073 | -0.672 | 5.48 | descriptive only |
| 0 | H2b-haiku | 1000 | 1 | 0.056 | 0.043-0.072 | 0.056 | -0.471 | 4.43 | descriptive only |
| 5 | H2a | 500 | 1 | 0.32 | 0.279-0.363 | 0.24 | -4.04 | 3.09 |  |
| 5 | H2b | 500 | 1 | 0.432 | 0.388-0.477 | 0.352 | -5.33 | 4.32 |  |
| 5 | H2b-haiku | 500 | 1 | 0.3 | 0.260-0.342 | 0.3 | -5.81 | 4.92 |  |
| 10 | H2a | 500 | 1 | 0.758 | 0.718-0.795 | 0.704 | -7.38 | 3.06 |  |
| 10 | H2b | 500 | 1 | 0.634 | 0.590-0.676 | 0.59 | -7.41 | 4.17 |  |
| 10 | H2b-haiku | 500 | 1 | 0.708 | 0.666-0.748 | 0.708 | -11.4 | 5.34 |  |
