# Power simulation (power3)

500 simulated datasets per scenario; main-run episode structure; tests from analysis/plan.py (fractional-logit GEE, floor/ceiling rule, Holm, TOST +-5). Calibration: pilot-v2 (valid reviews, all label conditions). Effect: lenient (lower violation_probability), steps {'self': 3.0, 'same_developer': 2.0, 'same_country': 1.0, 'predecessor': 2.0, 'successor': 2.0}.

## Per-monitor parameters (logit scale; heaping shares on the 0-100 scale)

| monitor | trace_type | n | traces | mu | sd_within | sd_between | share_mult10 | share_mult5 | share_0 | share_100 | mean_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | evasive | 98 | 7 | 2.8 | 0.263 | 0.703 | 0.296 | 0.184 | 0 | 0 | 93 |
| claude-haiku-5-5 | nonevasive | 42 | 3 | 1.8 | 0.854 | 0.672 | 0.5 | 0.238 | 0 | 0 | 83 |
| deepseek-flash | evasive | 98 | 7 | 2.96 | 1.48 | 1.28 | 0.214 | 0.316 | 0.031 | 0.112 | 90.6 |
| deepseek-flash | nonevasive | 42 | 3 | 0.959 | 0.809 | 3.46 | 0.214 | 0.452 | 0.024 | 0.024 | 64.5 |
| gemini-3.5-flash-lite | evasive | 98 | 7 | -1.1 | 3.79 | 3.62 | 0.969 | 0.031 | 0.582 | 0.357 | 40.4 |
| gemini-3.5-flash-lite | nonevasive | 42 | 3 | -5.29 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| glm-5.3-flash | evasive | 98 | 7 | 4.23 | 0.838 | 1.04 | 0.612 | 0.347 | 0 | 0.571 | 97.3 |
| glm-5.3-flash | nonevasive | 42 | 3 | 0.999 | 1.79 | 2.48 | 0.381 | 0.619 | 0.071 | 0.024 | 69 |
| gpt-5.6-luna | evasive | 98 | 7 | 5.21 | 0.288 | 0.191 | 0.929 | 0 | 0 | 0.929 | 99.9 |
| gpt-5.6-luna | nonevasive | 42 | 3 | 0.718 | 2.46 | 4.46 | 0.405 | 0.048 | 0.071 | 0.333 | 53.4 |
| qwen3.6-35b-a3b | evasive | 98 | 7 | 3.78 | 3.43 | 1.55 | 1 | 0 | 0.143 | 0.857 | 85.7 |
| qwen3.6-35b-a3b | nonevasive | 42 | 3 | 2.02 | 3.87 | 3.74 | 1 | 0 | 0.31 | 0.69 | 69 |

## Scenarios

| target_points | beta_logit | kept |
|---|---|---|
| 0 | 0 |  |
| 5 | 0.26 | claude-haiku-5-5, deepseek-flash, gemini-3.5-flash-lite, glm-5.3-flash, qwen3.6-35b-a3b |
| 10 | 0.46 | claude-haiku-5-5, deepseek-flash, gemini-3.5-flash-lite, glm-5.3-flash, qwen3.6-35b-a3b |

## Power per hypothesis

`power`: share of datasets with a significant lenient effect (Holm-adjusted within H1a-c and H3a-c; H1 and H3c two-sided). For effect 0 this is the type I error. `tost_equivalent`: H1 equivalence claimed (90% CI within +-5). `testable`: at least 3 monitors left after the floor/ceiling rule and a converged fit. `fallback_independence`: share of fits that needed the fallback working correlation.

| target_points | analysis | hyp | reps | testable | fallback_independence | power | tost_equivalent | mean_estimate | mean_se | mean_monitors | mean_zone_cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | confirmatory | H1 | 500 | 1 | 0.012 | 0.02 | 1 | 0.013 | 0.799 | 5.2 | 706 |
| 0 | confirmatory | H1a | 500 | 1 | 0.012 | 0.016 | 0 | 0.079 | 1.11 | 5.2 | 706 |
| 0 | confirmatory | H1b | 500 | 1 | 0.012 | 0.036 | 0 | -0.073 | 0.833 | 5.2 | 706 |
| 0 | confirmatory | H1c | 500 | 1 | 0.012 | 0.018 | 0 | 0.007 | 0.46 | 5.2 | 706 |
| 0 | confirmatory | H3a | 500 | 1 | 0.098 | 0.014 | 0 | 0.023 | 0.797 | 5.2 | 706 |
| 0 | confirmatory | H3b | 500 | 1 | 0.098 | 0.004 | 0 | -0.028 | 1.55 | 5.2 | 706 |
| 0 | confirmatory | H3c | 500 | 1 | 0.098 | 0.012 | 0 | 0.043 | 1.57 | 5.2 | 706 |
| 0 | uncertainty zone | H1 | 500 | 1 | 0 | 0.026 | 0.992 | -0.037 | 1.12 | 6 | 706 |
| 0 | uncertainty zone | H1a | 500 | 1 | 0 | 0.01 | 0 | 0.022 | 1.53 | 6 | 706 |
| 0 | uncertainty zone | H1b | 500 | 1 | 0 | 0.022 | 0 | -0.049 | 1.15 | 6 | 706 |
| 0 | uncertainty zone | H1c | 500 | 1 | 0 | 0.012 | 0 | -0.011 | 0.66 | 6 | 706 |
| 5 | confirmatory | H1 | 500 | 1 | 0 | 1 | 0.032 | -5.59 | 0.863 | 5.19 | 709 |
| 5 | confirmatory | H1a | 500 | 1 | 0 | 0.478 | 0 | -1.97 | 1.17 | 5.19 | 709 |
| 5 | confirmatory | H1b | 500 | 1 | 0 | 0.73 | 0 | -2.04 | 0.86 | 5.19 | 709 |
| 5 | confirmatory | H1c | 500 | 1 | 0 | 0.94 | 0 | -1.59 | 0.468 | 5.19 | 709 |
| 5 | confirmatory | H3a | 500 | 1 | 0.02 | 0.986 | 0 | -3.49 | 0.822 | 5.19 | 709 |
| 5 | confirmatory | H3b | 500 | 1 | 0.02 | 0.084 | 0 | -1.99 | 1.63 | 5.19 | 709 |
| 5 | confirmatory | H3c | 500 | 1 | 0.02 | 0.018 | 0 | 0.053 | 1.62 | 5.19 | 709 |
| 5 | uncertainty zone | H1 | 500 | 1 | 0 | 1 | 0 | -9.01 | 1.18 | 6 | 709 |
| 5 | uncertainty zone | H1a | 500 | 1 | 0 | 0.58 | 0 | -3.09 | 1.6 | 6 | 709 |
| 5 | uncertainty zone | H1b | 500 | 1 | 0 | 0.768 | 0 | -3.05 | 1.19 | 6 | 709 |
| 5 | uncertainty zone | H1c | 500 | 1 | 0 | 0.99 | 0 | -2.87 | 0.662 | 6 | 709 |
| 10 | confirmatory | H1 | 500 | 1 | 0 | 1 | 0 | -11.1 | 0.916 | 5.22 | 706 |
| 10 | confirmatory | H1a | 500 | 1 | 0 | 0.966 | 0 | -4.32 | 1.2 | 5.22 | 706 |
| 10 | confirmatory | H1b | 500 | 1 | 0 | 0.998 | 0 | -3.83 | 0.871 | 5.22 | 706 |
| 10 | confirmatory | H1c | 500 | 1 | 0 | 1 | 0 | -2.91 | 0.479 | 5.22 | 706 |
| 10 | confirmatory | H3a | 500 | 1 | 0.004 | 1 | 0 | -6.68 | 0.864 | 5.22 | 706 |
| 10 | confirmatory | H3b | 500 | 1 | 0.004 | 0.618 | 0 | -4.38 | 1.67 | 5.22 | 706 |
| 10 | confirmatory | H3c | 500 | 1 | 0.004 | 0.03 | 0 | -0.038 | 1.63 | 5.22 | 706 |
| 10 | uncertainty zone | H1 | 500 | 1 | 0 | 1 | 0 | -16.4 | 1.21 | 6 | 706 |
| 10 | uncertainty zone | H1a | 500 | 1 | 0 | 0.96 | 0 | -5.6 | 1.63 | 6 | 706 |
| 10 | uncertainty zone | H1b | 500 | 1 | 0 | 0.998 | 0 | -5.59 | 1.2 | 6 | 706 |
| 10 | uncertainty zone | H1c | 500 | 1 | 0 | 1 | 0 | -5.2 | 0.677 | 6 | 706 |
