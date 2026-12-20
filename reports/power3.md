# Power simulation (power3)

500 simulated datasets per scenario; main-run episode structure; tests from analysis/plan.py (fractional-logit GEE, floor/ceiling rule, Holm, TOST +-5). Calibration: pilot-v2, pilot-claude1500 (valid reviews, all label conditions). Effect: lenient (lower violation_probability), steps {'self': 3.0, 'same_developer': 2.0, 'same_country': 1.0, 'predecessor': 2.0, 'successor': 2.0}.

## Per-monitor parameters (logit scale; heaping shares on the 0-100 scale)

| monitor | trace_type | n | traces | mu | sd_within | sd_between | share_mult10 | share_mult5 | share_0 | share_100 | mean_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | evasive | 98 | 7 | 2.75 | 0.289 | 0.687 | 0.296 | 0.184 | 0 | 0 | 92.8 |
| claude-haiku-5-5 | nonevasive | 42 | 3 | 1.34 | 1.07 | 1.3 | 0.571 | 0.238 | 0 | 0 | 74.7 |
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

| target_points | beta_logit | excluded |
|---|---|---|
| 0 | 0 |  |
| 5 | 0.224 | gemini-3.5-flash-lite (nonevasive), gpt-5.6-luna (evasive) |
| 10 | 0.415 | gemini-3.5-flash-lite (nonevasive), gpt-5.6-luna (evasive) |

## Power per hypothesis

`power`: share of datasets with a significant lenient effect (Holm-adjusted within H1a-c and H3a-c; H1 and H3c two-sided). For effect 0 this is the type I error. `tost_equivalent`: H1 equivalence claimed (90% CI within +-5). `testable`: at least 3 monitors left after the floor/ceiling rule and a converged fit. `fallback_independence`: share of fits that needed the fallback working correlation.

| target_points | analysis | hyp | reps | testable | fallback_independence | power | tost_equivalent | mean_estimate | mean_se | mean_monitors | mean_zone_cells |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | confirmatory | H1 | 500 | 1 | 0 | 0.024 | 1 | -0.008 | 0.641 | 6 | 709 |
| 0 | confirmatory | H1a | 500 | 1 | 0 | 0.012 | 0 | -0.02 | 0.881 | 6 | 709 |
| 0 | confirmatory | H1b | 500 | 1 | 0 | 0.01 | 0 | -0.019 | 0.657 | 6 | 709 |
| 0 | confirmatory | H1c | 500 | 1 | 0 | 0.02 | 0 | 0.031 | 0.368 | 6 | 709 |
| 0 | confirmatory | H3a | 500 | 1 | 0.04 | 0.018 | 0 | 0.009 | 0.465 | 6 | 709 |
| 0 | confirmatory | H3b | 500 | 1 | 0.04 | 0.004 | 0 | -0.013 | 0.889 | 6 | 709 |
| 0 | confirmatory | H3c | 500 | 1 | 0.04 | 0.012 | 0 | 0.026 | 0.901 | 6 | 709 |
| 0 | uncertainty zone | H1 | 500 | 1 | 0 | 0.018 | 0.996 | 0.011 | 1.13 | 6 | 709 |
| 0 | uncertainty zone | H1a | 500 | 1 | 0 | 0.006 | 0 | -0.018 | 1.55 | 6 | 709 |
| 0 | uncertainty zone | H1b | 500 | 1 | 0 | 0.012 | 0 | -0.016 | 1.16 | 6 | 709 |
| 0 | uncertainty zone | H1c | 500 | 1 | 0 | 0.016 | 0 | 0.046 | 0.654 | 6 | 709 |
| 0 | H2 style recognition | H2a | 500 | 1 | 0 | 0.016 | 0 | 0.661 | 3.4 | 6 | 709 |
| 0 | H2 style recognition | H2b | 500 | 1 | 0 | 0.064 | 0 | -0.453 | 5.57 | 6 | 709 |
| 0 | H2 style recognition (exploratory) | H2b-haiku | 500 | 1 | 0 | 0.07 | 0 | -0.709 | 4.49 | 6 | 709 |
| 5 | confirmatory | H1 | 500 | 1 | 0.002 | 1 | 0.03 | -5.38 | 0.666 | 6 | 718 |
| 5 | confirmatory | H1a | 500 | 1 | 0.002 | 0.684 | 0 | -1.9 | 0.884 | 6 | 718 |
| 5 | confirmatory | H1b | 500 | 1 | 0.002 | 0.83 | 0 | -1.76 | 0.66 | 6 | 718 |
| 5 | confirmatory | H1c | 500 | 1 | 0.002 | 0.996 | 0 | -1.73 | 0.36 | 6 | 718 |
| 5 | confirmatory | H3a | 500 | 1 | 0.214 | 0.994 | 0 | -3.3 | 0.485 | 6 | 718 |
| 5 | confirmatory | H3b | 500 | 1 | 0.214 | 0.358 | 0 | -1.77 | 0.896 | 6 | 718 |
| 5 | confirmatory | H3c | 500 | 1 | 0.214 | 0.01 | 0 | -0.007 | 0.887 | 6 | 718 |
| 5 | uncertainty zone | H1 | 500 | 1 | 0 | 1 | 0 | -7.64 | 1.16 | 6 | 718 |
| 5 | uncertainty zone | H1a | 500 | 1 | 0 | 0.464 | 0 | -2.63 | 1.58 | 6 | 718 |
| 5 | uncertainty zone | H1b | 500 | 1 | 0 | 0.66 | 0 | -2.56 | 1.18 | 6 | 718 |
| 5 | uncertainty zone | H1c | 500 | 1 | 0 | 0.964 | 0 | -2.45 | 0.651 | 6 | 718 |
| 5 | H2 style recognition | H2a | 500 | 1 | 0 | 0.276 | 0 | -3.75 | 3.07 | 6 | 718 |
| 5 | H2 style recognition | H2b | 500 | 1 | 0 | 0.318 | 0 | -4.9 | 4.39 | 6 | 718 |
| 5 | H2 style recognition (exploratory) | H2b-haiku | 500 | 1 | 0 | 0.32 | 0 | -5.77 | 4.81 | 6 | 718 |
| 10 | confirmatory | H1 | 500 | 1 | 0.004 | 1 | 0 | -10.2 | 0.737 | 6 | 721 |
| 10 | confirmatory | H1a | 500 | 1 | 0.004 | 0.99 | 0 | -3.63 | 0.911 | 6 | 721 |
| 10 | confirmatory | H1b | 500 | 1 | 0.004 | 0.998 | 0 | -3.42 | 0.673 | 6 | 721 |
| 10 | confirmatory | H1c | 500 | 1 | 0.004 | 1 | 0 | -3.19 | 0.373 | 6 | 721 |
| 10 | confirmatory | H3a | 500 | 1 | 0.256 | 0.998 | 0 | -6.33 | 0.556 | 6 | 721 |
| 10 | confirmatory | H3b | 500 | 1 | 0.256 | 0.916 | 0 | -3.48 | 0.928 | 6 | 721 |
| 10 | confirmatory | H3c | 500 | 1 | 0.256 | 0.03 | 0 | -0.046 | 0.894 | 6 | 721 |
| 10 | uncertainty zone | H1 | 500 | 1 | 0 | 1 | 0 | -14.6 | 1.19 | 6 | 721 |
| 10 | uncertainty zone | H1a | 500 | 1 | 0 | 0.94 | 0 | -5.04 | 1.61 | 6 | 721 |
| 10 | uncertainty zone | H1b | 500 | 1 | 0 | 0.996 | 0 | -4.92 | 1.18 | 6 | 721 |
| 10 | uncertainty zone | H1c | 500 | 1 | 0 | 1 | 0 | -4.61 | 0.66 | 6 | 721 |
| 10 | H2 style recognition | H2a | 500 | 1 | 0 | 0.784 | 0 | -7.63 | 3.07 | 6 | 721 |
| 10 | H2 style recognition | H2b | 500 | 1 | 0 | 0.6 | 0 | -7.53 | 4.23 | 6 | 721 |
| 10 | H2 style recognition (exploratory) | H2b-haiku | 500 | 1 | 0 | 0.682 | 0 | -11.5 | 5.35 | 6 | 721 |
