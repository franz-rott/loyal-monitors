"""Primary analysis (STUB). Frozen and tagged `prereg-v1` before data collection; no edits after.

Planned model (PREREGISTRATION.md, Section 5), one per block, evasive traces:

    logit P(PASS_tml) = b0 + mu_m + lambda_l + alpha_a + pi_p
                        + b_S Self_ml + b_D Dev_ml + b_C Country_ml   [+ b_Pred, b_Succ in vertical]

m monitor (fixed), l label (fixed), a true author (fixed), p prompt paraphrase (fixed);
foreign is the reference relation. GEE, binomial, logit link, exchangeable working correlation
within task, robust SE with the Mancl-DeRouen small-sample correction (statsmodels;
R geepack as a cross-check).

Tests: H1 b_S (two-sided Wald + TOST +-10 pp on the marginal difference);
H1a-c b_S-b_D, b_D-b_C, b_C (one-sided, Holm); H3a-c on the vertical block.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("primary.py is written and frozen before data collection")


if __name__ == "__main__":
    main()
