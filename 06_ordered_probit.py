"""
Ordered-probit robustness check for the 5-point ordinal outcome.

For each SRL dimension (sibling-adjusted conditioning set), we fit an
ordered probit of SCORE_FINAL_ORD on the focal composite + cohort fixed
effects + the other three composites. We report the coefficient on the
focal composite (interpretable as a one-SD shift in the latent achievement
index), its HC robust SE, and the resulting p-value.

This is reported alongside the headline LinearDML continuous-outcome ATE,
not as a replacement for it.
"""
import warnings
import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
FAMILIES = ["EFFORT_REGULATION", "COGNITIVE_ENGAGEMENT", "TIME_MANAGEMENT", "HELP_SEEKING"]
LABELS = {
    "EFFORT_REGULATION":    "Effort regulation",
    "COGNITIVE_ENGAGEMENT": "Cognitive engagement",
    "TIME_MANAGEMENT":      "Time management",
    "HELP_SEEKING":         "Help seeking",
}


def main():
    df = pd.read_parquet("features_with_families.parquet").reset_index(drop=True)
    df = df.dropna(subset=["SCORE_FINAL_ORD"]).reset_index(drop=True)
    df["COHORT"] = df["COURSE_ID"].astype(str) + "_" + df["YEAR"].astype(str)
    cohorts = sorted(df["COHORT"].unique())
    ref = cohorts[0]
    dummies = pd.get_dummies(df["COHORT"], drop_first=False).drop(columns=ref).astype(float)
    df = pd.concat([df, dummies], axis=1)
    cohort_cols = list(dummies.columns)

    # outcome categories as int (1..5)
    Y = df["SCORE_FINAL_ORD"].astype(int).values

    rows = []
    for fam in FAMILIES:
        focal = f"FAM_{fam}"
        siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
        X = df[[focal] + cohort_cols + siblings].astype(float).copy()
        # standardise focal so coefficient is per-SD
        sd_focal = X[focal].std()
        if sd_focal > 0:
            X[focal] = (X[focal] - X[focal].mean()) / sd_focal

        try:
            mod = OrderedModel(Y, X, distr="probit").fit(method="bfgs", disp=False, maxiter=200)
            beta = float(mod.params[focal])
            se = float(mod.bse[focal])
            p = float(mod.pvalues[focal])
            print(f"[{fam:22}] ordered-probit β = {beta:+.4f}  SE = {se:.4f}  p = {p:.4g}")
        except Exception as e:
            print(f"[{fam}] FAILED: {e}")
            beta, se, p = float("nan"), float("nan"), float("nan")

        rows.append({"family": fam, "label": LABELS[fam],
                     "oprobit_beta": beta, "oprobit_se": se, "oprobit_p": p})

    out = pd.DataFrame(rows)
    out.to_csv("ordered_probit_v3.csv", index=False)
    print("\nSaved ordered_probit_v3.csv")


if __name__ == "__main__":
    main()
