"""
S2 — Binary outcome DML (corrected).

Strategy: use PASSED_FIRST_ATTEMPT (0/1) as outcome but with a continuous
regression model_y (GradientBoostingRegressor predicting the probability),
which is the standard way to run LinearDML on a binary outcome and avoids
the classifier <-> LinearDML interface issues that caused NaNs in the
earlier run. ATE is the change in pass probability per 1-SD treatment.

Outputs:
  results/s2_binary_outcome.csv : dimension-level ATEs on probability scale
"""
import json
import warnings

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import GradientBoostingRegressor
from scipy.stats import norm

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
    df = df.dropna(subset=["SCORE_FINAL_ORD", "PASSED_FIRST_ATTEMPT"]).reset_index(drop=True)
    df["COHORT"] = df["COURSE_ID"].astype(str) + "_" + df["YEAR"].astype(str)
    cohorts = sorted(df["COHORT"].unique())
    ref = cohorts[0]
    dummies = pd.get_dummies(df["COHORT"], drop_first=False).drop(columns=ref).astype(float)
    df = pd.concat([df, dummies], axis=1)
    cohort_cols = list(dummies.columns)

    Y_bin = df["PASSED_FIRST_ATTEMPT"].astype(float).values
    print(f"n = {len(df)}; outcome mean (pass rate) = {Y_bin.mean():.3f}")

    rows = []
    for fam in FAMILIES:
        T = df[f"FAM_{fam}"].values
        siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
        W = df[cohort_cols + siblings].fillna(0).astype(float).values

        # standard regression model for the binary outcome (treat as continuous probability target)
        my = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       random_state=42)
        mt = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       random_state=42)
        dml = LinearDML(model_y=my, model_t=mt, discrete_treatment=False, cv=5, random_state=42)
        dml.fit(Y_bin, T, W=W)
        inf = dml.ate_inference()
        ci = np.atleast_1d(np.array(inf.conf_int_mean()).ravel())
        ate, se = float(inf.mean_point), float(inf.stderr_mean)
        p = 2 * (1 - norm.cdf(abs(ate) / se)) if se > 0 else float("nan")
        rows.append({"family": fam, "label": LABELS[fam],
                     "s2_ate": ate, "s2_se": se,
                     "s2_ci_low": float(ci[0]), "s2_ci_high": float(ci[1]), "s2_p": p})
        print(f"  [{fam:22}] ATE = {ate:+.4f}  SE = {se:.4f}  p = {p:.4f}  "
              f"95% CI = [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    out = pd.DataFrame(rows)
    out.to_csv("s2_binary_outcome_v3.csv", index=False)
    print("\nSaved s2_binary_outcome_v3.csv")


if __name__ == "__main__":
    main()
