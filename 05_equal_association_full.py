"""
Equal-association bootstrap range test using ALL features in each dimension
(no focal subset). For each iteration, resample 70% of records, refit DML
for every feature in the dimension, take max-min of the resulting ATE list.

Outputs:
  results/equal_association_full.csv with bootstrap median range,
  95% empirical interval, and reject flag (reject if interval excludes 0).
"""
import json
import warnings
import numpy as np
import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")

FAMILIES_4 = {
    "EFFORT_REGULATION": [
        "TOTAL NUMBER OF SESSIONS", "TOTAL SESSIONS DURATION",
    ],
    "COGNITIVE_ENGAGEMENT": [
        "MEDIAN SESSION DURATION", "MEDIAN NUMBER OF ACTIONS PER SESSION",
    ],
    "TIME_MANAGEMENT": [
        "PROPORTION OF ACTIVE WEEKS", "PROPORTION OF ACTIVE DAYS",
        "MEDIAN NUMBER OF ACTIVE DAYS PER WEEK", "MEDIAN DIFF. BETWEEN ACTIVE DAYS",
        "PROPORTION OF ACTIVE DAYS: COURSE MATERIAL",
        "PROPORTION OF ACTIVE WEEKS: COURSE MATERIAL",
        "CONSTANCY_CLICKS", "CONSTANCY_SESSION_LENGTH",
        "PROPORTION OF WEEKS WITH FIRST-DAY ACTIVITY",
        "PROPORTION OF FIRST-DAY-OF-WEEK ACTIVITY",
        "CONSTANCY_CLICKS_COURSE_LECTURE_DAILY",
        "CONSTANCY_CLICKS_COURSE_LECTURE_WEEKLY",
        "UNIFORMITY_SESSIONS", "BINGEING_SESSIONS", "REGULARITY_SESSIONS",
        "PROPORTION OF ACTIVE DAYS: COURSE MAIN PAGE",
        "PROPORTION OF ACTIVE WEEKS: COURSE MAIN PAGE",
        "CONSTANCY OF CLICKS: COURSE MAIN PAGE DAILY",
        "CONSTANCY OF CLICKS: COURSE MAIN PAGE WEEKLY",
    ],
    "HELP_SEEKING": [
        "PROPORTION OF POSTS READ", "TOTAL NUMBER OF CREATED POSTS",
    ],
}
INVERTED = {"BINGEING_SESSIONS", "MEDIAN DIFF. BETWEEN ACTIVE DAYS"}
N_BOOT = 100
FRAC = 0.7


def fit_dml(Y, T, W, random_state=42):
    my = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05,
                                   random_state=random_state)
    mt = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05,
                                   random_state=random_state)
    dml = LinearDML(model_y=my, model_t=mt, discrete_treatment=False, cv=3,
                    random_state=random_state)
    dml.fit(Y, T, W=W)
    return float(dml.ate_inference().mean_point)


def main():
    df = pd.read_parquet("features_with_families.parquet").reset_index(drop=True)
    df = df.dropna(subset=["SCORE_FINAL_ORD"]).reset_index(drop=True)
    df["COHORT"] = df["COURSE_ID"].astype(str) + "_" + df["YEAR"].astype(str)
    cohorts = sorted(df["COHORT"].unique())
    ref = cohorts[0]
    dummies = pd.get_dummies(df["COHORT"], drop_first=False).drop(columns=ref).astype(float)
    df = pd.concat([df, dummies], axis=1)
    cohort_cols = list(dummies.columns)

    # within-cohort z-score
    cohort_key = df["COHORT"]
    for fam, feats in FAMILIES_4.items():
        for f in feats:
            if f not in df.columns:
                continue
            col = df[f].astype(float).copy()
            if f in INVERTED:
                col = -col
            mu = col.groupby(cohort_key).transform("mean")
            sd = col.groupby(cohort_key).transform("std").replace(0, 1)
            df[f + "_Z"] = (col - mu) / sd

    Y_full = df["SCORE_FINAL_ORD"].values
    n = len(df)
    rng = np.random.default_rng(7)

    rows = []
    for fam, feats in FAMILIES_4.items():
        valid = [f for f in feats if f in df.columns]
        n_feats = len(valid)
        print(f"\n[{fam}] {n_feats} features, {N_BOOT} bootstrap iterations...")
        ranges = []
        for b in range(N_BOOT):
            idx = rng.choice(n, size=int(n * FRAC), replace=False)
            ates = []
            for feat in valid:
                T = df[feat + "_Z"].fillna(0).values[idx]
                # condition on other within-family features + other-family composites
                siblings_within = [c + "_Z" for c in valid if c != feat]
                siblings_other = [f"FAM_{ff}" for ff in FAMILIES_4 if ff != fam]
                W = df.iloc[idx][cohort_cols + siblings_within + siblings_other].fillna(0).astype(float).values
                try:
                    ate = fit_dml(Y_full[idx], T, W, random_state=b)
                    ates.append(ate)
                except Exception:
                    continue
            if len(ates) >= 2:
                ranges.append(max(ates) - min(ates))
            if (b + 1) % 20 == 0:
                print(f"  iter {b+1}/{N_BOOT}")

        ranges = np.array(ranges)
        med_r = float(np.median(ranges))
        lo, hi = float(np.percentile(ranges, 2.5)), float(np.percentile(ranges, 97.5))
        reject = lo > 0
        rows.append({"family": fam, "n_features": n_feats,
                     "median_range": med_r, "ci_low": lo, "ci_high": hi,
                     "reject_equal_assoc": reject})
        print(f"  [{fam}] median range = {med_r:.3f}  95% CI = [{lo:.3f}, {hi:.3f}]  "
              f"reject = {reject}")

    out = pd.DataFrame(rows)
    out.to_csv("equal_association_full.csv", index=False)
    print("\nSaved equal_association_full.csv")


if __name__ == "__main__":
    main()
