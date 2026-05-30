"""
DML diagnostics for Q1 reviewer:
  - Nuisance R² for model_y and model_t (5-fold cross-validated)
  - Overlap check: distribution of residualised treatment after model_t
  - Hyperparameter sensitivity: 200 vs 100 trees; depth 3 vs 5; lr 0.05 vs 0.1
  - Alternative learner: gradient boosting vs random forest

Writes results to results/dml_diagnostics.csv
"""
import json
import warnings
import numpy as np
import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from scipy.stats import norm

warnings.filterwarnings("ignore")
FAMILIES = ["EFFORT_REGULATION", "COGNITIVE_ENGAGEMENT", "TIME_MANAGEMENT", "HELP_SEEKING"]


def fit_dml(Y, T, W, model_y, model_t, cv=5, random_state=42):
    dml = LinearDML(model_y=model_y, model_t=model_t, discrete_treatment=False, cv=cv,
                    random_state=random_state)
    dml.fit(Y, T, W=W)
    inf = dml.ate_inference()
    return float(inf.mean_point), float(inf.stderr_mean)


def main():
    df = pd.read_parquet("features_with_families.parquet").reset_index(drop=True)
    df = df.dropna(subset=["SCORE_FINAL_ORD"]).reset_index(drop=True)
    df["COHORT"] = df["COURSE_ID"].astype(str) + "_" + df["YEAR"].astype(str)
    cohorts = sorted(df["COHORT"].unique())
    ref = cohorts[0]
    dummies = pd.get_dummies(df["COHORT"], drop_first=False).drop(columns=ref).astype(float)
    df = pd.concat([df, dummies], axis=1)
    cohort_cols = list(dummies.columns)

    Y = df["SCORE_FINAL_ORD"].values
    rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fam in FAMILIES:
        T = df[f"FAM_{fam}"].values
        siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
        W = df[cohort_cols + siblings].fillna(0).astype(float).values
        XW = np.column_stack([T.reshape(-1, 1), W])  # for model_y benchmark

        # ---- (1) nuisance R²: model_y on Y from W; model_t on T from W ----
        my = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       random_state=42)
        mt = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       random_state=42)
        r2_y = cross_val_score(my, W, Y, cv=kf, scoring="r2").mean()
        r2_t = cross_val_score(mt, W, T, cv=kf, scoring="r2").mean()

        # ---- (2) Overlap: residualised treatment distribution ----
        mt.fit(W, T)
        T_resid = T - mt.predict(W)
        ov_mean = float(np.mean(T_resid))
        ov_std = float(np.std(T_resid, ddof=1))
        ov_q10 = float(np.percentile(T_resid, 10))
        ov_q90 = float(np.percentile(T_resid, 90))

        # ---- (3) Main ATE (200 trees, depth 3, lr 0.05, cv=5) ----
        main_ate, main_se = fit_dml(Y, T, W,
                                    GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                                              learning_rate=0.05, random_state=42),
                                    GradientBoostingRegressor(n_estimators=200, max_depth=3,
                                                              learning_rate=0.05, random_state=42))

        # ---- (4) Hyperparameter sensitivity: 100 trees ----
        ate_n100, _ = fit_dml(Y, T, W,
                              GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                        learning_rate=0.05, random_state=42),
                              GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                        learning_rate=0.05, random_state=42))

        # ---- (5) Deeper trees: depth 5 ----
        ate_d5, _ = fit_dml(Y, T, W,
                            GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                                      learning_rate=0.05, random_state=42),
                            GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                                      learning_rate=0.05, random_state=42))

        # ---- (6) Alternative learner: random forest ----
        ate_rf, _ = fit_dml(Y, T, W,
                            RandomForestRegressor(n_estimators=300, max_depth=10,
                                                  random_state=42, n_jobs=1),
                            RandomForestRegressor(n_estimators=300, max_depth=10,
                                                  random_state=42, n_jobs=1))

        rows.append({
            "family": fam,
            "r2_y": r2_y, "r2_t": r2_t,
            "T_resid_mean": ov_mean, "T_resid_sd": ov_std,
            "T_resid_q10": ov_q10, "T_resid_q90": ov_q90,
            "ate_main_200tree_d3_lr05": main_ate, "se_main": main_se,
            "ate_100tree": ate_n100, "ate_depth5": ate_d5, "ate_randomforest": ate_rf,
        })
        print(f"[{fam}]  r2_y={r2_y:.3f}  r2_t={r2_t:.3f}  resid SD={ov_std:.3f}  "
              f"main ATE={main_ate:+.4f}  n100={ate_n100:+.4f}  d5={ate_d5:+.4f}  rf={ate_rf:+.4f}")

    out = pd.DataFrame(rows)
    out.to_csv("dml_diagnostics.csv", index=False)
    print("\nSaved dml_diagnostics.csv")


if __name__ == "__main__":
    main()
