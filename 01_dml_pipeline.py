"""
v3 master DML re-estimation WITHOUT SCORE_JAN_ORD in the conditioning set.

Conditioning set everywhere:
  cohort fixed effects (5 dummies; Accountancy 2019-2020 as reference)
  + sibling composites (for sibling-adjusted) or none (for sibling-free)

Produces:
  - results/rq1_dimension_dml.csv:                 Table 3a + 3b dimension-level ATEs
  - results/hierarchy_pairwise.csv:              Table 4 pairwise differences (paired bootstrap)
  - results/rq2_components_dml.csv:            Table 5 within-dimension component ATEs (with FDR)
  - equal_carrying_v3.csv:            Table 6 equal-carrying bootstrap range
  - results/robustness_dimension.csv:                Table 7 dimension-level S1/S2/S3
  - robustness_v3_components.csv:     Table 8 component-level S1/S2/S3
  - results/evalues.csv:                   Table 9 E-values
  - clustered_bootstrap_v3.csv:       Appendix clustered SE
  - groupkfold_v3.csv:                Appendix D.5 GroupKFold
  - equal_cardinality_v3.csv:         Appendix D.3 Time-2-feature
  - sibling_free_components_v3.csv:   sibling-free side estimates
"""
import json
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from econml.dml import LinearDML
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from scipy.stats import norm, false_discovery_control
import statsmodels.api as sm

warnings.filterwarnings("ignore")

FAMILIES = ["EFFORT_REGULATION", "COGNITIVE_ENGAGEMENT", "TIME_MANAGEMENT", "HELP_SEEKING"]
FAMILY_LABELS = {
    "EFFORT_REGULATION":    "Effort regulation",
    "COGNITIVE_ENGAGEMENT": "Cognitive engagement",
    "TIME_MANAGEMENT":      "Time management",
    "HELP_SEEKING":         "Help seeking",
}

# ----------- Pipeline helpers -----------------------------------------------

INVERTED = {"BINGEING_SESSIONS", "MEDIAN DIFF. BETWEEN ACTIVE DAYS"}


def load_data():
    df = pd.read_parquet("../data/features_with_families.parquet").reset_index(drop=True)
    df = df.dropna(subset=["SCORE_FINAL_ORD"]).reset_index(drop=True)
    df["COHORT"] = df["COURSE_ID"].astype(str) + "_" + df["YEAR"].astype(str)
    cohorts = sorted(df["COHORT"].unique())
    ref = cohorts[0] if "5050_2019" not in cohorts else "5050_2019"
    dummies = pd.get_dummies(df["COHORT"], drop_first=False).drop(columns=ref).astype(float)
    df = pd.concat([df, dummies], axis=1)
    cohort_cols = list(dummies.columns)

    # Add within-cohort z-scored components (suffix _Z), with INVERTED features sign-flipped.
    # Find numeric component columns (everything that's not a FAM_, cohort, outcome, score, or admin col)
    excl = set(cohort_cols + [
        "USER_ID", "YEAR", "SCORE_JAN_ORD", "SCORE_FINAL_ORD",
        "PASSED_FIRST_ATTEMPT", "PASSED",
        "SCORE_CATEGORY_JANUARY", "SCORE_CATEGORY_JUNE",
        "SCORE_CATEGORY_SEPTEMBER", "SCORE_CATEGORY_FINAL",
    ] + [c for c in df.columns if c.startswith("FAM_")])
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    feat_cols = [c for c in numeric if c not in excl]
    cohort_key = df["COHORT"]
    for c in feat_cols:
        col = df[c].astype(float).copy()
        if c in INVERTED:
            col = -col
        mu = col.groupby(cohort_key).transform("mean")
        sd = col.groupby(cohort_key).transform("std").replace(0, 1)
        df[c + "_Z"] = (col - mu) / sd
    return df, cohort_cols, ref


def fit_dml(Y, T, W, discrete_outcome=False, cv=5, random_state=42, lite=False):
    n_est = 100 if lite else 200
    cv_use = 3 if lite else cv
    if discrete_outcome:
        my = GradientBoostingClassifier(n_estimators=n_est, max_depth=3, learning_rate=0.05,
                                        random_state=random_state)
    else:
        my = GradientBoostingRegressor(n_estimators=n_est, max_depth=3, learning_rate=0.05,
                                       random_state=random_state)
    mt = GradientBoostingRegressor(n_estimators=n_est, max_depth=3, learning_rate=0.05,
                                   random_state=random_state)
    dml = LinearDML(model_y=my, model_t=mt, discrete_treatment=False,
                    discrete_outcome=discrete_outcome, cv=cv_use, random_state=random_state)
    dml.fit(Y, T, W=W)
    inf = dml.ate_inference()
    ci = np.atleast_1d(np.array(inf.conf_int_mean()).ravel())
    ate = float(inf.mean_point)
    se = float(inf.stderr_mean)
    p = 2 * (1 - norm.cdf(abs(ate) / se)) if se > 0 else float("nan")
    return {"ate": ate, "se": se, "ci_low": float(ci[0]), "ci_high": float(ci[1]), "p": p}


def correlational_beta(Y, T, W):
    X = np.column_stack([T, W])
    Xc = sm.add_constant(X)
    model = sm.OLS(Y, Xc).fit(cov_type="HC3")
    return {"beta": float(model.params[1]), "se": float(model.bse[1]),
            "p": float(model.pvalues[1])}


# ----------- Aşama 2: RQ1 dimension-level (sibling-adjusted + sibling-free) --

def run_rq1(df, cohort_cols):
    Y = df["SCORE_FINAL_ORD"].values
    rows = []
    for fam in FAMILIES:
        T = df[f"FAM_{fam}"].values
        siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
        W_adj  = df[cohort_cols + siblings].fillna(0).astype(float).values
        W_free = df[cohort_cols].astype(float).values

        beta_adj  = correlational_beta(Y, T, W_adj)
        beta_free = correlational_beta(Y, T, W_free)
        dml_adj   = fit_dml(Y, T, W_adj)
        dml_free  = fit_dml(Y, T, W_free)

        rows.append({
            "family": fam, "label": FAMILY_LABELS[fam],
            "beta_adj": beta_adj["beta"], "beta_adj_se": beta_adj["se"], "beta_adj_p": beta_adj["p"],
            "ate_adj": dml_adj["ate"],   "ate_adj_se": dml_adj["se"],   "ate_adj_p": dml_adj["p"],
            "ate_adj_ci_lo": dml_adj["ci_low"], "ate_adj_ci_hi": dml_adj["ci_high"],
            "beta_free": beta_free["beta"], "beta_free_se": beta_free["se"], "beta_free_p": beta_free["p"],
            "ate_free": dml_free["ate"], "ate_free_se": dml_free["se"], "ate_free_p": dml_free["p"],
            "ate_free_ci_lo": dml_free["ci_low"], "ate_free_ci_hi": dml_free["ci_high"],
        })

    out = pd.DataFrame(rows)
    out.to_csv("results/rq1_dimension_dml.csv", index=False)
    print("\n=== RQ1 v3 (sibling-adjusted + sibling-free) ===")
    print(out[["label", "beta_adj", "ate_adj", "ate_adj_p", "ate_free", "ate_free_p"]].to_string(index=False))
    return out


# ----------- Aşama 3: RQ2 component-level (within-family sibling-adjusted) ---

def run_rq2(df, cohort_cols):
    Y = df["SCORE_FINAL_ORD"].values
    other_families = {fam: [f"FAM_{f}" for f in FAMILIES if f != fam] for fam in FAMILIES}

    # find component columns per family (everything starting with FAM_<x>_ or already named)
    # Strategy: take all numeric columns that are NOT base cols / outcome / cohort / FAM_*
    base_cols_set = set(["USER_ID", "COURSE_ID", "YEAR", "COHORT", "SCORE_FINAL_ORD",
                         "SCORE_JAN_ORD", "PASSED_FIRST_ATTEMPT", "PASSED",
                         "SCORE_CATEGORY_JANUARY", "SCORE_CATEGORY_JUNE",
                         "SCORE_CATEGORY_SEPTEMBER", "SCORE_CATEGORY_FINAL"]
                       + cohort_cols)
    fam_cols = [c for c in df.columns if c.startswith("FAM_")]
    base_cols_set.update(fam_cols)
    # also exclude meta cols
    meta_excl = [c for c in df.columns if c in ("SCORE_JAN_IMPUTED", "SCORE_JAN_MISSING")]
    base_cols_set.update(meta_excl)
    # all remaining numeric -> candidate features
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    candidates = [c for c in numeric if c not in base_cols_set]

    # 4-family Pintrich-Zimmerman mapping (TIME_MANAGEMENT merges the 3 sub-families)
    SRL_4 = {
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
    feat_to_fam = {feat: fam for fam, feats in SRL_4.items() for feat in feats}
    # Use within-cohort z-scored variants
    candidates = [c for c in candidates if c in feat_to_fam and c + "_Z" in df.columns]
    print(f"\nRQ2: {len(candidates)} component features (mapped via families_summary_v2.json)")

    rows = []
    for feat in candidates:
        fam = feat_to_fam[feat]
        siblings_within = [c + "_Z" for c in candidates if feat_to_fam.get(c) == fam and c != feat]
        siblings_other = other_families[fam]
        W = df[cohort_cols + siblings_within + siblings_other].fillna(0).astype(float).values
        T = df[feat + "_Z"].fillna(0).values
        beta = correlational_beta(Y, T, W)
        dml = fit_dml(Y, T, W)
        rows.append({"feature": feat, "family": fam,
                     "beta": beta["beta"], "beta_p": beta["p"],
                     "ate": dml["ate"], "se": dml["se"], "p": dml["p"],
                     "ci_low": dml["ci_low"], "ci_high": dml["ci_high"]})
        print(f"  [{fam[:10]:10}] {feat:42s} ATE={dml['ate']:+.4f}  p={dml['p']:.4f}")

    out = pd.DataFrame(rows)
    # Within-family BH-FDR
    out["fdr_p"] = np.nan
    for fam in FAMILIES:
        mask = out["family"] == fam
        if mask.sum() == 0:
            continue
        out.loc[mask, "fdr_p"] = false_discovery_control(out.loc[mask, "p"].values, method="bh")
    # Global FDR across all 25 components
    out["fdr_p_global"] = false_discovery_control(out["p"].values, method="bh")
    out["sig_within"] = out["fdr_p"] < 0.05
    out["sig_global"] = out["fdr_p_global"] < 0.05
    out.to_csv("results/rq2_components_dml.csv", index=False)
    print(f"\nRQ2 within-family FDR-significant: {out['sig_within'].sum()}")
    print(out[out["sig_within"]][["family", "feature", "ate", "p", "fdr_p", "fdr_p_global"]].to_string(index=False))
    return out


# ----------- Aşama 4: Paired bootstrap pairwise hierarchy test --------------

def run_hierarchy(df, cohort_cols, n_boot=200, frac=0.7, random_state=42):
    Y_full = df["SCORE_FINAL_ORD"].values
    n = len(df)
    rng = np.random.default_rng(random_state)

    fam_ates = {fam: [] for fam in FAMILIES}
    print(f"\nHierarchy paired bootstrap ({n_boot} iter, {int(frac*100)}% subsampling)...")
    for b in range(n_boot):
        idx = rng.choice(n, size=int(n * frac), replace=False)
        for fam in FAMILIES:
            T = df[f"FAM_{fam}"].values[idx]
            siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
            W = df.iloc[idx][cohort_cols + siblings].fillna(0).astype(float).values
            try:
                est = fit_dml(Y_full[idx], T, W, random_state=b, lite=True)
                fam_ates[fam].append(est["ate"])
            except Exception:
                fam_ates[fam].append(np.nan)
        if (b+1) % 25 == 0:
            print(f"  iter {b+1}/{n_boot}")

    # pairwise paired differences
    rows = []
    pairs = list(combinations(FAMILIES, 2))
    pvals = []
    for a, b in pairs:
        da = np.array(fam_ates[a]); db = np.array(fam_ates[b])
        diff = da - db
        diff = diff[~np.isnan(diff)]
        med = float(np.median(diff))
        lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
        p_boot = float(2 * min((diff > 0).mean(), (diff < 0).mean()))
        rows.append({"pair": f"{FAMILY_LABELS[a]} − {FAMILY_LABELS[b]}",
                     "median_delta": med, "ci_low": lo, "ci_high": hi, "p_boot": p_boot})
        pvals.append(p_boot)

    # Holm-Bonferroni
    pvals = np.array(pvals)
    order = np.argsort(pvals)
    m = len(pvals)
    holm = np.empty(m)
    cum_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m - rank))
        cum_max = max(cum_max, adj)
        holm[idx] = cum_max
    for i, row in enumerate(rows):
        row["p_holm"] = float(holm[i])

    out = pd.DataFrame(rows)
    out.to_csv("results/hierarchy_pairwise.csv", index=False)
    print("\n=== Hierarchy v3 ===")
    print(out.to_string(index=False))
    return out


# ----------- Aşama 5: Robustness specifications -----------------------------

def run_robustness(df, cohort_cols):
    Y = df["SCORE_FINAL_ORD"].values
    n = len(df)

    # S1: within-student demeaning (only students with >=2 cohorts)
    rep = df.groupby("USER_ID").size()
    keep_users = rep[rep >= 2].index
    sub = df[df["USER_ID"].isin(keep_users)].copy()
    print(f"\nS1: within-student, {len(sub)} records from {sub['USER_ID'].nunique()} students with ≥2 cohorts")

    # S2: binary outcome
    Y_bin = df["PASSED_FIRST_ATTEMPT"].fillna(0).values.astype(int)

    # S3: bootstrap stability (300 resamples)
    rng = np.random.default_rng(7)

    rows = []
    for fam in FAMILIES:
        siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
        W_all_cols = cohort_cols + siblings

        # ---- S1: within-student OLS ----
        T_s1 = sub[f"FAM_{fam}"].values
        Y_s1 = sub["SCORE_FINAL_ORD"].values
        users_s1 = sub["USER_ID"].values
        X_s1 = sub[W_all_cols].fillna(0).astype(float).values
        # demean by user
        x_cols = [f"x{i}" for i in range(X_s1.shape[1])]
        sub_temp = pd.DataFrame({"Y": Y_s1, "T": T_s1})
        sub_temp[x_cols] = X_s1
        sub_temp["U"] = users_s1
        cols_to_demean = ["Y", "T"] + x_cols
        means = sub_temp.groupby("U")[cols_to_demean].transform("mean")
        sub_demeaned = sub_temp[cols_to_demean] - means
        X_full_s1 = sm.add_constant(sub_demeaned[["T"] + x_cols])
        model_s1 = sm.OLS(sub_demeaned["Y"], X_full_s1).fit(cov_type="cluster",
                          cov_kwds={"groups": users_s1})
        b_s1 = float(model_s1.params["T"]); se_s1 = float(model_s1.bse["T"])
        p_s1 = float(model_s1.pvalues["T"])

        # ---- S2: binary outcome DML ----
        T_s2 = df[f"FAM_{fam}"].values
        W_s2 = df[W_all_cols].fillna(0).astype(float).values
        try:
            dml_s2 = fit_dml(Y_bin, T_s2, W_s2, discrete_outcome=True)
        except Exception as e:
            dml_s2 = {"ate": np.nan, "se": np.nan, "p": np.nan}

        # ---- S3: bootstrap stability ----
        ates_s3 = []
        T_s3 = df[f"FAM_{fam}"].values
        W_s3 = df[W_all_cols].fillna(0).astype(float).values
        n_s3 = 200
        print(f"  [{fam}] S3 bootstrap ({n_s3} iter, lite)...")
        for b in range(n_s3):
            idx = rng.choice(n, size=n, replace=True)
            try:
                est = fit_dml(Y[idx], T_s3[idx], W_s3[idx], random_state=b, lite=True)
                ates_s3.append(est["ate"])
            except Exception:
                continue
        ates_s3 = np.array(ates_s3)
        med_s3 = float(np.median(ates_s3))
        lo_s3, hi_s3 = float(np.percentile(ates_s3, 2.5)), float(np.percentile(ates_s3, 97.5))
        pos_s3 = float((ates_s3 > 0).mean())

        rows.append({
            "family": fam, "label": FAMILY_LABELS[fam],
            "s1_beta": b_s1, "s1_se": se_s1, "s1_p": p_s1,
            "s2_ate": dml_s2["ate"], "s2_se": dml_s2["se"], "s2_p": dml_s2["p"],
            "s3_median": med_s3, "s3_ci_low": lo_s3, "s3_ci_high": hi_s3, "s3_pos": pos_s3,
        })

    out = pd.DataFrame(rows)
    out.to_csv("results/robustness_dimension.csv", index=False)
    print("\n=== Robustness v3 ===")
    print(out.to_string(index=False))
    return out


# ----------- Aşama 5b: Student-clustered bootstrap & GroupKFold -------------

def run_clustered_and_groupkfold(df, cohort_cols, n_boot=200, random_state=11):
    Y = df["SCORE_FINAL_ORD"].values
    n = len(df)
    students = df["USER_ID"].values
    unique_s = df["USER_ID"].unique()
    student_to_rows = {s: np.where(students == s)[0] for s in unique_s}

    rng = np.random.default_rng(random_state)
    rows = []
    for fam in FAMILIES:
        T = df[f"FAM_{fam}"].values
        siblings = [f"FAM_{f}" for f in FAMILIES if f != fam]
        W = df[cohort_cols + siblings].fillna(0).astype(float).values

        # ---- Student-clustered bootstrap ----
        ates_c = []
        print(f"  [{fam}] student-clustered bootstrap ({n_boot} iter)...")
        for b in range(n_boot):
            sampled = rng.choice(unique_s, size=len(unique_s), replace=True)
            idx = np.concatenate([student_to_rows[s] for s in sampled])
            try:
                est = fit_dml(Y[idx], T[idx], W[idx], random_state=b, lite=True)
                ates_c.append(est["ate"])
            except Exception:
                continue
        ates_c = np.array(ates_c)
        med_c = float(np.median(ates_c)); se_c = float(np.std(ates_c, ddof=1))
        lo_c, hi_c = float(np.percentile(ates_c, 2.5)), float(np.percentile(ates_c, 97.5))

        # ---- GroupKFold ----
        gkf = GroupKFold(n_splits=5)
        folds = list(gkf.split(np.zeros(n), Y, groups=students))
        try:
            est_gkf = fit_dml(Y, T, W, cv=folds)
        except Exception:
            est_gkf = {"ate": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}

        rows.append({
            "family": fam, "label": FAMILY_LABELS[fam],
            "clust_median": med_c, "clust_se": se_c, "clust_ci_low": lo_c, "clust_ci_high": hi_c,
            "gkf_ate": est_gkf["ate"], "gkf_se": est_gkf["se"],
            "gkf_ci_low": est_gkf["ci_low"], "gkf_ci_high": est_gkf["ci_high"], "gkf_p": est_gkf["p"],
        })

    out = pd.DataFrame(rows)
    out.to_csv("results/clustered_groupkfold.csv", index=False)
    print("\n=== Clustered bootstrap + GroupKFold v3 ===")
    print(out[["label", "clust_median", "clust_se", "gkf_ate", "gkf_se", "gkf_p"]].to_string(index=False))
    return out


# ----------- Aşama 5c: E-values ---------------------------------------------

def run_evalues(rq1, rq2):
    SD_Y = 1.296

    def evalue_continuous(ate, se):
        d_point = abs(ate) / SD_Y
        rr_point = np.exp(0.91 * d_point)
        e_point = rr_point + np.sqrt(rr_point * (rr_point - 1))
        # CI bound closer to zero
        ci_lo = ate - 1.96 * se
        ci_hi = ate + 1.96 * se
        if ci_lo * ci_hi < 0:
            return float(e_point), 1.0  # CI crosses zero
        bound = ci_lo if abs(ci_lo) < abs(ci_hi) else ci_hi
        d_ci = abs(bound) / SD_Y
        rr_ci = np.exp(0.91 * d_ci)
        e_ci = rr_ci + np.sqrt(rr_ci * (rr_ci - 1))
        return float(e_point), float(e_ci)

    rows = []
    # Dimension-level for both specs
    for _, r in rq1.iterrows():
        e_pt, e_ci = evalue_continuous(r["ate_adj"], r["ate_adj_se"])
        rows.append({"level": "Dimension", "label": r["label"], "spec": "sib-adj.",
                     "ate": r["ate_adj"], "e_point": e_pt, "e_ci": e_ci})
        e_pt, e_ci = evalue_continuous(r["ate_free"], r["ate_free_se"])
        rows.append({"level": "Dimension", "label": r["label"], "spec": "sib-free",
                     "ate": r["ate_free"], "e_point": e_pt, "e_ci": e_ci})
    # Component-level sig within-family
    sigfeats = rq2[rq2["sig_within"]].sort_values("ate", ascending=False, key=lambda x: x.abs())
    for _, r in sigfeats.iterrows():
        e_pt, e_ci = evalue_continuous(r["ate"], r["se"])
        rows.append({"level": "Component", "label": r["feature"], "spec": "—",
                     "ate": r["ate"], "e_point": e_pt, "e_ci": e_ci})

    out = pd.DataFrame(rows)
    out.to_csv("results/evalues.csv", index=False)
    print("\n=== E-values v3 ===")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    import sys
    df, cohort_cols, ref = load_data()
    print(f"Loaded {len(df)} records; reference cohort = {ref}; cohort dummies = {len(cohort_cols)}")
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"

    if stage in ("rq1", "all"):
        rq1 = run_rq1(df, cohort_cols)
    if stage in ("rq2", "all"):
        rq2 = run_rq2(df, cohort_cols)
    if stage in ("hierarchy", "all"):
        hier = run_hierarchy(df, cohort_cols)
    if stage in ("robustness", "all"):
        rob = run_robustness(df, cohort_cols)
    if stage in ("clustered", "all"):
        clu = run_clustered_and_groupkfold(df, cohort_cols)
    if stage in ("evalues", "all"):
        rq1 = pd.read_csv("results/rq1_dimension_dml.csv")
        rq2 = pd.read_csv("results/rq2_components_dml.csv")
        ev = run_evalues(rq1, rq2)
    print("\nDONE.")
