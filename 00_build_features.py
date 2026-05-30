"""
Tüm 6 kohort (3 yıl × 2 ders) için davranışsal öznitelikleri üretir.
Tiukhova et al. (2026, Scientific Data, doi: 10.1038/s41597-026-06821-3) data
descriptor'ında Tablo 3'te tanımlanan öznitelikleri uygular.

Çıktı: features_all_cohorts.parquet, features_all_cohorts.csv
"""
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

with open("course_info.json") as f:
    course_info = json.load(f)
with open("final_column_names.json") as f:
    rename_mapping = json.load(f)

COHORTS = []
for year in ["1819", "1920", "2021"]:
    for course_name in ["Global economics", "Accountancy"]:
        if year == "2021" and course_name == "Global economics":
            course_ids = ["Global economics 1", "Global economics 2"]
        else:
            course_ids = [course_name]
        COHORTS.append((year, course_name, course_ids))


def shannon_entropy(probs):
    p = np.asarray(probs, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def build_features_for_cohort(year, course_name, course_ids):
    info = course_info[year][course_name]
    course_start = datetime(*info["course_start"])
    course_finish = datetime(*info["course_finish"])
    semester_weeks = info["semester_weeks"]

    # ---- Load ----
    log = pd.read_csv(f"../data/{year}_log_activity.csv")
    grades = pd.read_excel(f"../data/{year}_course_participation.xlsx", engine="openpyxl")
    df_consumption = pd.read_excel(f"../data/{year}_df_consumption.xlsx", engine="openpyxl")
    df_contribution = pd.read_excel(f"../data/{year}_df_contribution.xlsx", engine="openpyxl")
    course_content = pd.read_excel(f"../data/{year}_course_content.xlsx", engine="openpyxl")

    # ---- Filter to cohort ----
    log = log[log["COURSE_ID"].isin(course_ids)].copy()
    log["TIMESTAMP"] = pd.to_datetime(log["TIMESTAMP"])
    log = log[(log["TIMESTAMP"] > course_start) & (log["TIMESTAMP"] < course_finish)]
    log["DATE"] = log["TIMESTAMP"].dt.date
    log["WEEK"] = log["TIMESTAMP"].dt.isocalendar().week.astype(int)
    log["YEAR_ISO"] = log["TIMESTAMP"].dt.isocalendar().year.astype(int)
    log["WEEK_KEY"] = "Week " + log["WEEK"].astype(str) + " of " + log["YEAR_ISO"].astype(str)
    log["DAY_OF_WEEK"] = log["TIMESTAMP"].dt.dayofweek

    cc = course_content[course_content["COURSE_ID"].isin(course_ids)].copy()
    type_map = dict(zip(cc["CONTENT_ID"].astype(int), cc["CONTENT_TYPE"]))
    log["CONTENT_TYPE"] = log["CONTENT_ID"].map(type_map).fillna("Other")

    grades = grades[grades["COURSE_ID"].isin(course_ids)].copy()

    posts = df_contribution[df_contribution["COURSE_ID"].isin(course_ids)].copy()
    if "DTCREATED" in posts.columns:
        posts["DTCREATED"] = pd.to_datetime(posts["DTCREATED"])
        posts = posts[(posts["DTCREATED"] >= course_start) & (posts["DTCREATED"] <= course_finish)]

    consumption = df_consumption[df_consumption["COURSE_ID"].isin(course_ids)].copy()

    # Canonical course label (collapses Global economics 1/2 in 2021)
    grades["COURSE_ID_OUT"] = course_name

    n_total_days = (course_finish - course_start).days + 1
    n_semester_weeks = len(semester_weeks)

    # ---- Session-level features ----
    sess_grp = log.groupby(["USER_ID", "SESSION_ID"])["TIMESTAMP"]
    sess_dur = (sess_grp.max() - sess_grp.min()).dt.total_seconds().reset_index(name="SESSION_DURATION")
    nz_sess = sess_dur[sess_dur["SESSION_DURATION"] > 0]

    f_sess_count = nz_sess.groupby("USER_ID").size().reset_index(name="NON_ZERO_SESSION_COUNT")
    f_total_dur = nz_sess.groupby("USER_ID")["SESSION_DURATION"].sum().reset_index(name="TOTAL_SESSION_DURATION")
    f_avg_dur = nz_sess.groupby("USER_ID")["SESSION_DURATION"].median().reset_index(name="AVERAGE_SESSION_DURATION")

    actions_per_sess = log.groupby(["USER_ID", "SESSION_ID"]).size().reset_index(name="N_ACTIONS")
    f_avg_actions = actions_per_sess.groupby("USER_ID")["N_ACTIONS"].median().reset_index(name="AVERAGE_ACTIONS_PER_SESSION")

    # ---- Active days/weeks ----
    f_active_weeks = log.groupby("USER_ID")["WEEK_KEY"].nunique().reset_index(name="N_AW")
    f_active_weeks["PROPORTION_ACTIVE_WEEKS"] = f_active_weeks["N_AW"] / n_semester_weeks
    f_active_weeks = f_active_weeks[["USER_ID", "PROPORTION_ACTIVE_WEEKS"]]

    f_active_days = log.groupby("USER_ID")["DATE"].nunique().reset_index(name="N_AD")
    f_active_days["ACTIVE_DAYS_PROPORTION"] = f_active_days["N_AD"] / n_total_days
    f_active_days = f_active_days[["USER_ID", "ACTIVE_DAYS_PROPORTION"]]

    days_per_week = log.groupby(["USER_ID", "WEEK_KEY"])["DATE"].nunique().reset_index()
    f_avg_days_pw = days_per_week.groupby("USER_ID")["DATE"].median().reset_index(name="AVERAGE_ACTIVE_DAYS_PER_WEEK")

    def median_diff_days(s):
        s = sorted(set(s))
        if len(s) < 2:
            return np.nan
        diffs = [(s[i + 1] - s[i]).days for i in range(len(s) - 1)]
        return float(np.median(diffs))

    f_diff = log.groupby("USER_ID")["DATE"].apply(median_diff_days).reset_index(name="AVG_TIME_DIFF_BETWEEN_ACTIVE_DAYS")

    # ---- By CONTENT_TYPE (Course Material vs Course Main Page) ----
    def _prop_active_days(sub):
        d = sub.groupby("USER_ID")["DATE"].nunique().reset_index(name="N")
        d["PROP"] = d["N"] / n_total_days
        return d[["USER_ID", "PROP"]]

    def _prop_active_weeks(sub):
        d = sub.groupby("USER_ID")["WEEK_KEY"].nunique().reset_index(name="N")
        d["PROP"] = d["N"] / n_semester_weeks
        return d[["USER_ID", "PROP"]]

    log_main = log[log["CONTENT_TYPE"] == "Course Main Page"]
    log_material = log[log["CONTENT_TYPE"] == "Course Material"]

    f_main_days = _prop_active_days(log_main).rename(columns={"PROP": "ACTIVE_DAYS_PROPORTION_COURSE_MAIN_PAGE"})
    f_lec_days = _prop_active_days(log_material).rename(columns={"PROP": "ACTIVE_DAYS_PROPORTION_COURSE_LECTURE"})
    f_main_weeks = _prop_active_weeks(log_main).rename(columns={"PROP": "PROPORTION_ACTIVE_WEEKS_COURSE_MAIN"})
    f_lec_weeks = _prop_active_weeks(log_material).rename(columns={"PROP": "PROPORTION_ACTIVE_WEEKS_COURSE_LECTURE"})

    # ---- Forum: posts read & posts created ----
    f_posts_created = posts.groupby("USER_ID").size().reset_index(name="POSTS_CREATED")

    # NUM_READ_POSTS toplamı / forumdaki toplam post sayısı
    total_posts = posts["POST_ID"].nunique() if "POST_ID" in posts.columns else len(posts)
    if total_posts == 0:
        f_posts_read = pd.DataFrame({"USER_ID": [], "PROPORTION_POSTS_READ": []})
    else:
        f_posts_read = consumption.groupby("USER_ID")["NUM_READ_POSTS"].sum().reset_index()
        f_posts_read["PROPORTION_POSTS_READ"] = f_posts_read["NUM_READ_POSTS"] / total_posts
        f_posts_read = f_posts_read[["USER_ID", "PROPORTION_POSTS_READ"]]

    # ---- Constancy (entropy) features ----
    # PDF tanımı: Constancy of clicks = entropy over (actions per session / total actions)
    def constancy_clicks(sub):
        rows = []
        for uid, g in sub.groupby("USER_ID"):
            counts = g.groupby("SESSION_ID").size().values
            tot = counts.sum()
            if tot == 0:
                rows.append((uid, 0.0))
                continue
            rows.append((uid, shannon_entropy(counts / tot)))
        return pd.DataFrame(rows, columns=["USER_ID", "ENT"])

    f_const_clicks = constancy_clicks(log).rename(columns={"ENT": "ENTROPY_CLICKS"})

    # Constancy of session length: entropy over session-duration distribution per user
    def constancy_session_length(sd):
        rows = []
        for uid, g in sd.groupby("USER_ID"):
            durs = g["SESSION_DURATION"].values
            tot = durs.sum()
            if tot == 0:
                rows.append((uid, 0.0))
                continue
            rows.append((uid, shannon_entropy(durs / tot)))
        return pd.DataFrame(rows, columns=["USER_ID", "ENT"])

    f_const_sess_len = constancy_session_length(nz_sess).rename(columns={"ENT": "ENTROPY_SESSION_LENGTH"})

    # Constancy of clicks per content area, daily/weekly
    def constancy_views(sub, time_col):
        rows = []
        for uid, g in sub.groupby("USER_ID"):
            counts = g.groupby(time_col).size().values
            tot = counts.sum()
            if tot == 0:
                rows.append((uid, 0.0))
                continue
            rows.append((uid, shannon_entropy(counts / tot)))
        return pd.DataFrame(rows, columns=["USER_ID", "ENT"])

    f_main_daily = constancy_views(log_main, "DATE").rename(columns={"ENT": "ENTROPY_CLICKS_COURSE_MAIN_DAILY"})
    f_main_weekly = constancy_views(log_main, "WEEK_KEY").rename(columns={"ENT": "ENTROPY_CLICKS_COURSE_MAIN_WEEKLY"})
    f_lec_daily = constancy_views(log_material, "DATE").rename(columns={"ENT": "ENTROPY_CLICKS_COURSE_LECTURE_DAILY"})
    f_lec_weekly = constancy_views(log_material, "WEEK_KEY").rename(columns={"ENT": "ENTROPY_CLICKS_COURSE_LECTURE_WEEKLY"})

    # ---- First-day-of-week activity ----
    log_fd = log[log["DAY_OF_WEEK"] == 0]
    actions_fd = log_fd.groupby("USER_ID").size().reset_index(name="A_FD")
    actions_total = log.groupby("USER_ID").size().reset_index(name="A_TOT")
    f_prop_la_fd = actions_total.merge(actions_fd, on="USER_ID", how="left")
    f_prop_la_fd["A_FD"] = f_prop_la_fd["A_FD"].fillna(0)
    f_prop_la_fd["PROPORTION_LA_FIRST_DAY_OF_WEEK"] = f_prop_la_fd["A_FD"] / f_prop_la_fd["A_TOT"]
    f_prop_la_fd = f_prop_la_fd[["USER_ID", "PROPORTION_LA_FIRST_DAY_OF_WEEK"]]

    weeks_fd = log_fd.groupby("USER_ID")["WEEK_KEY"].nunique().reset_index(name="N_FD")
    f_prop_w_fd = weeks_fd.copy()
    f_prop_w_fd["PROPORTION_WEEKS_FIRST_DAY_ACTIVE"] = f_prop_w_fd["N_FD"] / n_semester_weeks
    f_prop_w_fd = f_prop_w_fd[["USER_ID", "PROPORTION_WEEKS_FIRST_DAY_ACTIVE"]]

    # ---- Bingeing: share in top-3 active weeks ----
    sess_per_week = log.groupby(["USER_ID", "WEEK_KEY"])["SESSION_ID"].nunique().reset_index(name="N_SESS")
    bing_rows, unif_rows = [], []
    for uid, g in sess_per_week.groupby("USER_ID"):
        n = g["N_SESS"].values
        tot = n.sum()
        if tot == 0:
            bing_rows.append((uid, 0.0))
            unif_rows.append((uid, 0.0))
            continue
        top3 = sorted(n, reverse=True)[:3]
        bing_rows.append((uid, sum(top3) / tot))
        unif_rows.append((uid, shannon_entropy(n / tot)))
    f_bing = pd.DataFrame(bing_rows, columns=["USER_ID", "LOYALTY_OVERALL"])
    f_unif = pd.DataFrame(unif_rows, columns=["USER_ID", "DIVERSITY_OVERALL"])

    # ---- Regularity: PDF says "differences in patterns by comparing Uniformity & Bingeing
    # over study weeks vs entire semester". Yaklaşım: sınav-haftalarını dışlayıp aynı iki
    # ölçüyü hesapla, sonra (uniformity_diff + (1 - bingeing_diff))/2 tarzı kompozit.
    # Çalışmaya yakınlaştırmak için: regularity = |uniformity_full - uniformity_studyweeks|
    #   küçük değer = düzenli, büyük değer = düzensiz; raporlarken işareti tersine çeviriyoruz.
    study_week_keys = set(semester_weeks)  # all semester weeks; exam_weeks dışlanmış
    log_sw = log[log["WEEK_KEY"].isin(study_week_keys)]
    sess_per_week_sw = log_sw.groupby(["USER_ID", "WEEK_KEY"])["SESSION_ID"].nunique().reset_index(name="N_SESS")
    unif_sw_rows = []
    for uid, g in sess_per_week_sw.groupby("USER_ID"):
        n = g["N_SESS"].values
        tot = n.sum()
        if tot == 0:
            unif_sw_rows.append((uid, 0.0))
            continue
        unif_sw_rows.append((uid, shannon_entropy(n / tot)))
    f_unif_sw = pd.DataFrame(unif_sw_rows, columns=["USER_ID", "UNIF_SW"])
    reg_df = f_unif.merge(f_unif_sw, on="USER_ID", how="outer").fillna(0)
    # düşük fark = yüksek düzen → REGULARITY = -|fark| (yorum: yüksek değer = düzenli)
    reg_df["REGULARITY"] = -np.abs(reg_df["DIVERSITY_OVERALL"] - reg_df["UNIF_SW"])
    f_reg = reg_df[["USER_ID", "REGULARITY"]]

    # ---- Merge ----
    base_cols = [
        "USER_ID", "COURSE_ID_OUT", "SCORE_CATEGORY_JANUARY", "SCORE_CATEGORY_JUNE",
        "SCORE_CATEGORY_SEPTEMBER", "SCORE_CATEGORY_FINAL", "PASSED_FIRST_ATTEMPT", "PASSED",
    ]
    base = grades[base_cols].rename(columns={"COURSE_ID_OUT": "COURSE_ID"})

    feats = [
        f_sess_count, f_total_dur, f_avg_dur, f_avg_actions,
        f_active_weeks, f_active_days, f_avg_days_pw, f_diff,
        f_main_days, f_lec_days, f_main_weeks, f_lec_weeks,
        f_posts_read, f_posts_created,
        f_const_clicks, f_const_sess_len,
        f_prop_w_fd, f_prop_la_fd,
        f_main_daily, f_main_weekly, f_lec_daily, f_lec_weekly,
        f_unif, f_bing, f_reg,
    ]
    out = base.copy()
    for p in feats:
        if "USER_ID" in p.columns and len(p) > 0:
            out = out.merge(p, how="left", on="USER_ID")

    out["YEAR"] = year
    return out


def main():
    all_dfs = []
    for year, course_name, course_ids in tqdm(COHORTS, desc="Cohorts"):
        df = build_features_for_cohort(year, course_name, course_ids)
        print(f"  {year}/{course_name}: {df.shape}")
        all_dfs.append(df)

    full = pd.concat(all_dfs, ignore_index=True)

    # Davranışsal sütunları 0 ile doldur (notebook'taki yaklaşım)
    base_cols = {
        "USER_ID", "COURSE_ID", "YEAR",
        "SCORE_CATEGORY_JANUARY", "SCORE_CATEGORY_JUNE", "SCORE_CATEGORY_SEPTEMBER",
        "SCORE_CATEGORY_FINAL", "PASSED_FIRST_ATTEMPT", "PASSED",
    }
    behav_cols = [c for c in full.columns if c not in base_cols]
    full[behav_cols] = full[behav_cols].fillna(0)

    # Renaming (entropy → constancy → readable)
    rename_used = {k: v for k, v in rename_mapping.items() if k in full.columns}
    full = full.rename(columns=rename_used)

    full.to_parquet("features_all_cohorts.parquet", index=False)
    full.to_csv("features_all_cohorts.csv", index=False)

    print("\nSaved features_all_cohorts.{parquet,csv}")
    print("Final shape:", full.shape)
    print("Columns:")
    for c in full.columns:
        print(f"  - {c}")


if __name__ == "__main__":
    main()
