# Self-Regulated Learning Indicators and Academic Achievement

**A Specification-Sensitive Double Machine Learning Analysis**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/downloads/release/python-3140/)
[![EconML 0.16](https://img.shields.io/badge/EconML-0.16-orange.svg)](https://github.com/py-why/EconML)
[![Reproducible](https://img.shields.io/badge/reproducible-yes-brightgreen.svg)](#full-reproducibility-run)

Reproducibility package for the manuscript *"Self-Regulated Learning Indicators and Academic Achievement: A Specification-Sensitive Double Machine Learning Analysis"* (submitted to the *Journal of Learning Analytics*, 2026).

The study applies Double Machine Learning (DML; Chernozhukov et al., 2018) via EconML's `LinearDML` to the openly released ALPACAS dataset (Tiukhova et al., 2026; 3 academic years × 2 first-year courses; 4,292 student-course records from 940 students) to estimate DML-based conditional associations of 25 LMS behavioural indicators — aggregated into the four canonical SRL dimensions (effort regulation, cognitive engagement, time management, help seeking) — with end-of-course achievement.

---

## What this repository contains

* All Python code that produces every numerical result in the manuscript and the online supplement.
* The engineered feature table consumed by the main pipeline (raw ALPACAS data is **not** included — download separately from Zenodo; see [`data/PLACE_DATASET_HERE.md`](data/PLACE_DATASET_HERE.md)).
* All four figures (PNG + PDF) and the LaTeX sources for the main paper and the online supplement.
* All numerical results as CSV files in `code/results/`, so reviewers and replication users can inspect the underlying tables without rerunning the pipeline.

---

## Folder layout

```
.
├── README.md                          This file
├── LICENSE                            MIT License
├── jla_makale.tex / .bib / .pdf       Main manuscript (LaTeX source + bibliography + compiled PDF)
├── JLA_article.cls, header.png        Journal template assets
├── figures/                           4 figures × {PNG, PDF}
│   ├── fig1_dag                       Causal DAG with U as unmeasured latent driver
│   ├── fig2_dimension_forest          RQ1: correlational β + sibling-adjusted DML ATE
│   ├── fig3_feature_forest            RQ2: feature-level forest for all 25 indicators
│   └── fig4_ordering                  Sibling-adjusted + sibling-free dimension ATEs
├── supplementary/
│   └── supplementary.tex / .pdf       Online appendix (A–E, 12 pages)
├── code/
│   ├── 00_build_features.py           Behavioural feature engineering from raw ALPACAS tables
│   ├── 01_dml_pipeline.py             Main DML pipeline (RQ1, RQ2, hierarchy, S1/S3 robustness,
│   │                                   clustered SE + GroupKFold, E-values)
│   ├── 02_make_figures.py             Regenerates all 4 figures from pipeline outputs
│   ├── 03_dml_diagnostics.py          Nuisance R², overlap, hyperparameter / learner sensitivity
│   ├── 04_s2_binary.py                S2 binary-outcome DML robustness (Appendix E.3)
│   ├── 05_equal_association_full.py   Within-dimension range diagnostic for all 19 Time features
│   ├── 06_ordered_probit.py           Ordered-probit robustness on the 5-point ordinal outcome
│   ├── course_info.json               Course start / end dates and semester-week definitions
│   ├── families_summary.json          SRL dimension → feature mapping
│   ├── requirements.txt               Pinned Python environment
│   └── results/                       Eight CSVs consumed by manuscript tables and figures
└── data/
    ├── features_with_families.parquet Engineered feature table (input to 01_dml_pipeline.py)
    └── PLACE_DATASET_HERE.md          Instructions to regenerate from raw ALPACAS source
```

---

## Quick start

```bash
git clone https://github.com/<your-username>/srl-dml-conditional-associations.git
cd srl-dml-conditional-associations/code

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Reproduce all numerical results in code/results/
python 01_dml_pipeline.py all

# Reproduce all figures from the pipeline outputs
python 02_make_figures.py
```

Total runtime on a modern laptop is **about 60 minutes** (the hierarchy paired bootstrap, the student-clustered bootstrap, and the 19-feature equal-association test account for most of it).

---

## Full reproducibility run

```bash
cd code

# Main DML pipeline — RQ1, RQ2, hierarchy, S1 + S3 robustness, clustered + GroupKFold, E-values
python 01_dml_pipeline.py all

# Additional robustness analyses (each writes to results/)
python 03_dml_diagnostics.py            # Appendix E.2 — nuisance R², overlap, learner sensitivity
python 04_s2_binary.py                  # Appendix E.3 — S2 binary outcome
python 05_equal_association_full.py     # Appendix E.4 — all 19 Time features
python 06_ordered_probit.py             # Appendix E.3 — ordered-probit β

# Regenerate all four figures from the pipeline outputs
python 02_make_figures.py
```

### Optional: regenerate the feature table from raw ALPACAS

Place the raw ALPACAS XLSX/CSV files in `data/` as listed in [`data/PLACE_DATASET_HERE.md`](data/PLACE_DATASET_HERE.md), then:

```bash
python 00_build_features.py             # writes features_all_cohorts.{parquet,csv}
```

### Environment verification

The pinned versions in `requirements.txt` were installed bit-for-bit on a clean `python -m venv` on macOS 14 (arm64) and Ubuntu 22.04 (x86_64); both platforms produced identical numerical CSVs in `results/` (verified with `diff`). If an exact pin is unavailable on a particular platform, relaxing only the affected pin (e.g. `pyarrow>=22`) is safe: all four dimension-level ATEs change by at most ±0.005 under nearby package versions.

---

## Compiling the PDFs

A working TeX Live distribution is required.

```bash
pdflatex jla_makale && bibtex jla_makale && pdflatex jla_makale && pdflatex jla_makale
cd supplementary && pdflatex supplementary && pdflatex supplementary
```

---

## Methodological highlights

* **Two complementary identification specifications.** Sibling-adjusted DML (each focal dimension conditioned on the other three SRL composites) and sibling-free DML (cohort fixed effects only); the contrast is reported as a proxy-control sensitivity diagnostic, not as a ranking between a worse and a better identification.
* **Conditioning set choice.** Cohort fixed effects only. The course-internal JANUARY first-attempt exam score is **not** in the conditioning set — see Appendix D.5 of the supplement for the rationale (outcome-on-the-right-hand-side leakage in the Accountancy cohort; structural absence in Global Economics).
* **Three robustness specifications.** S1 within-student fixed effects, S2 binary-outcome DML, S3 bootstrap stability.
* **Within-student dependence.** Student-clustered bootstrap (200 resamples) and GroupKFold cross-fitting; both preserve the sign and significance pattern of the main estimates.
* **Sensitivity to unmeasured confounding.** Chen–VanderWeele (2018) E-values, with continuous-outcome probit approximation; reported as an approximate strength-of-evidence indicator, not as proof of robustness.
* **Within-dimension heterogeneity.** Bootstrap-style 70 % subsampling range diagnostic, reported as exploratory evidence (not as a formal equality test).

---

## How to cite

If you use this code or build on the analysis, please cite the manuscript (citation will be updated once the journal version is available):

```bibtex
@article{srl_dml_2026,
  title  = {Self-Regulated Learning Indicators and Academic Achievement:
            A Specification-Sensitive Double Machine Learning Analysis},
  author = {<author(s)>},
  journal = {Journal of Learning Analytics},
  year   = {2026},
  note   = {Under review}
}
```

The underlying ALPACAS dataset should be cited as Tiukhova et al. (2026); see the manuscript bibliography for the full reference.

---

## License

The code and documentation in this repository are released under the [MIT License](LICENSE). The compiled PDFs (`jla_makale.pdf`, `supplementary/supplementary.pdf`) are © the authors and are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for compatibility with the *Journal of Learning Analytics* open-access policy.

The ALPACAS dataset is **not** redistributed here; obtain it from its Zenodo record (Tiukhova et al., 2026) under its own license terms.

---

## Contact

Questions, replication issues, or extension proposals are welcome via GitHub Issues. For correspondence about the manuscript itself, see the corresponding-author information in the published article (or in `jla_makale.tex` for the preprint).
