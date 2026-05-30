# DML Pipeline for SRL Indicators and Academic Achievement

Python code that produces all numerical results and figures for a Double Machine Learning analysis of 25 LMS behavioural indicators across four self-regulated learning dimensions on the ALPACAS dataset.

## Requirements

* Python 3.14 (tested with 3.14.4)
* Packages pinned in `requirements.txt`
* The engineered feature table `features_with_families.parquet` placed one level up (`../data/`); if you only have the raw ALPACAS XLSX/CSV files, run `00_build_features.py` first.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Scripts

| Script | Purpose |
|---|---|
| `00_build_features.py` | Behavioural-feature engineering from raw ALPACAS tables (only needed if you regenerate from raw data). |
| `01_dml_pipeline.py` | Main DML pipeline — dimension-level and component-level ATEs, pairwise ordering, S1 + S3 robustness, student-clustered bootstrap, GroupKFold, E-values. |
| `02_make_figures.py` | Regenerates all four figures from `results/` outputs. |
| `03_dml_diagnostics.py` | Nuisance R², overlap, hyperparameter / alternative-learner sensitivity. |
| `04_s2_binary.py` | S2 binary-outcome DML robustness. |
| `05_equal_association_full.py` | Within-dimension range diagnostic for all 19 Time-management features. |
| `06_ordered_probit.py` | Ordered-probit robustness on the 5-point ordinal outcome. |

## Running the pipeline

```bash
# 1. Main pipeline — writes results/*.csv
python 01_dml_pipeline.py all

# 2. Additional robustness analyses
python 03_dml_diagnostics.py
python 04_s2_binary.py
python 05_equal_association_full.py
python 06_ordered_probit.py

# 3. Regenerate the figures from the pipeline outputs
python 02_make_figures.py
```

Total runtime on a modern laptop is about **60 minutes**. The hierarchy paired bootstrap, the student-clustered bootstrap, and the 19-feature equal-association test account for most of it.

## Outputs

All numerical results are written to `results/` as CSV files:

| File | Content |
|---|---|
| `rq1_dimension_dml.csv` | Dimension-level ATEs (sibling-adjusted + sibling-free) |
| `rq2_components_dml.csv` | Within-dimension component ATEs for all 25 indicators (with within-family and global FDR) |
| `hierarchy_pairwise.csv` | Pairwise paired-bootstrap differences with Holm correction |
| `robustness_dimension.csv` | Dimension-level S1 + S3 robustness |
| `clustered_groupkfold.csv` | Student-clustered SE + GroupKFold |
| `evalues.csv` | E-values (both specifications, dimension + component level) |
| `dml_diagnostics.csv` | Nuisance R², overlap, learner sensitivity |
| `s2_binary_outcome.csv` | S2 binary-outcome DML ATEs |
| `ordered_probit.csv` | Ordered-probit coefficients |

Figures are written to `../figures/` as PNG and PDF.

## Configuration files

| File | Purpose |
|---|---|
| `course_info.json` | Course start / end dates and semester-week definitions per cohort. |
| `families_summary.json` | SRL dimension → feature mapping. |
| `final_column_names.json` | Column-name normalisation between raw ALPACAS and the feature table. |
| `requirements.txt` | Pinned package versions. |

## Environment notes

Pinned versions in `requirements.txt` were installed bit-for-bit on a clean `python -m venv` on macOS 14 (arm64) and Ubuntu 22.04 (x86_64); both platforms produced identical CSVs in `results/`. If an exact pin is unavailable on your platform, relaxing only the affected pin (e.g. `pyarrow>=22`) is safe: all four dimension-level ATEs change by at most ±0.005 under nearby package versions.

## License

MIT — see `LICENSE` in the repository root.
