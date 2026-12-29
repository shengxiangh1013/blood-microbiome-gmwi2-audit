# Cross-Cohort Transportability, Calibration, and Component Asymmetry Audit of Routine Blood Tests Predicting GMWI2

> **Status**: Internal pre-specified methodological audit & one-shot independent external validation (`v1.2.2d`) complete.  
> **Scope**: Pure public-data methodological benchmark (Paper 1). No raw individual-level HKU tables or private clinical datasets are redistributed in this repository; all public data sources are linked verbatim with pinned commits, DOIs/PMIDs, and SHA-256 digests.

## Overview

This repository provides the core analysis scripts, frozen model manifests, cryptographic verification logs, and formal external validation summary tables for auditing whether routine clinical blood biomarkers (specifically demographics + triglycerides [TG] and LDL cholesterol) can generalize across cohorts to predict the **Gut Microbiome Wellness Index 2 (GMWI2)** and Shannon diversity.

### Key Methodological Components
1. **Upstream Taxonomy & Data Quality Audit (`code/01_upstream_audit_and_fix/`)**
   - Identification and correction of multi-rank taxonomic normalization distortion in `curatedMetagenomicData` v3 (cMD3) matrices (where summing across `k__` through `s__` yields ~700% instead of 100%).
   - Exact concordance check against the official GMWI2 `decision_function` (max absolute decomposition error `1.332e-15`).
   - Clinical laboratory unit auditing (flagging internal lipid inconsistency in `KarlssonFH_2013` and HbA1c unit anomalies in `LiJ_2014`) and longitudinal technical-replicate deduplication (`HMP_2019_t2d`).
   - Provenance and GMWI2 training-set overlap classification.
2. **Development Modeling, Centering & Calibration (`code/02_dev_modeling_and_calibration/`)**
   - Strict nested leave-one-study-out (LOSO) cross-validation comparing pooled Ridge (`A1`, `A2`), study fixed-effects (`B`), and within-study centered Ridge (`C1`) across 5 development cohorts (`N = 972`) and 4-cohort sensitivity excluding `KarlssonFH_2013` (`N = 827`).
   - Few-shot local intercept calibration (`S5`) and shrinkage intercept calibration (`S6`) evaluated against both uncalibrated zero-shot (`S0-C`) and the local-mean baseline (`S1`), with nested subject-level bootstrap uncertainty.
   - Exploratory GMWI2 positive/negative component (`S_pos`, `S_neg`) predictability asymmetry and matched-feature null models.
3. **One-Shot Independent External Validation (`code/03_hku_external_validation_v1_2_2d/`)**
   - Guarded, hash-verified one-shot validation runner (`hku_check.py` / `hku_core.py`) applied to the independent Hong Kong University (HKU) cohort (`N = 284`, Virwani et al., *Hypertension* 2023, PMID `37073724`).
   - All 8 frozen development model bundles verified via SHA-256 (`manifests/frozen_model_sha256_verification.csv`) without retraining or post-hoc tuning.
4. **Calibration Gain Decomposition, Post Hoc Simulation & Open-Cohort Screening Scripts (`code/04_calibration_decomposition_and_simulation/`)**
   - Comparable six-cohort zero-shot & `k = 20` calibration gain decomposition ($G_0, G_1, G_2$) plus the 1,080-scenario × 1,000-replicate post hoc Monte Carlo simulation (`paper1_calibration_audit_cpu.py`, seed `20261229`).
   - Strict whitelist-only aggregate verification script for public candidate cohort screening (`rebuild_sun_whitelist_audit.py`) and targeted public API literature/repository verification (`step3_targeted_open_verification.py`). Scripts only; no individual-level data redistributed.
5. **Publication Figures & Tables Generation Scripts (`code/05_figures_and_tables/`)**
   - Reproducible local Python scripts for generating Figures 1–4 (`plot_chinese_main_figures.py`), Supplementary Figures S1–S3, and formatted academic tables (`generate_chinese_tables_and_supp_figs.py`). Scripts only.

---

## Summary of Formal HKU External Validation Results (`N = 284`)

All values below are taken directly from `results/hku_external_validation/`:

| Evaluation Question | Metric / Comparison | Point Estimate | 95% CI / Uncertainty | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **1. Primary Zero-Shot Ranking** (`5-cohort C1-M2`, `N=284`) | Spearman $\rho$ | `0.0860` | `[-0.0349, 0.1998]` | Weak positive point estimate; CI crosses 0 (insufficient evidence) |
| **1b. Primary Zero-Shot Error** (`5-cohort C1-M2`) | Raw $R^2$ / RMSE | `-0.1665` / `0.9908` | Bias² share `14.52%` | Negative raw $R^2$; substantial cohort baseline shift |
| **2. Centering vs Pooled** (`C1-M2 - A2-M2`, 5-cohort) | $\Delta\rho$ | `-0.0612` | `[-0.1655, 0.0429]` | No ranking improvement over pooled `A2` (4-cohort: `-0.0060 [-0.1258, 0.1070]`) |
| **3. Lipid Increment (Zero-Shot)** (`C1-M2 - C1-M1`) | $\Delta\rho$ | `-0.0460` | `[-0.1397, 0.0512]` | No positive zero-shot increment from TG + LDL |
| **3b. Lipid Increment (`k=20` Calibrated)** (`S5-M2 vs S5-M1`) | Mean RMSE gain | `-0.0063` | Nested CI `[-0.0288, 0.0156]` | Single-split harm rate `84.0%`; no positive increment |
| **4. Few-Shot Calibration (`k=20`)** (`S5-M2 vs S0-C-M2`) | Mean RMSE gain | `+0.0515` | Nested CI `[+0.0014, +0.0919]` | Reliably corrects cohort offset vs uncalibrated zero-shot (harm `7.0%`) |
| **4b. Few-Shot Calibration (`k=20`)** (`S5-M2 vs S1 Local Mean`) | Mean RMSE gain | `+0.0017` | Nested CI `[-0.0267, 0.0293]` | Minimal gain over local-mean dummy (harm `41.7%`; CI crosses 0) |
| **5. Exploratory Asymmetry** (`S_pos - S_neg`, `C1-M2`) | $\rho_{\text{pos}} - \rho_{\text{neg}}$ / Lipid $\Delta\rho$ diff | `+0.0385` / `+0.0956` | `[-0.1134, 0.1867]` / `[-0.0383, 0.2167]` | Both CIs cross 0 (insufficient evidence of external asymmetry) |

> **Governance Note**: The first formal invocation (`v1.2.2c`) terminated during clinical column parsing before outcome computation due to a regex ambiguity (`r"lipid.?lowering"` matching two columns in `Primary_data.csv`). After a blinded exact-column-name patch (`v1.2.2d`) binding to the preserved first-attempt failure state, the second controlled invocation completed the first valid external validation (`status = COMPLETE`). This study follows an **internal pre-specified protocol** (not publicly pre-registered); overlap between HKU and the original GMWI2 training set is conservatively classified as **no documented overlap**.

---

## Repository Structure

```text
├── README.md
├── LICENSE
├── requirements.txt                           # Exact Python 3.11.9 dependencies for v1.2.2d external validation
├── data_sources/
│   ├── DATA_SOURCES.md                        # Direct public data links, PMIDs, DOIs, pinned commits & SHA-256s
│   └── 01_verified_cohort_provenance.csv      # Verified provenance table for all cohorts
├── code/
│   ├── 01_upstream_audit_and_fix/                   # Upstream GMWI2/Shannon normalization, clinical units & overlap audits
│   ├── 02_dev_modeling_and_calibration/             # Nested LOSO CV, within-study centering, calibration, freezing & P2 nulls
│   ├── 03_hku_external_validation_v1_2_2d/          # Official guarded one-shot HKU external validation CLI & test suite
│   ├── 04_calibration_decomposition_and_simulation/ # Calibration gain decomposition, 1,080-scenario simulation & open-cohort scripts
│   └── 05_figures_and_tables/                       # Reproducible local Python scripts for manuscript figures and tables
├── manifests/
│   ├── 02_complete_frozen_model_manifest.json # Frozen model coefficients, preprocessing parameters & SHA-256s
│   ├── 02_HKU_frozen_input_manifest.json      # Pinned HKU raw input SHA-256 digests
│   └── frozen_model_sha256_verification.csv   # 8/8 frozen model load & SHA-256 verification log
└── results/
    ├── hku_external_validation/               # Formal v1.2.2d outputs (zeroshot, fewshot, exploratory, state & QC log)
    └── HKU_audit_summary_zh.md                # Full Chinese audit report
```

## Public Data Sources

See [`data_sources/DATA_SOURCES.md`](data_sources/DATA_SOURCES.md) and [`data_sources/01_verified_cohort_provenance.csv`](data_sources/01_verified_cohort_provenance.csv) for all direct public links, accession numbers, and pinned file checksums.

## Reproducing the Guarded External Validation Environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -B code/03_hku_external_validation_v1_2_2d/test_guards.py
```

## License

Code and documentation in this repository are released under the [MIT License](LICENSE). Original public datasets remain subject to the licenses and terms of their respective source studies.
