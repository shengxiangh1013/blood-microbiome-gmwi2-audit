# Public Data Sources & Cryptographic Provenance

All analyses in this study use **100% publicly available datasets**. No raw individual-level clinical or metagenomic files are redistributed in this repository; users can retrieve the exact original files from the primary public sources below.

---

## 1. Official GMWI2 Reference Implementation & Model

- **Repository**: https://github.com/danielchang2002/GMWI2
- **Reference Paper**: Chang et al., *Gut Microbiome Wellness Index 2 enhances health status prediction from gut microbiome taxonomic profiles*, **Nature Communications** (2024). PMCID: `PMC11358288` | URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11358288/
- **Pinned `GMWI2_model.joblib` SHA-256**: `5db7e708f984f4d167e90a52bd83e9f09df302745bea527348f43791214646a3`

---

## 2. Development & Longitudinal Cohorts (`curatedMetagenomicData` v3 / cMD3)

- **Bioconductor Portal**: https://waldronlab.io/curatedMetagenomicData/
- **GitHub**: https://github.com/waldronlab/curatedMetagenomicData
- **Complete Verified Provenance Table**: [`01_verified_cohort_provenance.csv`](01_verified_cohort_provenance.csv)

| Cohort Name (cMD3) | Role in Study | Primary Panel Complete Cases | Original Publication |
| :--- | :--- | :---: | :--- |
| `MetaCardis_2020_a` | Development (5-cohort & 4-cohort) | 401 | Fromentin et al., *Nature Medicine* 2022 (`10.1038/s41591-022-01688-4`) |
| `JieZ_2017` | Development (5-cohort & 4-cohort) | 279 | Jie et al., *Nature Communications* 2017 (`10.1038/s41467-017-00900-1`) |
| `FengQ_2015` | Development (5-cohort & 4-cohort) | 96 | Feng et al., *Nature Communications* 2015 (`10.1038/ncomms7528`) |
| `YuJ_2015` | Development (5-cohort & 4-cohort) | 51 | Yu et al., *Gut* 2017 (`10.1136/gutjnl-2015-309800`) |
| `KarlssonFH_2013` | Development (5-cohort only; excluded in 4-cohort sensitivity due to internal lipid unit anomaly) | 145 | Karlsson et al., *Nature* 2013 (`10.1038/nature12198`) |
| `HMP_2019_t2d` | Longitudinal within-subject audit | Deduplicated visits | Zhou et al., *Nature* 2019 (PMID `31142858`, `10.1038/s41586-019-1236-x`) |

---

## 3. Independent External Validation Cohort (HKU, `N = 284`)

- **Publication**: Virwani et al., *Sex Differences in Association Between Gut Microbiome and Essential Hypertension Based on Ambulatory Blood Pressure Monitoring*, **Hypertension** (2023).
  - **PMID**: `37073724`
  - **DOI**: `10.1161/HYPERTENSIONAHA.122.20752`
  - **PMCID**: `PMC10191209` (https://pmc.ncbi.nlm.nih.gov/articles/PMC10191209/)
- **Public GitHub Repository**: https://github.com/holab-hku/hypertension_cohort_study
- **Pinned Commit**: `c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb`
- **Pinned Data Directory**: https://github.com/holab-hku/hypertension_cohort_study/tree/c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb/Data

### Exact Raw Input Files & Verified Binary SHA-256 Digests

| File | Direct Raw Download URL (Pinned Commit) | Verified SHA-256 |
| :--- | :--- | :--- |
| `Primary_data.csv` | https://raw.githubusercontent.com/holab-hku/hypertension_cohort_study/c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb/Data/Primary_data.csv | `79ad2ede7f89e1fb857a96f2eccba198ce700c44ae56fc910bb68778c0183c48` |
| `Blood_stool_biomarkers.csv` | https://raw.githubusercontent.com/holab-hku/hypertension_cohort_study/c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb/Data/Blood_stool_biomarkers.csv | `d347a63bc0328e824b06a5876b6ac711b57ce6579f003295bfb802ae0a2ef842` |
| `metaphlan3_res.tsv` | https://raw.githubusercontent.com/holab-hku/hypertension_cohort_study/c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb/Data/metaphlan3_res.tsv | `115f2b977bc1f8122af53b0664fa05c4321bea716d7d27a0f4fc02e318814eb6` |
