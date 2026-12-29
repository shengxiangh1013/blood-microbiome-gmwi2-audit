"""
Read-only cohort-level baseline & stepwise attrition computation script.
Reproduces:
  1. Five-cohort cMD3 development stepwise attrition (1,860 -> 972; excl. Karlsson: 827)
  2. Cohort-level baseline summaries (counts, %, median [IQR], and GMWI2 mean ± SD)
     for all five development cohorts and the independent Hong Kong cohort (n = 284).

Usage (environment variables):
  DEV_CSV_DIR       Directory containing the 5 frozen v1.2 dev clinical CSVs + clone_dedup_manifest.json
  ENGINE_DIR        Directory containing hku_core.py, GMWI2_model.joblib, feature_map.csv, and manifests
  HKU_INPUT_DIR     Directory containing Primary_data.csv, Blood_stool_biomarkers.csv, metaphlan3_res.tsv
  OUT_DIR           Output directory for aggregate summary CSVs

Outputs ONLY cohort-level aggregate statistics. Does NOT export individual-level records,
retrain models, or alter validation locks. Uses raw TG concentration (TG_raw, mmol/L) for baselines.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

DEV_DIR = Path(os.environ.get("DEV_CSV_DIR", "./dev_frozen_csv"))
ENGINE_DIR = Path(os.environ.get("ENGINE_DIR", "./code/03_hku_external_validation_v1_2_2d"))
MANIFEST_DIR = Path(os.environ.get("MANIFEST_DIR", "./manifests"))
HKU_INPUT_DIR = Path(os.environ.get("HKU_INPUT_DIR", "./hku_input"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "./out_baselines"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ENGINE_DIR))
import hku_core  # noqa: E402

COH5 = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]
COH_DISPLAY = {
    "MetaCardis_2020_a": "MetaCardis",
    "JieZ_2017": "JieZ",
    "FengQ_2015": "FengQ",
    "KarlssonFH_2013": "Karlsson",
    "YuJ_2015": "YuJ",
}
DEMO_COLS = ["age_senior", "gender_male", "BMI_num"]
LAB_COLS = ["lab_TG", "lab_LDL"]
OUTCOME_COLS = ["GMWI2_v1_2", "GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().lower()


def fmt_med_iqr(ser: pd.Series, ndigits: int = 2) -> str:
    s = pd.to_numeric(ser, errors="coerce").dropna()
    q25, med, q75 = np.percentile(s, [25, 50, 75])
    return f"{med:.{ndigits}f} ({q25:.{ndigits}f}, {q75:.{ndigits}f})"


def fmt_mean_sd(ser: pd.Series, ndigits: int = 2) -> str:
    s = pd.to_numeric(ser, errors="coerce").dropna()
    return f"{s.mean():.{ndigits}f} ± {s.std(ddof=1):.{ndigits}f}"


def summarize_row(label: str, cohort_id: str, df: pd.DataFrame) -> dict:
    n = len(df)
    n_sen = int((df["age_senior"] == 1).sum())
    n_male = int((df["gender_male"] == 1).sum())
    gm = pd.to_numeric(df["GMWI2_v1_2"], errors="coerce").dropna()
    return {
        "Cohort_ID": cohort_id,
        "Cohort": label,
        "No_of_participants": n,
        "Older_age_group": f"{n_sen} ({n_sen / n * 100:.1f})",
        "Male": f"{n_male} ({n_male / n * 100:.1f})",
        "BMI_med_IQR": fmt_med_iqr(df["BMI_num"], 2),
        "TG_med_IQR": fmt_med_iqr(df["lab_TG"], 2),
        "LDL_med_IQR": fmt_med_iqr(df["lab_LDL"], 2),
        "GMWI2_med_IQR": fmt_med_iqr(gm, 2),
        "GMWI2_mean_SD": fmt_mean_sd(gm, 2),
        "GMWI2_mean": round(float(gm.mean()), 4),
        "GMWI2_sd": round(float(gm.std(ddof=1)), 4),
    }


def main():
    man = json.loads((MANIFEST_DIR / "02_complete_frozen_model_manifest.json").read_text(encoding="utf-8"))
    exp_hashes = man["input_file_sha256"]

    clone_fp = DEV_DIR / "clone_dedup_manifest.json"
    drop_by_study = {}
    if clone_fp.is_file():
        clone_info = json.loads(clone_fp.read_text(encoding="utf-8"))
        for pair in clone_info.get("pairs", []):
            drop_by_study.setdefault(pair["drop_study"], set()).add(str(pair["drop_sample"]))

    attrition_rows = []
    baseline_rows = []
    frames = {}

    for st in COH5:
        fp = DEV_DIR / f"{st}_clinical_v1_2.csv"
        assert sha256_file(fp) == exp_hashes[fp.name], f"SHA-256 mismatch: {fp.name}"

        df0 = pd.read_csv(fp, low_memory=False)
        df1 = df0[~df0["sample_id"].astype(str).isin(drop_by_study.get(st, set()))].copy()
        df2 = df1.drop_duplicates("subject_id").copy()
        df3 = df2.dropna(subset=DEMO_COLS).copy()
        df4 = df3.dropna(subset=LAB_COLS).copy()
        df5 = df4.dropna(subset=OUTCOME_COLS).copy()

        attrition_rows.append({
            "Cohort": st,
            "Step0_initial_records": len(df0),
            "Drop_cross_study_clone": len(df0) - len(df1),
            "Drop_within_study_dup_subject": len(df1) - len(df2),
            "Drop_missing_M1_demo_or_BMI": len(df2) - len(df3),
            "Drop_missing_TG_or_LDL": len(df3) - len(df4),
            "Drop_missing_microbiome_outcomes": len(df4) - len(df5),
            "Step5_final_analytic_n": len(df5),
        })
        frames[st] = df5
        baseline_rows.append(summarize_row(COH_DISPLAY[st], st, df5))

    df5_all = pd.concat([frames[st] for st in COH5], ignore_index=True)
    df4_all = pd.concat([frames[st] for st in COH5 if st != "KarlssonFH_2013"], ignore_index=True)
    assert len(df5_all) == 972 and len(df4_all) == 827
    baseline_rows.append(summarize_row("All development cohorts", "Dev_5Cohorts", df5_all))
    baseline_rows.append(summarize_row("Development cohorts excluding Karlsson", "Dev_4Cohorts_Excl_Karlsson", df4_all))

    # Optional Hong Kong aggregate baseline summary if local HKU inputs are supplied
    if (HKU_INPUT_DIR / "Primary_data.csv").is_file():
        hku_man = json.loads((MANIFEST_DIR / "02_HKU_frozen_input_manifest.json").read_text(encoding="utf-8"))
        for fn, eh in hku_man["hku_source"]["expected_raw_file_sha256"].items():
            assert sha256_file(HKU_INPUT_DIR / fn) == eh, f"HKU SHA-256 mismatch: {fn}"

        qc_log = []
        clin, mpa, sample_cols = hku_core.load_and_match_hku_tables(HKU_INPUT_DIR, qc_log)
        gm_df = hku_core.compute_official_gmwi2_and_shannon(
            mpa, sample_cols, ENGINE_DIR / "GMWI2_model.joblib", qc_log
        )
        hku_merged = clin.merge(gm_df, on="mpa_col", how="inner")
        assert len(hku_merged) == 284

        # Strictly use raw TG concentration (TG_raw, mmol/L), NOT log1p-transformed lab_TG
        hku_std = pd.DataFrame({
            "age_senior": hku_merged["age_senior"],
            "gender_male": hku_merged["gender_male"],
            "BMI_num": pd.to_numeric(hku_merged["BMI_num"], errors="coerce"),
            "lab_TG": pd.to_numeric(hku_merged["TG_raw"], errors="coerce"),
            "lab_LDL": pd.to_numeric(hku_merged["lab_LDL"], errors="coerce"),
            "GMWI2_v1_2": pd.to_numeric(hku_merged["GMWI2_v1_2"], errors="coerce"),
        })
        baseline_rows.append(summarize_row("Hong Kong", "HKU_Virwani_2023", hku_std))

    pd.DataFrame(attrition_rows).to_csv(OUT_DIR / "dev5_stepwise_attrition.csv", index=False)
    pd.DataFrame(baseline_rows).to_csv(OUT_DIR / "all6_cohorts_baselines.csv", index=False)
    print("Saved aggregate attrition and baseline summaries to:", OUT_DIR)


if __name__ == "__main__":
    main()
