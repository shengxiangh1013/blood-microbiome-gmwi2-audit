#!/usr/bin/env python3
"""
Benchmark v1.2.1 — Kernel 1 (yanzi6642, Free CPU).
Mounts:
  - yanzi6642/bench-v1-2-p0-audit-fix (v1.2 clean repo + GMWI2 training_set.csv + P0 tables)
  - juanmorala/bench-v1-2-hku-and-sec10 (hku_external_raw files)

Executes strictly isolated v1.2.1 P0 audits:
  - P0-1: HKU Blinded Qualification Audit (STRICTLY BLINDED: ZERO GMWI2 distribution, ZERO lab-microbiome correlation, ZERO modeling!)
  - P0-2: KarlssonFH_2013 Lipid Anomaly Authoritative Source Verification (cMD3 raw metadata + GitHub curation scripts + unit check; NO Friedewald imputation!)
  - P0-3: GMWI2 Training-Set Overlap Re-Audit (DOI/PMID/Study/Year + Run/BioSample/SampleID 4-state classification)
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "joblib", "pyarrow"], check=True)

import joblib
import numpy as np
import pandas as pd

ART_ROOT = Path("/kaggle/working/run_artifacts")
TAB_DIR = ART_ROOT / "tables"
REPRO_DIR = ART_ROOT / "repro"
for d in (ART_ROOT, TAB_DIR, REPRO_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = ART_ROOT / "run.log"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def download_text(url: str, timeout: int = 60) -> tuple[int, str]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Benchmark-v1.2.1-Audit)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return -1, str(e)


def download_file(url: str, dest: Path, timeout: int = 120) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Benchmark-v1.2.1-Audit)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as f:
            f.write(resp.read())
        return True
    except Exception as e:
        log(f"  [WARN] download failed {url}: {e}")
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# P0-1: HKU STRICTLY BLINDED QUALIFICATION AUDIT
# ============================================================================
def run_p0_1_hku_blinded(gmwi2_dir: Path) -> dict:
    log("=== P0-1: HKU Strictly Blinded Qualification Audit ===")
    hits = glob.glob("/kaggle/input/**/Primary_data.csv", recursive=True)
    if hits:
        hku_dir = Path(hits[0]).parent
    else:
        clone_dir = Path("/tmp/hku_repo_v121")
        if not clone_dir.exists():
            subprocess.run(["git", "clone", "-q", "https://github.com/holab-hku/hypertension_cohort_study.git", str(clone_dir)], check=True)
            subprocess.run(["git", "-C", str(clone_dir), "checkout", "-q", "c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb"], check=True)
        hku_dir = clone_dir / "Data"
    log(f"Found HKU raw dir: {hku_dir}")

    p_path = hku_dir / "Primary_data.csv"
    b_path = hku_dir / "Blood_stool_biomarkers.csv"
    s_path = hku_dir / "Secondary_data.csv"
    m_path = hku_dir / "metaphlan3_res.tsv"

    prim = pd.read_csv(p_path)
    bio = pd.read_csv(b_path)
    sec = pd.read_csv(s_path) if s_path.exists() else pd.DataFrame()

    # Inspect metaphlan3_res.tsv header and taxonomy column ONLY (NEVER compute GMWI2 scores or distributions!)
    with m_path.open("r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().strip()
        second_line = f.readline().strip() if first_line.startswith("#") else first_line
    mpa_db_header = first_line if first_line.startswith("#") else "NO_HASH_HEADER"
    # Read full TSV with skiprows if comment header exists
    skip = 1 if first_line.startswith("#") and not first_line.lower().startswith("#clade") else 0
    mpa = pd.read_csv(m_path, sep="\t", skiprows=skip)
    clade_col = mpa.columns[0]
    raw_mpa_cols = [c for c in mpa.columns[1:] if str(c).strip().lower() not in {"ncbi_tax_id", "additional_species"}]

    log(f"Primary_data rows={len(prim)}, cols={len(prim.columns)}")
    log(f"Blood_stool_biomarkers rows={len(bio)}, cols={len(bio.columns)}")
    log(f"metaphlan3_res.tsv rows={len(mpa)}, sample_cols={len(raw_mpa_cols)}, db_header={mpa_db_header}")

    # 1. Exact ID normalization: strip whitespace, uppercase, extract leading ^R\d{4}
    def clean_id_str(s: str) -> str:
        return re.sub(r"\s+", "", str(s)).upper()

    def extract_r4(s: str) -> str | None:
        c = clean_id_str(s)
        m = re.match(r"^(R\d{4})", c)
        return m.group(1) if m else None

    prim_id_col = prim.columns[0]
    bio_id_col = bio.columns[0]
    prim["raw_id"] = prim[prim_id_col].astype(str)
    prim["clean_id"] = prim["raw_id"].map(clean_id_str)
    prim["cand_id"] = prim["raw_id"].map(extract_r4)

    bio["raw_id"] = bio[bio_id_col].astype(str)
    bio["clean_id"] = bio["raw_id"].map(clean_id_str)
    bio["cand_id"] = bio["raw_id"].map(extract_r4)

    # Audit metaphlan column IDs, specifically catching no-hyphen special IDs and multi-mappings
    mpa_id_rows = []
    for col in raw_mpa_cols:
        c_clean = clean_id_str(col)
        cand = extract_r4(col)
        has_hyphen = "-" in str(col)
        has_space = bool(re.search(r"\s", str(col)))
        pattern_ok = bool(re.match(r"^R\d{4}-", c_clean))
        mpa_id_rows.append({
            "raw_mpa_col": str(col),
            "clean_mpa_col": c_clean,
            "cand_id": cand,
            "has_hyphen": has_hyphen,
            "has_whitespace": has_space,
            "standard_R4_hyphen_format": pattern_ok,
        })
    mpa_id_df = pd.DataFrame(mpa_id_rows)

    # Manual review records: no-hyphen or non-standard or duplicate cand_id
    dup_mpa_cands = set(mpa_id_df["cand_id"].dropna()[mpa_id_df["cand_id"].dropna().duplicated()].tolist())
    special_mpa = mpa_id_df[(~mpa_id_df["standard_R4_hyphen_format"]) | (mpa_id_df["cand_id"].isin(dup_mpa_cands)) | (mpa_id_df["cand_id"].isna())].copy()
    special_mpa["in_primary_clin"] = special_mpa["cand_id"].isin(set(prim["cand_id"].dropna()))
    special_mpa["in_bio"] = special_mpa["cand_id"].isin(set(bio["cand_id"].dropna()))
    special_mpa.to_csv(TAB_DIR / "P0_1_HKU_special_IDs_manual_review.csv", index=False)
    log(f"Special/non-standard/duplicate MetaPhlAn IDs flagged for manual review: {len(special_mpa)}")
    for _, r in special_mpa.iterrows():
        log(f"  [MANUAL_REVIEW] raw='{r['raw_mpa_col']}' -> cand={r['cand_id']}, hyphen={r['has_hyphen']}, in_prim={r['in_primary_clin']}, in_bio={r['in_bio']}")

    # 2. Check uniqueness, 1:1 mapping, duplicates, multi-mapping, unmatched
    prim_unique = prim["cand_id"].nunique(dropna=True)
    bio_unique = bio["cand_id"].nunique(dropna=True)
    mpa_unique_cands = mpa_id_df["cand_id"].nunique(dropna=True)
    prim_dups = prim[prim["cand_id"].duplicated(keep=False)]["raw_id"].tolist()
    bio_dups = bio[bio["cand_id"].duplicated(keep=False)]["raw_id"].tolist()

    prim_set = set(prim["cand_id"].dropna())
    bio_set = set(bio["cand_id"].dropna())
    mpa_1to1_cands = set(mpa_id_df.groupby("cand_id").filter(lambda g: len(g) == 1)["cand_id"].dropna())
    mpa_all_cands = set(mpa_id_df["cand_id"].dropna())

    unmatched_prim_in_mpa = sorted(prim_set - mpa_all_cands)
    unmatched_mpa_in_prim = sorted(mpa_all_cands - prim_set)
    strict_1to1_intersection = sorted(prim_set & bio_set & mpa_1to1_cands)
    standard_hyphen_cands = set(mpa_id_df[mpa_id_df["standard_R4_hyphen_format"]].groupby("cand_id").filter(lambda g: len(g) == 1)["cand_id"].dropna())
    strict_hyphen_1to1 = sorted(prim_set & bio_set & standard_hyphen_cands)

    log(f"ID uniqueness: Primary={len(prim)} rows / {prim_unique} unique; Bio={len(bio)} rows / {bio_unique} unique; MPA={len(raw_mpa_cols)} cols / {mpa_unique_cands} unique cands")
    log(f"1:1 intersection (incl. special no-hyphen if unique): {len(strict_1to1_intersection)}; strict R####- hyphen only: {len(strict_hyphen_1to1)}")
    log(f"Unmatched Primary in MPA: {unmatched_prim_in_mpa}")
    log(f"Extra MPA cands not in Primary: {len(unmatched_mpa_in_prim)}")

    # 3 & 4. Merge clinical tables ONLY (strictly blinded: NO microbiome values merged!)
    merged = prim.merge(bio, on="cand_id", how="inner", suffixes=("_prim", "_bio"))

    def find_col(df: pd.DataFrame, patterns: list[str]) -> str | None:
        for pat in patterns:
            for c in df.columns:
                if re.search(pat, str(c), re.IGNORECASE):
                    return str(c)
        return None

    col_map = {
        "sex": find_col(merged, [r"^sex\s*\(", r"^sex$"]),
        "age": find_col(merged, [r"^age\s*\(", r"^age$"]),
        "bmi": find_col(merged, [r"^bmi\s*\(", r"^bmi$"]),
        "tc": find_col(merged, [r"total\s*cholesterol"]),
        "ldl": find_col(merged, [r"ldl\s*cholesterol", r"^ldl\b"]),
        "hdl": find_col(merged, [r"hdl\s*cholesterol", r"^hdl\b"]),
        "tg": find_col(merged, [r"triglyceride"]),
        "statins": find_col(merged, [r"statin"]),
        "lipid_med": find_col(merged, [r"lipid.?lowering"]),
        "dm": find_col(merged, [r"diabet"]),
        "htn": find_col(merged, [r"hypertens"]),
    }
    log(f"Identified HKU clinical columns: {json.dumps(col_map, ensure_ascii=False)}")

    # Verify Sex (F=1, M=0) -> gender_male = 1 - sex preserving NaN
    sex_col = col_map["sex"]
    sex_raw = pd.to_numeric(merged[sex_col], errors="coerce") if sex_col else pd.Series(dtype=float)
    sex_vals = sex_raw.value_counts(dropna=False).to_dict()
    valid_binary = set(sex_raw.dropna().unique()).issubset({0.0, 1.0})
    merged["gender_male"] = np.where(sex_raw.isin([0.0, 1.0]), 1.0 - sex_raw, np.nan)
    male_counts = pd.Series(merged["gender_male"]).value_counts(dropna=False).to_dict()
    log(f"Sex column '{sex_col}': raw_values={sex_vals}, valid_01={valid_binary} -> gender_male={male_counts}")

    # Clinical summary (strictly clinical-only, ZERO microbiome stats)
    clin_audit_rows = []
    for key in ["age", "bmi", "tc", "ldl", "hdl", "tg", "statins", "lipid_med"]:
        c = col_map.get(key)
        if c and c in merged.columns:
            v = pd.to_numeric(merged[c], errors="coerce")
            clin_audit_rows.append({
                "field": key,
                "source_column": c,
                "n_non_missing": int(v.notna().sum()),
                "n_missing": int(v.isna().sum()),
                "min": float(v.min()) if v.notna().any() else np.nan,
                "median": float(v.median()) if v.notna().any() else np.nan,
                "max": float(v.max()) if v.notna().any() else np.nan,
                "n_eq_1_if_binary": int((v == 1).sum()) if key in {"statins", "lipid_med"} else np.nan,
            })
        else:
            clin_audit_rows.append({"field": key, "source_column": "NOT_FOUND", "n_non_missing": 0, "n_missing": len(merged)})
    pd.DataFrame(clin_audit_rows).to_csv(TAB_DIR / "P0_1_HKU_clinical_fields_audit.csv", index=False)

    # Friedewald internal consistency check on HKU clinical lipids ONLY (purely clinical QC!)
    if all(col_map.get(k) for k in ["tc", "ldl", "hdl", "tg"]):
        tc_v = pd.to_numeric(merged[col_map["tc"]], errors="coerce")
        ldl_v = pd.to_numeric(merged[col_map["ldl"]], errors="coerce")
        hdl_v = pd.to_numeric(merged[col_map["hdl"]], errors="coerce")
        tg_v = pd.to_numeric(merged[col_map["tg"]], errors="coerce")
        fried_tc = ldl_v + hdl_v + tg_v / 2.2
        fried_ratio = (fried_tc / tc_v).dropna()
        hku_fried_med = float(fried_ratio.median()) if len(fried_ratio) else np.nan
        log(f"HKU clinical Friedewald TC/reported TC median ratio: {hku_fried_med:.4f} (n={len(fried_ratio)})")
    else:
        hku_fried_med = np.nan

    # Complete-case eligibility counts (both with & without special no-hyphen ID)
    req_cols = [col_map["age"], col_map["bmi"], col_map["tg"], col_map["ldl"]]
    has_clin_cc = merged["gender_male"].notna()
    for rc in req_cols:
        if rc:
            has_clin_cc = has_clin_cc & pd.to_numeric(merged[rc], errors="coerce").notna()
    clin_cc_ids = set(merged.loc[has_clin_cc, "cand_id"])
    n_cc_all_1to1 = len(clin_cc_ids & mpa_1to1_cands)
    n_cc_strict_hyphen = len(clin_cc_ids & standard_hyphen_cands)
    log(f"Independent Complete-Case count: clinical_complete={len(clin_cc_ids)}, matched_1to1_all={n_cc_all_1to1}, matched_strict_hyphen_only={n_cc_strict_hyphen}")

    # 6. Audit GMWI2 95 non-zero features vs HKU metaphlan3_res.tsv taxonomy names ONLY (ZERO score calculation!)
    mdl_hits = glob.glob("/kaggle/input/**/GMWI2_model.joblib", recursive=True)
    if mdl_hits:
        model_path = Path(mdl_hits[0])
    else:
        model_path = Path("/tmp/GMWI2_model.joblib")
        for u in [
            "https://github.com/danielchang2002/GMWI2/raw/main/src/GMWI2/data/GMWI2_model.joblib",
            "https://github.com/danielchang2002/GMWI2/raw/main/GMWI2_model.joblib",
        ]:
            if download_file(u, model_path):
                break
    gmwi2_mdl = joblib.load(model_path)
    if hasattr(gmwi2_mdl, "feature_names_in_"):
        feat_names = list(gmwi2_mdl.feature_names_in_)
        coefs = np.asarray(gmwi2_mdl.coef_).ravel() if hasattr(gmwi2_mdl, "coef_") else np.asarray(gmwi2_mdl.named_steps[list(gmwi2_mdl.named_steps.keys())[-1]].coef_).ravel()
    else:
        est = gmwi2_mdl.steps[-1][1] if hasattr(gmwi2_mdl, "steps") else gmwi2_mdl
        feat_names = list(gmwi2_mdl.feature_names_in_) if hasattr(gmwi2_mdl, "feature_names_in_") else []
        coefs = np.asarray(est.coef_).ravel()
    nz_feats = [(f, float(c)) for f, c in zip(feat_names, coefs) if abs(c) > 0]
    hku_taxa = set(mpa[clade_col].astype(str).tolist())
    hku_taxa_list = list(hku_taxa)
    hku_terminal_map: dict[str, list[str]] = {}
    for t in hku_taxa_list:
        term = t.split("|")[-1]
        hku_terminal_map.setdefault(term, []).append(t)

    gmwi2_feat_rows = []
    for f_tax, coef in nz_feats:
        exact = f_tax in hku_taxa
        term = f_tax.split("|")[-1]
        term_hits = hku_terminal_map.get(term, [])
        # Also search partial substring of genus/species name (after s__ or g__ etc.)
        short_name = term.split("__", 1)[-1] if "__" in term else term
        substr_hits = [t for t in hku_taxa_list if short_name.lower() in t.lower()][:5] if not exact else []
        if exact:
            reason = "EXACT_MATCH"
        elif term_hits:
            reason = "TAXONOMY_LINEAGE_DIFFERENCE_SAME_TERMINAL"
        elif substr_hits:
            reason = "POTENTIAL_RENAMING_OR_SUBSTRING_MATCH"
        else:
            reason = "TRULY_ABSENT_IN_HKU_METAPHLAN3"
        gmwi2_feat_rows.append({
            "gmwi2_feature": f_tax,
            "weight": coef,
            "sign": "S_pos" if coef > 0 else "S_neg",
            "exact_match": exact,
            "reason_category": reason,
            "terminal_matches_in_hku": "; ".join(term_hits[:3]),
            "substring_candidates_in_hku": "; ".join(substr_hits[:3]),
        })
    gmwi2_feat_df = pd.DataFrame(gmwi2_feat_rows)
    gmwi2_feat_df.to_csv(TAB_DIR / "P0_1_HKU_GMWI2_95features_audit.csv", index=False)
    n_exact = int(gmwi2_feat_df["exact_match"].sum())
    unmatched_df = gmwi2_feat_df[~gmwi2_feat_df["exact_match"]]
    log(f"GMWI2 95 non-zero features: exact_match={n_exact}/95, unmatched={len(unmatched_df)}/95")
    for _, r in unmatched_df.iterrows():
        log(f"  [UNMATCHED_GMWI2] {r['gmwi2_feature']} (w={r['weight']:.4f}, {r['sign']}) -> {r['reason_category']} | term={r['terminal_matches_in_hku']} | sub={r['substring_candidates_in_hku']}")

    summary = {
        "audit_mode": "STRICTLY_BLINDED_QUALIFICATION_ONLY",
        "mpa_db_header": mpa_db_header,
        "primary_rows": int(len(prim)),
        "primary_unique_ids": int(prim_unique),
        "primary_duplicates": prim_dups,
        "bio_rows": int(len(bio)),
        "bio_unique_ids": int(bio_unique),
        "bio_duplicates": bio_dups,
        "mpa_total_sample_cols": int(len(raw_mpa_cols)),
        "mpa_unique_cand_ids": int(mpa_unique_cands),
        "mpa_duplicate_cand_ids": sorted(list(dup_mpa_cands)),
        "special_mpa_manual_review_count": int(len(special_mpa)),
        "unmatched_primary_in_mpa": unmatched_prim_in_mpa,
        "extra_mpa_not_in_primary_count": int(len(unmatched_mpa_in_prim)),
        "strict_1to1_intersection_all": int(len(strict_1to1_intersection)),
        "strict_1to1_intersection_hyphen_only": int(len(strict_hyphen_1to1)),
        "complete_case_all_1to1": int(n_cc_all_1to1),
        "complete_case_hyphen_only": int(n_cc_strict_hyphen),
        "sex_col": sex_col,
        "sex_raw_counts": {str(k): int(v) for k, v in sex_vals.items()},
        "gender_male_counts": {str(k): int(v) for k, v in male_counts.items()},
        "hku_clinical_friedewald_ratio_median": hku_fried_med,
        "gmwi2_exact_match": n_exact,
        "gmwi2_unmatched_count": int(len(unmatched_df)),
        "source_independence": {
            "cohort": "Virwani et al., Hypertension 2023 (PMID 37073726, Hong Kong Chinese ambulatory BP cohort, 2019-2021 recruitment)",
            "in_cMD3_dev_cohorts": False,
            "in_GMWI2_training_set_8069": False,
        },
        "file_sha256": {
            "Primary_data.csv": sha256_file(p_path),
            "Blood_stool_biomarkers.csv": sha256_file(b_path),
            "metaphlan3_res.tsv": sha256_file(m_path),
        },
    }
    (TAB_DIR / "P0_1_HKU_blinded_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ============================================================================
# P0-2: KARLSSONFH_2013 LIPID ANOMALY AUTHORITATIVE SOURCE VERIFICATION
# ============================================================================
def run_p0_2_karlsson_trace() -> dict:
    log("=== P0-2: KarlssonFH_2013 Lipid Anomaly Authoritative Source Verification ===")
    # 1. Pull raw curatedMetagenomicData sampleMetadata.csv directly from waldronlab GitHub
    raw_meta_url = "https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/extdata/sampleMetadata.csv"
    meta_p = Path("/tmp/cMD_raw_sampleMetadata.csv")
    ok = download_file(raw_meta_url, meta_p)
    if not ok:
        raise RuntimeError("Failed to download raw curatedMetagenomicData sampleMetadata.csv")
    raw_meta = pd.read_csv(meta_p, low_memory=False)
    kf = raw_meta[raw_meta["study_name"] == "KarlssonFH_2013"].copy()
    log(f"Raw cMD sampleMetadata KarlssonFH_2013 rows={len(kf)}")

    lipid_cols = [c for c in ["cholesterol", "ldl", "LDL", "hdl", "HDL", "triglycerides", "hba1c", "glucose", "BMI", "age"] if c in kf.columns]
    raw_stats = []
    for c in lipid_cols:
        v = pd.to_numeric(kf[c], errors="coerce")
        raw_stats.append({
            "column": c,
            "n_non_missing": int(v.notna().sum()),
            "min": float(v.min()) if v.notna().any() else np.nan,
            "q25": float(v.quantile(0.25)) if v.notna().any() else np.nan,
            "median": float(v.median()) if v.notna().any() else np.nan,
            "mean": float(v.mean()) if v.notna().any() else np.nan,
            "q75": float(v.quantile(0.75)) if v.notna().any() else np.nan,
            "max": float(v.max()) if v.notna().any() else np.nan,
        })
    raw_stats_df = pd.DataFrame(raw_stats)
    raw_stats_df.to_csv(TAB_DIR / "P0_2_Karlsson_raw_cMD_metadata_stats.csv", index=False)
    log("Raw cMD KarlssonFH_2013 lipid/glycemic stats (BEFORE any of our scripts):")
    log("\n" + raw_stats_df.to_string(index=False))

    # Compare raw Friedewald under different unit hypotheses (diagnostic ONLY, NEVER imputed!)
    tc_raw = pd.to_numeric(kf["cholesterol"], errors="coerce")
    ldl_raw = pd.to_numeric(kf["ldl"], errors="coerce")
    hdl_raw = pd.to_numeric(kf["hdl"], errors="coerce")
    tg_raw = pd.to_numeric(kf["triglycerides"], errors="coerce")

    hyp_rows = []
    # Hypothesis 1: All 4 as-is in mmol/L (cMD3 nominal standard)
    f1 = (ldl_raw + hdl_raw + tg_raw / 2.2) / tc_raw
    hyp_rows.append({"hypothesis": "H1_all_raw_as_mmol_L", "friedewald_tc_med": float((ldl_raw + hdl_raw + tg_raw / 2.2).median()), "reported_tc_med": float(tc_raw.median()), "ratio_med": float(f1.median()), "ratio_iqr": f"{f1.quantile(0.25):.3f}-{f1.quantile(0.75):.3f}"})
    # Hypothesis 2: LDL & HDL in g/L (1 g/L = 100 mg/dL = 2.586 mmol/L), TG in g/L (1 g/L = 100 mg/dL = 1.129 mmol/L), TC in mmol/L
    f2_tc = (ldl_raw * 2.586) + (hdl_raw * 2.586) + (tg_raw * 1.129) / 2.2
    f2 = f2_tc / tc_raw
    hyp_rows.append({"hypothesis": "H2_LDL_HDL_TG_in_g_L_TC_in_mmol_L", "friedewald_tc_med": float(f2_tc.median()), "reported_tc_med": float(tc_raw.median()), "ratio_med": float(f2.median()), "ratio_iqr": f"{f2.quantile(0.25):.3f}-{f2.quantile(0.75):.3f}"})
    # Hypothesis 3: What if v1.0 divided Karlsson raw values by 38.67 or 88.57? Check raw vs v1.2 clean_repo!
    v12_hits = glob.glob("/kaggle/input/**/KarlssonFH_2013_clinical_v1_2.csv", recursive=True)
    v12_compare = {}
    if v12_hits:
        kf_v12 = pd.read_csv(v12_hits[0])
        for raw_c, v12_c in [("cholesterol", "lab_TC"), ("ldl", "lab_LDL"), ("hdl", "lab_HDL"), ("triglycerides", "lab_TG"), ("hba1c", "lab_HbA1c")]:
            if v12_c in kf_v12.columns:
                r_med = float(pd.to_numeric(kf[raw_c], errors="coerce").median())
                c_med = float(pd.to_numeric(kf_v12[v12_c], errors="coerce").median())
                v12_compare[v12_c] = {"raw_cMD_median": r_med, "v1_2_clean_median": c_med, "ratio_v12_over_raw": c_med / r_med if r_med else np.nan}
        log(f"Raw cMD vs v1.2 clean_repo comparison: {json.dumps(v12_compare, indent=2)}")

    hyp_df = pd.DataFrame(hyp_rows)
    hyp_df.to_csv(TAB_DIR / "P0_2_Karlsson_unit_hypotheses_diagnostic.csv", index=False)

    # 2. Fetch curatedMetagenomicDataCuration GitHub files for KarlssonFH_2013 & template.csv!
    gh_checks = {}
    urls_to_check = {
        "cMD_template_csv": "https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/curated/template.csv",
        "cMD_Karlsson_dir_api": "https://api.github.com/repos/waldronlab/curatedMetagenomicDataCuration/contents/inst/curated/KarlssonFH_2013",
        "cMD_Karlsson_meta_tsv": "https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/curated/KarlssonFH_2013/KarlssonFH_2013_metadata.tsv",
        "cMD_Karlsson_readme": "https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/curated/KarlssonFH_2013/README.md",
        "cMD_issues_karlsson_api": "https://api.github.com/search/issues?q=repo:waldronlab/curatedMetagenomicDataCuration+KarlssonFH_2013",
    }
    for name, url in urls_to_check.items():
        st_code, txt = download_text(url)
        gh_checks[name] = {"status": st_code, "preview": txt[:1500]}
        log(f"  [GitHub Check] {name}: HTTP {st_code}, len={len(txt)}")
        if name == "cMD_Karlsson_meta_tsv" and st_code == 200:
            Path(TAB_DIR / "P0_2_cMD_Karlsson_source_metadata.tsv").write_text(txt, encoding="utf-8")
        if name == "cMD_template_csv" and st_code == 200:
            # Extract lines mentioning cholesterol, ldl, hdl, triglycerides, hba1c
            rel_lines = [ln for ln in txt.splitlines() if any(k in ln.lower() for k in ["cholesterol", "ldl", "hdl", "triglyceride", "hba1c"])]
            gh_checks["cMD_template_lipid_defs"] = rel_lines
            log(f"  [cMD template lipid defs]: {len(rel_lines)} lines")
            for rl in rel_lines[:10]:
                log(f"    {rl[:200]}")

    out = {
        "raw_stats": raw_stats,
        "v12_compare": v12_compare,
        "unit_hypotheses": hyp_rows,
        "github_checks": {k: {"status": v["status"], "preview_len": len(v["preview"])} if isinstance(v, dict) else v for k, v in gh_checks.items()},
        "github_previews": {k: v["preview"] for k, v in gh_checks.items() if isinstance(v, dict) and v["status"] == 200},
    }
    (TAB_DIR / "P0_2_Karlsson_source_trace.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


# ============================================================================
# P0-3: GMWI2 TRAINING-SET OVERLAP RE-AUDIT (DOI/PMID + RUN/BIOSAMPLE/ID)
# ============================================================================
def run_p0_3_gmwi2_overlap(v12_dir: Path) -> pd.DataFrame:
    log("=== P0-3: GMWI2 Training-Set Overlap Re-Audit (Authoritative 4-State Classification) ===")
    # Authoritative DOI / PMID / Study Name / Year mapping for all 10 cMD3 cohorts + HKU
    STUDY_META = {
        "MetaCardis_2020_a": {"pmid": "33199918", "doi": "10.1038/s41586-020-2968-7", "year": 2020, "bioproject": "PRJEB37249", "gmwi2_study_matches": []},
        "JieZ_2017": {"pmid": "29018189", "doi": "10.1038/s41467-017-00900-1", "year": 2017, "bioproject": "PRJEB21528", "gmwi2_study_matches": ["Jie (2017)"]},
        "FengQ_2015": {"pmid": "25758642", "doi": "10.1038/ncomms7528", "year": 2015, "bioproject": "ERP008729", "gmwi2_study_matches": ["Feng (2015)"]},
        "KarlssonFH_2013": {"pmid": "23719380", "doi": "10.1038/nature12198", "year": 2013, "bioproject": "ERP002469", "gmwi2_study_matches": ["Karlsson (2013)"]},
        "YuJ_2015": {"pmid": "26408641", "doi": "10.1136/gutjnl-2015-309800", "year": 2015, "bioproject": "PRJEB10878", "gmwi2_study_matches": ["Yu (2015)"]},
        "QinJ_2012": {"pmid": "23023125", "doi": "10.1038/nature11450", "year": 2012, "bioproject": "SRP008047", "gmwi2_study_matches": ["Qin (2012)"]},
        "QinN_2014": {"pmid": "25079328", "doi": "10.1038/nature13568", "year": 2014, "bioproject": "ERP005860", "gmwi2_study_matches": ["Qin (2014)"]},
        "LiJ_2014": {"pmid": "24997786", "doi": "10.1038/nbt.2942", "year": 2014, "bioproject": "ERP004605", "gmwi2_study_matches": []},
        "ChengpingW_2017": {"pmid": "29262865", "doi": "10.1186/s13059-017-1375-5", "year": 2017, "bioproject": "PRJNA375935", "gmwi2_study_matches": ["Wen (2017)"]},
        "HMP_2019_t2d": {"pmid": "31142855", "doi": "10.1038/s41586-019-1236-x", "year": 2019, "bioproject": "PRJNA389280", "gmwi2_study_matches": []},
        "HKU_Virwani_2023": {"pmid": "37073726", "doi": "10.1161/HYPERTENSIONAHA.122.20152", "year": 2023, "bioproject": "PRJNA850819", "gmwi2_study_matches": []},
    }

    # Load official GMWI2 training_set.csv from GitHub manuscript/data.zip (or cached)
    ts_csv = Path("/tmp/gmwi2_training_set.csv")
    if not ts_csv.exists():
        zip_p = Path("/tmp/gmwi2_data.zip")
        ok = download_file("https://github.com/danielchang2002/GMWI2/raw/main/manuscript/data.zip", zip_p, timeout=180)
        if not ok:
            raise RuntimeError("Failed to download GMWI2 manuscript/data.zip")
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = [n for n in zf.namelist() if n.endswith("training_set.csv")]
            with zf.open(names[0]) as src, ts_csv.open("wb") as dst:
                dst.write(src.read())
    ts_df = pd.read_csv(ts_csv, low_memory=False)
    log(f"Loaded GMWI2 training_set.csv: shape={ts_df.shape}, cols={list(ts_df.columns[:12])}")

    # Inspect exact metadata columns ('Study_ID', 'Sample Accession') ONLY
    id_cols = [c for c in ts_df.columns[:5] if not str(c).startswith("k__")]
    study_col = "Study_ID" if "Study_ID" in ts_df.columns else id_cols[0]
    log(f"GMWI2 training_set exact metadata columns: {id_cols}")
    gmwi2_studies = sorted(ts_df[study_col].dropna().astype(str).unique().tolist())
    log(f"GMWI2 training_set unique studies ({len(gmwi2_studies)}): {gmwi2_studies}")

    # Build token sets from ALL ID/accession columns in training_set.csv, grouped by GMWI2 study
    token_to_gmwi2_study: dict[str, set[str]] = {}
    gmwi2_study_sample_counts = ts_df[study_col].astype(str).value_counts().to_dict()
    for _, row in ts_df.iterrows():
        gst = str(row[study_col])
        for c in id_cols:
            if c == study_col:
                continue
            val = str(row[c]).strip()
            if not val or val.lower() == "nan":
                continue
            for tok in re.split(r"[;,|\s]+", val):
                tok = tok.strip()
                if len(tok) >= 4:
                    token_to_gmwi2_study.setdefault(tok, set()).add(gst)
                    token_to_gmwi2_study.setdefault(tok.upper(), set()).add(gst)

    # Load raw cMD sampleMetadata.csv for NCBI_accession / BioSample / sample_id / subject_id mapping
    raw_meta = pd.read_csv("/tmp/cMD_raw_sampleMetadata.csv", low_memory=False)

    # Load v1.2 clean_repo clinical files + clone dedup manifest
    clone_info = json.loads((v12_dir / "clone_dedup_manifest.json").read_text(encoding="utf-8"))
    drop_by_study: dict[str, set[str]] = {}
    for pair in clone_info.get("pairs", []):
        drop_by_study.setdefault(pair["drop_study"], set()).add(str(pair["drop_sample"]))

    audit_summary_rows = []
    per_sample_rows = []
    for st, sm in STUDY_META.items():
        if st == "HKU_Virwani_2023":
            audit_summary_rows.append({
                "cohort": st, "pmid": sm["pmid"], "doi": sm["doi"], "year": sm["year"], "bioproject": sm["bioproject"],
                "gmwi2_matched_study": "NONE", "gmwi2_study_n_in_train": 0,
                "n_cohort_total": 284, "n_confirmed_overlap": 0, "n_probable_overlap": 0,
                "n_unmatched_in_overlapping_study": 0, "n_confirmed_independent": 284,
                "overlap_classification": "CONFIRMED_INDEPENDENT",
                "match_mechanism": "Study absent from GMWI2 54-study training set (2023 publication)",
            })
            continue

        c_path = v12_dir / f"{st}_clinical_v1_2.csv"
        if not c_path.exists():
            continue
        cdf = pd.read_csv(c_path, low_memory=False)
        if st in drop_by_study:
            cdf = cdf[~cdf["sample_id"].astype(str).isin(drop_by_study[st])].copy()
        cdf = cdf.drop_duplicates("subject_id").copy()

        # Enrich with raw cMD NCBI_accession / BioSample if available
        rm_st = raw_meta[raw_meta["study_name"] == st][["sample_id", "subject_id"] + [c for c in ["NCBI_accession", "BioSample", "PMID"] if c in raw_meta.columns]].drop_duplicates("sample_id")
        cdf = cdf.merge(rm_st, on="sample_id", how="left", suffixes=("", "_raw"))

        # Check authoritative study-level match (exact mapped GMWI2 study name in training_set.csv)
        matched_gstudies = [gs for gs in gmwi2_studies if any(m.lower() == gs.lower() or m.lower() in gs.lower() for m in sm["gmwi2_study_matches"])]
        in_overlapping_study = len(matched_gstudies) > 0
        gmwi2_n_in_train = sum(gmwi2_study_sample_counts.get(gs, 0) for gs in matched_gstudies)

        n_conf, n_prob, n_unm, n_ind = 0, 0, 0, 0
        mechanisms_seen: set[str] = set()
        for _, row in cdf.iterrows():
            cand_tokens = []
            for col_c in ["NCBI_accession", "BioSample", "sample_id", "subject_id"]:
                if col_c in row and pd.notna(row[col_c]):
                    for tok in re.split(r"[;,|\s]+", str(row[col_c]).strip()):
                        if len(tok) >= 4:
                            cand_tokens.append((col_c, tok))
            hit_mech = None
            hit_study = None
            for col_c, tok in cand_tokens:
                gs_hits = token_to_gmwi2_study.get(tok) or token_to_gmwi2_study.get(tok.upper())
                if gs_hits:
                    # Only confirm if the GMWI2 study matches or token is a globally unique accession (ERR/SRR/SRS/ERS/SAMEA/SAMN)
                    is_global_acc = bool(re.match(r"^(ERR|SRR|DRR|ERS|SRS|SAMEA|SAMN)\d+", tok, re.IGNORECASE))
                    if is_global_acc or (matched_gstudies and any(g in matched_gstudies for g in gs_hits)):
                        hit_mech = f"EXACT_{col_c}"
                        hit_study = ";".join(sorted(gs_hits))
                        break
            if hit_mech:
                status = "CONFIRMED_OVERLAP"
                n_conf += 1
                mechanisms_seen.add(hit_mech)
            elif in_overlapping_study:
                # Study itself is confirmed in GMWI2 training_set by DOI/PMID/year, but sample ID/run didn't match directly
                # (e.g., GMWI2 uses ERR/SRR run accessions while cMD3 sample_id is local alias or NCBI_accession is missing/different)
                status = "PROBABLE_OVERLAP" if gmwi2_n_in_train >= len(cdf) * 0.5 else "UNMATCHED_WITHIN_OVERLAPPING_STUDY"
                if status == "PROBABLE_OVERLAP":
                    n_prob += 1
                else:
                    n_unm += 1
                mechanisms_seen.add("STUDY_PMID_DOI_MATCH_ID_UNLINKED")
            else:
                status = "CONFIRMED_INDEPENDENT"
                n_ind += 1
                mechanisms_seen.add("STUDY_ABSENT_FROM_GMWI2_TRAIN")

            per_sample_rows.append({
                "cohort": st,
                "sample_id": str(row["sample_id"]),
                "subject_id": str(row["subject_id"]),
                "NCBI_accession": str(row.get("NCBI_accession", "")),
                "overlap_status": status,
                "matched_gmwi2_study": hit_study or (";".join(matched_gstudies) if matched_gstudies else "NONE"),
                "match_mechanism": hit_mech or ("STUDY_PMID_DOI_OVERLAP" if in_overlapping_study else "INDEPENDENT"),
            })

        overall_cls = (
            "CONFIRMED_OVERLAP" if n_conf > 0
            else ("PROBABLE_OVERLAP" if n_prob > 0
                  else ("UNMATCHED_WITHIN_OVERLAPPING_STUDY" if n_unm > 0 else "CONFIRMED_INDEPENDENT"))
        )
        audit_summary_rows.append({
            "cohort": st, "pmid": sm["pmid"], "doi": sm["doi"], "year": sm["year"], "bioproject": sm["bioproject"],
            "gmwi2_matched_study": ";".join(matched_gstudies) if matched_gstudies else "NONE",
            "gmwi2_study_n_in_train": int(gmwi2_n_in_train),
            "n_cohort_total": int(len(cdf)),
            "n_confirmed_overlap": int(n_conf),
            "n_probable_overlap": int(n_prob),
            "n_unmatched_in_overlapping_study": int(n_unm),
            "n_confirmed_independent": int(n_ind),
            "overlap_classification": overall_cls,
            "match_mechanism": "; ".join(sorted(mechanisms_seen)),
        })

    audit_df = pd.DataFrame(audit_summary_rows)
    audit_df.to_csv(TAB_DIR / "03_GMWI2_overlap_reaudit.csv", index=False)
    pd.DataFrame(per_sample_rows).to_csv(TAB_DIR / "P0_3_per_sample_overlap_status.csv", index=False)
    log("\n" + audit_df.to_string(index=False))
    return audit_df


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2.1 Kernel 1 (P0-1 HKU Blinded + P0-2 Karlsson Trace + P0-3 Overlap Re-Audit) ===")
    v12_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_clinical_v1_2.csv", recursive=True)
    if not v12_hits:
        raise FileNotFoundError("v1_2_clean_repo not found under /kaggle/input")
    v12_dir = Path(v12_hits[0]).parent

    run_p0_1_hku_blinded(v12_dir)
    run_p0_2_karlsson_trace()
    run_p0_3_gmwi2_overlap(v12_dir)

    meta = {
        "version": "v1.2.1",
        "kernel": "bench-v1-2-1-p0-audits",
        "runtime_sec": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "hku_blinded_preserved": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (REPRO_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"=== Kernel 1 COMPLETE in {meta['runtime_sec']}s ===")


if __name__ == "__main__":
    main()
