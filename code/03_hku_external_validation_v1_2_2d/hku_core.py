"""HKU v1.2.2d candidate. Internal pre-specification, not a release decision.
Run hku_check.py for the guarded CLI. This module contains the shared computation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

BASE_SEED = 20261228
K_GRID = [5, 10, 20, 30, 50]
N_BOOT_ZEROSHOT = 1000
N_REP_CAL = 1000
B_OUTER_K20 = 200
M_INNER_K20 = 25


def stable_seed(*parts: object) -> int:
    raw = "|".join([str(BASE_SEED)] + [str(p) for p in parts]).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % (2**31 - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_age_senior(age_series: pd.Series) -> pd.Series:
    """Authoritative cMD3-aligned rule: age_senior = 1.0 if Age > 65 else 0.0 (NaN preserved)."""
    num = pd.to_numeric(age_series, errors="coerce")
    out = pd.Series(np.nan, index=age_series.index, dtype=float)
    valid = num.notna()
    out.loc[valid] = (num.loc[valid] > 65.0).astype(float)
    return out


def transform_frozen(X: np.ndarray, params: dict) -> np.ndarray:
    """Exact frozen preprocessing order: (1) median impute -> (2) 1%/99% winsor -> (3) z-score."""
    med = np.asarray(params["median"], dtype=float)
    lo = np.asarray(params["winsor_lo"], dtype=float)
    hi = np.asarray(params["winsor_hi"], dtype=float)
    mu = np.asarray(params["mean"], dtype=float)
    sd = np.asarray(params["std"], dtype=float)
    out = np.where(np.isnan(X), med[None, :], X)
    out = np.clip(out, lo, hi)
    return (out - mu) / sd


def compute_official_gmwi2_and_shannon(
    mpa_df: pd.DataFrame,
    sample_cols: list[str],
    gmwi2_model_path: Path,
    qc_log: list[str],
) -> pd.DataFrame:
    """
    Exact development-stage & official src/gmwi2_metaphlan_output.py computation:
      - Rejects duplicate taxonomy rows explicitly (NEVER silently takes .iloc[0]!).
      - Handles UNKNOWN row: denominator = (100 - UNKNOWN) if UNKNOWN present else 100.0;
        logs any sample with non-positive denominator and marks NaN.
      - Full taxonomy string match across all ranks; presence > 1e-5.
      - Non-negative S_pos >= 0, S_neg >= 0; GMWI2 = intercept + S_pos - S_neg.
      - Cross-verifies against official gmwi2_mdl.decision_function() with max_abs_diff < 1e-10!
      - Shannon strictly on pure |s__ species rows (excluding |t__), using exact index-aligned
        boolean mask, renormalized to sum=1.0 per sample, natural logarithm.
    """
    clade_col = mpa_df.columns[0]
    tax_names = mpa_df[clade_col].astype(str).str.strip()

    # Strict check: NO duplicate taxonomy rows!
    dup_mask = tax_names.duplicated(keep=False)
    if tax_names.str.upper().eq("UNKNOWN").sum()>1 or dup_mask.any():
        dup_list = sorted(tax_names[dup_mask].unique().tolist())[:10]
        raise ValueError(f"Duplicate taxonomy rows detected in MetaPhlAn table (refusing silent iloc[0]): {dup_list}")

    raw_mat = mpa_df[sample_cols].apply(pd.to_numeric, errors="coerce")
    numbers = raw_mat.to_numpy(dtype=float)
    if not np.isfinite(numbers).all() or (numbers < 0).any() or (numbers > 100).any():
        raise ValueError("Invalid abundance: missing, non-finite or outside 0..100; no zero imputation.")
    raw_mat.index = tax_names.values  # string taxonomy index

    # Handle UNKNOWN row normalization strictly per official gmwi2_metaphlan_output.py
    unk_mask = raw_mat.index.str.upper() == "UNKNOWN"
    if unk_mask.any():
        unk_vals = raw_mat.loc[unk_mask].iloc[0].values.astype(float)
        denom = 100.0 - unk_vals
        qc_log.append(f"[QC_INFO] UNKNOWN row present: min={unk_vals.min():.4f}%, max={unk_vals.max():.4f}%; using denom=(100-UNKNOWN).")
        work_mat = raw_mat.loc[~unk_mask].copy()
    else:
        denom = np.full(len(sample_cols), 100.0, dtype=float)
        qc_log.append("[QC_INFO] No UNKNOWN row present; using denom=100.0.")
        work_mat = raw_mat.copy()

    nonpos_denom = denom <= 0.0
    if nonpos_denom.any():
        bad_cols = [sample_cols[i] for i in np.where(nonpos_denom)[0]]
        qc_log.append(f"[QC_WARN] Non-positive denominator (UNKNOWN >= 100) in {len(bad_cols)} samples: {bad_cols[:5]}; setting GMWI2=NaN.")
    safe_denom = np.where(denom > 0.0, denom, np.nan)
    prop_mat = work_mat.div(safe_denom, axis=1)  # proportion scale (0..1 per rank)

    # Load official GMWI2 model
    mdl = joblib.load(gmwi2_model_path)
    feat_names = list(mdl.feature_names_in_)
    est = mdl if hasattr(mdl, "coef_") else mdl.steps[-1][1]
    coefs = np.asarray(est.coef_, dtype=float).ravel()
    intercept = float(est.intercept_.ravel()[0]) if hasattr(est, "intercept_") else 0.0

    # Exact full-taxonomy string alignment (zero terminal-name fallback!)
    X_pres = np.zeros((len(sample_cols), len(feat_names)), dtype=float)
    matched_count = 0
    for j, fname in enumerate(feat_names):
        if fname in prop_mat.index:
            X_pres[:, j] = (prop_mat.loc[fname].values > 1e-5).astype(float)
            matched_count += 1
    qc_log.append(f"[QC_INFO] GMWI2 exact full-taxonomy match: {matched_count}/{len(feat_names)} total features.")

    expected = pd.read_csv(Path(__file__).with_name("feature_map.csv"))
    nonzero = {name for name,c in zip(feat_names,coefs) if c!=0}
    observed = nonzero.intersection(prop_mat.index)
    if (len(nonzero)!=95 or nonzero!=set(expected.gmwi2_feature)
        or observed!=set(expected.loc[expected.exact_match, "gmwi2_feature"])):
        raise ValueError("Weighted taxonomy mismatch: require the audited 91 of 95 exact names.")
    qc_log.append("[QC] Verified exact identities of 91/95 nonzero-weight features.")
    # Exact development-stage non-negative decomposition!
    w_pos = np.where(coefs > 0.0, coefs, 0.0)
    w_neg = np.where(coefs < 0.0, -coefs, 0.0)
    s_pos = X_pres @ w_pos
    s_neg = X_pres @ w_neg
    gmwi2_manual = intercept + s_pos - s_neg

    # Independent cross-check against official decision_function()!
    X_pres_df = pd.DataFrame(X_pres, columns=feat_names)
    gmwi2_official = np.asarray(mdl.decision_function(X_pres_df), dtype=float).ravel()
    max_abs_diff = float(np.max(np.abs(gmwi2_manual - gmwi2_official)))
    qc_log.append(f"[QC_VERIFY] Official decision_function vs manual (intercept + S_pos - S_neg) max_abs_diff = {max_abs_diff:.3e}")
    if not np.isfinite(max_abs_diff) or max_abs_diff >= 1e-10:
        raise RuntimeError(f"GMWI2 decomposition mismatch: max_abs_diff={max_abs_diff} >= 1e-10!")
    if np.any(s_pos < 0.0) or np.any(s_neg < 0.0):
        raise RuntimeError("Negative S_pos or S_neg detected! Must satisfy S_pos >= 0 and S_neg >= 0.")

    # Mask non-positive denominator samples to NaN
    if nonpos_denom.any():
        s_pos[nonpos_denom] = np.nan
        s_neg[nonpos_denom] = np.nan
        gmwi2_manual[nonpos_denom] = np.nan
        gmwi2_official[nonpos_denom] = np.nan

    # Shannon strictly on pure |s__ species rows (excluding |t__), using index-aligned boolean array!
    idx_arr = work_mat.index.astype(str)
    is_species = np.asarray(idx_arr.str.contains(r"\|s__", regex=True) & ~idx_arr.str.contains(r"\|t__", regex=True), dtype=bool)
    sp_mat = work_mat.iloc[is_species].copy()
    sp_sums = sp_mat.sum(axis=0).values.astype(float)
    n_zero_sp = int(np.sum(sp_sums <= 0.0))
    if n_zero_sp > 0:
        qc_log.append(f"[QC_WARN] {n_zero_sp} samples have zero total |s__ species abundance; setting Shannon_v1_2=NaN.")

    shannon_vals = np.full(len(sample_cols), np.nan, dtype=float)
    for i in range(len(sample_cols)):
        if sp_sums[i] > 0.0 and not nonpos_denom[i]:
            p = sp_mat.iloc[:, i].values.astype(float) / sp_sums[i]
            p = p[p > 0.0]
            shannon_vals[i] = float(-np.sum(p * np.log(p)))

    return pd.DataFrame({
        "mpa_col": sample_cols,
        "GMWI2_v1_2": gmwi2_manual,
        "GMWI2_official_decision_fn": gmwi2_official,
        "GMWI2_max_abs_diff_vs_official": max_abs_diff,
        "GMWI2_S_pos_v1_2": s_pos,
        "GMWI2_S_neg_v1_2": s_neg,
        "Shannon_v1_2": shannon_vals,
        "species_total_abundance": sp_sums,
    })


def verify_and_load_all_frozen_models(manifest_path: Path, models_dir: Path) -> tuple[dict, dict, list[dict]]:
    """Verify 64-char SHA-256 of ALL 8 frozen .joblib bundles and load them."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded: dict = {"primary": {}, "exploratory": {}}
    ver_rows = []

    for pname, info in manifest["primary_endpoint_GMWI2_v1_2_reused_untouched"].items():
        jp = models_dir / info["joblib_file"]
        if not jp.exists():
            raise FileNotFoundError(f"Missing frozen primary model: {jp}")
        got_sha = sha256_file(jp)
        exp_sha = info["verified_sha256"]
        if got_sha != exp_sha:
            raise ValueError(f"SHA-256 MISMATCH for {jp.name}: expected {exp_sha}, got {got_sha}")
        loaded["primary"][pname] = joblib.load(jp)
        ver_rows.append({"endpoint": "GMWI2_v1_2", "panel": pname, "joblib_file": jp.name, "expected_sha256": exp_sha, "observed_sha256": got_sha, "sha256_match": True, "loaded_ok": True})

    for tgt, pdict in manifest["exploratory_endpoints_frozen"].items():
        loaded["exploratory"][tgt] = {}
        for pname, info in pdict.items():
            jp = models_dir / info["joblib_file"]
            if not jp.exists():
                raise FileNotFoundError(f"Missing frozen exploratory model: {jp}")
            got_sha = sha256_file(jp)
            exp_sha = info["joblib_sha256"]
            if got_sha != exp_sha:
                raise ValueError(f"SHA-256 MISMATCH for {jp.name}: expected {exp_sha}, got {got_sha}")
            loaded["exploratory"][tgt][pname] = joblib.load(jp)
            ver_rows.append({"endpoint": tgt, "panel": pname, "joblib_file": jp.name, "expected_sha256": exp_sha, "observed_sha256": got_sha, "sha256_match": True, "loaded_ok": True})

    return manifest, loaded, ver_rows


def load_and_match_hku_tables(hku_data_dir: Path, qc_log: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Read Primary_data.csv, Blood_stool_biomarkers.csv, metaphlan3_res.tsv.
    Strict 1:1 ID normalization (^R\\d{4} after stripping whitespace & uppercasing),
    explicit R0131LFL-DNA handling, zero silent overwrites, strict duplicate checks.
    """
    p_path = hku_data_dir / "Primary_data.csv"
    b_path = hku_data_dir / "Blood_stool_biomarkers.csv"
    m_path = hku_data_dir / "metaphlan3_res.tsv"
    for fp in (p_path, b_path, m_path):
        if not fp.exists():
            raise FileNotFoundError(f"Required input file missing: {fp}")

    prim = pd.read_csv(p_path)
    bio = pd.read_csv(b_path)
    with m_path.open("r", encoding="utf-8", errors="replace") as f:
        line1 = f.readline().strip()
    skip = 1 if line1.startswith("#") and not line1.lower().startswith("#clade") else 0
    mpa = pd.read_csv(m_path, sep="\t", skiprows=skip)
    qc_log.append(f"[INPUT] Primary={len(prim)}, Bio={len(bio)}, MPA={mpa.shape}, header='{line1[:60]}'")

    def norm_r4(val: object) -> str | None:
        s = re.sub(r"\s+", "", str(val)).upper()
        m = re.match(r"^(R\d{4})", s)
        return m.group(1) if m else None

    prim["cand_id"] = prim.iloc[:, 0].map(norm_r4)
    bio["cand_id"] = bio.iloc[:, 0].map(norm_r4)
    if prim["cand_id"].isna().any() or bio["cand_id"].isna().any():
        raise ValueError("Unparseable subject ID detected in Primary_data.csv or Blood_stool_biomarkers.csv!")
    if prim["cand_id"].duplicated().any():
        raise ValueError(f"Duplicate subject IDs in Primary_data.csv: {prim[prim['cand_id'].duplicated()]['cand_id'].tolist()}")
    if bio["cand_id"].duplicated().any():
        raise ValueError(f"Duplicate subject IDs in Blood_stool_biomarkers.csv: {bio[bio['cand_id'].duplicated()]['cand_id'].tolist()}")

    # Check exact cross-table match
    p_ids, b_ids = set(prim["cand_id"]), set(bio["cand_id"])
    if p_ids != b_ids:
        raise ValueError(f"Cross-table ID mismatch between Primary and Bio: only_in_prim={sorted(p_ids - b_ids)[:5]}, only_in_bio={sorted(b_ids - p_ids)[:5]}")

    raw_mpa_cols = [c for c in mpa.columns[1:] if str(c).strip().lower() not in {"ncbi_tax_id", "additional_species"}]
    mpa_map: dict[str, str] = {}
    mpa_strict_hyphen: dict[str, bool] = {}
    for col in raw_mpa_cols:
        cid = norm_r4(col)
        if cid is None:
            raise ValueError("Unparseable MetaPhlAn ID")
        if cid in mpa_map:
            raise ValueError(f"Duplicate MetaPhlAn candidate ID {cid}: '{mpa_map[cid]}' and '{col}'")
        mpa_map[cid] = str(col)
        mpa_strict_hyphen[cid] = bool(re.match(r"^R\d{4}-", re.sub(r"\s+", "", str(col)).upper()))

    if len(mpa_map)!=343 or len(p_ids)!=284 or mpa_map.get("R0131")!="R0131LFL-DNA":
        raise ValueError("Pre-specified 343/284 or special ID mapping incorrect")
    if any(not mpa_strict_hyphen[x] for x in p_ids & set(mpa_map) if x!="R0131"):
        raise ValueError("Unexpected non-hyphen ID")
    missing_in_mpa = sorted(p_ids - set(mpa_map.keys()))
    if missing_in_mpa:
        raise ValueError(f"Clinical subject IDs missing from MetaPhlAn table: {missing_in_mpa[:10]}")

    clin = prim.merge(bio, on="cand_id", how="inner", suffixes=("_prim", "_bio"))
    clin["mpa_col"] = clin["cand_id"].map(mpa_map)
    clin["strict_hyphen_id"] = clin["cand_id"].map(mpa_strict_hyphen)

    # Strict clinical field validation & encoding
    def req_col(df: pd.DataFrame, pat: str, label: str) -> str:
        hits = [c for c in df.columns if re.search(pat, str(c), re.IGNORECASE)]
        if len(hits)!=1:
            raise ValueError(f"Required clinical column '{label}' (pattern '{pat}') missing or ambiguous!")
        return str(hits[0])

    c_age = req_col(clin, r"^age$", "Age")
    c_sex = req_col(clin, r"^sex\s*\(", "Sex (F=1, M=0)")
    c_bmi = req_col(clin, r"^bmi$", "BMI")
    c_tg = req_col(clin, r"triglyceride", "Triglyceride (mmol/L)")
    c_ldl = req_col(clin, r"ldl\s*cholesterol", "LDL Cholesterol (mmol/L)")
    c_aht = req_col(clin, r"anti-?hypertensive", "Anti-hypertensive Agents")
    c_statin = req_col(clin, r"statin", "Statins")
    # Frozen v1.2.1 clinical audit field. "Other Lipid Lowering Agents" is a different variable.
    c_lipid = "Use of any lipid-lowering medication (Yes=1,No=0)"
    if list(prim.columns).count(c_lipid) != 1 or list(clin.columns).count(c_lipid) != 1:
        raise ValueError("Missing or ambiguous audited any-lipid-lowering field in Primary_data.csv")
    qc_log.append("[QC] Exact Primary_data.csv field: " + c_lipid)

    # Validate Sex is strictly in {0, 1} (preserving NaN)
    sex_num = pd.to_numeric(clin[c_sex], errors="coerce")
    bad_sex = sex_num.dropna()[~sex_num.dropna().isin([0.0, 1.0])]
    if len(bad_sex) > 0:
        raise ValueError(f"Invalid Sex values outside {{0, 1}}: {bad_sex.unique().tolist()}")

    clin["Age_num"] = pd.to_numeric(clin[c_age], errors="coerce")
    clin["age_senior"] = encode_age_senior(clin["Age_num"])
    clin["gender_male"] = np.where(sex_num.isin([0.0, 1.0]), 1.0 - sex_num, np.nan)
    clin["BMI_num"] = pd.to_numeric(clin[c_bmi], errors="coerce")
    clin["TG_raw"] = pd.to_numeric(clin[c_tg], errors="coerce")
    clin["lab_TG"] = np.log1p(np.clip(clin["TG_raw"].values, a_min=0.0, a_max=None))
    clin["lab_LDL"] = pd.to_numeric(clin[c_ldl], errors="coerce")
    clin["anti_htn"] = pd.to_numeric(clin[c_aht], errors="coerce")
    clin["statin_use"] = pd.to_numeric(clin[c_statin], errors="coerce")
    clin["lipid_med_use"] = pd.to_numeric(clin[c_lipid], errors="coerce")

    if (not np.isfinite(clin[["Age_num","gender_male","BMI_num","TG_raw","lab_LDL","anti_htn","statin_use","lipid_med_use"]].to_numpy(float)).all()
        or not clin[["anti_htn","statin_use","lipid_med_use"]].isin([0,1]).all().all()
        or clin.gender_male.sum()!=140 or int((clin.Age_num==65).sum())!=6
        or clin.age_senior.sum()!=0 or not (clin.loc[clin.cand_id=="R0414","Age_num"].tolist()==[39])
        or (clin[["BMI_num","TG_raw","lab_LDL"]]<=0).any().any()):
        raise ValueError("Clinical data disagree with complete-case blinded audit")
    matched_mpa_cols = clin["mpa_col"].tolist()
    return clin, mpa, matched_mpa_cols


def safe_spearman(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 3 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return np.nan
    return float(stats.spearmanr(y, p).statistic)


def safe_pearson(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) < 3 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return np.nan
    return float(stats.pearsonr(y, p).statistic)


def compute_zeroshot_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    vy = float(np.var(y))
    mse = float(np.mean((p - y) ** 2))
    b2 = float(np.mean(p - y) ** 2)
    mse_w = float(np.mean(((p - np.mean(p)) - (y - np.mean(y))) ** 2))
    cal_slope, cal_int = (np.polyfit(p, y, 1) if np.std(p) > 1e-12 else (np.nan, np.nan))
    return {
        "rho": safe_spearman(y, p),
        "pearson_r": safe_pearson(y, p),
        "raw_R2": 1.0 - mse / vy if vy > 1e-12 else np.nan,
        "cen_R2": 1.0 - mse_w / vy if vy > 1e-12 else np.nan,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(np.mean(np.abs(p - y))),
        "Bias2": b2,
        "Bias_share_pct": (b2 / mse * 100.0) if mse > 1e-12 else np.nan,
        "cal_intercept": float(cal_int),
        "cal_slope": float(cal_slope),
    }


def eval_zeroshot_with_bootstrap(
    y: np.ndarray, p_c1_m2: np.ndarray, p_c1_m1: np.ndarray, p_a2_m2: np.ndarray, p_a1_m2: np.ndarray, tag: str
) -> dict:
    m_c2 = compute_zeroshot_metrics(y, p_c1_m2)
    m_c1 = compute_zeroshot_metrics(y, p_c1_m1)
    m_a2 = compute_zeroshot_metrics(y, p_a2_m2)
    m_a1 = compute_zeroshot_metrics(y, p_a1_m2)

    rng = np.random.default_rng(stable_seed("HKU_ZS_BOOT", tag))
    n = len(y)
    arrs = {k: np.empty(N_BOOT_ZEROSHOT) for k in [
        "rho_c2", "d_rho_a2", "d_cen_a2", "d_raw_a2", "d_rmse_a2",
        "d_rho_c1", "d_cen_c1", "d_raw_c1", "d_rmse_c1",
    ]}
    for b in range(N_BOOT_ZEROSHOT):
        idx = rng.integers(0, n, size=n)
        yt = y[idx]
        pc2, pc1, pa2 = p_c1_m2[idx], p_c1_m1[idx], p_a2_m2[idx]
        vy = float(np.var(yt))
        rc2, rc1, ra2 = safe_spearman(yt, pc2), safe_spearman(yt, pc1), safe_spearman(yt, pa2)
        mse_c2, mse_c1, mse_a2 = float(np.mean((pc2 - yt) ** 2)), float(np.mean((pc1 - yt) ** 2)), float(np.mean((pa2 - yt) ** 2))
        w_c2 = float(np.mean(((pc2 - np.mean(pc2)) - (yt - np.mean(yt))) ** 2))
        w_c1 = float(np.mean(((pc1 - np.mean(pc1)) - (yt - np.mean(yt))) ** 2))
        w_a2 = float(np.mean(((pa2 - np.mean(pa2)) - (yt - np.mean(yt))) ** 2))
        arrs["rho_c2"][b] = rc2
        arrs["d_rho_a2"][b] = rc2 - ra2
        arrs["d_cen_a2"][b] = (w_a2 - w_c2) / vy if vy > 1e-12 else np.nan
        arrs["d_raw_a2"][b] = (mse_a2 - mse_c2) / vy if vy > 1e-12 else np.nan
        arrs["d_rmse_a2"][b] = float(np.sqrt(mse_c2) - np.sqrt(mse_a2))
        arrs["d_rho_c1"][b] = rc2 - rc1
        arrs["d_cen_c1"][b] = (w_c1 - w_c2) / vy if vy > 1e-12 else np.nan
        arrs["d_raw_c1"][b] = (mse_c1 - mse_c2) / vy if vy > 1e-12 else np.nan
        arrs["d_rmse_c1"][b] = float(np.sqrt(mse_c2) - np.sqrt(mse_c1))

    def ci(v):
        f = v[np.isfinite(v)]
        return (float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))) if len(f) else (np.nan, np.nan)

    extras = {}
    for label, ref in (("A2M2","a2"), ("C1M1","c1")):
        for metric,code in (("raw_R2","raw"),("RMSE","rmse")):
            prefix=f"C1M2_vs_{label}_delta_{metric}_ci_"
            extras[prefix+"lo"], extras[prefix+"hi"] = ci(arrs[f"d_{code}_{ref}"])
    for label,row in (("A1_M2",m_a1),("A2_M2",m_a2),("C1_M1",m_c1)):
        extras.update({label+"_"+k:v for k,v in row.items()})
    return {
        **extras, "tag": tag, "n": n,
        "C1_M2_rho": m_c2["rho"], "C1_M2_rho_ci_lo": ci(arrs["rho_c2"])[0], "C1_M2_rho_ci_hi": ci(arrs["rho_c2"])[1],
        "C1_M2_pearson_r": m_c2["pearson_r"], "C1_M2_raw_R2": m_c2["raw_R2"], "C1_M2_cen_R2": m_c2["cen_R2"],
        "C1_M2_RMSE": m_c2["RMSE"], "C1_M2_MAE": m_c2["MAE"], "C1_M2_Bias2": m_c2["Bias2"],
        "C1_M2_Bias_share_pct": m_c2["Bias_share_pct"], "C1_M2_cal_intercept": m_c2["cal_intercept"], "C1_M2_cal_slope": m_c2["cal_slope"],
        "C1_M1_rho": m_c1["rho"], "C1_M1_cen_R2": m_c1["cen_R2"], "C1_M1_raw_R2": m_c1["raw_R2"], "C1_M1_RMSE": m_c1["RMSE"],
        "A2_M2_rho": m_a2["rho"], "A2_M2_cen_R2": m_a2["cen_R2"], "A2_M2_raw_R2": m_a2["raw_R2"], "A2_M2_RMSE": m_a2["RMSE"],
        "A1_M2_rho": m_a1["rho"], "A1_M2_cen_R2": m_a1["cen_R2"],
        "C1M2_vs_A2M2_delta_rho": m_c2["rho"] - m_a2["rho"], "C1M2_vs_A2M2_delta_rho_ci_lo": ci(arrs["d_rho_a2"])[0], "C1M2_vs_A2M2_delta_rho_ci_hi": ci(arrs["d_rho_a2"])[1],
        "C1M2_vs_A2M2_delta_cen_R2": m_c2["cen_R2"] - m_a2["cen_R2"], "C1M2_vs_A2M2_delta_cen_R2_ci_lo": ci(arrs["d_cen_a2"])[0], "C1M2_vs_A2M2_delta_cen_R2_ci_hi": ci(arrs["d_cen_a2"])[1],
        "C1M2_vs_A2M2_delta_raw_R2": m_c2["raw_R2"] - m_a2["raw_R2"], "C1M2_vs_A2M2_delta_RMSE": m_c2["RMSE"] - m_a2["RMSE"],
        "C1M2_vs_C1M1_delta_rho": m_c2["rho"] - m_c1["rho"], "C1M2_vs_C1M1_delta_rho_ci_lo": ci(arrs["d_rho_c1"])[0], "C1M2_vs_C1M1_delta_rho_ci_hi": ci(arrs["d_rho_c1"])[1],
        "C1M2_vs_C1M1_delta_cen_R2": m_c2["cen_R2"] - m_c1["cen_R2"], "C1M2_vs_C1M1_delta_cen_R2_ci_lo": ci(arrs["d_cen_c1"])[0], "C1M2_vs_C1M1_delta_cen_R2_ci_hi": ci(arrs["d_cen_c1"])[1],
        "C1M2_vs_C1M1_delta_raw_R2": m_c2["raw_R2"] - m_c1["raw_R2"], "C1M2_vs_C1M1_delta_RMSE": m_c2["RMSE"] - m_c1["RMSE"],
    }


def eval_fewshot_calibration(
    y: np.ndarray, p_c1_m2: np.ndarray, p_c1_m1: np.ndarray, pr_c2: dict, tag: str
) -> list[dict]:
    """
    Strictly separate few-shot calibration (S5_C_M2_Int primary at k=20; S6 secondary).
    Includes nested Subject-Outer Bootstrap (B=200) x Inner Multi-Split (M=25) at k=20
    ensuring ZERO original subject overlap between calibration and test sets!
    """
    rows = []
    n = len(y)
    for k in K_GRID:
        if n <= k + 15:
            continue
        w_s6 = pr_c2["tau2_between"] / (pr_c2["tau2_between"] + pr_c2["sigma2_within"] / k)
        rng = np.random.default_rng(stable_seed("HKU_CAL_REP", tag, k))
        rmses = {s: np.empty(N_REP_CAL) for s in ["S0_C_M2", "S1_LocalDummy", "S5_C_M1", "S5_C_M2", "S6_C_M2"]}
        for r in range(N_REP_CAL):
            perm = rng.permutation(n)
            ci, ei = perm[:k], perm[k:]
            yc, ye = y[ci], y[ei]
            off2 = float(np.mean(yc - p_c1_m2[ci]))
            off1 = float(np.mean(yc - p_c1_m1[ci]))
            off6 = w_s6 * off2 + (1.0 - w_s6) * pr_c2["mu_0"]
            rmses["S0_C_M2"][r] = float(np.sqrt(np.mean((p_c1_m2[ei] - ye) ** 2)))
            rmses["S1_LocalDummy"][r] = float(np.sqrt(np.mean((np.mean(yc) - ye) ** 2)))
            rmses["S5_C_M1"][r] = float(np.sqrt(np.mean((p_c1_m1[ei] + off1 - ye) ** 2)))
            rmses["S5_C_M2"][r] = float(np.sqrt(np.mean((p_c1_m2[ei] + off2 - ye) ** 2)))
            rmses["S6_C_M2"][r] = float(np.sqrt(np.mean((p_c1_m2[ei] + off6 - ye) ** 2)))

        # Nested subject-outer bootstrap at primary k=20
        nested_ci = {c: (np.nan, np.nan) for c in ["S5M2_vs_S1", "S5M2_vs_S5M1", "S5M2_vs_S0CM2", "S6M2_vs_S5M2"]}
        if k == 20:
            rng_nb = np.random.default_rng(stable_seed("HKU_CAL_NESTED_BOOT", tag, k))
            ob = {c: np.empty(B_OUTER_K20) for c in nested_ci}
            for b in range(B_OUTER_K20):
                while True:
                    draw = rng_nb.integers(0, n, size=n)
                    uniq_u, cnt_u = np.unique(draw, return_counts=True)
                    if len(uniq_u) >= k + 10:
                        break
                inn = {c: np.empty(M_INNER_K20) for c in nested_ci}
                for m in range(M_INNER_K20):
                    pu = rng_nb.permutation(len(uniq_u))
                    cu, cw = uniq_u[pu[:k]], cnt_u[pu[:k]].astype(float)
                    eu, ew = uniq_u[pu[k:]], cnt_u[pu[k:]].astype(float)
                    yc_b, ye_b = y[cu], y[eu]
                    swc, swe = float(np.sum(cw)), float(np.sum(ew))
                    mu_yc = float(np.sum(yc_b * cw) / swc)
                    o1 = float(np.sum((yc_b - p_c1_m1[cu]) * cw) / swc)
                    o2 = float(np.sum((yc_b - p_c1_m2[cu]) * cw) / swc)
                    o6 = w_s6 * o2 + (1.0 - w_s6) * pr_c2["mu_0"]
                    r0 = float(np.sqrt(np.sum(ew * (p_c1_m2[eu] - ye_b) ** 2) / swe))
                    r1 = float(np.sqrt(np.sum(ew * (mu_yc - ye_b) ** 2) / swe))
                    r51 = float(np.sqrt(np.sum(ew * (p_c1_m1[eu] + o1 - ye_b) ** 2) / swe))
                    r52 = float(np.sqrt(np.sum(ew * (p_c1_m2[eu] + o2 - ye_b) ** 2) / swe))
                    r62 = float(np.sqrt(np.sum(ew * (p_c1_m2[eu] + o6 - ye_b) ** 2) / swe))
                    inn["S5M2_vs_S1"][m] = r1 - r52
                    inn["S5M2_vs_S5M1"][m] = r51 - r52
                    inn["S5M2_vs_S0CM2"][m] = r0 - r52
                    inn["S6M2_vs_S5M2"][m] = r52 - r62
                for c in nested_ci:
                    ob[c][b] = float(np.mean(inn[c]))
            for c in nested_ci:
                nested_ci[c] = (float(np.percentile(ob[c], 2.5)), float(np.percentile(ob[c], 97.5)))

        for cname, ref_k, new_k in [
            ("S5M2_vs_S1", "S1_LocalDummy", "S5_C_M2"),
            ("S5M2_vs_S5M1", "S5_C_M1", "S5_C_M2"),
            ("S5M2_vs_S0CM2", "S0_C_M2", "S5_C_M2"),
            ("S6M2_vs_S5M2", "S5_C_M2", "S6_C_M2"),
        ]:
            diff = rmses[ref_k] - rmses[new_k]
            rows.append({
                "tag": tag, "n": n, "n_test": n-k, "k": k, "is_primary_k20": (k == 20), "comparison": cname,
                "new_rmse_mean": float(np.mean(rmses[new_k])), "ref_rmse_mean": float(np.mean(rmses[ref_k])),
                "gain_mean_1000rep": float(np.mean(diff)),
                "gain_repeat_q025": float(np.percentile(diff, 2.5)), "gain_repeat_q975": float(np.percentile(diff, 97.5)),
                "harm_single_split_pct": float(np.mean(diff < 0) * 100.0),
                "nested_boot_mean_gain_ci_lo": nested_ci[cname][0], "nested_boot_mean_gain_ci_hi": nested_ci[cname][1],
            })
    return rows


def _evaluate(loaded_models, ver_rows, hku_data_dir, gmwi2_model_path, out_dir, qc_log):
    """Shared evaluation. The guarded runner owns file verification, run state and logging."""
    pd.DataFrame(ver_rows).to_csv(out_dir / "frozen_model_sha256_verification.csv", index=False)

    clin, mpa, matched_mpa_cols = load_and_match_hku_tables(hku_data_dir, qc_log)
    df = clin
    # Define ALL 7 pre-specified subsets (strictly from frozen clinical rules, NEVER outcomes!)
    SUBSETS = {
        "Primary_All_284": np.ones(len(df), dtype=bool),
        "Sens1_NoAntihypertensive_241": (df["anti_htn"] == 0).values,
        "Sens2_Age40to65_283": ((df["Age_num"] >= 40) & (df["Age_num"] <= 65)).values,
        "Sens3_Age40to65_NoAHT_240": ((df["Age_num"] >= 40) & (df["Age_num"] <= 65) & (df["anti_htn"] == 0)).values,
        "Sens4_StrictHyphenID_283": df["strict_hyphen_id"].values.astype(bool),
        "Sens5_NoStatins_260": (df["statin_use"] == 0).values,
        "Sens6_NoLipidLowering_257": (df["lipid_med_use"] == 0).values,
    }

    counts=[int(mask.sum()) for mask in SUBSETS.values()]
    if counts != [284,241,283,240,283,260,257]:
        raise ValueError(f"Blinded subset counts mismatch {counts}")
    qc_log.append(f"[QC] Prespecified clinical counts verified {counts}")
    outcomes = compute_official_gmwi2_and_shannon(mpa, matched_mpa_cols, gmwi2_model_path, qc_log)
    df = clin.merge(outcomes, on="mpa_col", how="left", validate="one_to_one", sort=False)
    if df.mpa_col.tolist()!=matched_mpa_cols:
        raise ValueError("Row order changed")
    if not np.isfinite(df[["GMWI2_v1_2","GMWI2_S_pos_v1_2","GMWI2_S_neg_v1_2"]].to_numpy(float)).all():
        raise ValueError("Undefined primary outcome. Retain lock for blinded-protocol deviation review.")
    qc_log.append(f"[QC] Shannon available {int(df.Shannon_v1_2.notna().sum())}/284")
    X1_full = df[["age_senior", "gender_male", "BMI_num"]].values.astype(float)
    X2_full = df[["age_senior", "gender_male", "BMI_num", "lab_TG", "lab_LDL"]].values.astype(float)

    zs_rows, cal_rows, exp_rows = [], [], []
    # Run primary 5-cohort frozen models on ALL subsets, plus Sens7 (4-cohort Excl-Karlsson frozen models) on Primary_All_284!
    panel_subset_pairs = [("Primary_TG_LDL_5Cohorts", sname, smask) for sname, smask in SUBSETS.items()]
    panel_subset_pairs.append(("Primary_Excl_Karlsson_4Cohorts", "Sens7_ExclKarlsson4Coh_Primary284", SUBSETS["Primary_All_284"]))

    for pname, sname, smask in panel_subset_pairs:
        b_prim = loaded_models["primary"][pname]
        valid = smask & np.isfinite(df["GMWI2_v1_2"].values)
        y = df.loc[valid, "GMWI2_v1_2"].values.astype(float)
        X1_s = transform_frozen(X1_full[valid], b_prim["preproc_M1"])
        X2_s = transform_frozen(X2_full[valid], b_prim["preproc_M2"])

        p_c1_m2 = b_prim["C1_M2"]["intercept_zeroshot"] + X2_s @ np.asarray(b_prim["C1_M2"]["coef"])
        p_c1_m1 = b_prim["C1_M1"]["intercept_zeroshot"] + X1_s @ np.asarray(b_prim["C1_M1"]["coef"])
        p_a2_m2 = b_prim["A2_M2"]["intercept"] + X2_s @ np.asarray(b_prim["A2_M2"]["coef"])
        p_a1_m2 = b_prim["A1_M2"]["intercept"] + X2_s @ np.asarray(b_prim["A1_M2"]["coef"])

        tag = f"{pname}__{sname}"
        zs_rows.append(eval_zeroshot_with_bootstrap(y, p_c1_m2, p_c1_m1, p_a2_m2, p_a1_m2, tag))
        if sname in {"Primary_All_284", "Sens1_NoAntihypertensive_241", "Sens5_NoStatins_260", "Sens6_NoLipidLowering_257", "Sens7_ExclKarlsson4Coh_Primary284"}:
            cal_rows.extend(eval_fewshot_calibration(y, p_c1_m2, p_c1_m1, b_prim["shrinkage_prior_C1_M2"], tag))

    # Exploratory endpoints (S_pos, S_neg, Shannon) on Primary_All_284 for BOTH 5-cohort and 4-cohort frozen models
    for pname in ["Primary_TG_LDL_5Cohorts", "Primary_Excl_Karlsson_4Cohorts"]:
        preds_exp = {}
        for tgt in ["GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]:
            be = loaded_models["exploratory"][tgt][pname]
            valid = np.isfinite(df[tgt].values)
            yt = df.loc[valid, tgt].values.astype(float)
            p1 = be["C1_M1"]["intercept_zeroshot"] + transform_frozen(X1_full[valid], be["preproc_M1"]) @ np.asarray(be["C1_M1"]["coef"])
            p2 = be["C1_M2"]["intercept_zeroshot"] + transform_frozen(X2_full[valid], be["preproc_M2"]) @ np.asarray(be["C1_M2"]["coef"])
            preds_exp[tgt] = (valid, yt, p1, p2)

            if len(yt)<3:
                exp_rows.append({"panel":pname,"endpoint_EXPLORATORY":tgt,"n":len(yt),"status":"NOT_ESTIMABLE"})
                continue
            rng = np.random.default_rng(stable_seed("HKU_EXP_BOOT", pname, tgt))
            b_r2, b_dr = np.empty(N_BOOT_ZEROSHOT), np.empty(N_BOOT_ZEROSHOT)
            for b in range(N_BOOT_ZEROSHOT):
                idx = rng.integers(0, len(yt), size=len(yt))
                r1, r2 = safe_spearman(yt[idx], p1[idx]), safe_spearman(yt[idx], p2[idx])
                b_r2[b], b_dr[b] = r2, r2 - r1
            exp_rows.append({
                "panel": pname, "endpoint_EXPLORATORY": tgt, "n": len(yt),
                "C1_M1_rho": safe_spearman(yt, p1), "C1_M2_rho": safe_spearman(yt, p2),
                "C1_M2_rho_ci_lo": float(np.nanpercentile(b_r2, 2.5)), "C1_M2_rho_ci_hi": float(np.nanpercentile(b_r2, 97.5)),
                "lipid_delta_rho": safe_spearman(yt, p2) - safe_spearman(yt, p1),
                "lipid_delta_rho_ci_lo": float(np.nanpercentile(b_dr, 2.5)), "lipid_delta_rho_ci_hi": float(np.nanpercentile(b_dr, 97.5)),
            })

        # Paired S_pos vs S_neg asymmetry & lipid-increment asymmetry (exploratory!)
        vp, yp, p1p, p2p = preds_exp["GMWI2_S_pos_v1_2"]
        vn, yn, p1n, p2n = preds_exp["GMWI2_S_neg_v1_2"]
        if np.array_equal(vp, vn):
            rng = np.random.default_rng(stable_seed("HKU_EXP_ASYM", pname))
            b_dm2, b_dlip = np.empty(N_BOOT_ZEROSHOT), np.empty(N_BOOT_ZEROSHOT)
            for b in range(N_BOOT_ZEROSHOT):
                idx = rng.integers(0, len(yp), size=len(yp))
                rp1, rp2 = safe_spearman(yp[idx], p1p[idx]), safe_spearman(yp[idx], p2p[idx])
                rn1, rn2 = safe_spearman(yn[idx], p1n[idx]), safe_spearman(yn[idx], p2n[idx])
                b_dm2[b] = rp2 - rn2
                b_dlip[b] = (rp2 - rp1) - (rn2 - rn1)
            exp_rows.append({
                "panel": pname, "endpoint_EXPLORATORY": "ASYM_Spos_minus_Sneg", "n": len(yp),
                "C1_M1_rho": safe_spearman(yp, p1p) - safe_spearman(yn, p1n),
                "C1_M2_rho": safe_spearman(yp, p2p) - safe_spearman(yn, p2n),
                "C1_M2_rho_ci_lo": float(np.nanpercentile(b_dm2, 2.5)), "C1_M2_rho_ci_hi": float(np.nanpercentile(b_dm2, 97.5)),
                "lipid_delta_rho": (safe_spearman(yp, p2p) - safe_spearman(yp, p1p)) - (safe_spearman(yn, p2n) - safe_spearman(yn, p1n)),
                "lipid_delta_rho_ci_lo": float(np.nanpercentile(b_dlip, 2.5)), "lipid_delta_rho_ci_hi": float(np.nanpercentile(b_dlip, 97.5)),
            })

    if ([r["n"] for r in zs_rows]!=counts+[284] or len(cal_rows)!=100 or len(exp_rows)!=8):
        raise ValueError("Incomplete result sets")
    pd.DataFrame(zs_rows).to_csv(out_dir / "hku_zeroshot_results.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(out_dir / "hku_fewshot_calibration_results.csv", index=False)
    pd.DataFrame(exp_rows).to_csv(out_dir / "hku_exploratory_endpoints_results.csv", index=False)
    return {"n_matched":len(df), "subset_counts":dict(zip(SUBSETS,counts)),
            "gmwi2_official_max_abs_diff":float(outcomes["GMWI2_max_abs_diff_vs_official"].iloc[0]),
            "rows":[len(zs_rows),len(cal_rows),len(exp_rows)]}
