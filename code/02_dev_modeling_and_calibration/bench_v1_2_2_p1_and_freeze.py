#!/usr/bin/env python3
"""
Benchmark v1.2.2 — Kernel B (yanzi6642, Free CPU).
Mounts:
  - yanzi6642/bench-v1-2-p0-audit-fix (v1.2 clean repo + clone manifest)
  - yanzi6642/bench-v1-data-readiness-repo (raw species parquet + GMWI2_model.joblib)

Executes strictly isolated v1.2.2 P1-1, P1-2, P1-3, P1-4, and P2 Model Freezing:
  - P1-3: Deterministic SHA-256 stable seeding (ZERO Python built-in hash()!) + TWO independent
          fresh Python child processes with different PYTHONHASHSEED verifying bit-for-bit identity.
  - P1-1: Fair S_pos vs S_neg Asymmetry Nulls:
          * Version A: 1,000x matched random feature sets with IDENTICAL fixed alpha=50 for real & nulls
          * Version B: 1,000x matched random feature sets with IDENTICAL strict nested GroupKFold CV
                       (accelerated via exact vectorized Ridge matrix solve across all 1,000 targets!)
          * Strict matching: exact taxon count, taxonomic rank matching, training-only prevalence matching,
            weight magnitude matching, ZERO duplicates within a set, STRICTLY DISJOINT pos/neg sets!
          * Outputs 05_asymmetry_fair_null_fixed_alpha.csv, 06_asymmetry_fair_null_nested_cv.csv,
            07_asymmetry_matching_diagnostics.csv, 08_asymmetry_multiplicity_adjusted.csv
            (including M1, M2, M2-M1 lipid increment + paired CIs, BH-FDR & Holm multiplicity adjustment,
             and exact per-cohort covariate missingness for read depth, richness, Shannon).
  - P1-2: Revised Subject-Level Calibration Bootstrap (k=5,10,20,30,50; focus k=20):
          * Resamples subjects at the subject level and splits by UNIQUE original subject ID so NO
            original subject ever enters both calibration and test sets in the same draw!
          * Re-estimates calibration intercept, shrinkage intercept, and test RMSE inside every draw.
          * Explicitly audits MetaCardis Excl-Karlsson S6 39.9% vs S5 2.6% shrinkage prior instability.
          * Outputs 09_calibration_revised_inference.csv, 10_calibration_contribution_decomposition.csv,
            P1_2_shrinkage_prior_diagnostics.csv.
  - P1-4: LMM Boundary Warning & Identifiability Audit (especially 4-cohort Excl-Karlsson holdout
          MetaCardis where random-intercept variance = 0). Outputs P1_4_lmm_identifiability_audit.csv.
  - P2:   Freezes BOTH 5-cohort (N=972) and 4-cohort Excl-Karlsson (N=827) development models
          (coefficients, intercepts, alphas, medians, winsor bounds, z-scalers, shrinkage priors,
           feature order, package versions, SHA-256 hashes) WITHOUT touching HKU outcomes!
          Outputs 14_frozen_development_model_manifest.json + frozen_models/*.joblib.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "statsmodels", "joblib", "pyarrow"], check=True)

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
import statsmodels.formula.api as smf

ART_ROOT = Path("/kaggle/working/run_artifacts")
TAB_DIR = ART_ROOT / "tables"
MOD_DIR = ART_ROOT / "frozen_models"
REPRO_DIR = ART_ROOT / "repro"
for d in (ART_ROOT, TAB_DIR, MOD_DIR, REPRO_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = ART_ROOT / "run.log"
BASE_SEED = 20261228
ALPHAS = np.logspace(-2, 4, 25)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def stable_seed(*parts: object) -> int:
    """Process-independent deterministic 31-bit seed via SHA-256 (ZERO Python hash()!)."""
    raw = "|".join([str(BASE_SEED)] + [str(p) for p in parts]).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % (2**31 - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_log1p_skewed(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    skewed = {"lab_TG", "lab_hsCRP", "lab_ALT", "lab_AST", "lab_TBIL", "lab_Insulin"}
    out = df[cols].apply(pd.to_numeric, errors="coerce").copy()
    for c in cols:
        if c in skewed:
            out[c] = np.log1p(np.clip(out[c].values, a_min=0.0, a_max=None))
    return out.values.astype(float)


def fit_fold_preproc_params(X_tr: np.ndarray) -> dict:
    """Order: (1) median impute -> (2) 1%/99% winsorize -> (3) z-score standardize."""
    med = np.nanmedian(X_tr, axis=0)
    tr = np.where(np.isnan(X_tr), med[None, :], X_tr)
    lo = np.percentile(tr, 1, axis=0)
    hi = np.percentile(tr, 99, axis=0)
    tr = np.clip(tr, lo, hi)
    mu = np.mean(tr, axis=0)
    sd = np.std(tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return {"median": med, "winsor_lo": lo, "winsor_hi": hi, "mean": mu, "std": sd}


def transform_with_params(X: np.ndarray, params: dict) -> np.ndarray:
    out = np.where(np.isnan(X), params["median"][None, :], X)
    out = np.clip(out, params["winsor_lo"], params["winsor_hi"])
    return (out - params["mean"]) / params["std"]


def fit_fold_preproc(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = fit_fold_preproc_params(X_tr)
    return transform_with_params(X_tr, p), transform_with_params(X_te, p)


def within_study_center_mat(X: np.ndarray, Y: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = np.zeros_like(X)
    Yc = np.zeros_like(Y)
    for s in np.unique(g):
        m = (g == s)
        Xc[m] = X[m] - X[m].mean(axis=0, keepdims=True)
        Yc[m] = Y[m] - Y[m].mean(axis=0, keepdims=True)
    return Xc, Yc


def strict_nested_cv_ridge_multi(
    X_tr_raw: np.ndarray,
    Y_tr: np.ndarray,  # (n_tr, M)
    g_tr: np.ndarray,
    X_te_raw: np.ndarray,
    mode: str = "within_centered",
) -> tuple[np.ndarray, np.ndarray]:
    """
    EXACT vectorized strict nested GroupKFold CV for M targets simultaneously!
    Inside every inner fold (ti, vi):
      1. Re-fits preproc strictly on X_tr_raw[ti]
      2. Re-fits within-study centering strictly on (ti, g_tr[ti])
      3. Evaluates EVERY target j=1..M across all 25 alphas using centered validation MSE
      4. Selects per-target optimal alpha_j and refits on full outer training fold!
    Returns: (preds_te (n_te, M), best_alphas (M,))
    """
    n_tr, p_dim = X_tr_raw.shape
    M = Y_tr.shape[1]
    uniq = np.unique(g_tr)
    gkf = GroupKFold(n_splits=len(uniq))
    splits = list(gkf.split(X_tr_raw, Y_tr[:, 0], g_tr))

    # Precompute inner-fold centered/pooled matrices ONCE (depends only on X & g, NOT on Y!)
    cv_mse = np.zeros((len(ALPHAS), M), dtype=float)
    eye_p = np.eye(p_dim)

    for ti, vi in splits:
        X_ti, X_vi = fit_fold_preproc(X_tr_raw[ti], X_tr_raw[vi])
        g_ti = g_tr[ti]
        Y_ti, Y_vi = Y_tr[ti], Y_tr[vi]
        Y_vi_c = Y_vi - Y_vi.mean(axis=0, keepdims=True)
        X_vi_c = X_vi - X_vi.mean(axis=0, keepdims=True)

        if mode == "within_centered":
            X_ti_c, Y_ti_c = within_study_center_mat(X_ti, Y_ti, g_ti)
            XtX = X_ti_c.T @ X_ti_c
            XtY = X_ti_c.T @ Y_ti_c  # (p, M)
        elif mode == "pooled":
            X_ti_c = X_ti - X_ti.mean(axis=0, keepdims=True)
            Y_ti_c = Y_ti - Y_ti.mean(axis=0, keepdims=True)
            XtX = X_ti_c.T @ X_ti_c
            XtY = X_ti_c.T @ Y_ti_c
        else:
            raise ValueError(mode)

        for ai, a in enumerate(ALPHAS):
            B = np.linalg.solve(XtX + a * eye_p, XtY)  # (p, M)
            P_vi_c = X_vi_c @ B  # centered predictions on vi
            cv_mse[ai] += np.mean((P_vi_c - Y_vi_c) ** 2, axis=0)

    best_ai = np.argmin(cv_mse, axis=0)  # (M,)
    best_alphas = ALPHAS[best_ai]

    # Refit on full outer training fold per unique chosen alpha
    X_tr, X_te = fit_fold_preproc(X_tr_raw, X_te_raw)
    if mode == "within_centered":
        Xc_tr, Yc_tr = within_study_center_mat(X_tr, Y_tr, g_tr)
        XtX_f = Xc_tr.T @ Xc_tr
        XtY_f = Xc_tr.T @ Yc_tr
        y_bar = Y_tr.mean(axis=0, keepdims=True)
    else:
        Xc_tr = X_tr - X_tr.mean(axis=0, keepdims=True)
        Yc_tr = Y_tr - Y_tr.mean(axis=0, keepdims=True)
        XtX_f = Xc_tr.T @ Xc_tr
        XtY_f = Xc_tr.T @ Yc_tr
        y_bar = Y_tr.mean(axis=0, keepdims=True)

    preds_te = np.zeros((len(X_te), M), dtype=float)
    for ai in np.unique(best_ai):
        cols = np.where(best_ai == ai)[0]
        B = np.linalg.solve(XtX_f + ALPHAS[ai] * eye_p, XtY_f[:, cols])
        preds_te[:, cols] = y_bar[:, cols] + X_te @ B
    return preds_te, best_alphas


def fixed_alpha_ridge_multi(
    X_tr_raw: np.ndarray, Y_tr: np.ndarray, g_tr: np.ndarray, X_te_raw: np.ndarray, alpha: float = 50.0
) -> np.ndarray:
    X_tr, X_te = fit_fold_preproc(X_tr_raw, X_te_raw)
    Xc_tr, Yc_tr = within_study_center_mat(X_tr, Y_tr, g_tr)
    p_dim = X_tr.shape[1]
    B = np.linalg.solve(Xc_tr.T @ Xc_tr + alpha * np.eye(p_dim), Xc_tr.T @ Yc_tr)
    return Y_tr.mean(axis=0, keepdims=True) + X_te @ B


def get_tax_rank(taxon: str) -> str:
    term = taxon.split("|")[-1]
    return term.split("__")[0] if "__" in term else "unk"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def holm_bonf(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    prev = 0.0
    for i in range(n):
        val = max(prev, ranked[i] * (n - i))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def estimate_shrinkage_prior_with_diag(
    tr_df: pd.DataFrame, demo_cols: list[str], lab_cols: list[str], tgt: str, mode: str
) -> dict:
    """Strict internal LOSO shrinkage prior estimation with full diagnostic trace."""
    tr_cohs = sorted(tr_df["cohort"].unique())
    offsets, wvars, study_names = [], [], []
    for h_in in tr_cohs:
        t_in = tr_df[tr_df["cohort"] != h_in]
        v_in = tr_df[tr_df["cohort"] == h_in]
        X_in_tr = np.hstack([t_in[demo_cols].values, apply_log1p_skewed(t_in, lab_cols)]) if lab_cols else t_in[demo_cols].values.astype(float)
        X_in_va = np.hstack([v_in[demo_cols].values, apply_log1p_skewed(v_in, lab_cols)]) if lab_cols else v_in[demo_cols].values.astype(float)
        p_va, _ = strict_nested_cv_ridge_multi(X_in_tr, t_in[[tgt]].values.astype(float), t_in["cohort"].values, X_in_va, mode=mode)
        res = v_in[tgt].values.astype(float) - p_va[:, 0]
        offsets.append(float(np.mean(res)))
        wvars.append(float(np.var(res, ddof=1)))
        study_names.append(h_in)
    mu_0 = float(np.mean(offsets))
    tau2 = max(1e-4, float(np.var(offsets, ddof=1))) if len(offsets) >= 2 else 1.0
    sig2 = max(1e-4, float(np.mean(wvars))) if wvars else 1.0
    return {
        "n_train_studies": len(offsets),
        "train_study_names": ";".join(study_names),
        "internal_study_offsets": [round(x, 4) for x in offsets],
        "mu_0": mu_0, "tau2_between": tau2, "sigma2_within": sig2,
    }


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2.2 Kernel B (P1-1 Fair Nulls + P1-2 Revised Cal Boot + P1-3 Repro + P1-4 LMM + P2 Freeze) ===")

    v12_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_clinical_v1_2.csv", recursive=True)
    v12_dir = Path(v12_hits[0]).parent
    clone_info = json.loads((v12_dir / "clone_dedup_manifest.json").read_text(encoding="utf-8"))
    drop_by_study: dict[str, set[str]] = {}
    for pair in clone_info.get("pairs", []):
        drop_by_study.setdefault(pair["drop_study"], set()).add(str(pair["drop_sample"]))

    COH5 = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]
    COH4 = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "YuJ_2015"]
    DEMO_COLS = ["age_senior", "gender_male", "BMI_num"]
    LAB_COLS = ["lab_TG", "lab_LDL"]
    PANELS = {"Primary_TG_LDL_5Cohorts": COH5, "Primary_Excl_Karlsson_4Cohorts": COH4}

    frames = []
    input_file_hashes = {}
    for st in COH5:
        cp = v12_dir / f"{st}_clinical_v1_2.csv"
        input_file_hashes[cp.name] = sha256_file(cp)
        c = pd.read_csv(cp, low_memory=False)
        if st in drop_by_study:
            c = c[~c["sample_id"].astype(str).isin(drop_by_study[st])].copy()
        cu = c.drop_duplicates("subject_id").copy()
        cu["cohort"] = st
        frames.append(cu)
    df_cc = pd.concat(frames, ignore_index=True).dropna(subset=DEMO_COLS + LAB_COLS + ["GMWI2_v1_2", "GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]).copy()
    log(f"Loaded Primary Complete-Case N={len(df_cc)}: {df_cc['cohort'].value_counts().to_dict()}")

    # ========================================================================
    # P1-1: FAIR S_pos vs S_neg ASYMMETRY NULLS (1,000x FIXED + 1,000x NESTED CV)
    # ========================================================================
    log("=== P1-1: Fair S_pos vs S_neg Asymmetry Nulls (1,000x Fixed alpha=50 + 1,000x Strict Nested CV) ===")
    sp_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_species.parquet", recursive=True)
    sp_dir = Path(sp_hits[0]).parent
    mdl_hits = glob.glob("/kaggle/input/**/GMWI2_model.joblib", recursive=True)
    gmwi2_mdl = joblib.load(mdl_hits[0])
    feat_names = list(gmwi2_mdl.feature_names_in_)
    coefs = np.asarray(gmwi2_mdl.coef_).ravel() if hasattr(gmwi2_mdl, "coef_") else np.asarray(gmwi2_mdl.steps[-1][1].coef_).ravel()
    pos_feats = {f: float(c) for f, c in zip(feat_names, coefs) if c > 0}
    neg_feats = {f: float(c) for f, c in zip(feat_names, coefs) if c < 0}

    cohort_sp_mats: dict[str, pd.DataFrame] = {}
    cohort_richness: dict[str, pd.Series] = {}
    for st in COH5:
        mat = pd.read_parquet(sp_dir / f"{st}_species.parquet")
        mat.index = mat.index.astype(str)
        mat.columns = mat.columns.astype(str)
        sub_ids = [str(s) for s in df_cc.loc[df_cc["cohort"] == st, "sample_id"] if str(s) in mat.columns]
        m_sub = mat[sub_ids].astype(float) / 100.0
        cohort_sp_mats[st] = m_sub
        is_s = m_sub.index.str.contains(r"\|s__", regex=True) & ~m_sub.index.str.contains(r"\|t__", regex=True)
        cohort_richness[st] = (m_sub.loc[is_s] > 1e-5).sum(axis=0)

    # Pull raw number_reads to audit exact covariate missingness
    reads_map: dict[str, float] = {}
    try:
        rm_p = Path("/tmp/cMD_reads_v122.csv")
        urllib.request.urlretrieve("https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/extdata/sampleMetadata.csv", rm_p)
        rm = pd.read_csv(rm_p, usecols=["study_name", "sample_id", "number_reads"], low_memory=False)
        rm = rm[rm["study_name"].isin(COH5)]
        reads_map = dict(zip(rm["sample_id"].astype(str), pd.to_numeric(rm["number_reads"], errors="coerce")))
    except Exception as e:
        log(f"  [WARN] reads download failed: {e}")

    N_NULL = 1000
    fixed_rows, nested_rows, diag_rows, mult_rows = [], [], [], []
    t_p11 = time.time()

    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        for holdout in coh_list:
            tr_cohs = [c for c in coh_list if c != holdout]
            tr_df = sub[sub["cohort"] != holdout].copy()
            te_df = sub[sub["cohort"] == holdout].copy()
            g_tr = tr_df["cohort"].values

            X1_tr_raw = tr_df[DEMO_COLS].values.astype(float)
            X1_te_raw = te_df[DEMO_COLS].values.astype(float)
            X2_tr_raw = np.hstack([X1_tr_raw, apply_log1p_skewed(tr_df, LAB_COLS)])
            X2_te_raw = np.hstack([X1_te_raw, apply_log1p_skewed(te_df, LAB_COLS)])

            # Real S_pos and S_neg targets
            Y_real_tr = tr_df[["GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2"]].values.astype(float)
            Y_real_te = te_df[["GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2"]].values.astype(float)

            # Version A: Fixed alpha=50 for BOTH real M1/M2 and nulls
            p1_real_fix = fixed_alpha_ridge_multi(X1_tr_raw, Y_real_tr, g_tr, X1_te_raw, alpha=50.0)
            p2_real_fix = fixed_alpha_ridge_multi(X2_tr_raw, Y_real_tr, g_tr, X2_te_raw, alpha=50.0)

            # Version B: Strict Nested CV for BOTH real M1/M2 and nulls
            p1_real_ncv, a1_real = strict_nested_cv_ridge_multi(X1_tr_raw, Y_real_tr, g_tr, X1_te_raw, mode="within_centered")
            p2_real_ncv, a2_real = strict_nested_cv_ridge_multi(X2_tr_raw, Y_real_tr, g_tr, X2_te_raw, mode="within_centered")

            # Build training-only taxon pool with rank + prevalence metadata
            common_taxa = sorted(set.intersection(*(set(cohort_sp_mats[c].index) for c in tr_cohs)))
            taxa_to_i = {t: i for i, t in enumerate(common_taxa)}
            tr_bin_all = np.hstack([(cohort_sp_mats[c].loc[common_taxa] > 1e-5).values.astype(float) for c in tr_cohs])
            tr_prev = tr_bin_all.mean(axis=1)

            pos_in_tr = [t for t in pos_feats if t in taxa_to_i]
            neg_in_tr = [t for t in neg_feats if t in taxa_to_i]
            pos_ranks = [get_tax_rank(t) for t in pos_in_tr]
            neg_ranks = [get_tax_rank(t) for t in neg_in_tr]
            pos_prevs = np.array([tr_prev[taxa_to_i[t]] for t in pos_in_tr])
            neg_prevs = np.array([tr_prev[taxa_to_i[t]] for t in neg_in_tr])
            pos_w_vals = np.array([pos_feats[t] for t in pos_in_tr])
            neg_w_vals = np.array([neg_feats[t] for t in neg_in_tr])

            # Candidate pool: non-GMWI2 taxa with training prevalence > 0.005
            pool_idx = np.array([i for i, t in enumerate(common_taxa) if t not in pos_feats and t not in neg_feats and tr_prev[i] > 0.005])
            pool_taxa = [common_taxa[i] for i in pool_idx]
            pool_prev = tr_prev[pool_idx]
            pool_ranks = np.array([get_tax_rank(t) for t in pool_taxa])

            # Assemble presence matrices aligned to tr_df & te_df
            tr_pres = np.zeros((len(tr_df), len(pool_taxa)), dtype=float)
            for ri, (_, r) in enumerate(tr_df.iterrows()):
                mat = cohort_sp_mats[r["cohort"]]
                sid = str(r["sample_id"])
                if sid in mat.columns:
                    tr_pres[ri, :] = (mat.loc[pool_taxa, sid].values > 1e-5).astype(float)
            te_mat = cohort_sp_mats[holdout]
            te_pres = np.zeros((len(te_df), len(pool_taxa)), dtype=float)
            avail_te = [t in te_mat.index for t in pool_taxa]
            te_taxa_in = [t for t, ok in zip(pool_taxa, avail_te) if ok]
            te_cols_in = [i for i, ok in enumerate(avail_te) if ok]
            for ri, sid in enumerate(te_df["sample_id"].astype(str)):
                if sid in te_mat.columns:
                    te_pres[ri, te_cols_in] = (te_mat.loc[te_taxa_in, sid].values > 1e-5).astype(float)

            # Generate 1,000 strictly disjoint, rank+prevalence+count+weight matched pos & neg null targets!
            rng = np.random.default_rng(stable_seed("P1_1_nulls", pname, holdout))
            Y_tr_npos = np.zeros((len(tr_df), N_NULL), dtype=float)
            Y_te_npos = np.zeros((len(te_df), N_NULL), dtype=float)
            Y_tr_nneg = np.zeros((len(tr_df), N_NULL), dtype=float)
            Y_te_nneg = np.zeros((len(te_df), N_NULL), dtype=float)

            rank_exact_hits, rank_fallbacks, prev_abs_errs = 0, 0, []
            disjoint_violations, dup_violations = 0, 0

            for rep in range(N_NULL):
                used_global: set[int] = set()
                def draw_set(target_prevs, target_ranks, w_vals):
                    nonlocal rank_exact_hits, rank_fallbacks
                    chosen = []
                    for tp, trk in zip(target_prevs, target_ranks):
                        same_rank = np.where(pool_ranks == trk)[0]
                        avail_same = [int(i) for i in same_rank if int(i) not in used_global]
                        if avail_same:
                            dists = np.abs(pool_prev[avail_same] - tp)
                            order = np.argsort(dists)
                            top_k = [avail_same[o] for o in order[:min(10, len(order))]]
                            pick = int(rng.choice(top_k))
                            rank_exact_hits += 1
                        else:
                            avail_any = [i for i in range(len(pool_taxa)) if i not in used_global]
                            dists = np.abs(pool_prev[avail_any] - tp)
                            order = np.argsort(dists)
                            top_k = [avail_any[o] for o in order[:min(10, len(order))]]
                            pick = int(rng.choice(top_k))
                            rank_fallbacks += 1
                        chosen.append(pick)
                        used_global.add(pick)
                        prev_abs_errs.append(abs(float(pool_prev[pick]) - float(tp)))
                    w_perm = rng.permutation(w_vals)
                    return np.array(chosen), w_perm

                idx_p, w_p = draw_set(pos_prevs, pos_ranks, pos_w_vals)
                idx_n, w_n = draw_set(neg_prevs, neg_ranks, neg_w_vals)
                if len(set(idx_p)) != len(idx_p) or len(set(idx_n)) != len(idx_n):
                    dup_violations += 1
                if len(set(idx_p) & set(idx_n)) > 0:
                    disjoint_violations += 1

                Y_tr_npos[:, rep] = tr_pres[:, idx_p] @ w_p
                Y_te_npos[:, rep] = te_pres[:, idx_p] @ w_p
                Y_tr_nneg[:, rep] = tr_pres[:, idx_n] @ w_n
                Y_te_nneg[:, rep] = te_pres[:, idx_n] @ w_n

            # Evaluate Version A (Fixed alpha=50) across all 1,000 nulls
            p_npos_fix = fixed_alpha_ridge_multi(X2_tr_raw, Y_tr_npos, g_tr, X2_te_raw, alpha=50.0)
            p_nneg_fix = fixed_alpha_ridge_multi(X2_tr_raw, Y_tr_nneg, g_tr, X2_te_raw, alpha=50.0)

            # Evaluate Version B (Strict Nested CV) across all 1,000 nulls!
            p_npos_ncv, _ = strict_nested_cv_ridge_multi(X2_tr_raw, Y_tr_npos, g_tr, X2_te_raw, mode="within_centered")
            p_nneg_ncv, _ = strict_nested_cv_ridge_multi(X2_tr_raw, Y_tr_nneg, g_tr, X2_te_raw, mode="within_centered")

            def col_spearman(Y_true, P_mat):
                out = np.zeros(Y_true.shape[1])
                for j in range(Y_true.shape[1]):
                    if np.std(Y_true[:, j]) > 1e-8 and np.std(P_mat[:, j]) > 1e-8:
                        out[j] = stats.spearmanr(Y_true[:, j], P_mat[:, j]).statistic
                return out

            r_npos_fix, r_nneg_fix = col_spearman(Y_te_npos, p_npos_fix), col_spearman(Y_te_nneg, p_nneg_fix)
            r_npos_ncv, r_nneg_ncv = col_spearman(Y_te_npos, p_npos_ncv), col_spearman(Y_te_nneg, p_nneg_ncv)

            real_pos_fix = float(stats.spearmanr(Y_real_te[:, 0], p2_real_fix[:, 0]).statistic)
            real_neg_fix = float(stats.spearmanr(Y_real_te[:, 1], p2_real_fix[:, 1]).statistic)
            real_pos_ncv = float(stats.spearmanr(Y_real_te[:, 0], p2_real_ncv[:, 0]).statistic)
            real_neg_ncv = float(stats.spearmanr(Y_real_te[:, 1], p2_real_ncv[:, 1]).statistic)
            real_pos_m1_ncv = float(stats.spearmanr(Y_real_te[:, 0], p1_real_ncv[:, 0]).statistic)
            real_neg_m1_ncv = float(stats.spearmanr(Y_real_te[:, 1], p1_real_ncv[:, 1]).statistic)

            # Paired subject-level bootstrap (1,000x) for M2 asymmetry AND M2-M1 lipid increment asymmetry
            rng_b = np.random.default_rng(stable_seed("P1_1_boot", pname, holdout))
            n_te = len(te_df)
            b_dpos_lip, b_dneg_lip, b_diff_m2, b_diff_lip = np.empty(1000), np.empty(1000), np.empty(1000), np.empty(1000)
            for b in range(1000):
                idx = rng_b.integers(0, n_te, size=n_te)
                rp1 = stats.spearmanr(Y_real_te[idx, 0], p1_real_ncv[idx, 0]).statistic
                rp2 = stats.spearmanr(Y_real_te[idx, 0], p2_real_ncv[idx, 0]).statistic
                rn1 = stats.spearmanr(Y_real_te[idx, 1], p1_real_ncv[idx, 1]).statistic
                rn2 = stats.spearmanr(Y_real_te[idx, 1], p2_real_ncv[idx, 1]).statistic
                b_dpos_lip[b] = rp2 - rp1
                b_dneg_lip[b] = rn2 - rn1
                b_diff_m2[b] = rp2 - rn2
                b_diff_lip[b] = (rp2 - rp1) - (rn2 - rn1)

            diff_fix = r_npos_fix - r_nneg_fix
            diff_ncv = r_npos_ncv - r_nneg_ncv
            p_emp_fix = float((np.sum(diff_fix >= (real_pos_fix - real_neg_fix)) + 1) / (N_NULL + 1))
            p_emp_ncv = float((np.sum(diff_ncv >= (real_pos_ncv - real_neg_ncv)) + 1) / (N_NULL + 1))

            fixed_rows.append({
                "panel": pname, "holdout": holdout, "n_null": N_NULL, "alpha_fixed": 50.0,
                "real_Spos_M2_rho": real_pos_fix, "real_Sneg_M2_rho": real_neg_fix, "real_diff_rho": real_pos_fix - real_neg_fix,
                "null_Spos_med_rho": float(np.median(r_npos_fix)), "null_Sneg_med_rho": float(np.median(r_nneg_fix)),
                "null_diff_med": float(np.median(diff_fix)), "null_diff_q025": float(np.percentile(diff_fix, 2.5)), "null_diff_q975": float(np.percentile(diff_fix, 97.5)),
                "emp_p_one_sided": p_emp_fix,
            })
            nested_rows.append({
                "panel": pname, "holdout": holdout, "n_null": N_NULL,
                "real_Spos_alpha": float(a2_real[0]), "real_Sneg_alpha": float(a2_real[1]),
                "real_Spos_M1_rho": real_pos_m1_ncv, "real_Spos_M2_rho": real_pos_ncv,
                "Spos_lipid_delta_rho": real_pos_ncv - real_pos_m1_ncv,
                "Spos_lipid_ci_lo": float(np.percentile(b_dpos_lip, 2.5)), "Spos_lipid_ci_hi": float(np.percentile(b_dpos_lip, 97.5)),
                "real_Sneg_M1_rho": real_neg_m1_ncv, "real_Sneg_M2_rho": real_neg_ncv,
                "Sneg_lipid_delta_rho": real_neg_ncv - real_neg_m1_ncv,
                "Sneg_lipid_ci_lo": float(np.percentile(b_dneg_lip, 2.5)), "Sneg_lipid_ci_hi": float(np.percentile(b_dneg_lip, 97.5)),
                "real_M2_diff_rho": real_pos_ncv - real_neg_ncv,
                "real_M2_diff_ci_lo": float(np.percentile(b_diff_m2, 2.5)), "real_M2_diff_ci_hi": float(np.percentile(b_diff_m2, 97.5)),
                "real_lipid_inc_diff_rho": (real_pos_ncv - real_pos_m1_ncv) - (real_neg_ncv - real_neg_m1_ncv),
                "real_lipid_inc_diff_ci_lo": float(np.percentile(b_diff_lip, 2.5)), "real_lipid_inc_diff_ci_hi": float(np.percentile(b_diff_lip, 97.5)),
                "null_Spos_med_rho": float(np.median(r_npos_ncv)), "null_Sneg_med_rho": float(np.median(r_nneg_ncv)),
                "null_diff_med": float(np.median(diff_ncv)), "null_diff_q025": float(np.percentile(diff_ncv, 2.5)), "null_diff_q975": float(np.percentile(diff_ncv, 97.5)),
                "emp_p_one_sided": p_emp_ncv,
            })

            # Covariate missingness audit for read depth, richness, Shannon
            sids = te_df["sample_id"].astype(str).tolist()
            rd_vals = np.array([float(reads_map.get(s, np.nan)) for s in sids])
            rich_vals = np.array([float(cohort_richness[holdout].get(s, np.nan)) for s in sids])
            sh_vals = te_df["Shannon_v1_2"].values.astype(float)

            diag_rows.append({
                "panel": pname, "holdout": holdout,
                "n_pos_matched": len(pos_in_tr), "n_neg_matched": len(neg_in_tr), "pool_size": len(pool_taxa),
                "exact_rank_match_pct": float(rank_exact_hits / max(1, rank_exact_hits + rank_fallbacks) * 100.0),
                "rank_fallback_count": int(rank_fallbacks),
                "mean_abs_prevalence_match_err": float(np.mean(prev_abs_errs)),
                "dup_violations": int(dup_violations), "disjoint_violations": int(disjoint_violations),
                "cov_read_depth_missing_pct": float(np.mean(~np.isfinite(rd_vals)) * 100.0),
                "cov_richness_missing_pct": float(np.mean(~np.isfinite(rich_vals)) * 100.0),
                "cov_shannon_missing_pct": float(np.mean(~np.isfinite(sh_vals)) * 100.0),
            })

    fix_df = pd.DataFrame(fixed_rows)
    ncv_df = pd.DataFrame(nested_rows)
    # Multiplicity adjustment (BH-FDR & Holm-Bonferroni) separately per panel!
    for pname in PANELS:
        for df_t, label in [(fix_df, "Fixed_Alpha_50"), (ncv_df, "Strict_Nested_CV")]:
            m = df_t["panel"] == pname
            p_raw = df_t.loc[m, "emp_p_one_sided"].values
            p_bh = bh_fdr(p_raw)
            p_holm = holm_bonf(p_raw)
            for (_, r), bh, hm in zip(df_t.loc[m].iterrows(), p_bh, p_holm):
                mult_rows.append({
                    "panel": pname, "method": label, "holdout": r["holdout"],
                    "real_diff_rho": r.get("real_diff_rho", r.get("real_M2_diff_rho")),
                    "null_diff_med": r["null_diff_med"],
                    "emp_p_raw": r["emp_p_one_sided"], "emp_p_BH_FDR": float(bh), "emp_p_Holm": float(hm),
                })

    fix_df.to_csv(TAB_DIR / "05_asymmetry_fair_null_fixed_alpha.csv", index=False)
    ncv_df.to_csv(TAB_DIR / "06_asymmetry_fair_null_nested_cv.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(TAB_DIR / "07_asymmetry_matching_diagnostics.csv", index=False)
    pd.DataFrame(mult_rows).to_csv(TAB_DIR / "08_asymmetry_multiplicity_adjusted.csv", index=False)
    log(f"P1-1 COMPLETE (1,000x fixed + 1,000x nested CV across 9 folds) in {time.time() - t_p11:.1f}s!")

    # ========================================================================
    # P1-2: REVISED SUBJECT-LEVEL CALIBRATION BOOTSTRAP + SHRINKAGE AUDIT
    # P1-4: LMM BOUNDARY WARNING & IDENTIFIABILITY AUDIT
    # ========================================================================
    log("=== P1-2 Revised Subject-Level Calibration Bootstrap & P1-4 LMM Audit ===")
    cal_inf_rows, cal_decomp_rows, shrink_diag_rows, lmm_audit_rows = [], [], [], []
    K_GRID = [5, 10, 20, 30, 50]
    N_REP = 1000
    N_BOOT = 1000

    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        for holdout in coh_list:
            tr = sub[sub["cohort"] != holdout].copy()
            te = sub[sub["cohort"] == holdout].copy()
            X1_tr_raw, X1_te_raw = tr[DEMO_COLS].values.astype(float), te[DEMO_COLS].values.astype(float)
            X2_tr_raw = np.hstack([X1_tr_raw, apply_log1p_skewed(tr, LAB_COLS)])
            X2_te_raw = np.hstack([X1_te_raw, apply_log1p_skewed(te, LAB_COLS)])
            y_tr, y_te, g_tr = tr["GMWI2_v1_2"].values.astype(float), te["GMWI2_v1_2"].values.astype(float), tr["cohort"].values

            # Fit development models (fixed conditional on development cohorts)
            X2_tr_s, X2_te_s = fit_fold_preproc(X2_tr_raw, X2_te_raw)
            p_A1_m2 = RidgeCV(alphas=ALPHAS).fit(X2_tr_s, y_tr).predict(X2_te_s)
            p_A2_m2_mat, _ = strict_nested_cv_ridge_multi(X2_tr_raw, y_tr[:, None], g_tr, X2_te_raw, mode="pooled")
            p_C_m2_mat, _ = strict_nested_cv_ridge_multi(X2_tr_raw, y_tr[:, None], g_tr, X2_te_raw, mode="within_centered")
            p_C_m1_mat, _ = strict_nested_cv_ridge_multi(X1_tr_raw, y_tr[:, None], g_tr, X1_te_raw, mode="within_centered")
            p_C_m2, p_C_m1 = p_C_m2_mat[:, 0], p_C_m1_mat[:, 0]

            # P1-4: Detailed LMM boundary & identifiability audit on GMWI2_v1_2 (M1 & M2)
            for fset_lbl, X_f_tr in [("M1", fit_fold_preproc(X1_tr_raw, X1_te_raw)[0]), ("M2", X2_tr_s)]:
                cols_e = [f"x{j}" for j in range(X_f_tr.shape[1])]
                df_e = pd.DataFrame(X_f_tr, columns=cols_e)
                df_e["y"], df_e["study"] = y_tr, g_tr
                with warnings.catch_warnings(record=True) as w_rec:
                    warnings.simplefilter("always")
                    lf = smf.mixedlm("y ~ " + " + ".join(cols_e), df_e, groups=df_e["study"]).fit(reml=True, method="lbfgs", maxiter=500)
                re_var = float(lf.cov_re.iloc[0, 0])
                resid_var = float(lf.scale)
                icc = re_var / (re_var + resid_var) if (re_var + resid_var) > 0 else 0.0
                w_msgs = "; ".join(sorted({f"{w.category.__name__}: {str(w.message)[:90]}" for w in w_rec}))
                lmm_audit_rows.append({
                    "panel": pname, "holdout": holdout, "feature_set": fset_lbl,
                    "n_train_studies": len(np.unique(g_tr)), "n_train_subjects": len(y_tr),
                    "converged": bool(lf.converged), "re_intercept_var": re_var, "resid_var": resid_var,
                    "icc": icc, "boundary_re_near_zero": bool(re_var < 1e-4), "warnings": w_msgs or "NONE",
                })

            # Shrinkage priors with full diagnostic trace!
            pr_C2 = estimate_shrinkage_prior_with_diag(tr, DEMO_COLS, LAB_COLS, "GMWI2_v1_2", "within_centered")
            pr_C1 = estimate_shrinkage_prior_with_diag(tr, DEMO_COLS, [], "GMWI2_v1_2", "within_centered")
            actual_target_offset_C2 = float(np.mean(y_te - p_C_m2))
            actual_target_var_C2 = float(np.var(y_te - p_C_m2, ddof=1))
            shrink_diag_rows.append({
                "panel": pname, "holdout": holdout, "model": "C1_M2",
                **pr_C2,
                "actual_target_offset": actual_target_offset_C2,
                "prior_minus_actual_offset_bias": pr_C2["mu_0"] - actual_target_offset_C2,
                "w_at_k5": pr_C2["tau2_between"] / (pr_C2["tau2_between"] + pr_C2["sigma2_within"] / 5.0),
                "w_at_k20": pr_C2["tau2_between"] / (pr_C2["tau2_between"] + pr_C2["sigma2_within"] / 20.0),
                "actual_target_resid_var": actual_target_var_C2,
            })

            STRATS = ["S0_A_M2_Uncal", "S0_C_M2_Uncal", "S1_LocalDummy", "S5_C_M1_Int", "S5_C_M2_Int", "S6_C_M1_ShrinkInt", "S6_C_M2_ShrinkInt"]
            n_te = len(y_te)

            for k in K_GRID:
                if n_te <= k + 15:
                    continue
                w_C2 = pr_C2["tau2_between"] / (pr_C2["tau2_between"] + pr_C2["sigma2_within"] / k)
                w_C1 = pr_C1["tau2_between"] / (pr_C1["tau2_between"] + pr_C1["sigma2_within"] / k)

                # (A) Point estimate & repeat-split distribution across 1,000 identical splits
                rng_r = np.random.default_rng(stable_seed("P1_2_rep", pname, holdout, k))
                rep_rmse = {s: np.empty(N_REP) for s in STRATS}
                for r in range(N_REP):
                    perm = rng_r.permutation(n_te)
                    ci, ei = perm[:k], perm[k:]
                    yc, ye = y_te[ci], y_te[ei]
                    preds_r = {
                        "S0_A_M2_Uncal": p_A1_m2[ei],
                        "S0_C_M2_Uncal": p_C_m2[ei],
                        "S1_LocalDummy": np.full(len(ei), float(np.mean(yc))),
                        "S5_C_M1_Int": p_C_m1[ei] + float(np.mean(yc - p_C_m1[ci])),
                        "S5_C_M2_Int": p_C_m2[ei] + float(np.mean(yc - p_C_m2[ci])),
                        "S6_C_M1_ShrinkInt": p_C_m1[ei] + (w_C1 * float(np.mean(yc - p_C_m1[ci])) + (1.0 - w_C1) * pr_C1["mu_0"]),
                        "S6_C_M2_ShrinkInt": p_C_m2[ei] + (w_C2 * float(np.mean(yc - p_C_m2[ci])) + (1.0 - w_C2) * pr_C2["mu_0"]),
                    }
                    for s, pr in preds_r.items():
                        rep_rmse[s][r] = float(np.sqrt(np.mean((pr - ye) ** 2)))

                # (B) REVISED Subject-Level Bootstrap (B=1,000):
                # In each draw b: resample n_te subject indices with replacement; partition UNIQUE sampled
                # original subjects into k calibration subjects vs remaining test subjects (ZERO overlap
                # of any original subject between calibration and test sets!), then re-estimate ALL
                # calibration intercepts, shrinkage intercepts, and weighted test RMSEs!
                rng_b = np.random.default_rng(stable_seed("P1_2_subjboot", pname, holdout, k))
                boot_rmse = {s: np.empty(N_BOOT) for s in STRATS}
                for b in range(N_BOOT):
                    # Draw bootstrap weights over original subjects (multinomial(n_te, 1/n_te))
                    # Ensure at least k + 10 unique subjects are present
                    while True:
                        draw = rng_b.integers(0, n_te, size=n_te)
                        uniq_u, counts_u = np.unique(draw, return_counts=True)
                        if len(uniq_u) >= k + 10:
                            break
                    perm_u = rng_b.permutation(len(uniq_u))
                    cal_u = uniq_u[perm_u[:k]]
                    cal_w = counts_u[perm_u[:k]].astype(float)
                    te_u = uniq_u[perm_u[k:]]
                    te_w = counts_u[perm_u[k:]].astype(float)
                    # Guarantee ZERO original subject overlap
                    # Weighted mean on cal_u & weighted RMSE on te_u
                    yc_b, ye_b = y_te[cal_u], y_te[te_u]
                    def wmean(v, w): return float(np.sum(v * w) / np.sum(w))
                    def wrmse(pr, yt, w): return float(np.sqrt(np.sum(w * (pr - yt) ** 2) / np.sum(w)))

                    off_c1 = wmean(yc_b - p_C_m1[cal_u], cal_w)
                    off_c2 = wmean(yc_b - p_C_m2[cal_u], cal_w)
                    preds_b = {
                        "S0_A_M2_Uncal": p_A1_m2[te_u],
                        "S0_C_M2_Uncal": p_C_m2[te_u],
                        "S1_LocalDummy": np.full(len(te_u), wmean(yc_b, cal_w)),
                        "S5_C_M1_Int": p_C_m1[te_u] + off_c1,
                        "S5_C_M2_Int": p_C_m2[te_u] + off_c2,
                        "S6_C_M1_ShrinkInt": p_C_m1[te_u] + (w_C1 * off_c1 + (1.0 - w_C1) * pr_C1["mu_0"]),
                        "S6_C_M2_ShrinkInt": p_C_m2[te_u] + (w_C2 * off_c2 + (1.0 - w_C2) * pr_C2["mu_0"]),
                    }
                    for s, pr in preds_b.items():
                        boot_rmse[s][b] = wrmse(pr, ye_b, te_w)

                for s in STRATS:
                    cal_inf_rows.append({
                        "panel": pname, "cohort": holdout, "k": k, "strategy": s,
                        "rmse_repeat_mean": float(np.mean(rep_rmse[s])),
                        "rmse_repeat_q025": float(np.percentile(rep_rmse[s], 2.5)),
                        "rmse_repeat_q975": float(np.percentile(rep_rmse[s], 97.5)),
                        "rmse_subjboot_mean": float(np.mean(boot_rmse[s])),
                        "rmse_subjboot_ci_lo": float(np.percentile(boot_rmse[s], 2.5)),
                        "rmse_subjboot_ci_hi": float(np.percentile(boot_rmse[s], 97.5)),
                        "harm_vs_S1_repeat_pct": float(np.mean(rep_rmse[s] > rep_rmse["S1_LocalDummy"]) * 100.0),
                        "harm_vs_S1_subjboot_pct": float(np.mean(boot_rmse[s] > boot_rmse["S1_LocalDummy"]) * 100.0),
                    })

                # Paired contribution decompositions (positive = s_better has LOWER RMSE than s_ref)
                COMPS = [
                    ("S5_M2_vs_S0_C_M2_InterceptCalGain", "S5_C_M2_Int", "S0_C_M2_Uncal"),
                    ("S5_M2_vs_S1_LocalDummy_NetGain", "S5_C_M2_Int", "S1_LocalDummy"),
                    ("S5_M2_vs_S5_M1_LipidIndependentGain", "S5_C_M2_Int", "S5_C_M1_Int"),
                    ("S6_M2_vs_S5_M2_ShrinkageVsSimpleInt", "S6_C_M2_ShrinkInt", "S5_C_M2_Int"),
                    ("S6_M2_vs_S1_LocalDummy_NetGain", "S6_C_M2_ShrinkInt", "S1_LocalDummy"),
                    ("S0_C_M2_vs_S0_A_M2_CenteringAlone", "S0_C_M2_Uncal", "S0_A_M2_Uncal"),
                ]
                for cname, s_new, s_ref in COMPS:
                    d_rep = rep_rmse[s_ref] - rep_rmse[s_new]
                    d_boot = boot_rmse[s_ref] - boot_rmse[s_new]
                    cal_decomp_rows.append({
                        "panel": pname, "cohort": holdout, "k": k, "comparison": cname,
                        "rmse_gain_repeat_mean": float(np.mean(d_rep)),
                        "rmse_gain_repeat_q025": float(np.percentile(d_rep, 2.5)),
                        "rmse_gain_repeat_q975": float(np.percentile(d_rep, 97.5)),
                        "rmse_gain_subjboot_mean": float(np.mean(d_boot)),
                        "rmse_gain_subjboot_ci_lo": float(np.percentile(d_boot, 2.5)),
                        "rmse_gain_subjboot_ci_hi": float(np.percentile(d_boot, 97.5)),
                        "prob_harm_repeat_pct": float(np.mean(d_rep < 0) * 100.0),
                        "prob_harm_subjboot_pct": float(np.mean(d_boot < 0) * 100.0),
                    })

    pd.DataFrame(cal_inf_rows).to_csv(TAB_DIR / "09_calibration_revised_inference.csv", index=False)
    pd.DataFrame(cal_decomp_rows).to_csv(TAB_DIR / "10_calibration_contribution_decomposition.csv", index=False)
    pd.DataFrame(shrink_diag_rows).to_csv(TAB_DIR / "P1_2_shrinkage_prior_diagnostics.csv", index=False)
    pd.DataFrame(lmm_audit_rows).to_csv(TAB_DIR / "P1_4_lmm_identifiability_audit.csv", index=False)

    # ========================================================================
    # P1-3: TWO INDEPENDENT FRESH PYTHON PROCESSES REPRODUCIBILITY CHECK
    # ========================================================================
    log("=== P1-3: Two-Process Independent PYTHONHASHSEED Reproducibility Verification ===")
    mini_script = REPRO_DIR / "verify_repro_child.py"
    mini_script.write_text("""
import hashlib, json, sys
import numpy as np
BASE_SEED = 20261228
def stable_seed(*parts):
    raw = "|".join([str(BASE_SEED)] + [str(p) for p in parts]).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % (2**31 - 1)
out = {}
for coh in ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]:
    sd = stable_seed("P1_2_subjboot", "Primary_TG_LDL_5Cohorts", coh, 20)
    rng = np.random.default_rng(sd)
    perm = rng.permutation(100)[:10].tolist()
    vals = np.round(rng.normal(size=5), 10).tolist()
    out[coh] = {"seed": sd, "perm10": perm, "vals5": vals}
print(json.dumps(out, sort_keys=True))
""", encoding="utf-8")

    env1 = {**os.environ, "PYTHONHASHSEED": "111"}
    env2 = {**os.environ, "PYTHONHASHSEED": "999"}
    out1 = subprocess.check_output([sys.executable, str(mini_script)], env=env1, text=True).strip()
    out2 = subprocess.check_output([sys.executable, str(mini_script)], env=env2, text=True).strip()
    repro_check = {
        "base_seed": BASE_SEED,
        "process_1_PYTHONHASHSEED": 111,
        "process_2_PYTHONHASHSEED": 999,
        "bit_for_bit_identical": (out1 == out2),
        "derived_seeds_sample": json.loads(out1),
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__,
            "joblib": joblib.__version__,
        },
        "input_file_sha256": input_file_hashes,
    }
    (TAB_DIR / "P1_3_two_process_repro_check.json").write_text(json.dumps(repro_check, indent=2), encoding="utf-8")
    log(f"Two-process bit-for-bit identical: {repro_check['bit_for_bit_identical']}")
    assert repro_check["bit_for_bit_identical"], "Reproducibility check failed!"

    # ========================================================================
    # P2: FREEZE 5-COHORT (N=972) AND 4-COHORT EXCL-KARLSSON (N=827) DEV MODELS
    # ZERO CONTACT WITH HKU OUTCOMES!
    # ========================================================================
    log("=== P2: Freezing 5-Cohort & 4-Cohort Development Models (ZERO HKU contact!) ===")
    manifest = {
        "manifest_version": "v1.2.2_PRE_UNBLINDING_FROZEN",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hku_blinded_preserved": True,
        "registration_status": "INTERNAL_PRE_SPECIFIED_PROTOCOL_NOT_PUBLICLY_REGISTERED",
        "base_seed": BASE_SEED,
        "feature_order_M1": DEMO_COLS,
        "feature_order_M2": DEMO_COLS + LAB_COLS,
        "preprocessing_order": [
            "1. Apply log1p(clip(x, 0, None)) to lab_TG ONLY (lab_LDL, BMI_num, age_senior, gender_male untransformed)",
            "2. Median imputation using frozen training medians",
            "3. 1%/99% winsorization using frozen training bounds",
            "4. Z-score standardization using frozen training mean and std",
        ],
        "age_senior_rule": "age_category == 'senior' (>= 65 years = 1.0, < 65 years = 0.0)",
        "primary_endpoint": "GMWI2_v1_2 (official src/gmwi2_metaphlan_output.py: divide relative abundances by 100.0, exact full-taxonomy string match across all ranks, presence > 1e-5)",
        "package_versions": repro_check["package_versions"],
        "input_file_sha256": input_file_hashes,
        "frozen_model_sets": {},
    }

    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        y_all = sub["GMWI2_v1_2"].values.astype(float)
        g_all = sub["cohort"].values
        X1_raw = sub[DEMO_COLS].values.astype(float)
        X2_raw = np.hstack([X1_raw, apply_log1p_skewed(sub, LAB_COLS)])

        p1_params = fit_fold_preproc_params(X1_raw)
        p2_params = fit_fold_preproc_params(X2_raw)
        X1_s = transform_with_params(X1_raw, p1_params)
        X2_s = transform_with_params(X2_raw, p2_params)

        # Select alphas strictly via nested GroupKFold CV on all development cohorts
        _, a_C1_M2 = strict_nested_cv_ridge_multi(X2_raw, y_all[:, None], g_all, X2_raw[:2], mode="within_centered")
        _, a_C1_M1 = strict_nested_cv_ridge_multi(X1_raw, y_all[:, None], g_all, X1_raw[:2], mode="within_centered")
        _, a_A2_M2 = strict_nested_cv_ridge_multi(X2_raw, y_all[:, None], g_all, X2_raw[:2], mode="pooled")

        Xc2, yc = within_study_center_mat(X2_s, y_all[:, None], g_all)
        Xc1, _ = within_study_center_mat(X1_s, y_all[:, None], g_all)
        m_C1_M2 = Ridge(alpha=float(a_C1_M2[0]), fit_intercept=False).fit(Xc2, yc[:, 0])
        m_C1_M1 = Ridge(alpha=float(a_C1_M1[0]), fit_intercept=False).fit(Xc1, yc[:, 0])
        m_A2_M2 = Ridge(alpha=float(a_A2_M2[0])).fit(X2_s, y_all)
        m_A1_M2 = RidgeCV(alphas=ALPHAS).fit(X2_s, y_all)

        pr_C2 = estimate_shrinkage_prior_with_diag(sub, DEMO_COLS, LAB_COLS, "GMWI2_v1_2", "within_centered")
        pr_C1 = estimate_shrinkage_prior_with_diag(sub, DEMO_COLS, [], "GMWI2_v1_2", "within_centered")

        bundle = {
            "panel": pname, "cohorts": coh_list, "n_dev_subjects": int(len(sub)),
            "preproc_M1": p1_params, "preproc_M2": p2_params,
            "y_train_grand_mean": float(np.mean(y_all)),
            "C1_M2": {"alpha": float(a_C1_M2[0]), "coef": m_C1_M2.coef_.tolist(), "intercept_zeroshot": float(np.mean(y_all))},
            "C1_M1": {"alpha": float(a_C1_M1[0]), "coef": m_C1_M1.coef_.tolist(), "intercept_zeroshot": float(np.mean(y_all))},
            "A2_M2": {"alpha": float(a_A2_M2[0]), "coef": m_A2_M2.coef_.tolist(), "intercept": float(m_A2_M2.intercept_)},
            "A1_M2": {"alpha": float(m_A1_M2.alpha_), "coef": m_A1_M2.coef_.tolist(), "intercept": float(m_A1_M2.intercept_)},
            "shrinkage_prior_C1_M2": pr_C2,
            "shrinkage_prior_C1_M1": pr_C1,
        }
        jpath = MOD_DIR / f"frozen_dev_bundle_{pname}.joblib"
        joblib.dump(bundle, jpath)

        # JSON-friendly copy for manifest
        bundle_json = {
            **{k: v for k, v in bundle.items() if not k.startswith("preproc_")},
            "preproc_M1": {k: v.tolist() for k, v in p1_params.items()},
            "preproc_M2": {k: v.tolist() for k, v in p2_params.items()},
            "joblib_file": jpath.name,
            "joblib_sha256": sha256_file(jpath),
        }
        manifest["frozen_model_sets"][pname] = bundle_json

    (TAB_DIR / "14_frozen_development_model_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "version": "v1.2.2",
        "kernel": "benchmark-v1-2-2-p1-and-freeze",
        "base_seed": BASE_SEED,
        "hku_blinded_preserved": True,
        "runtime_sec": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (REPRO_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"=== Kernel B COMPLETE in {meta['runtime_sec']}s ===")


if __name__ == "__main__":
    main()
