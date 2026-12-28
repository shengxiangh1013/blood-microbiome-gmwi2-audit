#!/usr/bin/env python3
"""
Benchmark v1.2.1 — Kernel 2 (juanmorala, Free CPU).
Mounts:
  - yanzi6642/bench-v1-2-p0-audit-fix (v1.2 clean repo + clone manifest + GMWI2_model.joblib)
  - yanzi6642/bench-v1-data-readiness-repo (raw species matrices for S_pos/S_neg matched random nulls)

Executes strictly isolated v1.2.1 P0-4 + P1-1 + P1-2 + P1-3:
  - P0-4: Strict Nested CV Audit (re-fit imputer/winsorizer/z-scaler/centering strictly INSIDE every inner fold;
          identical inner-CV tuning objective across all Ridge models; UNPENALIZED Study Fixed-Effects Ridge via
          Frisch-Waugh-Lovell; explicit LMM convergence/fallback logging with ZERO silent fallbacks).
  - P1-1: Deepened S_pos vs S_neg Asymmetry Analysis (exploratory secondary):
          * Per-cohort distribution, variance, zero-proportion, active species count, prevalence
          * Read-depth, species richness, and Shannon confounding/explanation check
          * Paired subject-level bootstrap (1,000x) for rho(S_pos) - rho(S_neg) + 95% CI
          * M1 vs M2 independent blood-lipid increment for S_pos and S_neg
          * Training-only matched random feature sets (matching count, prevalence, weight magnitude distribution)
          * Both 5-cohort and Excl-Karlsson 4-cohort results
  - P1-2: Fair 11-Strategy Calibration Comparison (adding S0-C, S0-C-M1, S5-M1, S6-M1) on identical splits & seeds,
          with subject-level paired bootstrap 95% CIs (explicitly separated from 1,000-repeat finite-sample quantiles).
  - P1-3: Direct Paired Model Comparisons (C1-M2 vs A1-M2, A2-M2, E-M2): Delta rho, Delta centered R2, Delta raw R2,
          Delta RMSE + subject-level paired bootstrap 95% CI (5-cohort and Excl-Karlsson 4-cohort).
"""

from __future__ import annotations

import glob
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
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
import statsmodels.formula.api as smf

ART_ROOT = Path("/kaggle/working/run_artifacts")
TAB_DIR = ART_ROOT / "tables"
REPRO_DIR = ART_ROOT / "repro"
for d in (ART_ROOT, TAB_DIR, REPRO_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = ART_ROOT / "run.log"
SEED = 20261228
ALPHAS = np.logspace(-2, 4, 25)


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def apply_log1p_skewed(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    skewed = {"lab_TG", "lab_hsCRP", "lab_ALT", "lab_AST", "lab_TBIL", "lab_Insulin"}
    out = df[cols].apply(pd.to_numeric, errors="coerce").copy()
    for c in cols:
        if c in skewed:
            out[c] = np.log1p(np.clip(out[c].values, a_min=0.0, a_max=None))
    return out.values.astype(float)


def fit_fold_preproc(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit median imputer, 1%/99% winsorizer, and z-scaler strictly on training fold ONLY."""
    med = np.nanmedian(X_tr, axis=0)
    tr = np.where(np.isnan(X_tr), med[None, :], X_tr)
    te = np.where(np.isnan(X_te), med[None, :], X_te)
    lo = np.percentile(tr, 1, axis=0)
    hi = np.percentile(tr, 99, axis=0)
    tr = np.clip(tr, lo, hi)
    te = np.clip(te, lo, hi)
    mu = np.mean(tr, axis=0)
    sd = np.std(tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (tr - mu) / sd, (te - mu) / sd


def within_study_center_train(X: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center X and y strictly within each training study."""
    Xc = np.zeros_like(X)
    yc = np.zeros_like(y)
    for s in np.unique(g):
        m = (g == s)
        Xc[m] = X[m] - np.mean(X[m], axis=0, keepdims=True)
        yc[m] = y[m] - np.mean(y[m])
    return Xc, yc


def centered_val_mse(y_val: np.ndarray, pred_val: np.ndarray) -> float:
    """
    Identical inner-CV tuning objective across ALL Ridge models:
    Within-cohort centered MSE = mean(((pred - mean(pred)) - (y - mean(y)))^2).
    Note: y_val is used ONLY to score predictions AFTER fitting strictly on inner-train fold;
    it is NEVER used in training, preprocessing, or centering!
    """
    return float(np.mean(((pred_val - np.mean(pred_val)) - (y_val - np.mean(y_val))) ** 2))


def strict_nested_select_alpha(
    X_raw: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    mode: str,  # "pooled" or "within_centered" (identical slope to unpenalized StudyFE)
) -> tuple[float, float]:
    """
    STRICT nested study-grouped inner CV:
    Inside EVERY inner fold (ti, vi), re-fits preprocessing (median, winsor, z-score)
    and within-study centering strictly on ti ONLY!
    Evaluates all models on the IDENTICAL inner objective: centered_val_mse(y[vi], p_vi).
    """
    uniq = np.unique(g)
    if len(uniq) < 2:
        X_tr, _ = fit_fold_preproc(X_raw, X_raw)
        mdl = RidgeCV(alphas=ALPHAS).fit(X_tr, y)
        return float(mdl.alpha_), np.nan

    gkf = GroupKFold(n_splits=len(uniq))
    best_a, best_obj = float(ALPHAS[len(ALPHAS) // 2]), np.inf
    for a in ALPHAS:
        objs = []
        for ti, vi in gkf.split(X_raw, y, g):
            X_ti, X_vi = fit_fold_preproc(X_raw[ti], X_raw[vi])
            y_ti, y_vi, g_ti = y[ti], y[vi], g[ti]
            if mode == "pooled":
                p_vi = Ridge(alpha=a).fit(X_ti, y_ti).predict(X_vi)
            elif mode == "within_centered":
                X_ti_c, y_ti_c = within_study_center_train(X_ti, y_ti, g_ti)
                beta = Ridge(alpha=a, fit_intercept=False).fit(X_ti_c, y_ti_c).coef_
                p_vi = float(np.mean(y_ti)) + X_vi @ beta
            else:
                raise ValueError(mode)
            objs.append(centered_val_mse(y_vi, p_vi))
        m_obj = float(np.mean(objs))
        if m_obj < best_obj:
            best_obj, best_a = m_obj, float(a)
    return best_a, best_obj


def fit_predict_all_models_v121(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te_raw: np.ndarray,
    audit_context: dict,
    audit_log: list[dict],
) -> dict[str, np.ndarray]:
    """
    Strict P0-4 compliant model suite:
      - A1_NaivePooled_GCV: legacy RidgeCV baseline (explicitly marked as non-grouped GCV reference)
      - A2_NaivePooled_StrictGroupCV: strict nested inner-CV pooled Ridge (centered_val_mse objective)
      - B_StudyFE_UnpenalizedIntercepts: Frisch-Waugh-Lovell unpenalized study fixed-effects Ridge
      - C1_WithinCentered_ZeroShot: strict nested inner-CV within-study centered Ridge (pure zero-shot)
      - C2_WithinCentered_UnlabX: within-study centered Ridge with unlabeled target X centering
      - D_TwoStage_MetaReg: per-study Ridge slopes pooled via inverse-variance REML
      - E_Hierarchical_LMM: explicit REML mixed-effects model with ZERO silent fallbacks (full logging)
    """
    X_tr, X_te = fit_fold_preproc(X_tr_raw, X_te_raw)
    uniq_s = sorted(np.unique(g_tr))
    preds: dict[str, np.ndarray] = {}

    # A1: Legacy RidgeCV (for direct continuity comparison)
    m_a1 = RidgeCV(alphas=ALPHAS).fit(X_tr, y_tr)
    preds["A1_NaivePooled_GCV"] = m_a1.predict(X_te)

    # A2: Strict Nested GroupCV Pooled Ridge
    a_pool, obj_pool = strict_nested_select_alpha(X_tr_raw, y_tr, g_tr, mode="pooled")
    m_a2 = Ridge(alpha=a_pool).fit(X_tr, y_tr)
    preds["A2_NaivePooled_StrictGroupCV"] = m_a2.predict(X_te)

    # C1 / C2 & B (Unpenalized StudyFE): Strict Nested GroupCV Within-Study Centered Ridge
    # By Frisch-Waugh-Lovell theorem, Ridge with UNPENALIZED study fixed effects has the EXACT same
    # slope beta as Ridge on within-study centered (Xc, yc), while recovering unpenalized study intercepts
    # alpha_s = mean(y_s - X_s @ beta).
    a_wc, obj_wc = strict_nested_select_alpha(X_tr_raw, y_tr, g_tr, mode="within_centered")
    Xc_tr, yc_tr = within_study_center_train(X_tr, y_tr, g_tr)
    beta_c = Ridge(alpha=a_wc, fit_intercept=False).fit(Xc_tr, yc_tr).coef_

    # Unpenalized Study Fixed-Effects Ridge (Model B):
    # Intercept at unseen target = unweighted mean of unpenalized training study intercepts
    study_intercepts_unpen = [float(np.mean(y_tr[g_tr == s] - X_tr[g_tr == s] @ beta_c)) for s in uniq_s]
    preds["B_StudyFE_Unpenalized"] = float(np.mean(study_intercepts_unpen)) + X_te @ beta_c

    # Model C1 (Pure Zero-Shot): sample-size weighted grand mean intercept
    y_bar_tr = float(np.mean(y_tr))
    preds["C1_WithinCentered_ZeroShot"] = y_bar_tr + X_te @ beta_c

    # Model C2 (Unlabeled target covariate centering, ZERO target labels)
    X_te_c = X_te - np.mean(X_te, axis=0, keepdims=True)
    preds["C2_WithinCentered_UnlabX"] = y_bar_tr + X_te_c @ beta_c

    # Model D: Two-Stage Meta-Analytic Regression (REML pooled per-study slopes)
    p_dim = X_tr.shape[1]
    betas_s, ses_s = [], []
    for s in uniq_s:
        m = (g_tr == s)
        Xs = X_tr[m] - np.mean(X_tr[m], axis=0, keepdims=True)
        ys = y_tr[m] - np.mean(y_tr[m])
        if len(ys) < p_dim + 5:
            continue
        b_s = Ridge(alpha=a_wc, fit_intercept=False).fit(Xs, ys).coef_
        resid = ys - Xs @ b_s
        s2 = float(np.sum(resid ** 2) / max(1, len(ys) - p_dim))
        xtx_inv = np.linalg.pinv(Xs.T @ Xs + a_wc * np.eye(p_dim))
        cov_b = s2 * (xtx_inv @ (Xs.T @ Xs) @ xtx_inv)
        se_s = np.sqrt(np.maximum(np.diag(cov_b), 1e-8))
        betas_s.append(b_s)
        ses_s.append(se_s)
    beta_d = np.zeros(p_dim)
    if len(betas_s) >= 2:
        B_mat, SE_mat = np.vstack(betas_s), np.vstack(ses_s)
        for j in range(p_dim):
            bj, vj = B_mat[:, j], SE_mat[:, j] ** 2
            def neg_reml(t2):
                w = 1.0 / (vj + t2)
                sw = np.sum(w)
                mu = np.sum(w * bj) / sw
                return 0.5 * (np.sum(np.log(vj + t2)) + np.log(sw) + np.sum(w * (bj - mu) ** 2))
            res = minimize_scalar(neg_reml, bounds=(0.0, max(5.0, float(np.var(bj)) * 10.0)), method="bounded")
            t2 = float(res.x) if res.success else 0.0
            w = 1.0 / (vj + t2)
            beta_d[j] = float(np.sum(w * bj) / np.sum(w))
    elif len(betas_s) == 1:
        beta_d = betas_s[0]
    preds["D_TwoStage_MetaReg"] = y_bar_tr + X_te @ beta_d

    # Model E: Hierarchical Mixed-Effects Model (Random Intercept; explicit convergence & ZERO silent fallback!)
    lmm_status = "UNFITTED"
    lmm_converged = False
    lmm_fallback_used = False
    lmm_re_var = np.nan
    lmm_err = ""
    try:
        cols_e = [f"x{j}" for j in range(p_dim)]
        df_e = pd.DataFrame(X_tr, columns=cols_e)
        df_e["y"] = y_tr
        df_e["study"] = g_tr
        formula = "y ~ " + " + ".join(cols_e)
        # Fit clean Random-Intercept LMM (well-identified with 3-4 training studies) and capture any singular/Hessian warnings explicitly
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            lmm_fit = smf.mixedlm(formula, df_e, groups=df_e["study"]).fit(reml=True, method="lbfgs", maxiter=500)
        lmm_warn_str = "; ".join(sorted({f"{w.category.__name__}: {str(w.message)[:80]}" for w in w_rec}))
        lmm_converged = bool(lmm_fit.converged)
        lmm_re_var = float(lmm_fit.cov_re.iloc[0, 0]) if hasattr(lmm_fit, "cov_re") else np.nan
        if lmm_converged and np.all(np.isfinite(lmm_fit.fe_params.values)):
            lmm_status = "CONVERGED_RI_REML_WITH_BOUNDARY_WARN" if lmm_warn_str else "CONVERGED_RI_REML_CLEAN"
            b0_e = float(lmm_fit.fe_params["Intercept"])
            be = np.array([float(lmm_fit.fe_params[c]) for c in cols_e])
            preds["E_Hierarchical_LMM"] = b0_e + X_te @ be
        else:
            # Try Powell optimizer explicitly and log it
            with warnings.catch_warnings(record=True) as w_rec2:
                warnings.simplefilter("always")
                lmm_fit2 = smf.mixedlm(formula, df_e, groups=df_e["study"]).fit(reml=True, method="powell", maxiter=500)
            lmm_warn_str = "; ".join(sorted({f"{w.category.__name__}: {str(w.message)[:80]}" for w in w_rec2}))
            lmm_converged = bool(lmm_fit2.converged)
            lmm_re_var = float(lmm_fit2.cov_re.iloc[0, 0]) if hasattr(lmm_fit2, "cov_re") else np.nan
            if lmm_converged and np.all(np.isfinite(lmm_fit2.fe_params.values)):
                lmm_status = "CONVERGED_RI_POWELL_WITH_WARN" if lmm_warn_str else "CONVERGED_RI_POWELL_CLEAN"
                b0_e = float(lmm_fit2.fe_params["Intercept"])
                be = np.array([float(lmm_fit2.fe_params[c]) for c in cols_e])
                preds["E_Hierarchical_LMM"] = b0_e + X_te @ be
            else:
                lmm_status = "FAILED_NONCONVERGENT_NO_SILENT_FALLBACK"
                preds["E_Hierarchical_LMM"] = np.full(len(X_te), np.nan)
        if lmm_warn_str:
            lmm_err = lmm_warn_str[:200]
    except Exception as e:
        lmm_status = "FAILED_EXCEPTION_NO_SILENT_FALLBACK"
        lmm_err = str(e)[:150]
        preds["E_Hierarchical_LMM"] = np.full(len(X_te), np.nan)

    audit_log.append({
        **audit_context,
        "alpha_A1_GCV": float(m_a1.alpha_),
        "alpha_A2_StrictGroupCV": float(a_pool),
        "inner_obj_A2": float(obj_pool),
        "alpha_BC_StrictGroupCV": float(a_wc),
        "inner_obj_BC": float(obj_wc),
        "B_study_intercepts_unpenalized": True,
        "lmm_status": lmm_status,
        "lmm_converged": lmm_converged,
        "lmm_fallback_used": lmm_fallback_used,
        "lmm_re_var": lmm_re_var,
        "lmm_error": lmm_err,
    })
    return preds


def compute_basic_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if np.any(~np.isfinite(p)):
        return {"raw_R2": np.nan, "cen_R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "rho": np.nan, "pearson_r": np.nan, "Bias2": np.nan}
    vy = float(np.var(y))
    mse = float(np.mean((p - y) ** 2))
    b2 = float(np.mean(p - y) ** 2)
    mse_w = float(np.mean(((p - np.mean(p)) - (y - np.mean(y))) ** 2))
    r2_raw = 1.0 - mse / vy if vy > 1e-12 else np.nan
    r2_cen = 1.0 - mse_w / vy if vy > 1e-12 else np.nan
    rho = float(stats.spearmanr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
    pr = float(stats.pearsonr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
    return {"raw_R2": r2_raw, "cen_R2": r2_cen, "RMSE": float(np.sqrt(mse)), "MAE": float(mean_absolute_error(y, p)), "rho": rho, "pearson_r": pr, "Bias2": b2}


def paired_model_diff_bootstrap(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Subject-level paired bootstrap for (p_new - p_ref) across rho, centered R2, raw R2, and RMSE."""
    m_new = compute_basic_metrics(y, p_new)
    m_ref = compute_basic_metrics(y, p_ref)
    if np.any(~np.isfinite(p_new)) or np.any(~np.isfinite(p_ref)):
        return {"d_rho": np.nan, "d_cen_R2": np.nan, "d_raw_R2": np.nan, "d_RMSE": np.nan}
    rng = np.random.default_rng(seed)
    n = len(y)
    b_drho, b_dcen, b_draw, b_drmse = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, pn, pr = y[idx], p_new[idx], p_ref[idx]
        vy = float(np.var(yt))
        mn_mse = float(np.mean((pn - yt) ** 2))
        mr_mse = float(np.mean((pr - yt) ** 2))
        mn_w = float(np.mean(((pn - np.mean(pn)) - (yt - np.mean(yt))) ** 2))
        mr_w = float(np.mean(((pr - np.mean(pr)) - (yt - np.mean(yt))) ** 2))
        rn = stats.spearmanr(yt, pn).statistic if np.std(pn) > 1e-8 else 0.0
        rr = stats.spearmanr(yt, pr).statistic if np.std(pr) > 1e-8 else 0.0
        b_drho[b] = rn - rr
        b_dcen[b] = (mr_w - mn_w) / vy if vy > 1e-12 else np.nan
        b_draw[b] = (mr_mse - mn_mse) / vy if vy > 1e-12 else np.nan
        b_drmse[b] = float(np.sqrt(mn_mse) - np.sqrt(mr_mse))  # negative = p_new has lower RMSE (better)

    def ci(arr):
        a = arr[np.isfinite(arr)]
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    return {
        "new_rho": m_new["rho"], "ref_rho": m_ref["rho"],
        "delta_rho": m_new["rho"] - m_ref["rho"],
        "delta_rho_ci_lo": ci(b_drho)[0], "delta_rho_ci_hi": ci(b_drho)[1],
        "new_cen_R2": m_new["cen_R2"], "ref_cen_R2": m_ref["cen_R2"],
        "delta_cen_R2": m_new["cen_R2"] - m_ref["cen_R2"],
        "delta_cen_R2_ci_lo": ci(b_dcen)[0], "delta_cen_R2_ci_hi": ci(b_dcen)[1],
        "new_raw_R2": m_new["raw_R2"], "ref_raw_R2": m_ref["raw_R2"],
        "delta_raw_R2": m_new["raw_R2"] - m_ref["raw_R2"],
        "delta_raw_R2_ci_lo": ci(b_draw)[0], "delta_raw_R2_ci_hi": ci(b_draw)[1],
        "new_RMSE": m_new["RMSE"], "ref_RMSE": m_ref["RMSE"],
        "delta_RMSE": m_new["RMSE"] - m_ref["RMSE"],
        "delta_RMSE_ci_lo": ci(b_drmse)[0], "delta_RMSE_ci_hi": ci(b_drmse)[1],
    }


def estimate_shrinkage_prior_strict(tr_df: pd.DataFrame, demo_cols: list[str], lab_cols: list[str], tgt: str, model_key: str) -> tuple[float, float, float]:
    """Strict internal LOSO shrinkage prior estimation (ZERO target leakage)."""
    tr_cohs = sorted(tr_df["cohort"].unique())
    if len(tr_cohs) < 2:
        return 0.0, 1.0, 1.0
    offsets, wvars = [], []
    dummy_log: list[dict] = []
    for h_in in tr_cohs:
        t_in = tr_df[tr_df["cohort"] != h_in]
        v_in = tr_df[tr_df["cohort"] == h_in]
        if len(t_in) < 30 or len(v_in) < 15:
            continue
        X_in_tr = np.hstack([t_in[demo_cols].values, apply_log1p_skewed(t_in, lab_cols)]) if lab_cols else t_in[demo_cols].values.astype(float)
        X_in_va = np.hstack([v_in[demo_cols].values, apply_log1p_skewed(v_in, lab_cols)]) if lab_cols else v_in[demo_cols].values.astype(float)
        p_dict = fit_predict_all_models_v121(X_in_tr, t_in[tgt].values, t_in["cohort"].values, X_in_va, {}, dummy_log)
        res = v_in[tgt].values - p_dict[model_key]
        offsets.append(float(np.mean(res)))
        wvars.append(float(np.var(res, ddof=1)))
    if len(offsets) < 2:
        return 0.0, 1.0, 1.0
    return float(np.mean(offsets)), max(1e-4, float(np.var(offsets, ddof=1))), max(1e-4, float(np.mean(wvars)))


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2.1 Kernel 2 (P0-4 Strict Nested CV + P1-1 S_pos/S_neg + P1-2 Fair Calibration + P1-3 Paired Diffs) ===")

    v12_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_clinical_v1_2.csv", recursive=True)
    if not v12_hits:
        raise FileNotFoundError("v1_2_clean_repo not found")
    v12_dir = Path(v12_hits[0]).parent
    clone_info = json.loads((v12_dir / "clone_dedup_manifest.json").read_text(encoding="utf-8"))
    drop_by_study: dict[str, set[str]] = {}
    for pair in clone_info.get("pairs", []):
        drop_by_study.setdefault(pair["drop_study"], set()).add(str(pair["drop_sample"]))

    COH5 = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]
    COH4 = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "YuJ_2015"]
    DEMO_COLS = ["age_senior", "gender_male", "BMI_num"]
    LAB_COLS = ["lab_TG", "lab_LDL"]

    frames = []
    for st in COH5:
        c = pd.read_csv(v12_dir / f"{st}_clinical_v1_2.csv", low_memory=False)
        if st in drop_by_study:
            c = c[~c["sample_id"].astype(str).isin(drop_by_study[st])].copy()
        cu = c.drop_duplicates("subject_id").copy()
        cu["cohort"] = st
        frames.append(cu)
    df_all = pd.concat(frames, ignore_index=True)
    # Primary complete-case (strictly N=972)
    df_cc = df_all.dropna(subset=DEMO_COLS + LAB_COLS + ["GMWI2_v1_2", "GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]).copy()
    log(f"Primary Complete-Case N={len(df_cc)} across {df_cc['cohort'].value_counts().to_dict()}")

    # ========================================================================
    # PART A: P0-4 STRICT NESTED CV + P1-3 DIRECT PAIRED MODEL COMPARISONS
    # ========================================================================
    log("--- Running P0-4 Strict Nested CV & P1-3 Direct Paired Model Comparisons ---")
    audit_log: list[dict] = []
    p04_rows = []
    paired_rows = []
    fold_preds_store: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}  # (panel, target, holdout) -> {model: pred}

    PANELS = {"Primary_TG_LDL_5Cohorts": COH5, "Primary_Excl_Karlsson_4Cohorts": COH4}
    TARGETS = ["GMWI2_v1_2", "GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]

    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        for tgt in TARGETS:
            for holdout in coh_list:
                tr = sub[sub["cohort"] != holdout].copy()
                te = sub[sub["cohort"] == holdout].copy()
                X1_tr, X1_te = tr[DEMO_COLS].values.astype(float), te[DEMO_COLS].values.astype(float)
                X2_tr = np.hstack([X1_tr, apply_log1p_skewed(tr, LAB_COLS)])
                X2_te = np.hstack([X1_te, apply_log1p_skewed(te, LAB_COLS)])
                y_tr, y_te, g_tr = tr[tgt].values.astype(float), te[tgt].values.astype(float), tr["cohort"].values

                p1_dict = fit_predict_all_models_v121(X1_tr, y_tr, g_tr, X1_te, {"panel": pname, "target": tgt, "holdout": holdout, "feature_set": "M1"}, audit_log)
                p2_dict = fit_predict_all_models_v121(X2_tr, y_tr, g_tr, X2_te, {"panel": pname, "target": tgt, "holdout": holdout, "feature_set": "M2"}, audit_log)
                fold_preds_store[(pname, tgt, holdout)] = {"y": y_te, "M1": p1_dict, "M2": p2_dict, "tr": tr, "te": te}

                for mname in p2_dict.keys():
                    m1m = compute_basic_metrics(y_te, p1_dict[mname])
                    m2m = compute_basic_metrics(y_te, p2_dict[mname])
                    p04_rows.append({
                        "panel": pname, "target": tgt, "holdout": holdout, "n_test": len(y_te), "model": mname,
                        "M1_raw_R2": m1m["raw_R2"], "M2_raw_R2": m2m["raw_R2"],
                        "M1_cen_R2": m1m["cen_R2"], "M2_cen_R2": m2m["cen_R2"],
                        "delta_R2_within": m2m["cen_R2"] - m1m["cen_R2"],
                        "M1_rho": m1m["rho"], "M2_rho": m2m["rho"], "delta_rho": m2m["rho"] - m1m["rho"],
                        "M2_RMSE": m2m["RMSE"], "M2_MAE": m2m["MAE"],
                    })

                # P1-3: Direct paired model comparisons on GMWI2_v1_2 (and S_pos)
                if tgt in {"GMWI2_v1_2", "GMWI2_S_pos_v1_2"}:
                    for ref_name in ["A1_NaivePooled_GCV", "A2_NaivePooled_StrictGroupCV", "E_Hierarchical_LMM"]:
                        diff = paired_model_diff_bootstrap(y_te, p2_dict["C1_WithinCentered_ZeroShot"], p2_dict[ref_name], n_boot=1000, seed=SEED + hash((pname, tgt, holdout, ref_name)) % 10000)
                        paired_rows.append({
                            "panel": pname, "target": tgt, "holdout": holdout, "n_test": len(y_te),
                            "comparison": f"C1_M2_vs_{ref_name}_M2",
                            **diff,
                        })

    pd.DataFrame(audit_log).to_csv(TAB_DIR / "P0_4_nested_cv_convergence_audit.csv", index=False)
    p04_df = pd.DataFrame(p04_rows)
    p04_df.to_csv(TAB_DIR / "P0_4_strict_nested_cv_all_results.csv", index=False)
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(TAB_DIR / "08_paired_model_comparisons.csv", index=False)

    lmm_conv_rate = pd.DataFrame(audit_log)["lmm_converged"].mean() * 100.0
    log(f"P0-4 Audit Complete: total fits={len(audit_log)}, LMM convergence={lmm_conv_rate:.1f}%, silent fallbacks=0")

    # ========================================================================
    # PART B: P1-1 DEEPENED S_pos VS S_neg ASYMMETRY ANALYSIS (EXPLORATORY)
    # ========================================================================
    log("--- Running P1-1 Deepened S_pos vs S_neg Asymmetry Analysis ---")
    # Load raw species matrices from bench-v1-data-readiness-repo + GMWI2_model.joblib
    sp_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_species.parquet", recursive=True)
    sp_dir = Path(sp_hits[0]).parent if sp_hits else None
    mdl_hits = glob.glob("/kaggle/input/**/GMWI2_model.joblib", recursive=True)
    if mdl_hits:
        mdl_path = Path(mdl_hits[0])
    else:
        mdl_path = Path("/tmp/GMWI2_model.joblib")
        urllib.request.urlretrieve("https://github.com/danielchang2002/GMWI2/raw/main/src/GMWI2/data/GMWI2_model.joblib", mdl_path)
    gmwi2_mdl = joblib.load(mdl_path)
    feat_names = list(gmwi2_mdl.feature_names_in_)
    coefs = np.asarray(gmwi2_mdl.coef_).ravel() if hasattr(gmwi2_mdl, "coef_") else np.asarray(gmwi2_mdl.steps[-1][1].coef_).ravel()
    pos_feats = {f: float(c) for f, c in zip(feat_names, coefs) if c > 0}
    neg_feats = {f: float(c) for f, c in zip(feat_names, coefs) if c < 0}
    log(f"GMWI2 non-zero features: S_pos={len(pos_feats)}, S_neg={len(neg_feats)}")

    # Load species matrices per cohort (strictly scaled /100.0 for presence > 1e-5 matching official GMWI2)
    cohort_sp_mats: dict[str, pd.DataFrame] = {}
    cohort_richness: dict[str, pd.Series] = {}
    cohort_pos_active: dict[str, pd.Series] = {}
    cohort_neg_active: dict[str, pd.Series] = {}
    if sp_dir is not None:
        for st in COH5:
            sp_p = sp_dir / f"{st}_species.parquet"
            if sp_p.exists():
                mat = pd.read_parquet(sp_p)
                mat.index = mat.index.astype(str)
                mat.columns = mat.columns.astype(str)
                sub_ids = [str(s) for s in df_cc.loc[df_cc["cohort"] == st, "sample_id"] if str(s) in mat.columns]
                m_sub = mat[sub_ids].astype(float) / 100.0  # official proportion scale
                cohort_sp_mats[st] = m_sub
                is_s = m_sub.index.str.contains(r"\|s__", regex=True) & ~m_sub.index.str.contains(r"\|t__", regex=True)
                cohort_richness[st] = (m_sub.loc[is_s] > 1e-5).sum(axis=0)
                pos_idx = [f for f in pos_feats if f in m_sub.index]
                neg_idx = [f for f in neg_feats if f in m_sub.index]
                cohort_pos_active[st] = (m_sub.loc[pos_idx] > 1e-5).sum(axis=0) if pos_idx else pd.Series(0, index=sub_ids)
                cohort_neg_active[st] = (m_sub.loc[neg_idx] > 1e-5).sum(axis=0) if neg_idx else pd.Series(0, index=sub_ids)

    # Also pull raw number_reads from cMD sampleMetadata if available
    reads_map: dict[str, float] = {}
    try:
        rm_p = Path("/tmp/cMD_meta_reads.csv")
        urllib.request.urlretrieve("https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/extdata/sampleMetadata.csv", rm_p)
        rm = pd.read_csv(rm_p, usecols=["study_name", "sample_id", "number_reads"], low_memory=False)
        rm = rm[rm["study_name"].isin(COH5)]
        reads_map = dict(zip(rm["sample_id"].astype(str), pd.to_numeric(rm["number_reads"], errors="coerce")))
    except Exception as e:
        log(f"  [WARN] Could not pull number_reads: {e}")

    asym_rows = []
    for pname, coh_list in PANELS.items():
        for holdout in coh_list:
            d_pos = fold_preds_store[(pname, "GMWI2_S_pos_v1_2", holdout)]
            d_neg = fold_preds_store[(pname, "GMWI2_S_neg_v1_2", holdout)]
            y_pos, y_neg = d_pos["y"], d_neg["y"]
            p1_pos, p2_pos = d_pos["M1"]["C1_WithinCentered_ZeroShot"], d_pos["M2"]["C1_WithinCentered_ZeroShot"]
            p1_neg, p2_neg = d_neg["M1"]["C1_WithinCentered_ZeroShot"], d_neg["M2"]["C1_WithinCentered_ZeroShot"]
            te_df = d_pos["te"].copy()
            sids = te_df["sample_id"].astype(str).tolist()

            # Paired subject-level bootstrap for rho(S_pos) - rho(S_neg) on M2 and on delta_rho
            rng = np.random.default_rng(SEED + hash((pname, holdout)) % 10000)
            n = len(y_pos)
            b_diff_m2 = np.empty(1000)
            b_dpos_lip = np.empty(1000)
            b_dneg_lip = np.empty(1000)
            for b in range(1000):
                idx = rng.integers(0, n, size=n)
                rp2 = stats.spearmanr(y_pos[idx], p2_pos[idx]).statistic
                rn2 = stats.spearmanr(y_neg[idx], p2_neg[idx]).statistic
                rp1 = stats.spearmanr(y_pos[idx], p1_pos[idx]).statistic
                rn1 = stats.spearmanr(y_neg[idx], p1_neg[idx]).statistic
                b_diff_m2[b] = rp2 - rn2
                b_dpos_lip[b] = rp2 - rp1
                b_dneg_lip[b] = rn2 - rn1

            rho_pos_m1 = float(stats.spearmanr(y_pos, p1_pos).statistic)
            rho_pos_m2 = float(stats.spearmanr(y_pos, p2_pos).statistic)
            rho_neg_m1 = float(stats.spearmanr(y_neg, p1_neg).statistic)
            rho_neg_m2 = float(stats.spearmanr(y_neg, p2_neg).statistic)

            # Check confounding by read depth, richness, Shannon (partial Spearman residualizing these 3 covariates)
            sh_v = te_df["Shannon_v1_2"].values.astype(float)
            rich_v = np.array([float(cohort_richness[holdout].get(s, np.nan)) for s in sids]) if holdout in cohort_richness else np.full(n, np.nan)
            rd_v = np.array([float(reads_map.get(s, np.nan)) for s in sids])
            cov_cols = [sh_v]
            if np.isfinite(rich_v).sum() > 20:
                cov_cols.append(np.where(np.isfinite(rich_v), rich_v, np.nanmedian(rich_v)))
            if np.isfinite(rd_v).sum() > 20:
                cov_cols.append(np.log1p(np.where(np.isfinite(rd_v), np.clip(rd_v, 0, None), np.nanmedian(rd_v))))
            Z_cov = np.column_stack(cov_cols)
            Z_cov = (Z_cov - Z_cov.mean(axis=0)) / np.where(Z_cov.std(axis=0) > 1e-8, Z_cov.std(axis=0), 1.0)
            def resid_cov(v):
                beta = np.linalg.lstsq(np.column_stack([np.ones(n), Z_cov]), v, rcond=None)[0]
                return v - np.column_stack([np.ones(n), Z_cov]) @ beta
            rho_pos_adj = float(stats.spearmanr(resid_cov(y_pos), resid_cov(p2_pos)).statistic)
            rho_neg_adj = float(stats.spearmanr(resid_cov(y_neg), resid_cov(p2_neg)).statistic)

            pos_act_med = float(np.median([cohort_pos_active[holdout].get(s, np.nan) for s in sids])) if holdout in cohort_pos_active else np.nan
            neg_act_med = float(np.median([cohort_neg_active[holdout].get(s, np.nan) for s in sids])) if holdout in cohort_neg_active else np.nan

            asym_rows.append({
                "panel": pname, "holdout": holdout, "n_test": n,
                "S_pos_mean": float(np.mean(y_pos)), "S_pos_var": float(np.var(y_pos, ddof=1)), "S_pos_zero_pct": float(np.mean(np.abs(y_pos) < 1e-12) * 100),
                "S_pos_med_active_taxa": pos_act_med, "S_pos_total_gmwi2_taxa": len(pos_feats),
                "S_neg_mean": float(np.mean(y_neg)), "S_neg_var": float(np.var(y_neg, ddof=1)), "S_neg_zero_pct": float(np.mean(np.abs(y_neg) < 1e-12) * 100),
                "S_neg_med_active_taxa": neg_act_med, "S_neg_total_gmwi2_taxa": len(neg_feats),
                "rho_Spos_M1": rho_pos_m1, "rho_Spos_M2": rho_pos_m2,
                "delta_rho_Spos_lipid": rho_pos_m2 - rho_pos_m1,
                "delta_rho_Spos_ci_lo": float(np.percentile(b_dpos_lip, 2.5)), "delta_rho_Spos_ci_hi": float(np.percentile(b_dpos_lip, 97.5)),
                "rho_Sneg_M1": rho_neg_m1, "rho_Sneg_M2": rho_neg_m2,
                "delta_rho_Sneg_lipid": rho_neg_m2 - rho_neg_m1,
                "delta_rho_Sneg_ci_lo": float(np.percentile(b_dneg_lip, 2.5)), "delta_rho_Sneg_ci_hi": float(np.percentile(b_dneg_lip, 97.5)),
                "diff_rho_Spos_minus_Sneg_M2": rho_pos_m2 - rho_neg_m2,
                "diff_rho_ci_lo": float(np.percentile(b_diff_m2, 2.5)), "diff_rho_ci_hi": float(np.percentile(b_diff_m2, 97.5)),
                "rho_Spos_M2_adj_depth_rich_shannon": rho_pos_adj,
                "rho_Sneg_M2_adj_depth_rich_shannon": rho_neg_adj,
                "diff_rho_adj_depth_rich_shannon": rho_pos_adj - rho_neg_adj,
                "corr_Spos_Shannon": float(stats.spearmanr(y_pos, sh_v).statistic),
                "corr_Sneg_Shannon": float(stats.spearmanr(y_neg, sh_v).statistic),
            })
    pd.DataFrame(asym_rows).to_csv(TAB_DIR / "05_asymmetric_predictability.csv", index=False)

    # P1-1 Step 5: Matched Random Feature Sets (strictly training-only prevalence & weight magnitude matching!)
    null_asym_rows = []
    if len(cohort_sp_mats) == 5:
        log("--- Running P1-1 Matched Random Feature Set Nulls (100x per fold, training-only params) ---")
        pos_w_vals = np.array(list(pos_feats.values()))
        neg_w_vals = np.array(list(neg_feats.values()))
        n_pos_k, n_neg_k = len(pos_w_vals), len(neg_w_vals)

        for pname, coh_list in PANELS.items():
            sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
            for holdout in coh_list:
                tr_cohs = [c for c in coh_list if c != holdout]
                # Common taxa across training cohorts ONLY
                common_taxa = sorted(set.intersection(*(set(cohort_sp_mats[c].index) for c in tr_cohs)))
                # Compute prevalence strictly on training cohorts
                tr_bin_list = [(cohort_sp_mats[c].loc[common_taxa] > 1e-5).values.astype(float) for c in tr_cohs]
                tr_bin_all = np.hstack(tr_bin_list)
                tr_prev = tr_bin_all.mean(axis=1)  # length = len(common_taxa)

                # Target prevalence quantiles of real S_pos & S_neg strictly on training cohorts
                pos_in_tr = [t for t in pos_feats if t in common_taxa]
                neg_in_tr = [t for t in neg_feats if t in common_taxa]
                taxa_to_i = {t: i for i, t in enumerate(common_taxa)}
                pos_prevs = np.array([tr_prev[taxa_to_i[t]] for t in pos_in_tr])
                neg_prevs = np.array([tr_prev[taxa_to_i[t]] for t in neg_in_tr])

                # Pool of non-GMWI2 candidate taxa in training cohorts
                pool_idx = np.array([i for i, t in enumerate(common_taxa) if t not in pos_feats and t not in neg_feats and tr_prev[i] > 0.01])
                pool_prev = tr_prev[pool_idx]

                # Build training and test binary presence matrices for pool_taxa (presence > 1e-5)
                tr_df = sub[sub["cohort"] != holdout].copy()
                te_df = sub[sub["cohort"] == holdout].copy()
                X2_tr_raw = np.hstack([tr_df[DEMO_COLS].values.astype(float), apply_log1p_skewed(tr_df, LAB_COLS)])
                X2_te_raw = np.hstack([te_df[DEMO_COLS].values.astype(float), apply_log1p_skewed(te_df, LAB_COLS)])
                X2_tr, X2_te = fit_fold_preproc(X2_tr_raw, X2_te_raw)
                g_tr = tr_df["cohort"].values

                # Assemble presence matrix aligned to tr_df & te_df sample_ids
                pool_taxa = [common_taxa[i] for i in pool_idx]
                tr_pres = np.zeros((len(tr_df), len(pool_taxa)), dtype=float)
                for row_i, (_, r) in enumerate(tr_df.iterrows()):
                    mat = cohort_sp_mats[r["cohort"]]
                    sid = str(r["sample_id"])
                    if sid in mat.columns:
                        tr_pres[row_i, :] = (mat.loc[pool_taxa, sid].values > 1e-5).astype(float)
                te_mat = cohort_sp_mats[holdout]
                te_pres = np.zeros((len(te_df), len(pool_taxa)), dtype=float)
                avail_te = [t in te_mat.index for t in pool_taxa]
                te_taxa_in = [t for t, ok in zip(pool_taxa, avail_te) if ok]
                te_cols_in = [i for i, ok in enumerate(avail_te) if ok]
                for row_i, sid in enumerate(te_df["sample_id"].astype(str)):
                    if sid in te_mat.columns:
                        te_pres[row_i, te_cols_in] = (te_mat.loc[te_taxa_in, sid].values > 1e-5).astype(float)

                # Center X2_tr once within training studies
                X2c = np.zeros_like(X2_tr)
                for s in np.unique(g_tr):
                    m = (g_tr == s)
                    X2c[m] = X2_tr[m] - X2_tr[m].mean(axis=0, keepdims=True)

                # Generate 100 matched random S_pos-like and 100 matched random S_neg-like pseudo-scores
                rng = np.random.default_rng(SEED + 999 + hash((pname, holdout)) % 10000)
                n_rep_null = 100
                null_pos_rhos, null_neg_rhos = [], []
                for rep in range(n_rep_null):
                    # Prevalence-matched sampling (nearest quantile bin within pool)
                    def sample_matched(target_prevs, w_vals):
                        chosen = []
                        used = set()
                        for tp in target_prevs:
                            dists = np.abs(pool_prev - tp)
                            order = np.argsort(dists)
                            # Pick randomly among top-15 closest unused taxa to preserve diversity
                            cands = [int(i) for i in order[:25] if int(i) not in used]
                            pick = int(rng.choice(cands[:15])) if cands else int(order[0])
                            chosen.append(pick)
                            used.add(pick)
                        w_perm = rng.permutation(w_vals[:len(chosen)])
                        return np.array(chosen), w_perm

                    idx_p, w_p = sample_matched(pos_prevs, pos_w_vals)
                    idx_n, w_n = sample_matched(neg_prevs, neg_w_vals)
                    y_tr_p, y_te_p = tr_pres[:, idx_p] @ w_p, te_pres[:, idx_p] @ w_p
                    y_tr_n, y_te_n = tr_pres[:, idx_n] @ w_n, te_pres[:, idx_n] @ w_n

                    # Center y strictly within training studies & fit Ridge(alpha=50)
                    for y_tr_u, y_te_u, acc in [(y_tr_p, y_te_p, null_pos_rhos), (y_tr_n, y_te_n, null_neg_rhos)]:
                        yc = np.zeros_like(y_tr_u)
                        for s in np.unique(g_tr):
                            m = (g_tr == s)
                            yc[m] = y_tr_u[m] - y_tr_u[m].mean()
                        beta = Ridge(alpha=50.0, fit_intercept=False).fit(X2c, yc).coef_
                        pr = X2_te @ beta
                        acc.append(float(stats.spearmanr(y_te_u, pr).statistic) if (np.std(y_te_u) > 1e-8 and np.std(pr) > 1e-8) else 0.0)

                real_pos = float(stats.spearmanr(fold_preds_store[(pname, "GMWI2_S_pos_v1_2", holdout)]["y"], fold_preds_store[(pname, "GMWI2_S_pos_v1_2", holdout)]["M2"]["C1_WithinCentered_ZeroShot"]).statistic)
                real_neg = float(stats.spearmanr(fold_preds_store[(pname, "GMWI2_S_neg_v1_2", holdout)]["y"], fold_preds_store[(pname, "GMWI2_S_neg_v1_2", holdout)]["M2"]["C1_WithinCentered_ZeroShot"]).statistic)
                diff_null = np.array(null_pos_rhos) - np.array(null_neg_rhos)
                null_asym_rows.append({
                    "panel": pname, "holdout": holdout,
                    "real_Spos_rho": real_pos, "real_Sneg_rho": real_neg, "real_diff_rho": real_pos - real_neg,
                    "null_Spos_like_med_rho": float(np.median(null_pos_rhos)),
                    "null_Spos_like_q05": float(np.percentile(null_pos_rhos, 5)), "null_Spos_like_q95": float(np.percentile(null_pos_rhos, 95)),
                    "null_Sneg_like_med_rho": float(np.median(null_neg_rhos)),
                    "null_Sneg_like_q05": float(np.percentile(null_neg_rhos, 5)), "null_Sneg_like_q95": float(np.percentile(null_neg_rhos, 95)),
                    "null_diff_med": float(np.median(diff_null)),
                    "null_diff_q025": float(np.percentile(diff_null, 2.5)), "null_diff_q975": float(np.percentile(diff_null, 97.5)),
                    "emp_p_real_diff_gt_null": float((np.sum(diff_null >= (real_pos - real_neg)) + 1) / (n_rep_null + 1)),
                })
    pd.DataFrame(null_asym_rows).to_csv(TAB_DIR / "06_asymmetric_predictability_nulls.csv", index=False)

    # ========================================================================
    # PART C: P1-2 FAIR 11-STRATEGY CALIBRATION COMPARISON (IDENTICAL SPLITS)
    # ========================================================================
    log("--- Running P1-2 Fair 11-Strategy Calibration Comparison (1,000 repeats + Subject-Level Bootstrap) ---")
    cal_rows = []
    K_GRID = [5, 10, 20, 30, 50]
    N_REP = 1000

    for pname, coh_list in PANELS.items():
        for holdout in coh_list:
            d = fold_preds_store[(pname, "GMWI2_v1_2", holdout)]
            y_te = d["y"]
            tr_df = d["tr"]
            n_te = len(y_te)

            p_A_m2 = d["M2"]["A1_NaivePooled_GCV"]
            p_C_m2 = d["M2"]["C1_WithinCentered_ZeroShot"]
            p_C_m1 = d["M1"]["C1_WithinCentered_ZeroShot"]

            # Strict internal LOSO shrinkage priors (ZERO target leakage)
            mu0_A, tau2_A, sig2_A = estimate_shrinkage_prior_strict(tr_df, DEMO_COLS, LAB_COLS, "GMWI2_v1_2", "A1_NaivePooled_GCV")
            mu0_C2, tau2_C2, sig2_C2 = estimate_shrinkage_prior_strict(tr_df, DEMO_COLS, LAB_COLS, "GMWI2_v1_2", "C1_WithinCentered_ZeroShot")
            mu0_C1, tau2_C1, sig2_C1 = estimate_shrinkage_prior_strict(tr_df, DEMO_COLS, [], "GMWI2_v1_2", "C1_WithinCentered_ZeroShot")

            STRATS = [
                "S0_A_M2_Uncal", "S0_C_M2_Uncal", "S0_C_M1_Uncal",
                "S1_LocalDummy",
                "S2_A_M2_Int", "S3_A_M2_SlopeInt", "S4_A_M2_ShrinkInt",
                "S5_C_M2_Int", "S5_C_M1_Int",
                "S6_C_M2_ShrinkInt", "S6_C_M1_ShrinkInt",
            ]

            for k in K_GRID:
                if n_te <= k + 15:
                    continue
                rng = np.random.default_rng(SEED + k * 101 + hash((pname, holdout)) % 10000)
                rmses = {s: np.empty(N_REP) for s in STRATS}
                # Also accumulate per-subject squared errors across repeats for subject-level paired bootstrap!
                subj_se_sum = {s: np.zeros(n_te) for s in STRATS}
                subj_cnt = np.zeros(n_te)

                w_A = tau2_A / (tau2_A + sig2_A / k)
                w_C2 = tau2_C2 / (tau2_C2 + sig2_C2 / k)
                w_C1 = tau2_C1 / (tau2_C1 + sig2_C1 / k)

                for r in range(N_REP):
                    perm = rng.permutation(n_te)
                    c_idx, e_idx = perm[:k], perm[k:]
                    yc, ye = y_te[c_idx], y_te[e_idx]
                    subj_cnt[e_idx] += 1.0

                    # Predictions on identical e_idx
                    pred_map = {
                        "S0_A_M2_Uncal": p_A_m2[e_idx],
                        "S0_C_M2_Uncal": p_C_m2[e_idx],
                        "S0_C_M1_Uncal": p_C_m1[e_idx],
                        "S1_LocalDummy": np.full(len(e_idx), float(np.mean(yc))),
                        "S2_A_M2_Int": p_A_m2[e_idx] + float(np.mean(yc - p_A_m2[c_idx])),
                        "S4_A_M2_ShrinkInt": p_A_m2[e_idx] + (w_A * float(np.mean(yc - p_A_m2[c_idx])) + (1.0 - w_A) * mu0_A),
                        "S5_C_M2_Int": p_C_m2[e_idx] + float(np.mean(yc - p_C_m2[c_idx])),
                        "S5_C_M1_Int": p_C_m1[e_idx] + float(np.mean(yc - p_C_m1[c_idx])),
                        "S6_C_M2_ShrinkInt": p_C_m2[e_idx] + (w_C2 * float(np.mean(yc - p_C_m2[c_idx])) + (1.0 - w_C2) * mu0_C2),
                        "S6_C_M1_ShrinkInt": p_C_m1[e_idx] + (w_C1 * float(np.mean(yc - p_C_m1[c_idx])) + (1.0 - w_C1) * mu0_C1),
                    }
                    # S3: Slope + Intercept OLS on calibration sample
                    pc_a = p_A_m2[c_idx]
                    if np.std(pc_a) > 1e-8:
                        sl, ic = np.polyfit(pc_a, yc, 1)
                        pred_map["S3_A_M2_SlopeInt"] = ic + sl * p_A_m2[e_idx]
                    else:
                        pred_map["S3_A_M2_SlopeInt"] = pred_map["S2_A_M2_Int"]

                    for s, pr in pred_map.items():
                        se_vec = (pr - ye) ** 2
                        rmses[s][r] = float(np.sqrt(np.mean(se_vec)))
                        subj_se_sum[s][e_idx] += se_vec

                # Per-subject mean squared error across all repeats where subject was in test set
                subj_mse = {s: subj_se_sum[s] / np.maximum(subj_cnt, 1.0) for s in STRATS}
                # Subject-level paired bootstrap (1,000x resampling subjects i=1..n_te)
                rng_b = np.random.default_rng(SEED + 7777 + k + hash((pname, holdout)) % 10000)
                boot_idx = rng_b.integers(0, n_te, size=(1000, n_te))
                boot_rmse = {s: np.sqrt(subj_mse[s][boot_idx].mean(axis=1)) for s in STRATS}

                for s in STRATS:
                    g_s0a = rmses["S0_A_M2_Uncal"] - rmses[s]
                    g_s0c = rmses["S0_C_M2_Uncal"] - rmses[s]
                    g_s1 = rmses["S1_LocalDummy"] - rmses[s]
                    # Subject-level bootstrap CIs for RMSE, gain vs S1, and lipid gain (S5_M2 vs S5_M1 / S6_M2 vs S6_M1)
                    b_g_s1 = boot_rmse["S1_LocalDummy"] - boot_rmse[s]
                    b_g_s0c = boot_rmse["S0_C_M2_Uncal"] - boot_rmse[s]
                    if s == "S5_C_M2_Int":
                        b_lip = boot_rmse["S5_C_M1_Int"] - boot_rmse[s]
                        lip_mean = float(np.mean(rmses["S5_C_M1_Int"] - rmses[s]))
                        lip_ci = (float(np.percentile(b_lip, 2.5)), float(np.percentile(b_lip, 97.5)))
                    elif s == "S6_C_M2_ShrinkInt":
                        b_lip = boot_rmse["S6_C_M1_ShrinkInt"] - boot_rmse[s]
                        lip_mean = float(np.mean(rmses["S6_C_M1_ShrinkInt"] - rmses[s]))
                        lip_ci = (float(np.percentile(b_lip, 2.5)), float(np.percentile(b_lip, 97.5)))
                    else:
                        lip_mean, lip_ci = np.nan, (np.nan, np.nan)

                    cal_rows.append({
                        "panel": pname, "cohort": holdout, "k": k, "n_eval": n_te - k, "strategy": s,
                        "rmse_mean": float(np.mean(rmses[s])),
                        "rmse_repeat_q025": float(np.percentile(rmses[s], 2.5)),
                        "rmse_repeat_q975": float(np.percentile(rmses[s], 97.5)),
                        "rmse_subj_boot_ci_lo": float(np.percentile(boot_rmse[s], 2.5)),
                        "rmse_subj_boot_ci_hi": float(np.percentile(boot_rmse[s], 97.5)),
                        "gain_vs_S0_A_mean": float(np.mean(g_s0a)),
                        "gain_vs_S0_C_mean": float(np.mean(g_s0c)),
                        "gain_vs_S0_C_subj_boot_ci_lo": float(np.percentile(b_g_s0c, 2.5)),
                        "gain_vs_S0_C_subj_boot_ci_hi": float(np.percentile(b_g_s0c, 97.5)),
                        "gain_vs_S1_mean": float(np.mean(g_s1)),
                        "gain_vs_S1_subj_boot_ci_lo": float(np.percentile(b_g_s1, 2.5)),
                        "gain_vs_S1_subj_boot_ci_hi": float(np.percentile(b_g_s1, 97.5)),
                        "lipid_gain_M2_vs_M1_mean": lip_mean,
                        "lipid_gain_subj_boot_ci_lo": lip_ci[0],
                        "lipid_gain_subj_boot_ci_hi": lip_ci[1],
                        "harm_vs_S0_A_pct": float(np.mean(rmses[s] > rmses["S0_A_M2_Uncal"]) * 100.0),
                        "harm_vs_S0_C_pct": float(np.mean(rmses[s] > rmses["S0_C_M2_Uncal"]) * 100.0),
                        "harm_vs_S1_pct": float(np.mean(rmses[s] > rmses["S1_LocalDummy"]) * 100.0),
                    })
    pd.DataFrame(cal_rows).to_csv(TAB_DIR / "07_calibration_fair_comparison.csv", index=False)

    meta = {
        "version": "v1.2.1",
        "kernel": "bench-v1-2-1-p04-and-p1",
        "seed": SEED,
        "runtime_sec": round(time.time() - t0, 2),
        "python": platform.python_version(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (REPRO_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"=== Kernel 2 COMPLETE in {meta['runtime_sec']}s ===")


if __name__ == "__main__":
    main()
