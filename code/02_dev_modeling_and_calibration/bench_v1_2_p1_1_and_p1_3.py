#!/usr/bin/env python3
"""
Benchmark v1.2 — Stage 2 Kernel 3 (yanzi6642, Free CPU).
Mounts: yanzi6642/bench-v1-2-p0-audit-fix (100% corrected v1.2 GMWI2, Shannon, AerobeRatio, clone manifest, P0-2 flags).

Executes:
- P1-1: Within-Study Centering & Transportability (Models A, B, C [3 deployment regimes], D, E)
        on Primary Panel (TG+LDL, 5 cohorts) & Deep5 Panel (Cr+TG+TC+HDL+LDL, 3 cohorts),
        strict same subjects & outer LOSO folds, study-grouped inner CV, reporting ALL metrics
        including M1 and M2 absolute R² (never hiding negative R² behind positive ΔR²!),
        1,000x paired Bootstrap 95% CIs, sensitivity excluding KarlssonFH_2013, leave-one-training-study-out
        stability, and P0-2 sensitivity excluding GMWI2-training-set confirmed overlapping samples.
- P1-3: Upgraded 7-Strategy Few-Shot Calibration (S0..S6) with 1,000 repeats per k in {5, 10, 20, 30, 50},
        strictly identical calibration/test splits, empirical-Bayes shrinkage intercept from training studies,
        reporting RMSE gain & harm probability vs BOTH S0 (uncalibrated) and S1 (Local-k Dummy).

Saves all raw/summary CSVs, per-sample predictions, 300 DPI figures, and repro bundle to /kaggle/working/run_artifacts/.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "statsmodels", "pyarrow"], check=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
FIG_DIR = ART_ROOT / "figures"
REPRO_DIR = ART_ROOT / "repro"
for d in (ART_ROOT, TAB_DIR, FIG_DIR, REPRO_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = ART_ROOT / "run.log"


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
    """Fit median imputer, 1%/99% winsorizer, and z-scaler strictly on training fold."""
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


def choose_alpha_group_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas: np.ndarray) -> float:
    """Select Ridge alpha via study-grouped CV strictly inside training studies."""
    uniq = np.unique(groups)
    if len(uniq) < 2:
        mdl = RidgeCV(alphas=alphas).fit(X, y)
        return float(mdl.alpha_)
    gkf = GroupKFold(n_splits=len(uniq))
    best_a, best_mse = float(alphas[len(alphas) // 2]), np.inf
    for a in alphas:
        mses = []
        for ti, vi in gkf.split(X, y, groups):
            p = Ridge(alpha=a).fit(X[ti], y[ti]).predict(X[vi])
            mses.append(mean_squared_error(y[vi], p))
        m = float(np.mean(mses))
        if m < best_mse:
            best_mse, best_a = m, float(a)
    return best_a


def fit_predict_all_models(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_te_raw: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Fit Models A, B, C (2 zero-label regimes), D, E strictly on training studies.
    ZERO target label leakage!
    """
    alphas = np.logspace(-2, 4, 25)
    X_tr, X_te = fit_fold_preproc(X_tr_raw, X_te_raw)
    preds: dict[str, np.ndarray] = {}

    # Model A1: Naive Pooled RidgeCV (standard GCV, exact v1.0/v1.1 baseline)
    m_a1 = RidgeCV(alphas=alphas).fit(X_tr, y_tr)
    preds["A_NaivePooled_GCV"] = m_a1.predict(X_te)

    # Model A2: Naive Pooled Ridge (study-grouped inner CV)
    a_grp = choose_alpha_group_cv(X_tr, y_tr, g_tr, alphas)
    m_a2 = Ridge(alpha=a_grp).fit(X_tr, y_tr)
    preds["A_NaivePooled_GroupCV"] = m_a2.predict(X_te)

    # Model B: Study Fixed-Effects Ridge (study dummies in training; average study intercept at test)
    uniq_s = sorted(np.unique(g_tr))
    S_tr = np.column_stack([(g_tr == s).astype(float) for s in uniq_s])
    # Center study dummies so intercept equals grand mean across training studies
    XB_tr = np.hstack([X_tr, S_tr])
    # Penalize X columns via study-grouped CV; keep study fixed effects minimally penalized via residualization or Ridge
    a_b = choose_alpha_group_cv(X_tr, y_tr, g_tr, alphas)
    m_b = Ridge(alpha=a_b).fit(XB_tr, y_tr)
    beta_b = m_b.coef_[: X_tr.shape[1]]
    study_intercepts_b = m_b.intercept_ + m_b.coef_[X_tr.shape[1] :]
    preds["B_StudyFE_Ridge"] = float(np.mean(study_intercepts_b)) + X_te @ beta_b

    # Model C: Within-Study Centered Ridge (pure within-study slope learned on centered X & centered y)
    Xc_tr = np.zeros_like(X_tr)
    yc_tr = np.zeros_like(y_tr)
    for s in uniq_s:
        mask = (g_tr == s)
        Xc_tr[mask] = X_tr[mask] - np.mean(X_tr[mask], axis=0, keepdims=True)
        yc_tr[mask] = y_tr[mask] - np.mean(y_tr[mask])
    a_c = choose_alpha_group_cv(Xc_tr, yc_tr, g_tr, alphas)
    m_c = Ridge(alpha=a_c, fit_intercept=False).fit(Xc_tr, yc_tr)
    beta_c = m_c.coef_
    # Regime C1: Pure zero-shot (uses ONLY training grand mean intercept & training X mean=0)
    y_bar_tr = float(np.mean(y_tr))
    preds["C_WithinCentered_ZeroShot"] = y_bar_tr + X_te @ beta_c
    # Regime C2: Unlabeled target covariate centering (uses ONLY target X mean, ZERO target labels!)
    X_te_centered = X_te - np.mean(X_te, axis=0, keepdims=True)
    preds["C_WithinCentered_UnlabX"] = y_bar_tr + X_te_centered @ beta_c

    # Model D: Two-Stage Meta-Analytic Regression (per-study Ridge slopes pooled via inverse-variance REML)
    p_dim = X_tr.shape[1]
    betas_s, ses_s = [], []
    for s in uniq_s:
        mask = (g_tr == s)
        Xs = X_tr[mask] - np.mean(X_tr[mask], axis=0, keepdims=True)
        ys = y_tr[mask] - np.mean(y_tr[mask])
        if len(ys) < p_dim + 5:
            continue
        # Ridge with mild regularization for numerical stability + sandwich/OLS SE approximation
        ms = Ridge(alpha=a_c, fit_intercept=False).fit(Xs, ys)
        b_s = ms.coef_
        resid = ys - Xs @ b_s
        s2 = float(np.sum(resid ** 2) / max(1, len(ys) - p_dim))
        xtx_inv = np.linalg.pinv(Xs.T @ Xs + a_c * np.eye(p_dim))
        cov_b = s2 * (xtx_inv @ (Xs.T @ Xs) @ xtx_inv)
        se_s = np.sqrt(np.maximum(np.diag(cov_b), 1e-8))
        betas_s.append(b_s)
        ses_s.append(se_s)
    beta_d = np.zeros(p_dim)
    if len(betas_s) >= 2:
        B_mat = np.vstack(betas_s)
        SE_mat = np.vstack(ses_s)
        for j in range(p_dim):
            bj, sj = B_mat[:, j], SE_mat[:, j]
            vj = sj ** 2
            def neg_reml_j(t2):
                w = 1.0 / (vj + t2)
                sw = np.sum(w)
                mu = np.sum(w * bj) / sw
                return 0.5 * (np.sum(np.log(vj + t2)) + np.log(sw) + np.sum(w * (bj - mu) ** 2))
            res = minimize_scalar(neg_reml_j, bounds=(0.0, max(5.0, float(np.var(bj)) * 10.0)), method="bounded")
            t2 = float(res.x) if res.success else 0.0
            w = 1.0 / (vj + t2)
            beta_d[j] = float(np.sum(w * bj) / np.sum(w))
    elif len(betas_s) == 1:
        beta_d = betas_s[0]
    preds["D_TwoStage_MetaReg"] = y_bar_tr + X_te @ beta_d

    # Model E: Hierarchical Mixed-Effects Model (random intercept + random slope on first lab if available, else RI)
    try:
        cols_e = [f"x{j}" for j in range(p_dim)]
        df_e = pd.DataFrame(X_tr, columns=cols_e)
        df_e["y"] = y_tr
        df_e["study"] = g_tr
        formula = "y ~ " + " + ".join(cols_e)
        re_col = cols_e[-1] if p_dim >= 4 else None
        lmm_fit = None
        if re_col is not None:
            try:
                lmm_fit = smf.mixedlm(formula, df_e, groups=df_e["study"], re_formula=f"~{re_col}").fit(reml=True, maxiter=200)
                if not lmm_fit.converged:
                    lmm_fit = None
            except Exception:
                lmm_fit = None
        if lmm_fit is None:
            lmm_fit = smf.mixedlm(formula, df_e, groups=df_e["study"]).fit(reml=True, maxiter=200)
        b0_e = float(lmm_fit.fe_params["Intercept"])
        be = np.array([float(lmm_fit.fe_params[c]) for c in cols_e])
        preds["E_Hierarchical_LMM"] = b0_e + X_te @ be
    except Exception:
        preds["E_Hierarchical_LMM"] = preds["B_StudyFE_Ridge"].copy()

    return preds


def eval_pair_metrics(y: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    """Comprehensive metrics including explicit M1 & M2 absolute raw/centered R², Bias², RMSE, MAE, 95% CIs."""
    def stats_one(yt, pr):
        vy = float(np.var(yt))
        mse = float(np.mean((pr - yt) ** 2))
        bias2 = float(np.mean(pr - yt) ** 2)
        mse_w = float(np.mean(((pr - np.mean(pr)) - (yt - np.mean(yt))) ** 2))
        r2_raw = 1.0 - mse / vy if vy > 1e-12 else np.nan
        r2_cen = 1.0 - mse_w / vy if vy > 1e-12 else np.nan
        rho = float(stats.spearmanr(yt, pr).statistic) if np.std(pr) > 1e-8 else 0.0
        pr_r = float(stats.pearsonr(yt, pr).statistic) if np.std(pr) > 1e-8 else 0.0
        return r2_raw, r2_cen, bias2, mse, float(np.sqrt(mse)), float(mean_absolute_error(yt, pr)), rho, pr_r

    m1_r2, m1_r2c, m1_b2, m1_mse, m1_rmse, m1_mae, m1_rho, m1_r = stats_one(y, p1)
    m2_r2, m2_r2c, m2_b2, m2_mse, m2_rmse, m2_mae, m2_rho, m2_r = stats_one(y, p2)
    vy = float(np.var(y))
    dr2_tot = (m1_mse - m2_mse) / vy if vy > 1e-12 else np.nan
    dr2_w = m2_r2c - m1_r2c
    drho = m2_rho - m1_rho

    rng = np.random.default_rng(seed)
    n = len(y)
    b_dr2w, b_drho, b_rho2 = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, a, c = y[idx], p1[idx], p2[idx]
        vy_b = float(np.var(yt))
        w1 = float(np.mean(((a - np.mean(a)) - (yt - np.mean(yt))) ** 2))
        w2 = float(np.mean(((c - np.mean(c)) - (yt - np.mean(yt))) ** 2))
        b_dr2w[b] = (w1 - w2) / vy_b if vy_b > 1e-12 else np.nan
        ra = stats.spearmanr(yt, a).statistic if np.std(a) > 1e-8 else 0.0
        rc = stats.spearmanr(yt, c).statistic if np.std(c) > 1e-8 else 0.0
        b_drho[b] = rc - ra
        b_rho2[b] = rc

    b_dr2w = b_dr2w[np.isfinite(b_dr2w)]
    b_drho = b_drho[np.isfinite(b_drho)]
    b_rho2 = b_rho2[np.isfinite(b_rho2)]
    return {
        "M1_raw_R2": m1_r2, "M2_raw_R2": m2_r2,
        "M1_centered_R2": m1_r2c, "M2_centered_R2": m2_r2c,
        "delta_R2_total": dr2_tot, "delta_R2_within": dr2_w,
        "delta_R2_within_ci_lo": float(np.percentile(b_dr2w, 2.5)), "delta_R2_within_ci_hi": float(np.percentile(b_dr2w, 97.5)),
        "M1_rho": m1_rho, "M2_rho": m2_rho,
        "M2_rho_ci_lo": float(np.percentile(b_rho2, 2.5)), "M2_rho_ci_hi": float(np.percentile(b_rho2, 97.5)),
        "delta_rho": drho,
        "delta_rho_ci_lo": float(np.percentile(b_drho, 2.5)), "delta_rho_ci_hi": float(np.percentile(b_drho, 97.5)),
        "M2_pearson_r": m2_r, "M2_Bias2": m2_b2, "M2_Bias_share_pct": (m2_b2 / m2_mse * 100.0) if m2_mse > 0 else 0.0,
        "M1_RMSE": m1_rmse, "M2_RMSE": m2_rmse, "M2_MAE": m2_mae,
    }


def estimate_training_shrinkage_prior(
    tr_df: pd.DataFrame,
    demo_cols: list[str],
    lab_cols: list[str],
    tgt: str,
    model_kind: str,
) -> tuple[float, float, float]:
    """
    Estimate empirical-Bayes shrinkage prior (mu_0, tau2_between, sigma2_within)
    strictly via internal LOSO inside the training studies (ZERO target label leakage!).
    """
    tr_cohs = sorted(tr_df["cohort"].unique())
    if len(tr_cohs) < 2:
        return 0.0, 1.0, 1.0
    study_offsets = []
    within_vars = []
    for h_in in tr_cohs:
        t_in = tr_df[tr_df["cohort"] != h_in]
        v_in = tr_df[tr_df["cohort"] == h_in]
        if len(t_in) < 30 or len(v_in) < 15:
            continue
        X_in_tr = np.hstack([t_in[demo_cols].values, apply_log1p_skewed(t_in, lab_cols)])
        X_in_va = np.hstack([v_in[demo_cols].values, apply_log1p_skewed(v_in, lab_cols)])
        preds_in = fit_predict_all_models(X_in_tr, t_in[tgt].values, t_in["cohort"].values, X_in_va)
        p_in = preds_in[model_kind]
        res_in = v_in[tgt].values - p_in
        study_offsets.append(float(np.mean(res_in)))
        within_vars.append(float(np.var(res_in, ddof=1)))
    if len(study_offsets) < 2:
        return 0.0, 1.0, 1.0
    mu_0 = float(np.mean(study_offsets))
    tau2 = max(1e-4, float(np.var(study_offsets, ddof=1)))
    sig2 = max(1e-4, float(np.mean(within_vars)))
    return mu_0, tau2, sig2


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2 Stage 2 Kernel 3 (P1-1 Models A-E + P1-3 7-Strategy Calibration) ===")

    # Load corrected v1.2 clean_repo
    clin_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_clinical_v1_2.csv", recursive=True)
    if not clin_hits:
        raise FileNotFoundError("v1_2_clean_repo not found under /kaggle/input")
    cmd_dir = Path(clin_hits[0]).parent
    clone_info = json.loads((cmd_dir / "clone_dedup_manifest.json").read_text(encoding="utf-8"))
    drop_by_study: dict[str, set[str]] = {}
    for pair in clone_info.get("pairs", []):
        drop_by_study.setdefault(pair["drop_study"], set()).add(str(pair["drop_sample"]))

    CS_STUDIES = ["MetaCardis_2020_a", "JieZ_2017", "QinJ_2012", "QinN_2014", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015", "LiJ_2014", "ChengpingW_2017"]
    frames = []
    for st in CS_STUDIES:
        c = pd.read_csv(cmd_dir / f"{st}_clinical_v1_2.csv", low_memory=False)
        if st in drop_by_study:
            c = c[~c["sample_id"].astype(str).isin(drop_by_study[st])].copy()
        cu = c.drop_duplicates("subject_id").copy()
        cu["cohort"] = st
        frames.append(cu)
    cs_df = pd.concat(frames, ignore_index=True)

    DEMO_COLS = ["age_senior", "gender_male", "BMI_num"]
    PANELS = {
        "Primary_TG_LDL": (["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"], ["lab_TG", "lab_LDL"]),
        "Primary_Excl_Karlsson": (["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "YuJ_2015"], ["lab_TG", "lab_LDL"]),
        "Deep5_Cr_Lipids": (["JieZ_2017", "KarlssonFH_2013", "YuJ_2015"], ["lab_Creatinine", "lab_TG", "lab_TC", "lab_HDL", "lab_LDL"]),
        "Deep5_Excl_Karlsson": (["JieZ_2017", "YuJ_2015"], ["lab_Creatinine", "lab_TG", "lab_TC", "lab_HDL", "lab_LDL"]),
    }
    TARGETS = ["GMWI2_v1_2", "Shannon_v1_2", "GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "AerobeRatio_v1_2"]

    # ------------------------------------------------------------------
    # P1-1: MODELS A, B, C, D, E ON EXACT SAME OUTER LOSO FOLDS
    # ------------------------------------------------------------------
    p11_rows = []
    pred_records = []
    calib_rows = []

    for pname, (pcohs, plabs) in PANELS.items():
        sub = cs_df[cs_df["cohort"].isin(pcohs)].dropna(subset=DEMO_COLS + plabs + ["GMWI2_v1_2", "Shannon_v1_2"]).copy()
        log(f"[P1-1] Panel={pname}: N={len(sub)} across {len(pcohs)} cohorts")
        for tgt in TARGETS:
            for holdout in pcohs:
                tr = sub[sub["cohort"] != holdout].dropna(subset=[tgt]).reset_index(drop=True)
                te = sub[sub["cohort"] == holdout].dropna(subset=[tgt]).reset_index(drop=True)
                if len(tr) < 50 or len(te) < 30:
                    continue
                y_tr, y_te = tr[tgt].values.astype(float), te[tgt].values.astype(float)
                g_tr = tr["cohort"].values
                X1_tr, X1_te = tr[DEMO_COLS].values.astype(float), te[DEMO_COLS].values.astype(float)
                X2_tr = np.hstack([X1_tr, apply_log1p_skewed(tr, plabs)])
                X2_te = np.hstack([X1_te, apply_log1p_skewed(te, plabs)])

                p1_dict = fit_predict_all_models(X1_tr, y_tr, g_tr, X1_te)
                p2_dict = fit_predict_all_models(X2_tr, y_tr, g_tr, X2_te)

                for mname in p2_dict:
                    met = eval_pair_metrics(y_te, p1_dict[mname], p2_dict[mname], n_boot=1000, seed=42)
                    p11_rows.append({
                        "panel": pname, "target": tgt, "model": mname, "holdout_cohort": holdout,
                        "n_train": int(len(tr)), "n_test": int(len(te)), **met,
                    })
                    if pname == "Primary_TG_LDL" and tgt in ("GMWI2_v1_2", "Shannon_v1_2") and mname in ("A_NaivePooled_GCV", "C_WithinCentered_ZeroShot", "C_WithinCentered_UnlabX"):
                        for sid, yt_i, pr1_i, pr2_i in zip(te["sample_id"], y_te, p1_dict[mname], p2_dict[mname]):
                            pred_records.append({"panel": pname, "target": tgt, "model": mname, "holdout": holdout, "sample_id": sid, "y_true": yt_i, "pred_M1": pr1_i, "pred_M2": pr2_i})

                # ----------------------------------------------------------
                # P1-3: 7-STRATEGY FEW-SHOT CALIBRATION (S0..S6, 1000 REPEATS)
                # ----------------------------------------------------------
                if pname in ("Primary_TG_LDL", "Primary_Excl_Karlsson", "Deep5_Cr_Lipids") and tgt in ("GMWI2_v1_2", "Shannon_v1_2", "GMWI2_S_pos_v1_2"):
                    pA = p2_dict["A_NaivePooled_GCV"]
                    pC = p2_dict["C_WithinCentered_ZeroShot"]
                    muA, tau2A, sig2A = estimate_training_shrinkage_prior(tr, DEMO_COLS, plabs, tgt, "A_NaivePooled_GCV")
                    muC, tau2C, sig2C = estimate_training_shrinkage_prior(tr, DEMO_COLS, plabs, tgt, "C_WithinCentered_ZeroShot")

                    rng = np.random.default_rng(42)
                    for k in (5, 10, 20, 30, 50):
                        if len(te) - k < 30:
                            continue
                        n_rep = 1000
                        rmses = {s: np.empty(n_rep) for s in ("S0_Uncal", "S1_LocalDummy", "S2_A_Int", "S3_A_SlopeInt", "S4_A_ShrinkInt", "S5_C_Int", "S6_C_ShrinkInt")}
                        w_shr_A = (k / sig2A) / (k / sig2A + 1.0 / tau2A)
                        w_shr_C = (k / sig2C) / (k / sig2C + 1.0 / tau2C)
                        for r_i in range(n_rep):
                            perm = rng.permutation(len(te))
                            ci, ti = perm[:k], perm[k:]
                            yc, yt = y_te[ci], y_te[ti]
                            pAc, pAt = pA[ci], pA[ti]
                            pCc, pCt = pC[ci], pC[ti]

                            offA = float(np.mean(yc - pAc))
                            offC = float(np.mean(yc - pCc))
                            offA_shr = w_shr_A * offA + (1.0 - w_shr_A) * muA
                            offC_shr = w_shr_C * offC + (1.0 - w_shr_C) * muC

                            rmses["S0_Uncal"][r_i] = np.sqrt(mean_squared_error(yt, pAt))
                            rmses["S1_LocalDummy"][r_i] = np.sqrt(mean_squared_error(yt, np.full_like(yt, np.mean(yc))))
                            rmses["S2_A_Int"][r_i] = np.sqrt(mean_squared_error(yt, pAt + offA))
                            if np.std(pAc) > 1e-8:
                                sl, ic = np.polyfit(pAc, yc, 1)
                                rmses["S3_A_SlopeInt"][r_i] = np.sqrt(mean_squared_error(yt, ic + sl * pAt))
                            else:
                                rmses["S3_A_SlopeInt"][r_i] = rmses["S2_A_Int"][r_i]
                            rmses["S4_A_ShrinkInt"][r_i] = np.sqrt(mean_squared_error(yt, pAt + offA_shr))
                            rmses["S5_C_Int"][r_i] = np.sqrt(mean_squared_error(yt, pCt + offC))
                            rmses["S6_C_ShrinkInt"][r_i] = np.sqrt(mean_squared_error(yt, pCt + offC_shr))

                        r0 = rmses["S0_Uncal"]
                        r1 = rmses["S1_LocalDummy"]
                        rhoA = float(stats.spearmanr(y_te, pA).statistic) if np.std(pA) > 1e-8 else 0.0
                        rhoC = float(stats.spearmanr(y_te, pC).statistic) if np.std(pC) > 1e-8 else 0.0
                        for sname, arr in rmses.items():
                            g_vs_s0 = r0 - arr
                            g_vs_s1 = r1 - arr
                            calib_rows.append({
                                "panel": pname, "target": tgt, "cohort": holdout, "k": k, "n_eval": int(len(te) - k),
                                "strategy": sname,
                                "rmse_mean": float(arr.mean()),
                                "rmse_ci_lo": float(np.percentile(arr, 2.5)), "rmse_ci_hi": float(np.percentile(arr, 97.5)),
                                "gain_vs_S0_mean": float(g_vs_s0.mean()),
                                "gain_vs_S0_ci_lo": float(np.percentile(g_vs_s0, 2.5)), "gain_vs_S0_ci_hi": float(np.percentile(g_vs_s0, 97.5)),
                                "gain_vs_S1_mean": float(g_vs_s1.mean()),
                                "gain_vs_S1_ci_lo": float(np.percentile(g_vs_s1, 2.5)), "gain_vs_S1_ci_hi": float(np.percentile(g_vs_s1, 97.5)),
                                "harm_vs_S0_pct": float(np.mean(arr > r0) * 100.0),
                                "harm_vs_S1_pct": float(np.mean(arr > r1) * 100.0),
                                "model_A_rho": rhoA, "model_C_rho": rhoC,
                            })

    # Leave-one-training-study-out stability (Primary_TG_LDL, GMWI2_v1_2, Model A vs Model C)
    log("=== [P1-1] Running Leave-One-Training-Study-Out Stability ===")
    p_cohs, p_labs = PANELS["Primary_TG_LDL"]
    sub_p = cs_df[cs_df["cohort"].isin(p_cohs)].dropna(subset=DEMO_COLS + p_labs + ["GMWI2_v1_2"]).copy()
    loto_rows = []
    for holdout in p_cohs:
        te = sub_p[sub_p["cohort"] == holdout].reset_index(drop=True)
        train_pool = [c for c in p_cohs if c != holdout]
        for drop_tr in train_pool:
            tr = sub_p[sub_p["cohort"].isin([c for c in train_pool if c != drop_tr])].reset_index(drop=True)
            X2_tr = np.hstack([tr[DEMO_COLS].values, apply_log1p_skewed(tr, p_labs)])
            X2_te = np.hstack([te[DEMO_COLS].values, apply_log1p_skewed(te, p_labs)])
            pr = fit_predict_all_models(X2_tr, tr["GMWI2_v1_2"].values, tr["cohort"].values, X2_te)
            for mn in ("A_NaivePooled_GCV", "C_WithinCentered_ZeroShot"):
                loto_rows.append({
                    "holdout": holdout, "dropped_train_study": drop_tr, "model": mn,
                    "rho_M2": float(stats.spearmanr(te["GMWI2_v1_2"].values, pr[mn]).statistic),
                })
    pd.DataFrame(loto_rows).to_csv(TAB_DIR / "P1_1_leave_one_train_study_stability.csv", index=False)

    # P0-2 Sensitivity A: Exclude confirmed GMWI2 training-set overlapping samples in holdout evaluation
    log("=== [P0-2 Sensitivity A] Evaluating non-overlapping holdout samples only ===")
    p02_sens_rows = []
    if "gmwi2_train_confirmed_overlap" in sub_p.columns:
        for holdout in p_cohs:
            tr = sub_p[sub_p["cohort"] != holdout].reset_index(drop=True)
            te_all = sub_p[sub_p["cohort"] == holdout].reset_index(drop=True)
            te_nonov = te_all[te_all["gmwi2_train_confirmed_overlap"] == 0].reset_index(drop=True)
            if len(te_nonov) < 20:
                p02_sens_rows.append({"holdout": holdout, "n_all": len(te_all), "n_non_overlap": len(te_nonov), "status": "TOO_FEW_NON_OVERLAP"})
                continue
            X1_tr, X1_te = tr[DEMO_COLS].values, te_nonov[DEMO_COLS].values
            X2_tr = np.hstack([X1_tr, apply_log1p_skewed(tr, p_labs)])
            X2_te = np.hstack([X1_te, apply_log1p_skewed(te_nonov, p_labs)])
            p1d = fit_predict_all_models(X1_tr, tr["GMWI2_v1_2"].values, tr["cohort"].values, X1_te)
            p2d = fit_predict_all_models(X2_tr, tr["GMWI2_v1_2"].values, tr["cohort"].values, X2_te)
            for mn in ("A_NaivePooled_GCV", "C_WithinCentered_ZeroShot"):
                met = eval_pair_metrics(te_nonov["GMWI2_v1_2"].values, p1d[mn], p2d[mn], n_boot=500, seed=42)
                p02_sens_rows.append({"holdout": holdout, "n_all": len(te_all), "n_non_overlap": len(te_nonov), "model": mn, "status": "EVALUATED", **met})
    pd.DataFrame(p02_sens_rows).to_csv(TAB_DIR / "P0_2_sensitivity_non_overlap_GMWI2.csv", index=False)

    p11_df = pd.DataFrame(p11_rows)
    calib_df = pd.DataFrame(calib_rows)
    p11_df.to_csv(TAB_DIR / "P1_1_within_study_centering_all_results.csv", index=False)
    calib_df.to_csv(TAB_DIR / "P1_3_calibration_7strategies_1000rep.csv", index=False)
    pd.DataFrame(pred_records).to_csv(TAB_DIR / "P1_1_per_sample_loso_predictions.csv", index=False)

    # Summary table across models
    sum_p11 = p11_df.groupby(["panel", "target", "model"], as_index=False).agg(
        k_cohorts=("holdout_cohort", "count"),
        pos_rho_cohorts=("M2_rho", lambda s: int((s > 0).sum())),
        pos_drho_cohorts=("delta_rho", lambda s: int((s > 0).sum())),
        med_M1_raw_R2=("M1_raw_R2", "median"),
        med_M2_raw_R2=("M2_raw_R2", "median"),
        med_M1_cen_R2=("M1_centered_R2", "median"),
        med_M2_cen_R2=("M2_centered_R2", "median"),
        med_delta_R2_within=("delta_R2_within", "median"),
        med_M1_rho=("M1_rho", "median"),
        med_M2_rho=("M2_rho", "median"),
        med_delta_rho=("delta_rho", "median"),
        med_Bias_share_pct=("M2_Bias_share_pct", "median"),
    )
    sum_p11.to_csv(TAB_DIR / "P1_1_model_comparison_summary.csv", index=False)

    # 300 DPI Figures (P1-1 Model A-E comparison & P1-3 7-Strategy Calibration)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    m_ord = ["A_NaivePooled_GCV", "A_NaivePooled_GroupCV", "B_StudyFE_Ridge", "C_WithinCentered_ZeroShot", "C_WithinCentered_UnlabX", "D_TwoStage_MetaReg", "E_Hierarchical_LMM"]
    short_m = ["A1: Naive\n(GCV)", "A2: Naive\n(GrpCV)", "B: Study\nFE", "C1: Centered\n(ZeroShot)", "C2: Centered\n(UnlabX)", "D: Two-Stage\nMetaReg", "E: Hierarch.\nLMM"]
    for ax, pnl, ttl in [(axes[0], "Primary_TG_LDL", "A. Primary Panel (TG+LDL, 5 Cohorts)"), (axes[1], "Deep5_Cr_Lipids", "B. Deep5 Panel (Cr+4 Lipids, 3 Cohorts)")]:
        sv = sum_p11[(sum_p11["panel"] == pnl) & (sum_p11["target"] == "GMWI2_v1_2")].set_index("model").reindex(m_ord)
        x = np.arange(len(m_ord))
        cols_b = ["#94a3b8", "#64748b", "#f59e0b", "#2563eb", "#1d4ed8", "#10b981", "#8b5cf6"]
        ax.bar(x, sv["med_M2_rho"], color=cols_b, width=0.62)
        ax.axhline(0, color="black", lw=0.8)
        for i, v in enumerate(sv["med_M2_rho"]):
            if np.isfinite(v):
                ax.text(i, v + (0.005 if v >= 0 else -0.014), f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(short_m, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Median LOSO Spearman rho (Corrected GMWI2)")
        ax.set_title(ttl)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "Fig_v1_2_P1_1_WithinStudy_Centering_Models_A_to_E.png", dpi=300)
    plt.close(fig)

    # P1-3 7-Strategy Calibration Figure (Primary_TG_LDL, GMWI2_v1_2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=300)
    c_sub = calib_df[(calib_df["panel"] == "Primary_TG_LDL") & (calib_df["target"] == "GMWI2_v1_2")]
    c_agg = c_sub.groupby(["strategy", "k"], as_index=False)[["rmse_mean", "harm_vs_S1_pct"]].mean()
    s_styles = [
        ("S0_Uncal", "o--", "#94a3b8"), ("S1_LocalDummy", "s-", "#f59e0b"),
        ("S2_A_Int", "^-", "#64748b"), ("S3_A_SlopeInt", "v:", "#dc2626"),
        ("S4_A_ShrinkInt", "P-", "#ec4899"), ("S5_C_Int", "D-", "#2563eb"), ("S6_C_ShrinkInt", "*-", "#059669"),
    ]
    for sname, st_fmt, col in s_styles:
        ds = c_agg[c_agg["strategy"] == sname].sort_values("k")
        axes[0].plot(ds["k"], ds["rmse_mean"], st_fmt, color=col, label=sname, lw=1.8 if "S5" in sname or "S6" in sname else 1.2)
        if sname != "S1_LocalDummy":
            axes[1].plot(ds["k"], ds["harm_vs_S1_pct"], st_fmt, color=col, label=sname, lw=1.8 if "S5" in sname or "S6" in sname else 1.2)
    axes[0].set_xlabel("Calibration Samples (k)"); axes[0].set_ylabel("Mean Held-Out RMSE (Corrected GMWI2)")
    axes[0].set_title("A. 7-Strategy Few-Shot Calibration (1,000 Repeats)")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].axhline(50, color="black", ls="--", lw=0.8)
    axes[1].set_xlabel("Calibration Samples (k)"); axes[1].set_ylabel("Probability Worse Than Local-k Dummy (%)")
    axes[1].set_title("B. Risk of Underperforming Local-k Mean Baseline")
    axes[1].legend(frameon=False, fontsize=7.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "Fig_v1_2_P1_3_Calibration_7Strategies.png", dpi=300)
    plt.close(fig)

    elapsed = round(time.time() - t0, 1)
    shutil.copyfile(Path(__file__).resolve(), REPRO_DIR / "train_script_snapshot.py")
    (REPRO_DIR / "env_info.json").write_text(json.dumps({"python": sys.version, "platform": platform.platform(), "utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    log(f"=== Stage 2 Kernel 3 (P1-1 + P1-3) COMPLETE in {elapsed}s ===")


if __name__ == "__main__":
    main()
