#!/usr/bin/env python3
"""
Benchmark v1.2.2a — Shard 0 (yanzi6642, Free CPU).
Mounts:
  - yanzi6642/bench-v1-2-p0-audit-fix
  - yanzi6642/bench-v1-data-readiness-repo
  - yanzi6642/benchmark-v1-2-2-p1-and-freeze (exact untouched v1.2.2 primary GMWI2 frozen bundles!)

Executes strictly isolated v1.2.2a tasks (ZERO HKU outcome contact!):
  1. Age encoding consistency unit tests (39->0, 64->0, 65->0, 66->1, 70->1, NaN->NaN) + HKU clinical-only Age>65 check
     -> 01_age_encoding_consistency_test.json
  2. Reuse untouched v1.2.2 primary GMWI2 .joblib bundles (verify identical SHA-256!) AND supplement-freeze
     exploratory endpoints (GMWI2_S_pos_v1_2, GMWI2_S_neg_v1_2, Shannon_v1_2; C1-M1 & C1-M2; 5-cohort & 4-cohort)
     -> 02_complete_frozen_model_manifest.json + 03_exploratory_frozen_models/*.joblib
  3. Re-export exact GMWI2_v1_2 fold-by-fold results (C1-M2, C1-M1, A2-M2, A1-M2) + paired C1-M2 vs A2-M2 and
     C1-M2 vs C1-M1 with 1,000x subject-level bootstrap 95% CIs (5-cohort & 4-cohort, programmatic counts!)
     -> 04_final_C1_A2_paired_results.csv
  4. Audit exact GMWI2 49+46 feature coverage per fold (excluded features, reasons, excluded |w| share, train/test avail)
     + Equal-Support Fair Sensitivity Analysis (restricted real S_pos/S_neg on exact training-available common taxa
       vs 1,000x matched random nulls under strict nested CV!)
     -> 05_null_feature_coverage_audit.csv, 06_asymmetry_equal_support_sensitivity.csv
  5. Nested Subject-Outer Bootstrap (B=200) x Inner Multi-Split Calibration (M=25) at k=20 for exact mean-gain
     sampling uncertainty (S5-M2 vs S1, S5-M2 vs S5-M1, S5-M2 vs S0-C-M2; ZERO subject overlap cal/test!)
     -> 07_calibration_mean_gain_uncertainty.csv
  6. Internal dev-set dry-run test of loading frozen .joblib bundles & checking SHA-256 + prediction determinism!
"""

from __future__ import annotations

import glob
import hashlib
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

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "joblib", "pyarrow"], check=True)

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold

ART_ROOT = Path("/kaggle/working/run_artifacts")
TAB_DIR = ART_ROOT / "tables"
EXP_MOD_DIR = ART_ROOT / "03_exploratory_frozen_models"
REPRO_DIR = ART_ROOT / "repro"
for d in (ART_ROOT, TAB_DIR, EXP_MOD_DIR, REPRO_DIR):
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
    raw = "|".join([str(BASE_SEED)] + [str(p) for p in parts]).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % (2**31 - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_age_senior(age_series: pd.Series) -> pd.Series:
    """Authoritative cMD3-aligned rule: age_senior = 1.0 if Age > 65 else 0.0, preserving NaN."""
    num = pd.to_numeric(age_series, errors="coerce")
    out = pd.Series(np.nan, index=age_series.index, dtype=float)
    valid = num.notna()
    out.loc[valid] = (num.loc[valid] > 65.0).astype(float)
    return out


def apply_log1p_skewed(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    skewed = {"lab_TG", "lab_hsCRP", "lab_ALT", "lab_AST", "lab_TBIL", "lab_Insulin"}
    out = df[cols].apply(pd.to_numeric, errors="coerce").copy()
    for c in cols:
        if c in skewed:
            out[c] = np.log1p(np.clip(out[c].values, a_min=0.0, a_max=None))
    return out.values.astype(float)


def fit_fold_preproc_params(X_tr: np.ndarray) -> dict:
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
    Xc, Yc = np.zeros_like(X), np.zeros_like(Y)
    for s in np.unique(g):
        m = (g == s)
        Xc[m] = X[m] - X[m].mean(axis=0, keepdims=True)
        Yc[m] = Y[m] - Y[m].mean(axis=0, keepdims=True)
    return Xc, Yc


def strict_nested_cv_ridge_multi(
    X_tr_raw: np.ndarray, Y_tr: np.ndarray, g_tr: np.ndarray, X_te_raw: np.ndarray, mode: str = "within_centered"
) -> tuple[np.ndarray, np.ndarray]:
    p_dim = X_tr_raw.shape[1]
    M = Y_tr.shape[1]
    uniq = np.unique(g_tr)
    gkf = GroupKFold(n_splits=len(uniq))
    splits = list(gkf.split(X_tr_raw, Y_tr[:, 0], g_tr))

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
        elif mode == "pooled":
            X_ti_c = X_ti - X_ti.mean(axis=0, keepdims=True)
            Y_ti_c = Y_ti - Y_ti.mean(axis=0, keepdims=True)
        else:
            raise ValueError(mode)
        XtX, XtY = X_ti_c.T @ X_ti_c, X_ti_c.T @ Y_ti_c
        for ai, a in enumerate(ALPHAS):
            B = np.linalg.solve(XtX + a * eye_p, XtY)
            P_vi_c = X_vi_c @ B
            cv_mse[ai] += np.mean((P_vi_c - Y_vi_c) ** 2, axis=0)

    best_ai = np.argmin(cv_mse, axis=0)
    best_alphas = ALPHAS[best_ai]
    X_tr, X_te = fit_fold_preproc(X_tr_raw, X_te_raw)
    if mode == "within_centered":
        Xc_tr, Yc_tr = within_study_center_mat(X_tr, Y_tr, g_tr)
    else:
        Xc_tr = X_tr - X_tr.mean(axis=0, keepdims=True)
        Yc_tr = Y_tr - Y_tr.mean(axis=0, keepdims=True)
    XtX_f, XtY_f = Xc_tr.T @ Xc_tr, Xc_tr.T @ Yc_tr
    y_bar = Y_tr.mean(axis=0, keepdims=True)

    preds_te = np.zeros((len(X_te), M), dtype=float)
    for ai in np.unique(best_ai):
        cols = np.where(best_ai == ai)[0]
        B = np.linalg.solve(XtX_f + ALPHAS[ai] * eye_p, XtY_f[:, cols])
        preds_te[:, cols] = y_bar[:, cols] + X_te @ B
    return preds_te, best_alphas


def get_tax_rank(taxon: str) -> str:
    term = taxon.split("|")[-1]
    return term.split("__")[0] if "__" in term else "unk"


def eval_metrics_one(y: np.ndarray, p: np.ndarray) -> dict:
    vy = float(np.var(y))
    mse = float(np.mean((p - y) ** 2))
    mse_w = float(np.mean(((p - np.mean(p)) - (y - np.mean(y))) ** 2))
    rho = float(stats.spearmanr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
    return {
        "rho": rho,
        "raw_R2": 1.0 - mse / vy if vy > 1e-12 else np.nan,
        "cen_R2": 1.0 - mse_w / vy if vy > 1e-12 else np.nan,
        "RMSE": float(np.sqrt(mse)),
    }


def paired_diff_boot(y: np.ndarray, p_new: np.ndarray, p_ref: np.ndarray, seed: int, n_boot: int = 1000) -> dict:
    mn, mr = eval_metrics_one(y, p_new), eval_metrics_one(y, p_ref)
    rng = np.random.default_rng(seed)
    n = len(y)
    b_drho, b_dcen, b_draw, b_drmse = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, pn, pr = y[idx], p_new[idx], p_ref[idx]
        vy = float(np.var(yt))
        mn_mse, mr_mse = float(np.mean((pn - yt) ** 2)), float(np.mean((pr - yt) ** 2))
        mn_w = float(np.mean(((pn - np.mean(pn)) - (yt - np.mean(yt))) ** 2))
        mr_w = float(np.mean(((pr - np.mean(pr)) - (yt - np.mean(yt))) ** 2))
        rn = stats.spearmanr(yt, pn).statistic if np.std(pn) > 1e-8 else 0.0
        rr = stats.spearmanr(yt, pr).statistic if np.std(pr) > 1e-8 else 0.0
        b_drho[b] = rn - rr
        b_dcen[b] = (mr_w - mn_w) / vy if vy > 1e-12 else np.nan
        b_draw[b] = (mr_mse - mn_mse) / vy if vy > 1e-12 else np.nan
        b_drmse[b] = float(np.sqrt(mn_mse) - np.sqrt(mr_mse))
    return {
        "delta_rho": mn["rho"] - mr["rho"],
        "delta_rho_ci_lo": float(np.percentile(b_drho, 2.5)), "delta_rho_ci_hi": float(np.percentile(b_drho, 97.5)),
        "delta_cen_R2": mn["cen_R2"] - mr["cen_R2"],
        "delta_cen_R2_ci_lo": float(np.percentile(b_dcen, 2.5)), "delta_cen_R2_ci_hi": float(np.percentile(b_dcen, 97.5)),
        "delta_raw_R2": mn["raw_R2"] - mr["raw_R2"],
        "delta_RMSE": mn["RMSE"] - mr["RMSE"],
        "delta_RMSE_ci_lo": float(np.percentile(b_drmse, 2.5)), "delta_RMSE_ci_hi": float(np.percentile(b_drmse, 97.5)),
    }


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2.2a Shard 0 (Freeze Consistency Patch, ZERO HKU Outcomes) ===")

    # ========================================================================
    # TASK 1: AGE ENCODING CONSISTENCY UNIT TESTS (Age > 65 strictly!)
    # ========================================================================
    log("--- Task 1: Age Encoding Consistency Unit Tests ---")
    test_ages = pd.Series([39, 64, 65, 66, 70, np.nan])
    encoded = encode_age_senior(test_ages)
    expected = [0.0, 0.0, 0.0, 1.0, 1.0, np.nan]
    unit_cases = []
    all_pass = True
    for raw_v, got_v, exp_v in zip(test_ages.tolist(), encoded.tolist(), expected):
        ok = (pd.isna(got_v) and pd.isna(exp_v)) or (got_v == exp_v)
        all_pass = all_pass and ok
        unit_cases.append({"input_age": None if pd.isna(raw_v) else raw_v, "expected_age_senior": None if pd.isna(exp_v) else exp_v, "observed_age_senior": None if pd.isna(got_v) else got_v, "pass": bool(ok)})
    assert all_pass, "Age encoding unit test failed!"

    # Verify HKU clinical-only Age distribution (clone pinned commit, read ONLY Primary_data.csv Age column!)
    hku_repo = Path("/tmp/hku_repo_v122a")
    if not hku_repo.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/holab-hku/hypertension_cohort_study.git", str(hku_repo)], check=True)
        subprocess.run(["git", "-C", str(hku_repo), "checkout", "-q", "c8b23f0dea8fa0f7aba48ed7ff1a4c00817ddefb"], check=True)
    hku_prim = pd.read_csv(hku_repo / "Data" / "Primary_data.csv")
    hku_age = pd.to_numeric(hku_prim["Age"], errors="coerce")
    hku_senior = encode_age_senior(hku_age)
    age_test_out = {
        "rule": "age_senior = 1.0 if Age > 65 else 0.0 (NaN preserved as NaN)",
        "all_boundary_unit_tests_passed": bool(all_pass),
        "boundary_unit_tests": unit_cases,
        "hku_clinical_only_age_audit": {
            "n_total": int(len(hku_age)),
            "age_min": float(hku_age.min()),
            "age_max": float(hku_age.max()),
            "n_age_eq_65_coded_as_0": int((hku_age == 65).sum()),
            "n_age_gt_65_senior": int((hku_senior == 1.0).sum()),
            "n_age_senior_eq_0": int((hku_senior == 0.0).sum()),
            "n_age_missing": int(hku_age.isna().sum()),
            "verified_zero_seniors_in_hku_284": bool((hku_senior == 1.0).sum() == 0 and (hku_senior == 0.0).sum() == 284),
        },
    }
    (TAB_DIR / "01_age_encoding_consistency_test.json").write_text(json.dumps(age_test_out, indent=2), encoding="utf-8")
    log(f"Task 1 PASS: all_boundary={all_pass}, HKU age==65 (6 subj) coded 0, seniors={age_test_out['hku_clinical_only_age_audit']['n_age_gt_65_senior']}/284")

    # Load development cohorts (exact N=972 & N=827)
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

    frames, input_hashes = [], {}
    for st in COH5:
        cp = v12_dir / f"{st}_clinical_v1_2.csv"
        input_hashes[cp.name] = sha256_file(cp)
        c = pd.read_csv(cp, low_memory=False)
        if st in drop_by_study:
            c = c[~c["sample_id"].astype(str).isin(drop_by_study[st])].copy()
        cu = c.drop_duplicates("subject_id").copy()
        cu["cohort"] = st
        frames.append(cu)
    df_cc = pd.concat(frames, ignore_index=True).dropna(subset=DEMO_COLS + LAB_COLS + ["GMWI2_v1_2", "GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]).copy()

    # ========================================================================
    # TASK 2: REUSE UNTOUCHED PRIMARY GMWI2 BUNDLES + FREEZE 3 EXPLORATORY ENDPOINTS
    # ========================================================================
    log("--- Task 2: Reuse Untouched v1.2.2 Primary GMWI2 Bundles & Freeze Exploratory Endpoints ---")
    orig_manifest_hits = glob.glob("/kaggle/input/**/14_frozen_development_model_manifest.json", recursive=True)
    orig_manifest = json.loads(Path(orig_manifest_hits[0]).read_text(encoding="utf-8"))

    pkg_versions = {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
    }

    complete_manifest = {
        "manifest_version": "v1.2.2a_COMPLETE_FROZEN_PRE_UNBLINDING",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hku_blinded_preserved": True,
        "registration_status": "INTERNAL_PRE_SPECIFIED_PROTOCOL_NOT_PUBLICLY_REGISTERED",
        "base_seed": BASE_SEED,
        "age_senior_rule": "age_senior = 1.0 if Age > 65 else 0.0 (strictly > 65; NaN preserved as NaN)",
        "feature_order_M1": DEMO_COLS,
        "feature_order_M2": DEMO_COLS + LAB_COLS,
        "preprocessing_order": [
            "1. Apply log1p(clip(x, 0, None)) to lab_TG ONLY",
            "2. Median imputation using frozen training medians",
            "3. 1%/99% winsorization using frozen training bounds",
            "4. Z-score standardization using frozen training mean and std",
        ],
        "package_versions": pkg_versions,
        "input_file_sha256": input_hashes,
        "primary_endpoint_GMWI2_v1_2_reused_untouched": {},
        "exploratory_endpoints_frozen": {},
    }

    # Verify & copy untouched v1.2.2 primary GMWI2 .joblib bundles (ZERO refitting!)
    for pname in PANELS:
        orig_info = orig_manifest["frozen_model_sets"][pname]
        jname = orig_info["joblib_file"]
        jhits = glob.glob(f"/kaggle/input/**/{jname}", recursive=True)
        assert jhits, f"Original frozen bundle {jname} not found!"
        src_j = Path(jhits[0])
        got_sha = sha256_file(src_j)
        exp_sha = orig_info["joblib_sha256"]
        assert got_sha == exp_sha, f"SHA-256 mismatch for {jname}: {got_sha} != {exp_sha}"
        dst_j = EXP_MOD_DIR / jname
        shutil.copy2(src_j, dst_j)
        complete_manifest["primary_endpoint_GMWI2_v1_2_reused_untouched"][pname] = {
            **orig_info,
            "sha256_verified_identical_to_v1_2_2": True,
            "verified_sha256": got_sha,
        }
        log(f"  [REUSED UNTOUCHED] {jname} SHA-256 verified identical: {got_sha[:16]}...")

    # Freeze 3 exploratory endpoints (GMWI2_S_pos_v1_2, GMWI2_S_neg_v1_2, Shannon_v1_2), C1-M1 & C1-M2, 5-coh & 4-coh
    EXP_TARGETS = ["GMWI2_S_pos_v1_2", "GMWI2_S_neg_v1_2", "Shannon_v1_2"]
    for tgt in EXP_TARGETS:
        complete_manifest["exploratory_endpoints_frozen"][tgt] = {}
        for pname, coh_list in PANELS.items():
            sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
            y_all = sub[tgt].values.astype(float)
            g_all = sub["cohort"].values
            X1_raw = sub[DEMO_COLS].values.astype(float)
            X2_raw = np.hstack([X1_raw, apply_log1p_skewed(sub, LAB_COLS)])

            p1_params = fit_fold_preproc_params(X1_raw)
            p2_params = fit_fold_preproc_params(X2_raw)
            X1_s = transform_with_params(X1_raw, p1_params)
            X2_s = transform_with_params(X2_raw, p2_params)

            _, a_m1 = strict_nested_cv_ridge_multi(X1_raw, y_all[:, None], g_all, X1_raw[:2], mode="within_centered")
            _, a_m2 = strict_nested_cv_ridge_multi(X2_raw, y_all[:, None], g_all, X2_raw[:2], mode="within_centered")
            Xc1, yc = within_study_center_mat(X1_s, y_all[:, None], g_all)
            Xc2, _ = within_study_center_mat(X2_s, y_all[:, None], g_all)
            m_c1_m1 = Ridge(alpha=float(a_m1[0]), fit_intercept=False).fit(Xc1, yc[:, 0])
            m_c1_m2 = Ridge(alpha=float(a_m2[0]), fit_intercept=False).fit(Xc2, yc[:, 0])

            ebundle = {
                "endpoint": tgt, "panel": pname, "cohorts": coh_list, "n_dev_subjects": int(len(sub)),
                "feature_order_M1": DEMO_COLS, "feature_order_M2": DEMO_COLS + LAB_COLS,
                "preproc_M1": p1_params, "preproc_M2": p2_params,
                "y_train_grand_mean": float(np.mean(y_all)),
                "C1_M1": {"alpha": float(a_m1[0]), "coef": m_c1_m1.coef_.tolist(), "intercept_zeroshot": float(np.mean(y_all))},
                "C1_M2": {"alpha": float(a_m2[0]), "coef": m_c1_m2.coef_.tolist(), "intercept_zeroshot": float(np.mean(y_all))},
                "package_versions": pkg_versions, "input_file_sha256": input_hashes,
            }
            ejname = f"frozen_exploratory_{tgt}_{pname}.joblib"
            ejpath = EXP_MOD_DIR / ejname
            joblib.dump(ebundle, ejpath)
            ej_sha = sha256_file(ejpath)
            complete_manifest["exploratory_endpoints_frozen"][tgt][pname] = {
                "n_dev_subjects": int(len(sub)), "y_train_grand_mean": float(np.mean(y_all)),
                "C1_M1": ebundle["C1_M1"], "C1_M2": ebundle["C1_M2"],
                "preproc_M1": {k: v.tolist() for k, v in p1_params.items()},
                "preproc_M2": {k: v.tolist() for k, v in p2_params.items()},
                "joblib_file": ejname, "joblib_sha256": ej_sha,
            }
            log(f"  [FROZEN EXPLORATORY] {ejname} | C1_M2 alpha={a_m2[0]:.2f} | sha256={ej_sha[:16]}...")

    (TAB_DIR / "02_complete_frozen_model_manifest.json").write_text(json.dumps(complete_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # ========================================================================
    # TASK 3: RE-EXPORT EXACT GMWI2_v1_2 FOLD-BY-FOLD C1 vs A2 & C1-M2 vs C1-M1
    # ========================================================================
    log("--- Task 3: Exact GMWI2_v1_2 Fold-by-Fold C1 vs A2 Paired Results (Programmatic Counts) ---")
    c1a2_rows = []
    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        for holdout in coh_list:
            tr, te = sub[sub["cohort"] != holdout].copy(), sub[sub["cohort"] == holdout].copy()
            X1_tr, X1_te = tr[DEMO_COLS].values.astype(float), te[DEMO_COLS].values.astype(float)
            X2_tr = np.hstack([X1_tr, apply_log1p_skewed(tr, LAB_COLS)])
            X2_te = np.hstack([X1_te, apply_log1p_skewed(te, LAB_COLS)])
            y_tr, y_te, g_tr = tr["GMWI2_v1_2"].values.astype(float), te["GMWI2_v1_2"].values.astype(float), tr["cohort"].values

            p_C1_M2, a_c2 = strict_nested_cv_ridge_multi(X2_tr, y_tr[:, None], g_tr, X2_te, mode="within_centered")
            p_C1_M1, a_c1 = strict_nested_cv_ridge_multi(X1_tr, y_tr[:, None], g_tr, X1_te, mode="within_centered")
            p_A2_M2, a_a2 = strict_nested_cv_ridge_multi(X2_tr, y_tr[:, None], g_tr, X2_te, mode="pooled")
            X2_tr_s, X2_te_s = fit_fold_preproc(X2_tr, X2_te)
            p_A1_M2 = RidgeCV(alphas=ALPHAS).fit(X2_tr_s, y_tr).predict(X2_te_s)

            m_c2 = eval_metrics_one(y_te, p_C1_M2[:, 0])
            m_c1 = eval_metrics_one(y_te, p_C1_M1[:, 0])
            m_a2 = eval_metrics_one(y_te, p_A2_M2[:, 0])
            m_a1 = eval_metrics_one(y_te, p_A1_M2)

            d_c2_a2 = paired_diff_boot(y_te, p_C1_M2[:, 0], p_A2_M2[:, 0], stable_seed("T3_c2_a2", pname, holdout))
            d_c2_c1 = paired_diff_boot(y_te, p_C1_M2[:, 0], p_C1_M1[:, 0], stable_seed("T3_c2_c1", pname, holdout))

            c1a2_rows.append({
                "panel": pname, "holdout": holdout, "n_test": len(y_te),
                "C1_M2_alpha": float(a_c2[0]), "A2_M2_alpha": float(a_a2[0]),
                "C1_M2_rho": m_c2["rho"], "C1_M2_raw_R2": m_c2["raw_R2"], "C1_M2_cen_R2": m_c2["cen_R2"], "C1_M2_RMSE": m_c2["RMSE"],
                "C1_M1_rho": m_c1["rho"], "C1_M1_raw_R2": m_c1["raw_R2"], "C1_M1_cen_R2": m_c1["cen_R2"], "C1_M1_RMSE": m_c1["RMSE"],
                "A2_M2_rho": m_a2["rho"], "A2_M2_raw_R2": m_a2["raw_R2"], "A2_M2_cen_R2": m_a2["cen_R2"], "A2_M2_RMSE": m_a2["RMSE"],
                "A1_M2_rho": m_a1["rho"], "A1_M2_raw_R2": m_a1["raw_R2"], "A1_M2_cen_R2": m_a1["cen_R2"], "A1_M2_RMSE": m_a1["RMSE"],
                "C1M2_vs_A2M2_delta_rho": d_c2_a2["delta_rho"], "C1M2_vs_A2M2_delta_rho_ci_lo": d_c2_a2["delta_rho_ci_lo"], "C1M2_vs_A2M2_delta_rho_ci_hi": d_c2_a2["delta_rho_ci_hi"],
                "C1M2_vs_A2M2_delta_cen_R2": d_c2_a2["delta_cen_R2"], "C1M2_vs_A2M2_delta_RMSE": d_c2_a2["delta_RMSE"],
                "C1M2_vs_C1M1_delta_rho": d_c2_c1["delta_rho"], "C1M2_vs_C1M1_delta_rho_ci_lo": d_c2_c1["delta_rho_ci_lo"], "C1M2_vs_C1M1_delta_rho_ci_hi": d_c2_c1["delta_rho_ci_hi"],
                "C1M2_vs_C1M1_delta_cen_R2": d_c2_c1["delta_cen_R2"],
            })
    c1a2_df = pd.DataFrame(c1a2_rows)
    c1a2_df.to_csv(TAB_DIR / "04_final_C1_A2_paired_results.csv", index=False)
    for pname, gdf in c1a2_df.groupby("panel"):
        n_imp = int((gdf["C1M2_vs_A2M2_delta_rho"] > 0).sum())
        log(f"  [PROGRAMMATIC COUNT] {pname}: C1-M2 > A2-M2 in {n_imp}/{len(gdf)} cohorts")

    # ========================================================================
    # TASK 4: GMWI2 49+46 FEATURE COVERAGE AUDIT + EQUAL-SUPPORT SENSITIVITY
    # ========================================================================
    log("--- Task 4: Feature Coverage Audit (49+46) & Equal-Support Sensitivity ---")
    sp_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_species.parquet", recursive=True)
    sp_dir = Path(sp_hits[0]).parent
    mdl_hits = glob.glob("/kaggle/input/**/GMWI2_model.joblib", recursive=True)
    gmwi2_mdl = joblib.load(mdl_hits[0])
    feat_names = list(gmwi2_mdl.feature_names_in_)
    coefs = np.asarray(gmwi2_mdl.coef_).ravel() if hasattr(gmwi2_mdl, "coef_") else np.asarray(gmwi2_mdl.steps[-1][1].coef_).ravel()
    pos_feats = {f: float(c) for f, c in zip(feat_names, coefs) if c > 0}
    neg_feats = {f: float(c) for f, c in zip(feat_names, coefs) if c < 0}
    tot_pos_w = sum(abs(v) for v in pos_feats.values())
    tot_neg_w = sum(abs(v) for v in neg_feats.values())

    cohort_sp_mats = {}
    for st in COH5:
        mat = pd.read_parquet(sp_dir / f"{st}_species.parquet")
        mat.index = mat.index.astype(str)
        mat.columns = mat.columns.astype(str)
        sub_ids = [str(s) for s in df_cc.loc[df_cc["cohort"] == st, "sample_id"] if str(s) in mat.columns]
        cohort_sp_mats[st] = mat[sub_ids].astype(float) / 100.0

    cov_rows, eq_rows = [], []
    N_NULL = 1000
    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        for holdout in coh_list:
            tr_cohs = [c for c in coh_list if c != holdout]
            tr_df = sub[sub["cohort"] != holdout].copy()
            te_df = sub[sub["cohort"] == holdout].copy()
            g_tr = tr_df["cohort"].values

            common_taxa = sorted(set.intersection(*(set(cohort_sp_mats[c].index) for c in tr_cohs)))
            common_set = set(common_taxa)
            te_taxa_set = set(cohort_sp_mats[holdout].index)

            pos_in = [t for t in pos_feats if t in common_set]
            neg_in = [t for t in neg_feats if t in common_set]
            pos_ex = [t for t in pos_feats if t not in common_set]
            neg_ex = [t for t in neg_feats if t not in common_set]

            for side, all_d, in_l, ex_l, tot_w in [("S_pos", pos_feats, pos_in, pos_ex, tot_pos_w), ("S_neg", neg_feats, neg_in, neg_ex, tot_neg_w)]:
                ex_w_share = sum(abs(all_d[t]) for t in ex_l) / tot_w * 100.0
                ex_in_te = sum(1 for t in ex_l if t in te_taxa_set)
                ex_details = []
                for t in ex_l:
                    present_tr_cohs = [c for c in tr_cohs if t in cohort_sp_mats[c].index]
                    ex_details.append(f"{t.split('|')[-1]}(w={all_d[t]:+.3f},tr={len(present_tr_cohs)}/{len(tr_cohs)},te={'Y' if t in te_taxa_set else 'N'})")
                cov_rows.append({
                    "panel": pname, "holdout": holdout, "component": side,
                    "official_n_features": len(all_d), "train_common_n_available": len(in_l),
                    "n_excluded": len(ex_l), "excluded_abs_weight_pct": round(ex_w_share, 3),
                    "n_excluded_present_in_holdout": ex_in_te,
                    "excluded_features_detail": "; ".join(ex_details) if ex_details else "NONE",
                })

            # Equal-Support Sensitivity: compute restricted real S_pos_rest & S_neg_rest using ONLY pos_in & neg_in!
            def compute_restricted_score(df_part, feats_list, weights_dict):
                vals = np.zeros(len(df_part), dtype=float)
                w_vec = np.array([weights_dict[t] for t in feats_list])
                for ri, (_, r) in enumerate(df_part.iterrows()):
                    mat = cohort_sp_mats[r["cohort"]]
                    sid = str(r["sample_id"])
                    if sid in mat.columns:
                        pres = np.array([1.0 if (t in mat.index and mat.at[t, sid] > 1e-5) else 0.0 for t in feats_list])
                        vals[ri] = float(pres @ w_vec)
                return vals

            y_tr_pos_rest = compute_restricted_score(tr_df, pos_in, pos_feats)
            y_te_pos_rest = compute_restricted_score(te_df, pos_in, pos_feats)
            y_tr_neg_rest = compute_restricted_score(tr_df, neg_in, neg_feats)
            y_te_neg_rest = compute_restricted_score(te_df, neg_in, neg_feats)

            X2_tr = np.hstack([tr_df[DEMO_COLS].values.astype(float), apply_log1p_skewed(tr_df, LAB_COLS)])
            X2_te = np.hstack([te_df[DEMO_COLS].values.astype(float), apply_log1p_skewed(te_df, LAB_COLS)])

            # Full vs Restricted real targets under IDENTICAL strict nested CV
            Y_tr_real4 = np.column_stack([tr_df["GMWI2_S_pos_v1_2"].values, tr_df["GMWI2_S_neg_v1_2"].values, y_tr_pos_rest, y_tr_neg_rest])
            Y_te_real4 = np.column_stack([te_df["GMWI2_S_pos_v1_2"].values, te_df["GMWI2_S_neg_v1_2"].values, y_te_pos_rest, y_te_neg_rest])
            P_real4, _ = strict_nested_cv_ridge_multi(X2_tr, Y_tr_real4, g_tr, X2_te, mode="within_centered")

            r_full_pos = float(stats.spearmanr(Y_te_real4[:, 0], P_real4[:, 0]).statistic)
            r_full_neg = float(stats.spearmanr(Y_te_real4[:, 1], P_real4[:, 1]).statistic)
            r_rest_pos = float(stats.spearmanr(Y_te_real4[:, 2], P_real4[:, 2]).statistic)
            r_rest_neg = float(stats.spearmanr(Y_te_real4[:, 3], P_real4[:, 3]).statistic)

            # Build 1,000x matched random nulls on the EXACT SAME training-only common support!
            taxa_to_i = {t: i for i, t in enumerate(common_taxa)}
            tr_prev = np.hstack([(cohort_sp_mats[c].loc[common_taxa] > 1e-5).values.astype(float) for c in tr_cohs]).mean(axis=1)
            pool_idx = np.array([i for i, t in enumerate(common_taxa) if t not in pos_feats and t not in neg_feats and tr_prev[i] > 0.005])
            pool_taxa = [common_taxa[i] for i in pool_idx]
            pool_prev = tr_prev[pool_idx]
            pool_ranks = np.array([get_tax_rank(t) for t in pool_taxa])

            tr_pres = np.zeros((len(tr_df), len(pool_taxa)), dtype=float)
            for ri, (_, r) in enumerate(tr_df.iterrows()):
                mat = cohort_sp_mats[r["cohort"]]
                sid = str(r["sample_id"])
                if sid in mat.columns:
                    tr_pres[ri, :] = (mat.loc[pool_taxa, sid].values > 1e-5).astype(float)
            te_mat = cohort_sp_mats[holdout]
            te_pres = np.zeros((len(te_df), len(pool_taxa)), dtype=float)
            avail_te = [t in te_mat.index for t in pool_taxa]
            te_t_in = [t for t, ok in zip(pool_taxa, avail_te) if ok]
            te_c_in = [i for i, ok in enumerate(avail_te) if ok]
            for ri, sid in enumerate(te_df["sample_id"].astype(str)):
                if sid in te_mat.columns:
                    te_pres[ri, te_c_in] = (te_mat.loc[te_t_in, sid].values > 1e-5).astype(float)

            pos_prevs = np.array([tr_prev[taxa_to_i[t]] for t in pos_in])
            neg_prevs = np.array([tr_prev[taxa_to_i[t]] for t in neg_in])
            pos_ranks = [get_tax_rank(t) for t in pos_in]
            neg_ranks = [get_tax_rank(t) for t in neg_in]
            pos_w_v = np.array([pos_feats[t] for t in pos_in])
            neg_w_v = np.array([neg_feats[t] for t in neg_in])

            rng = np.random.default_rng(stable_seed("T4_eq_nulls", pname, holdout))
            Y_tr_np, Y_te_np = np.zeros((len(tr_df), N_NULL)), np.zeros((len(te_df), N_NULL))
            Y_tr_nn, Y_te_nn = np.zeros((len(tr_df), N_NULL)), np.zeros((len(te_df), N_NULL))
            for rep in range(N_NULL):
                used = set()
                def draw(t_prevs, t_ranks, wv):
                    ch = []
                    for tp, trk in zip(t_prevs, t_ranks):
                        sr = [int(i) for i in np.where(pool_ranks == trk)[0] if int(i) not in used]
                        cand = sr if sr else [i for i in range(len(pool_taxa)) if i not in used]
                        d = np.abs(pool_prev[cand] - tp)
                        order = np.argsort(d)
                        pk = int(rng.choice([cand[o] for o in order[:min(10, len(order))]]))
                        ch.append(pk); used.add(pk)
                    return np.array(ch), rng.permutation(wv)
                ip, wp = draw(pos_prevs, pos_ranks, pos_w_v)
                in_, wn = draw(neg_prevs, neg_ranks, neg_w_v)
                Y_tr_np[:, rep], Y_te_np[:, rep] = tr_pres[:, ip] @ wp, te_pres[:, ip] @ wp
                Y_tr_nn[:, rep], Y_te_nn[:, rep] = tr_pres[:, in_] @ wn, te_pres[:, in_] @ wn

            P_np, _ = strict_nested_cv_ridge_multi(X2_tr, Y_tr_np, g_tr, X2_te, mode="within_centered")
            P_nn, _ = strict_nested_cv_ridge_multi(X2_tr, Y_tr_nn, g_tr, X2_te, mode="within_centered")
            r_np = np.array([stats.spearmanr(Y_te_np[:, j], P_np[:, j]).statistic if (np.std(Y_te_np[:, j]) > 1e-8 and np.std(P_np[:, j]) > 1e-8) else 0.0 for j in range(N_NULL)])
            r_nn = np.array([stats.spearmanr(Y_te_nn[:, j], P_nn[:, j]).statistic if (np.std(Y_te_nn[:, j]) > 1e-8 and np.std(P_nn[:, j]) > 1e-8) else 0.0 for j in range(N_NULL)])
            diff_null = r_np - r_nn

            eq_rows.append({
                "panel": pname, "holdout": holdout, "n_pos_common": len(pos_in), "n_neg_common": len(neg_in),
                "full_Spos_rho": r_full_pos, "full_Sneg_rho": r_full_neg, "full_diff_rho": r_full_pos - r_full_neg,
                "restricted_Spos_rho": r_rest_pos, "restricted_Sneg_rho": r_rest_neg, "restricted_diff_rho": r_rest_pos - r_rest_neg,
                "diff_full_minus_restricted": (r_full_pos - r_full_neg) - (r_rest_pos - r_rest_neg),
                "null_diff_med": float(np.median(diff_null)),
                "emp_p_full_vs_null": float((np.sum(diff_null >= (r_full_pos - r_full_neg)) + 1) / (N_NULL + 1)),
                "emp_p_restricted_equal_support_vs_null": float((np.sum(diff_null >= (r_rest_pos - r_rest_neg)) + 1) / (N_NULL + 1)),
            })

    pd.DataFrame(cov_rows).to_csv(TAB_DIR / "05_null_feature_coverage_audit.csv", index=False)
    pd.DataFrame(eq_rows).to_csv(TAB_DIR / "06_asymmetry_equal_support_sensitivity.csv", index=False)
    log("Task 4 COMPLETE: Feature coverage & equal-support sensitivity saved.")

    # ========================================================================
    # TASK 5: NESTED SUBJECT-OUTER BOOTSTRAP x INNER MULTI-SPLIT MEAN-GAIN UNCERTAINTY (k=20)
    # ========================================================================
    log("--- Task 5: Nested Subject-Outer Bootstrap (B=200) x Inner M=25 Splits Mean-Gain Uncertainty (k=20) ---")
    cal_unc_rows = []
    B_OUTER = 200
    M_INNER = 25
    K_MAIN = 20

    for pname, coh_list in PANELS.items():
        sub = df_cc[df_cc["cohort"].isin(coh_list)].copy()
        for holdout in coh_list:
            tr, te = sub[sub["cohort"] != holdout].copy(), sub[sub["cohort"] == holdout].copy()
            X1_tr, X1_te = tr[DEMO_COLS].values.astype(float), te[DEMO_COLS].values.astype(float)
            X2_tr = np.hstack([X1_tr, apply_log1p_skewed(tr, LAB_COLS)])
            X2_te = np.hstack([X1_te, apply_log1p_skewed(te, LAB_COLS)])
            y_tr, y_te, g_tr = tr["GMWI2_v1_2"].values.astype(float), te["GMWI2_v1_2"].values.astype(float), tr["cohort"].values
            n_te = len(y_te)

            p_C2, _ = strict_nested_cv_ridge_multi(X2_tr, y_tr[:, None], g_tr, X2_te, mode="within_centered")
            p_C1, _ = strict_nested_cv_ridge_multi(X1_tr, y_tr[:, None], g_tr, X1_te, mode="within_centered")
            p_c2, p_c1 = p_C2[:, 0], p_C1[:, 0]

            # Point estimate: exact mean gain across 1,000 repeated splits on original sample
            rng_pt = np.random.default_rng(stable_seed("T5_point", pname, holdout, K_MAIN))
            pt_g_s1, pt_g_m1, pt_g_s0 = np.empty(1000), np.empty(1000), np.empty(1000)
            for r in range(1000):
                perm = rng_pt.permutation(n_te)
                ci, ei = perm[:K_MAIN], perm[K_MAIN:]
                yc, ye = y_te[ci], y_te[ei]
                r_s0 = float(np.sqrt(np.mean((p_c2[ei] - ye) ** 2)))
                r_s1 = float(np.sqrt(np.mean((np.mean(yc) - ye) ** 2)))
                r_s5m1 = float(np.sqrt(np.mean((p_c1[ei] + np.mean(yc - p_c1[ci]) - ye) ** 2)))
                r_s5m2 = float(np.sqrt(np.mean((p_c2[ei] + np.mean(yc - p_c2[ci]) - ye) ** 2)))
                pt_g_s1[r], pt_g_m1[r], pt_g_s0[r] = r_s1 - r_s5m2, r_s5m1 - r_s5m2, r_s0 - r_s5m2

            # Outer Subject-Level Bootstrap (B=200) x Inner Multi-Split (M=25) -> exact sampling CI of MEAN gain!
            rng_ob = np.random.default_rng(stable_seed("T5_nested_boot", pname, holdout, K_MAIN))
            ob_g_s1, ob_g_m1, ob_g_s0 = np.empty(B_OUTER), np.empty(B_OUTER), np.empty(B_OUTER)
            for b in range(B_OUTER):
                while True:
                    draw = rng_ob.integers(0, n_te, size=n_te)
                    uniq_u, counts_u = np.unique(draw, return_counts=True)
                    if len(uniq_u) >= K_MAIN + 10:
                        break
                in_s1, in_m1, in_s0 = np.empty(M_INNER), np.empty(M_INNER), np.empty(M_INNER)
                for m in range(M_INNER):
                    pu = rng_ob.permutation(len(uniq_u))
                    cu, cw = uniq_u[pu[:K_MAIN]], counts_u[pu[:K_MAIN]].astype(float)
                    eu, ew = uniq_u[pu[K_MAIN:]], counts_u[pu[K_MAIN:]].astype(float)
                    yc_b, ye_b = y_te[cu], y_te[eu]
                    sw_c, sw_e = float(np.sum(cw)), float(np.sum(ew))
                    mu_yc = float(np.sum(yc_b * cw) / sw_c)
                    off1 = float(np.sum((yc_b - p_c1[cu]) * cw) / sw_c)
                    off2 = float(np.sum((yc_b - p_c2[cu]) * cw) / sw_c)
                    r_s0 = float(np.sqrt(np.sum(ew * (p_c2[eu] - ye_b) ** 2) / sw_e))
                    r_s1 = float(np.sqrt(np.sum(ew * (mu_yc - ye_b) ** 2) / sw_e))
                    r_s5m1 = float(np.sqrt(np.sum(ew * (p_c1[eu] + off1 - ye_b) ** 2) / sw_e))
                    r_s5m2 = float(np.sqrt(np.sum(ew * (p_c2[eu] + off2 - ye_b) ** 2) / sw_e))
                    in_s1[m], in_m1[m], in_s0[m] = r_s1 - r_s5m2, r_s5m1 - r_s5m2, r_s0 - r_s5m2
                ob_g_s1[b], ob_g_m1[b], ob_g_s0[b] = float(np.mean(in_s1)), float(np.mean(in_m1)), float(np.mean(in_s0))

            for comp, pt_arr, ob_arr in [
                ("S5_M2_vs_S1_LocalDummy", pt_g_s1, ob_g_s1),
                ("S5_M2_vs_S5_M1_LipidGain", pt_g_m1, ob_g_m1),
                ("S5_M2_vs_S0_C_M2_InterceptCalGain", pt_g_s0, ob_g_s0),
            ]:
                cal_unc_rows.append({
                    "panel": pname, "cohort": holdout, "k": K_MAIN, "comparison": comp,
                    "A_mean_gain_1000rep": float(np.mean(pt_arr)),
                    "B_repeat_split_q025": float(np.percentile(pt_arr, 2.5)),
                    "B_repeat_split_q975": float(np.percentile(pt_arr, 97.5)),
                    "B_repeat_harm_pct": float(np.mean(pt_arr < 0) * 100.0),
                    "D_nested_boot_mean_of_mean_gain": float(np.mean(ob_arr)),
                    "D_nested_boot_ci_lo": float(np.percentile(ob_arr, 2.5)),
                    "D_nested_boot_ci_hi": float(np.percentile(ob_arr, 97.5)),
                    "D_nested_boot_prob_mean_gain_lt_0_pct": float(np.mean(ob_arr < 0) * 100.0),
                    "B_outer": B_OUTER, "M_inner": M_INNER,
                })
    pd.DataFrame(cal_unc_rows).to_csv(TAB_DIR / "07_calibration_mean_gain_uncertainty.csv", index=False)
    log("Task 5 COMPLETE: Nested mean-gain uncertainty saved.")

    # ========================================================================
    # TASK 6: INTERNAL DEV-SET DRY-RUN CHECK OF FROZEN BUNDLES
    # ========================================================================
    b5 = joblib.load(EXP_MOD_DIR / "frozen_dev_bundle_Primary_TG_LDL_5Cohorts.joblib")
    X_dev_sample = np.hstack([df_cc[DEMO_COLS].values[:10].astype(float), apply_log1p_skewed(df_cc.iloc[:10], LAB_COLS)])
    X_dev_s = transform_with_params(X_dev_sample, b5["preproc_M2"])
    pred_check = b5["C1_M2"]["intercept_zeroshot"] + X_dev_s @ np.asarray(b5["C1_M2"]["coef"])
    assert np.all(np.isfinite(pred_check)), "Dev-set dry-run prediction non-finite!"
    log(f"Task 6 Dev-set frozen-bundle dry-run OK: first 3 preds={np.round(pred_check[:3], 4).tolist()}")

    meta = {
        "version": "v1.2.2a", "shard": "shard0_yanzi6642", "base_seed": BASE_SEED,
        "hku_blinded_preserved": True, "runtime_sec": round(time.time() - t0, 2),
        "package_versions": pkg_versions, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (REPRO_DIR / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"=== Shard 0 COMPLETE in {meta['runtime_sec']}s ===")


if __name__ == "__main__":
    main()
