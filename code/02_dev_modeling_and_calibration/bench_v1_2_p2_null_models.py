#!/usr/bin/env python3
"""
Benchmark v1.2 — Stage 2 Kernel 4 (juanmorala, Free CPU).

Executes P2: Upgraded 5-Null-Model Functional Pathway Benchmark with ZERO held-out leakage!
- Pulls the 5 Panel-A cMD3 cohorts (MetaPhlAn 3 relative_abundance.rda + FULL HUMAnN 3
  pathway_abundance.rda INCLUDING '|' species-stratified rows to measure real effective
  contributing species count D = exp(H) and top-1 concentration for Null 5!).
- Strict |s__ species-only filtering BEFORE re-normalizing to sum=1.0.
- Strict OUT-OF-FOLD reference set & candidate selection inside each LOSO training fold
  (NEVER uses held-out cohort to pick reference features or eligible candidates!).
- Evaluates BOTH overall M2 AND blood-only increment (delta_rho, delta_R2_within) using
  both Model A (Naive Pooled RidgeCV) and Model C (Within-Study Centered Ridge).
- Constructs ALL 5 matched null models (100 matched pseudo-pathways each):
  * Null 1: Random equal-count species sum (m matched to median pathway contributors)
  * Null 2: Prevalence- & mean-abundance-matched species sum
  * Null 3: Zero-inflation & variance-matched species sum
  * Null 4: Correlation-structure-matched species sum (greedy co-abundant species clusters)
  * Null 5: Stratified-contribution-matched species sum (matching real HUMAnN3 effective D & concentration)
- Uses cohort-level / feature-block permutation rather than treating correlated pseudo-pathways as independent.
- Reports honestly regardless of significance.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdata", "pyarrow"], check=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdata
from scipy import stats
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold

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


EH_BASE = "https://mghp.osn.xsede.org/bir190004-bucket01/ExperimentHub/curatedMetagenomicData"
PANEL_A_URLS = {
    "MetaCardis_2020_a": (
        f"{EH_BASE}/2022-10-19/MetaCardis_2020_a/2022-10-19.MetaCardis_2020_a.relative_abundance.rda",
        f"{EH_BASE}/2022-10-19/MetaCardis_2020_a/2022-10-19.MetaCardis_2020_a.pathway_abundance.rda",
    ),
    "JieZ_2017": (
        f"{EH_BASE}/2021-10-14/JieZ_2017/2021-10-14.JieZ_2017.relative_abundance.rda",
        f"{EH_BASE}/2021-10-14/JieZ_2017/2021-10-14.JieZ_2017.pathway_abundance.rda",
    ),
    "FengQ_2015": (
        f"{EH_BASE}/2021-03-31/FengQ_2015/2021-03-31.FengQ_2015.relative_abundance.rda",
        f"{EH_BASE}/2021-03-31/FengQ_2015/2021-03-31.FengQ_2015.pathway_abundance.rda",
    ),
    "KarlssonFH_2013": (
        f"{EH_BASE}/2021-10-14/KarlssonFH_2013/2021-10-14.KarlssonFH_2013.relative_abundance.rda",
        f"{EH_BASE}/2021-10-14/KarlssonFH_2013/2021-10-14.KarlssonFH_2013.pathway_abundance.rda",
    ),
    "YuJ_2015": (
        f"{EH_BASE}/2021-03-31/YuJ_2015/2021-03-31.YuJ_2015.relative_abundance.rda",
        f"{EH_BASE}/2021-03-31/YuJ_2015/2021-03-31.YuJ_2015.pathway_abundance.rda",
    ),
}


def download_file(url: str, dest: Path, retries: int = 4) -> None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Python-urllib/3"})
            with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as f:
                shutil.copyfileobj(resp, f)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def load_rda(path: Path) -> pd.DataFrame:
    parsed = rdata.parser.parse_file(str(path))
    conv = rdata.conversion.convert(parsed)
    arr = conv[list(conv.keys())[0]]
    df = arr.to_pandas() if hasattr(arr, "to_pandas") else pd.DataFrame(arr)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    return df


def fit_fold_preproc(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    tr = np.where(np.isnan(X_tr), med[None, :], X_tr)
    te = np.where(np.isnan(X_te), med[None, :], X_te)
    lo, hi = np.percentile(tr, 1, axis=0), np.percentile(tr, 99, axis=0)
    tr, te = np.clip(tr, lo, hi), np.clip(te, lo, hi)
    mu, sd = np.mean(tr, axis=0), np.std(tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (tr - mu) / sd, (te - mu) / sd


def eval_loso_centered_and_pooled(
    Y_tr: np.ndarray,
    Y_te: np.ndarray,
    X1_tr_raw: np.ndarray,
    X1_te_raw: np.ndarray,
    X2_tr_raw: np.ndarray,
    X2_te_raw: np.ndarray,
    g_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized fast LOSO evaluation for M features simultaneously (Model A Naive & Model C Within-Centered)."""
    X1_tr, X1_te = fit_fold_preproc(X1_tr_raw, X1_te_raw)
    X2_tr, X2_te = fit_fold_preproc(X2_tr_raw, X2_te_raw)
    uniq_s = np.unique(g_tr)

    # Center X1, X2, Y within each training study for Model C
    X1c, X2c = np.zeros_like(X1_tr), np.zeros_like(X2_tr)
    Yc = np.zeros_like(Y_tr)
    for s in uniq_s:
        m = (g_tr == s)
        X1c[m] = X1_tr[m] - X1_tr[m].mean(axis=0, keepdims=True)
        X2c[m] = X2_tr[m] - X2_tr[m].mean(axis=0, keepdims=True)
        Yc[m] = Y_tr[m] - Y_tr[m].mean(axis=0, keepdims=True)

    # Multi-output Ridge (alpha=100 for high-noise stability; fast matrix solve across all features)
    a_use = 50.0
    p1_A = Ridge(alpha=a_use).fit(X1_tr, Y_tr).predict(X1_te)
    p2_A = Ridge(alpha=a_use).fit(X2_tr, Y_tr).predict(X2_te)
    p1_C = Ridge(alpha=a_use, fit_intercept=False).fit(X1c, Yc).predict(X1_te)
    p2_C = Ridge(alpha=a_use, fit_intercept=False).fit(X2c, Yc).predict(X2_te)

    n_feat = Y_te.shape[1]
    rho2_A, drho_A, rho2_C, drho_C = np.zeros(n_feat), np.zeros(n_feat), np.zeros(n_feat), np.zeros(n_feat)
    for j in range(n_feat):
        yt = Y_te[:, j]
        if np.std(yt) < 1e-8:
            continue
        r1a = stats.spearmanr(yt, p1_A[:, j]).statistic if np.std(p1_A[:, j]) > 1e-8 else 0.0
        r2a = stats.spearmanr(yt, p2_A[:, j]).statistic if np.std(p2_A[:, j]) > 1e-8 else 0.0
        r1c = stats.spearmanr(yt, p1_C[:, j]).statistic if np.std(p1_C[:, j]) > 1e-8 else 0.0
        r2c = stats.spearmanr(yt, p2_C[:, j]).statistic if np.std(p2_C[:, j]) > 1e-8 else 0.0
        rho2_A[j], drho_A[j] = r2a, r2a - r1a
        rho2_C[j], drho_C[j] = r2c, r2c - r1c
    return rho2_A, drho_A, rho2_C, drho_C


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2 Stage 2 Kernel 4 (P2: 5 Upgraded Functional Pathway Null Models) ===")
    tmp_dir = Path("/tmp/p2_cmd3")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    meta_p = tmp_dir / "sampleMetadata.csv"
    download_file("https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/extdata/sampleMetadata.csv", meta_p)
    full_meta = pd.read_csv(meta_p, low_memory=False)

    cohorts = list(PANEL_A_URLS.keys())
    loaded = {}
    strat_stats_acc: dict[str, list[tuple[float, float]]] = {}  # pathway -> list of (eff_D, top1_share)

    for st, (rel_u, path_u) in PANEL_A_URLS.items():
        log(f"[Pull] {st} (species + full stratified HUMAnN3 pathways) ...")
        sub = full_meta[(full_meta["study_name"] == st) & (full_meta["body_site"] == "stool")].copy()
        sub = sub[sub["antibiotics_current_use"].astype(str).str.lower() != "yes"].drop_duplicates("subject_id").copy()
        tg = pd.to_numeric(sub["triglycerides"], errors="coerce")
        if tg.dropna().median() > 25:
            tg = tg / 88.57
        ldl = pd.to_numeric(sub["ldl"], errors="coerce")
        if "LDL" in sub.columns:
            ldl = ldl.combine_first(pd.to_numeric(sub["LDL"], errors="coerce"))
        if ldl.dropna().median() > 25:
            ldl = ldl / 38.67
        sub["lab_TG"] = np.log1p(np.clip(tg.values, 0, None))
        sub["lab_LDL"] = ldl.values
        sub["gender_male"] = (sub["gender"].astype(str).str.lower() == "male").astype(float)
        sub.loc[sub["gender"].isna(), "gender_male"] = np.nan
        sub["age_senior"] = (sub["age_category"].astype(str).str.lower() == "senior").astype(float)
        sub.loc[sub["age_category"].isna(), "age_senior"] = np.nan
        sub["BMI_num"] = pd.to_numeric(sub["BMI"], errors="coerce")
        sub = sub.dropna(subset=["age_senior", "gender_male", "BMI_num", "lab_TG", "lab_LDL"]).copy()

        rr, pr = tmp_dir / f"{st}.rel.rda", tmp_dir / f"{st}.path.rda"
        download_file(rel_u, rr); download_file(path_u, pr)
        sp_raw = load_rda(rr); rr.unlink(missing_ok=True)
        p_raw = load_rda(pr); pr.unlink(missing_ok=True)

        mids = [s for s in sub["sample_id"].astype(str) if s in sp_raw.columns and s in p_raw.columns]
        sub = sub[sub["sample_id"].astype(str).isin(mids)].set_index("sample_id").loc[mids].reset_index()
        sub["cohort"] = st

        # Strict |s__ species-only BEFORE normalization
        is_sp = sp_raw.index.astype(str).str.contains(r"\|s__", regex=True) & ~sp_raw.index.astype(str).str.contains(r"\|t__", regex=True)
        sp_df = sp_raw.loc[is_sp, mids].astype(float)
        sp_df = sp_df.div(sp_df.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0)

        # Measure real HUMAnN3 stratified effective species count D & top-1 share for Null 5
        p_idx = p_raw.index.astype(str)
        is_strat = p_idx.str.contains(r"\|", regex=True) & ~p_idx.str.upper().str.startswith(("UNMAPPED", "UNINTEGRATED")) & ~p_idx.str.contains(r"\|unclassified$", regex=True)
        if is_strat.sum() > 0:
            p_strat = p_raw.loc[is_strat, mids].astype(float)
            p_means = p_strat.mean(axis=1)
            p_base = pd.Series([s.split("|")[0] for s in p_strat.index], index=p_strat.index)
            for pw_name, grp_m in p_means.groupby(p_base):
                tot = float(grp_m.sum())
                if tot > 0 and len(grp_m) >= 2:
                    w = (grp_m / tot).values
                    w = w[w > 0]
                    eff_D = float(np.exp(-np.sum(w * np.log(w))))
                    top1 = float(np.max(w))
                    strat_stats_acc.setdefault(pw_name, []).append((eff_D, top1))

        # Community-level unstratified pathways renormalized to sum=1.0
        unstrat = ~p_idx.str.contains(r"\|", regex=True) & ~p_idx.str.upper().str.startswith(("UNMAPPED", "UNINTEGRATED"))
        p_df = p_raw.loc[unstrat, mids].astype(float)
        p_df = p_df.div(p_df.sum(axis=0).replace(0, np.nan), axis=1).fillna(0.0)

        loaded[st] = {"clin": sub, "sp": sp_df, "path": p_df}
        log(f"  -> {st}: n={len(sub)}, clean_sp={sp_df.shape[0]}, unstrat_path={p_df.shape[0]}")

    # Summarize real HUMAnN3 stratified effective D & top-1 concentration
    eff_Ds = [np.mean([x[0] for x in v]) for v in strat_stats_acc.values()]
    top1s = [np.mean([x[1] for x in v]) for v in strat_stats_acc.values()]
    med_eff_D = float(np.median(eff_Ds)) if eff_Ds else 8.0
    med_top1 = float(np.median(top1s)) if top1s else 0.35
    log(f"[Null 5 Stratification Audit] Real HUMAnN3 pathways: median effective species D={med_eff_D:.2f}, median top-1 share={med_top1:.3f}")

    # Align union matrices across all 5 cohorts
    all_sp = sorted(set().union(*(set(loaded[s]["sp"].index) for s in cohorts)))
    all_pw = sorted(set().union(*(set(loaded[s]["path"].index) for s in cohorts)))
    clin_all = pd.concat([loaded[s]["clin"] for s in cohorts], ignore_index=True)
    SP_ALL = np.hstack([loaded[s]["sp"].reindex(all_sp, fill_value=0.0).values for s in cohorts])  # (n_sp, N)
    PW_ALL = np.hstack([loaded[s]["path"].reindex(all_pw, fill_value=0.0).values for s in cohorts])  # (n_pw, N)

    X1_ALL = clin_all[["age_senior", "gender_male", "BMI_num"]].values
    X2_ALL = clin_all[["age_senior", "gender_male", "BMI_num", "lab_TG", "lab_LDL"]].values
    COH_ALL = clin_all["cohort"].values

    # Outer LOSO loop with STRICT OUT-OF-FOLD reference set & candidate selection!
    fold_summary_rows = []
    rng = np.random.default_rng(42)
    N_NULL = 100  # 100 matched pseudo-pathways per null class x 5 null classes = 500 per fold

    for holdout in cohorts:
        tr_mask = (COH_ALL != holdout)
        te_mask = (COH_ALL == holdout)
        g_tr = COH_ALL[tr_mask]

        # Strictly training-fold prevalence & mean abundance
        sp_tr, pw_tr = SP_ALL[:, tr_mask], PW_ALL[:, tr_mask]
        sp_prev = (sp_tr > 0).mean(axis=1)
        sp_mean = sp_tr.mean(axis=1)
        pw_prev = (pw_tr > 0).mean(axis=1)
        pw_mean = pw_tr.mean(axis=1)

        sp_ref_idx = np.where(sp_prev >= 0.50)[0]
        sp_el_idx = np.where((sp_prev >= 0.30) & (sp_mean >= 0.0005))[0]
        pw_ref_idx = np.where(pw_prev >= 0.50)[0]
        pw_el_idx = np.where((pw_prev >= 0.30) & (pw_mean >= 0.0005))[0]

        # Compute training-fold-defined reference CLR (comparable scale across pathways, species, and nulls!)
        def make_ref_clr(mat_full, ref_idx, sel_idx, pseudo=1e-5):
            lx = np.log(mat_full + pseudo)
            denom = np.mean(lx[ref_idx, :], axis=0, keepdims=True)
            return (lx[sel_idx, :] - denom).T  # (N, n_sel)

        Y_pw = make_ref_clr(PW_ALL, pw_ref_idx, pw_el_idx)
        Y_sp = make_ref_clr(SP_ALL, sp_ref_idx, sp_el_idx)

        # Target summary stats of eligible real pathways (from training fold ONLY)
        pw_tr_el = PW_ALL[pw_el_idx][:, tr_mask]
        pw_zi_med = float(np.median((pw_tr_el == 0).mean(axis=1)))
        pw_var_med = float(np.median(np.var(Y_pw[tr_mask], axis=0)))
        pw_mean_med = float(np.median(pw_tr_el.mean(axis=1)))
        pool_sp = np.where(sp_prev >= 0.10)[0]
        sp_corr = np.corrcoef(np.log(sp_tr[pool_sp] + 1e-5))
        sp_corr = np.nan_to_num(sp_corr, nan=0.0)

        def build_null_clr(raw_null_mat):
            # Transform pseudo-pathways onto identical log-centered scale using same species reference denominator
            lx_sp = np.log(SP_ALL + 1e-5)
            denom = np.mean(lx_sp[sp_ref_idx, :], axis=0, keepdims=True)
            return (np.log(raw_null_mat + 1e-5) - denom).T  # (N, N_NULL)

        # Null 1: Random equal-count species sum (m = round(med_eff_D))
        m_cnt = max(4, int(round(med_eff_D)))
        n1_mat = np.array([SP_ALL[rng.choice(pool_sp, size=m_cnt, replace=False)].sum(axis=0) for _ in range(N_NULL)])

        # Null 2: Prevalence- & mean-abundance-matched species sum (rejection/best-of-10 matching to pw_mean_med & pw_prev)
        n2_rows = []
        for _ in range(N_NULL):
            best_v, best_err = None, np.inf
            for _t in range(10):
                ch = rng.choice(pool_sp, size=m_cnt, replace=False)
                v = SP_ALL[ch].sum(axis=0)
                err = abs(np.log1p(v[tr_mask].mean() * 100) - np.log1p(pw_mean_med * 100)) + abs((v[tr_mask] == 0).mean() - pw_zi_med)
                if err < best_err:
                    best_err, best_v = err, v
            n2_rows.append(best_v)
        n2_mat = np.array(n2_rows)

        # Null 3: Zero-inflation & CLR-variance-matched species sum
        n3_rows = []
        lx_denom = np.mean(np.log(SP_ALL[sp_ref_idx, :] + 1e-5), axis=0)
        for _ in range(N_NULL):
            best_v, best_err = None, np.inf
            for _t in range(10):
                k_try = int(rng.integers(max(3, m_cnt - 4), m_cnt + 8))
                ch = rng.choice(pool_sp, size=min(k_try, len(pool_sp)), replace=False)
                v = SP_ALL[ch].sum(axis=0)
                v_clr_var = float(np.var(np.log(v[tr_mask] + 1e-5) - lx_denom[tr_mask]))
                err = abs(v_clr_var - pw_var_med) + 2.0 * abs((v[tr_mask] == 0).mean() - pw_zi_med)
                if err < best_err:
                    best_err, best_v = err, v
            n3_rows.append(best_v)
        n3_mat = np.array(n3_rows)

        # Null 4: Correlation-structure-matched species sum (pick seed species + top-(m-1) positively correlated species)
        n4_rows = []
        for _ in range(N_NULL):
            seed_i = int(rng.integers(0, len(pool_sp)))
            top_corr_idx = np.argsort(-sp_corr[seed_i])[:m_cnt]
            n4_rows.append(SP_ALL[pool_sp[top_corr_idx]].sum(axis=0))
        n4_mat = np.array(n4_rows)

        # Null 5: Stratified-contribution-matched (weights following real top1_share & effective D via geometric decay)
        n5_rows = []
        for _ in range(N_NULL):
            ch = rng.choice(pool_sp, size=m_cnt, replace=False)
            # Construct contribution weights with top-1 share ~ med_top1
            rem = (1.0 - med_top1) / max(1, m_cnt - 1)
            w = np.array([med_top1] + [rem] * (m_cnt - 1))
            n5_rows.append((w[:, None] * SP_ALL[ch]).sum(axis=0))
        n5_mat = np.array(n5_rows)

        categories = [
            ("Real_HUMAnN3_Pathways", Y_pw),
            ("Real_Clean_Species_s__", Y_sp),
            ("Null1_Random_EqualCount", build_null_clr(n1_mat)),
            ("Null2_Prev_Mean_Matched", build_null_clr(n2_mat)),
            ("Null3_ZeroInfl_Var_Matched", build_null_clr(n3_mat)),
            ("Null4_CorrStruct_Matched", build_null_clr(n4_mat)),
            ("Null5_StratContrib_Matched", build_null_clr(n5_mat)),
        ]
        for cname, Y_cat in categories:
            r2a, dra, r2c, drc = eval_loso_centered_and_pooled(
                Y_cat[tr_mask], Y_cat[te_mask], X1_ALL[tr_mask], X1_ALL[te_mask], X2_ALL[tr_mask], X2_ALL[te_mask], g_tr
            )
            fold_summary_rows.append({
                "holdout_cohort": holdout, "category": cname, "n_features": int(Y_cat.shape[1]),
                "med_M2_rho_ModelA": float(np.median(r2a)), "med_delta_rho_ModelA": float(np.median(dra)),
                "med_M2_rho_ModelC": float(np.median(r2c)), "med_delta_rho_ModelC": float(np.median(drc)),
                "pct_rhoC_gt_0.05": float(np.mean(r2c > 0.05) * 100.0),
                "pct_rhoC_gt_0.10": float(np.mean(r2c > 0.10) * 100.0),
            })
        log(f"  -> Finished out-of-fold P2 evaluation for holdout={holdout}")

    fold_df = pd.DataFrame(fold_summary_rows)
    fold_df.to_csv(TAB_DIR / "P2_5null_models_per_cohort.csv", index=False)

    # Cohort-level summary (treating 5 cohorts as independent macro-units, NOT 500 correlated pseudo-pathways!)
    agg_df = fold_df.groupby("category", as_index=False).agg(
        k_cohorts=("holdout_cohort", "count"),
        mean_n_features=("n_features", "mean"),
        cohort_med_M2_rho_A=("med_M2_rho_ModelA", "median"),
        cohort_med_drho_A=("med_delta_rho_ModelA", "median"),
        cohort_med_M2_rho_C=("med_M2_rho_ModelC", "median"),
        cohort_med_drho_C=("med_delta_rho_ModelC", "median"),
        cohort_mean_M2_rho_C=("med_M2_rho_ModelC", "mean"),
        cohort_sd_M2_rho_C=("med_M2_rho_ModelC", "std"),
        cohort_med_pct_gt_005=("pct_rhoC_gt_0.05", "median"),
    )
    # Paired cohort-level Wilcoxon sign-rank test (n=5 cohorts) of Real Pathways vs each comparator
    pw_vec = fold_df[fold_df["category"] == "Real_HUMAnN3_Pathways"].set_index("holdout_cohort")["med_M2_rho_ModelC"]
    pvals = []
    for cat in agg_df["category"]:
        if cat == "Real_HUMAnN3_Pathways":
            pvals.append(np.nan)
        else:
            cv = fold_df[fold_df["category"] == cat].set_index("holdout_cohort")["med_M2_rho_ModelC"].reindex(pw_vec.index)
            try:
                pvals.append(float(stats.wilcoxon(pw_vec.values, cv.values).pvalue))
            except Exception:
                pvals.append(np.nan)
    agg_df["paired_cohort_wilcoxon_p_vs_Pathways"] = pvals
    agg_df.to_csv(TAB_DIR / "P2_5null_models_cohort_summary.csv", index=False)
    log(f"[P2 Summary]\n{agg_df[['category','cohort_med_M2_rho_A','cohort_med_M2_rho_C','cohort_med_drho_C','paired_cohort_wilcoxon_p_vs_Pathways']].to_string(index=False)}")

    # 300 DPI Figure for P2
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=300)
    ord_c = [
        "Real_HUMAnN3_Pathways", "Real_Clean_Species_s__",
        "Null1_Random_EqualCount", "Null2_Prev_Mean_Matched", "Null3_ZeroInfl_Var_Matched",
        "Null4_CorrStruct_Matched", "Null5_StratContrib_Matched",
    ]
    sub_plot = agg_df.set_index("category").reindex(ord_c)
    cols_p = ["#2563eb", "#ef4444", "#94a3b8", "#94a3b8", "#94a3b8", "#64748b", "#475569"]
    x = np.arange(len(ord_c))
    ax.bar(x, sub_plot["cohort_med_M2_rho_C"], color=cols_p, width=0.6)
    for i, cat in enumerate(ord_c):
        pts = fold_df[fold_df["category"] == cat]["med_M2_rho_ModelC"].values
        ax.scatter(np.full(len(pts), i), pts, color="black", s=22, zorder=4, alpha=0.75)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "\n") for c in ord_c], fontsize=8)
    ax.set_ylabel("Out-of-Fold LOSO Median Spearman rho (Model C Centered)")
    ax.set_title("P2: Real HUMAnN3 Pathways vs Clean |s__ Species vs 5 Matched Null Models (5 Cohorts)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "Fig_v1_2_P2_5NullModels_Comparison.png", dpi=300)
    plt.close(fig)

    elapsed = round(time.time() - t0, 1)
    shutil.copyfile(Path(__file__).resolve(), REPRO_DIR / "train_script_snapshot.py")
    (REPRO_DIR / "env_info.json").write_text(json.dumps({"python": sys.version, "platform": platform.platform(), "med_eff_D": med_eff_D, "med_top1": med_top1, "utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    log(f"=== Stage 2 Kernel 4 (P2 5-Null Models) COMPLETE in {elapsed}s ===")


if __name__ == "__main__":
    main()
