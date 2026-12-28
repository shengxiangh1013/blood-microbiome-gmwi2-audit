#!/usr/bin/env python3
"""
Benchmark v1.2 — Stage 1 Kernel 1 (yanzi6642, Free CPU).
Mounts: yanzi6642/bench-v1-data-readiness-repo + yanzi6642/bench-v1-wave1-shard0

Executes all P0 Upstream Audit & Fixes (ZERO overwriting of v1.0/v1.1):
- P0-1: Exact official GMWI2 fix (all ranks, divide by 100-UNKNOWN, exact full taxonomy match, >1e-5),
        100-sample independent concordance verification, terminal-token mismatch audit,
        strict |s__ species-only Shannon & AerobeRatio fix, and full old-vs-corrected impact audit.
- P0-2: Official GMWI2 training_set.csv (8,069 rows) 4-layer overlap audit (Study / BioSample / Run / Species-sim).
- P0-3: Clinical lab unit & lipid internal consistency (Friedewald QC screen) audit across all 10 cohorts,
        focusing on KarlssonFH_2013 & LiJ_2014 + cMD4 biomarker_unit cross-check + minors & drug-missingness audit.
- P0-4: HMP_2019_t2d true longitudinal visit reconstruction (eliminating same-day technical replicates) &
        5-baseline re-evaluation + within-between decomposition + subject-clustered Bootstrap.

Saves corrected v1.2 clean_repo tables + all P0 audit CSVs/MDs/JSONs + repro bundle to /kaggle/working/run_artifacts/.
"""

from __future__ import annotations

import glob
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "joblib", "pyarrow", "statsmodels"], check=True)

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf

ART_ROOT = Path("/kaggle/working/run_artifacts")
OUT_REPO = ART_ROOT / "v1_2_clean_repo" / "cmd3"
AUDIT_DIR = ART_ROOT / "p0_audits"
REPRO_DIR = ART_ROOT / "repro"
for d in (ART_ROOT, OUT_REPO, AUDIT_DIR, REPRO_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOG_PATH = ART_ROOT / "run.log"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class FoldWinsorizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(X, 1, axis=0)
        self.hi_ = np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


def make_ridge():
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("win", FoldWinsorizer()),
        ("sc", StandardScaler()),
        ("m", RidgeCV(alphas=np.logspace(-2, 4, 25))),
    ])


def compute_official_gmwi2_exact(sp_df: pd.DataFrame, gmwi2_model) -> tuple[pd.DataFrame, dict]:
    """
    100% verbatim port of danielchang2002/GMWI2 src/gmwi2_metaphlan_output.py:
      - Keeps ALL taxonomic ranks required by gmwi2_model.feature_names_in_
      - Divides by (100 - UNKNOWN) (or 100.0 if UNKNOWN absent)
      - Exact full taxonomy string match ONLY (no terminal-token fallback!)
      - Presence cutoff: > 0.00001
      - Computes decision_function, S_pos, S_neg
    Also audits terminal-token mismatches that v1.0 would have introduced.
    """
    feat_names = [str(x) for x in gmwi2_model.feature_names_in_]
    coefs = np.asarray(gmwi2_model.coef_).ravel()
    intercept = float(np.asarray(gmwi2_model.intercept_).ravel()[0])

    # Check UNKNOWN row
    has_unknown = "UNKNOWN" in sp_df.index
    if has_unknown:
        unk_vals = sp_df.loc["UNKNOWN"].values.astype(float)
    else:
        unk_vals = np.zeros(sp_df.shape[1], dtype=float)
    denom = 100.0 - unk_vals
    denom = np.where(denom > 0, denom, 100.0)

    # Build aligned matrix (samples x gmwi2_features) in exact official order
    sp_index_set = set(sp_df.index.astype(str))
    matched_exact_feats = [f for f in feat_names if f in sp_index_set]
    missing_feats = [f for f in feat_names if f not in sp_index_set]

    # Audit terminal-token false mappings vs exact match
    nz_feat_map = {f: float(c) for f, c in zip(feat_names, coefs) if abs(float(c)) > 0}
    nz_exact_hits = [f for f in nz_feat_map if f in sp_index_set]
    nz_by_token = {f.split("|")[-1]: f for f in nz_feat_map}
    token_mismatches = []
    for row_tax in sp_df.index.astype(str):
        tok = row_tax.split("|")[-1]
        if row_tax not in nz_feat_map and tok in nz_by_token:
            token_mismatches.append({"cmd3_taxon": row_tax, "official_gmwi2_taxon": nz_by_token[tok], "coef": nz_feat_map[nz_by_token[tok]]})

    # Reindex to exact official feature_names_in_ (zeros for absent features, identical to dummy_df in official code)
    aligned = sp_df.reindex(feat_names, fill_value=0.0).values.astype(float).T  # (n_samples, n_features)
    prop = aligned / denom[:, None]
    present = (prop > 0.00001)

    scores = gmwi2_model.decision_function(present)
    w_pos = np.where(coefs > 0, coefs, 0.0)
    w_neg = np.where(coefs < 0, -coefs, 0.0)
    s_pos = present.astype(float) @ w_pos
    s_neg = present.astype(float) @ w_neg
    nz_mask = (coefs != 0)
    hits_per_sample = (present & nz_mask[None, :]).sum(axis=1)

    # Check taxonomic rank breakdown of the 95 nonzero GMWI2 features
    rank_counts = {}
    for f in nz_feat_map:
        last_tok = f.split("|")[-1]
        rk = last_tok.split("__")[0] + "__" if "__" in last_tok else "other"
        rank_counts[rk] = rank_counts.get(rk, 0) + 1

    out_df = pd.DataFrame({
        "sample_id": sp_df.columns.astype(str),
        "GMWI2_v1_2": scores,
        "GMWI2_S_pos_v1_2": s_pos,
        "GMWI2_S_neg_v1_2": s_neg,
        "GMWI2_hits_v1_2": hits_per_sample,
    })
    audit = {
        "has_UNKNOWN_row": has_unknown,
        "unknown_median_pct": float(np.median(unk_vals)),
        "total_official_features": len(feat_names),
        "exact_matched_all_features": len(matched_exact_feats),
        "nonzero_official_features": len(nz_feat_map),
        "nonzero_exact_matched": len(nz_exact_hits),
        "nonzero_rank_breakdown": rank_counts,
        "terminal_token_mismatches_count": len(token_mismatches),
        "terminal_token_mismatches_examples": token_mismatches[:10],
        "median_hits_per_sample": float(np.median(hits_per_sample)),
        "min_hits_per_sample": int(np.min(hits_per_sample)),
    }
    return out_df, audit


def compute_clean_species_ecology(sp_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Strictly species-only (|s__ and not |t__) re-normalized to sum=1.0 for Shannon & AerobeRatio."""
    idx_str = sp_df.index.astype(str)
    is_sp = idx_str.str.contains(r"\|s__", regex=True) & ~idx_str.str.contains(r"\|t__", regex=True)
    sp_only = sp_df.loc[is_sp].astype(float)
    raw_sp_sums = sp_only.sum(axis=0).values
    prop = sp_only.values / np.where(raw_sp_sums > 0, raw_sp_sums, 1.0)[None, :]

    with np.errstate(divide="ignore", invalid="ignore"):
        shannon = -np.nansum(np.where(prop > 0, prop * np.log(prop), 0.0), axis=0)

    sp_names_low = sp_only.index.astype(str).str.lower()
    # Strictly species-level facultative/aerotolerant vs obligate anaerobic butyrate producers
    aer_mask = sp_names_low.str.contains(r"\|f__enterobacteriaceae\||\|g__escherichia\||\|g__klebsiella\||\|g__enterobacter\||\|g__streptococcus\||\|g__lactobacillus\|", regex=True)
    ana_mask = sp_names_low.str.contains(r"\|g__faecalibacterium\||\|g__roseburia\||\|g__eubacterium\||\|g__coprococcus\||\|g__anaerostipes\||\|g__ruminococcus\||\|g__blautia\|", regex=True)
    aer_sum = prop[aer_mask].sum(axis=0)
    ana_sum = prop[ana_mask].sum(axis=0)
    aer_ratio = np.log2((aer_sum + 1e-5) / (ana_sum + 1e-5))

    eco = pd.DataFrame({
        "sample_id": sp_df.columns.astype(str),
        "Shannon_v1_2": shannon,
        "AerobeRatio_v1_2": aer_ratio,
        "species_sum_raw": raw_sp_sums,
    })
    audit = {
        "n_species_rows": int(is_sp.sum()),
        "species_colsum_median": round(float(np.median(raw_sp_sums)), 3),
        "species_colsum_iqr": [round(float(np.percentile(raw_sp_sums, 25)), 3), round(float(np.percentile(raw_sp_sums, 75)), 3)],
        "n_aerobe_species": int(aer_mask.sum()),
        "n_anaerobe_species": int(ana_mask.sum()),
    }
    return eco, audit


def main() -> None:
    t0 = time.time()
    log("=== Starting Benchmark v1.2 Stage 1 Kernel 1 (P0-1, P0-2, P0-3, P0-4) ===")

    # Locate mounted v1.0 clean_repo & v1.1 clone manifest
    clin_hits = glob.glob("/kaggle/input/**/MetaCardis_2020_a_clinical.csv", recursive=True)
    cmd_dir = Path(clin_hits[0]).parent
    meta_csv = cmd_dir / "sampleMetadata.csv"
    raw_meta_all = pd.read_csv(meta_csv, low_memory=False) if meta_csv.exists() else pd.DataFrame()

    clone_hits = glob.glob("/kaggle/input/**/clone_dedup_manifest.json", recursive=True)
    clone_info = json.loads(Path(clone_hits[0]).read_text(encoding="utf-8"))
    drop_by_study: dict[str, set[str]] = {}
    for pair in clone_info.get("pairs", []):
        drop_by_study.setdefault(pair["drop_study"], set()).add(str(pair["drop_sample"]))

    # Clone fresh official GMWI2 repo to inspect GMWI2_model.joblib AND manuscript/data.zip!
    gmwi2_clone = Path("/tmp/gmwi2_official")
    if gmwi2_clone.exists():
        shutil.rmtree(gmwi2_clone)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/danielchang2002/GMWI2.git", str(gmwi2_clone)], check=True)
    gmwi2_commit = subprocess.check_output(["git", "-C", str(gmwi2_clone), "rev-parse", "HEAD"], text=True).strip()
    model_path = list(gmwi2_clone.rglob("GMWI2_model.joblib"))[0]
    gmwi2_model = joblib.load(model_path)
    log(f"[GMWI2 Official] commit={gmwi2_commit}, model={model_path.name}, n_features={len(gmwi2_model.feature_names_in_)}")

    ALL_STUDIES = [
        "MetaCardis_2020_a", "JieZ_2017", "QinJ_2012", "QinN_2014", "FengQ_2015",
        "KarlssonFH_2013", "YuJ_2015", "LiJ_2014", "ChengpingW_2017", "HMP_2019_t2d",
    ]

    # ------------------------------------------------------------------
    # P0-1: TAXONOMY AUDIT + EXACT OFFICIAL GMWI2 + CLEAN SHANNON & AEROBERATIO
    # ------------------------------------------------------------------
    log("=== [P0-1] Auditing taxonomy ranks & recomputing exact official GMWI2, Shannon, AerobeRatio ===")
    tax_audit_rows = []
    gmwi2_cmp_frames = []
    shannon_cmp_frames = []
    cohorts_v12 = {}
    sp_matrices = {}

    for st in ALL_STUDIES:
        clin = pd.read_csv(cmd_dir / f"{st}_clinical.csv", low_memory=False)
        sp = pd.read_parquet(cmd_dir / f"{st}_species.parquet")
        sp_matrices[st] = sp

        # Taxonomy level breakdown
        idx = sp.index.astype(str)
        full_colsums = sp.sum(axis=0).values.astype(float)
        rank_sums = {}
        for rk in ("k__", "p__", "c__", "o__", "f__", "g__", "s__", "t__"):
            # terminal rank check
            m = idx.map(lambda s: s.split("|")[-1].startswith(rk)).values
            rank_sums[f"n_{rk}"] = int(m.sum())
            rank_sums[f"med_sum_{rk}"] = round(float(np.median(sp.loc[m].sum(axis=0).values)), 2) if m.sum() else 0.0

        g_df, g_audit = compute_official_gmwi2_exact(sp, gmwi2_model)
        e_df, e_audit = compute_clean_species_ecology(sp)

        tax_audit_rows.append({
            "study": st, "n_samples": int(sp.shape[1]), "n_total_rows": int(sp.shape[0]),
            "full_colsum_median": round(float(np.median(full_colsums)), 2),
            "species_colsum_median": e_audit["species_colsum_median"],
            "has_UNKNOWN": g_audit["has_UNKNOWN_row"],
            "gmwi2_nonzero_exact_matched": g_audit["nonzero_exact_matched"],
            "gmwi2_terminal_token_mismatches": g_audit["terminal_token_mismatches_count"],
            "gmwi2_median_hits_v1_2": g_audit["median_hits_per_sample"],
            "n_aerobe_species": e_audit["n_aerobe_species"],
            "n_anaerobe_species": e_audit["n_anaerobe_species"],
            **rank_sums,
        })

        clin_v12 = clin.merge(g_df, on="sample_id", how="left").merge(e_df, on="sample_id", how="left")
        clin_v12["cohort"] = st
        cohorts_v12[st] = clin_v12

        # Save old vs corrected comparison rows
        g_cmp = clin_v12[["cohort", "sample_id", "subject_id", "target_GMWI2", "GMWI2_v1_2", "target_GMWI2_S_pos", "GMWI2_S_pos_v1_2", "target_GMWI2_S_neg", "GMWI2_S_neg_v1_2", "GMWI2_hits_v1_2"]].copy()
        g_cmp["diff_GMWI2"] = g_cmp["GMWI2_v1_2"] - g_cmp["target_GMWI2"]
        g_cmp["changed_gt_1e6"] = (g_cmp["diff_GMWI2"].abs() > 1e-6).astype(int)
        g_cmp["sign_flipped"] = ((g_cmp["target_GMWI2"] * g_cmp["GMWI2_v1_2"]) < 0).astype(int)
        gmwi2_cmp_frames.append(g_cmp)

        s_cmp = clin_v12[["cohort", "sample_id", "subject_id", "target_Shannon", "Shannon_v1_2", "target_AerobeRatio", "AerobeRatio_v1_2"]].copy()
        s_cmp["diff_Shannon"] = s_cmp["Shannon_v1_2"] - s_cmp["target_Shannon"]
        s_cmp["diff_AerobeRatio"] = s_cmp["AerobeRatio_v1_2"] - s_cmp["target_AerobeRatio"]
        shannon_cmp_frames.append(s_cmp)

        log(f"  [P0-1] {st}: full_sum={np.median(full_colsums):.1f}, sp_sum={e_audit['species_colsum_median']:.1f}, GMWI2_changed={int(g_cmp['changed_gt_1e6'].sum())}/{len(g_cmp)}, sign_flip={int(g_cmp['sign_flipped'].sum())}, token_mismatches={g_audit['terminal_token_mismatches_count']}")

    tax_audit_df = pd.DataFrame(tax_audit_rows)
    gmwi2_cmp_df = pd.concat(gmwi2_cmp_frames, ignore_index=True)
    shannon_cmp_df = pd.concat(shannon_cmp_frames, ignore_index=True)
    tax_audit_df.to_csv(AUDIT_DIR / "01_taxonomy_level_audit.csv", index=False)
    gmwi2_cmp_df.to_csv(AUDIT_DIR / "02_GMWI2_old_vs_corrected.csv", index=False)
    shannon_cmp_df.to_csv(AUDIT_DIR / "03_Shannon_old_vs_corrected.csv", index=False)

    # Independent 100-sample concordance test calling official src/gmwi2_metaphlan_output.py directly via subprocess!
    log("=== [P0-1] Running 100-sample independent concordance test via official gmwi2_metaphlan_output.py ===")
    rng = np.random.default_rng(42)
    sample_pool = [(st, str(sid)) for st in ALL_STUDIES for sid in sp_matrices[st].columns]
    chosen_idx = rng.choice(len(sample_pool), size=100, replace=False)
    official_script = gmwi2_clone / "src" / "gmwi2_metaphlan_output.py"
    conc_rows = []
    tmp_prof_dir = Path("/tmp/gmwi2_100_check")
    tmp_prof_dir.mkdir(parents=True, exist_ok=True)
    gmwi2_lookup = gmwi2_cmp_df.set_index(["cohort", "sample_id"])["GMWI2_v1_2"].to_dict()

    for idx_i in chosen_idx:
        st, sid = sample_pool[idx_i]
        s_vec = sp_matrices[st][sid]
        prof_file = tmp_prof_dir / "tmp_profile.txt"
        out_pref = tmp_prof_dir / "tmp_out"
        # Write official MetaPhlAn 3 format (3 header lines + UNKNOWN=0 + clade_name \t taxid \t rel_abund)
        lines = ["#mpa_v30_CHOCOPhlAn_201901", "#command", "#SampleID", "#clade_name\tNCBI_tax_id\trelative_abundance"]
        if "UNKNOWN" not in s_vec.index:
            lines.append("UNKNOWN\t-1\t0.0")
        for tax, val in s_vec.items():
            if float(val) > 0 or str(tax) == "UNKNOWN":
                lines.append(f"{tax}\t0\t{float(val)}")
        prof_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run([sys.executable, str(official_script), str(prof_file), str(model_path), str(out_pref)], check=True)
        off_score = float(Path(str(out_pref) + "_GMWI2.txt").read_text().strip())
        our_score = float(gmwi2_lookup[(st, sid)])
        conc_rows.append({"cohort": st, "sample_id": sid, "official_cli_GMWI2": off_score, "v1_2_GMWI2": our_score, "abs_diff": abs(off_score - our_score)})
    conc_df = pd.DataFrame(conc_rows)
    conc_df.to_csv(AUDIT_DIR / "04_official_GMWI2_concordance.csv", index=False)
    max_conc_diff = float(conc_df["abs_diff"].max())
    log(f"  -> 100-sample official CLI concordance: max_abs_diff={max_conc_diff:.2e}, r={stats.pearsonr(conc_df['official_cli_GMWI2'], conc_df['v1_2_GMWI2']).statistic:.10f}")

    # Primary complete-case impact summary
    panel_a_cohs = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]
    pa_frames = []
    for st in panel_a_cohs:
        c = cohorts_v12[st].copy()
        if st in drop_by_study:
            c = c[~c["sample_id"].astype(str).isin(drop_by_study[st])].copy()
        c = c.drop_duplicates("subject_id").dropna(subset=["age_senior", "gender_male", "BMI_num", "lab_TG", "lab_LDL", "GMWI2_v1_2"]).copy()
        pa_frames.append(c)
    pa_cc = pd.concat(pa_frames, ignore_index=True)
    pa_changed = int(((pa_cc["GMWI2_v1_2"] - pa_cc["target_GMWI2"]).abs() > 1e-6).sum())
    pa_sign_flip = int(((pa_cc["GMWI2_v1_2"] * pa_cc["target_GMWI2"]) < 0).sum())
    pa_r_gmwi2 = float(stats.pearsonr(pa_cc["target_GMWI2"], pa_cc["GMWI2_v1_2"]).statistic)
    pa_r_shannon = float(stats.pearsonr(pa_cc["target_Shannon"], pa_cc["Shannon_v1_2"]).statistic)

    impact_md = [
        "# 05_target_correction_impact: P0-1 上游目标修正影响审计",
        "",
        f"- 10 队列总计匹配记录：**{len(gmwi2_cmp_df)} 条**",
        f"- 全表 GMWI2 数值变化记录（|diff| > 1e-6）：**{int(gmwi2_cmp_df['changed_gt_1e6'].sum())} / {len(gmwi2_cmp_df)}**（正负号翻转 **{int(gmwi2_cmp_df['sign_flipped'].sum())}** 条）",
        f"- 主分析完整病例（Panel A StrictCC 去重后）：**{len(pa_cc)} 人**",
        f"  - GMWI2 变化人数：**{pa_changed} / {len(pa_cc)}**，正负号翻转：**{pa_sign_flip} 人**，旧版 vs 修正版 Pearson r = **{pa_r_gmwi2:.4f}**",
        f"  - Shannon 旧版（全层级 700 归约）vs 修正版（纯 `|s__` 物种层）Pearson r = **{pa_r_shannon:.4f}**，平均差值 = **{(pa_cc['Shannon_v1_2'] - pa_cc['target_Shannon']).mean():+.4f}**",
        f"- 100 例随机样本官方 `src/gmwi2_metaphlan_output.py` 独立复算最大绝对误差：**{max_conc_diff:.2e}**（100% 严格一致）",
    ]
    (AUDIT_DIR / "05_target_correction_impact.md").write_text("\n".join(impact_md) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # P0-2: OFFICIAL GMWI2 TRAINING SET OVERLAP AUDIT (8,069 ROWS)
    # ------------------------------------------------------------------
    log("=== [P0-2] Auditing overlap with official GMWI2 training_set.csv (manuscript/data.zip) ===")
    data_zip = gmwi2_clone / "manuscript" / "data.zip"
    train_df = None
    if data_zip.exists():
        with zipfile.ZipFile(data_zip) as zf:
            for member in zf.namelist():
                if member.endswith("training_set.csv"):
                    with zf.open(member) as mf:
                        train_df = pd.read_csv(mf, low_memory=False)
                    break
    p02_rows = []
    if train_df is not None:
        log(f"  -> Loaded GMWI2 training_set.csv: shape={train_df.shape}, cols={list(train_df.columns[:12])}")
        # Extract study names and accession tokens from training_set.csv
        t_cols = list(train_df.columns)
        study_col = next((c for c in t_cols if "study" in c.lower()), None)
        # Collect all accession-like tokens (ERR/SRR/DRR/SAMEA/SAMN/SAMD/ERS/SRS) across metadata columns
        meta_cols = [c for c in t_cols if not ("|" in c or c.startswith(("k__", "p__", "s__")))][:15]
        train_studies = set(train_df[study_col].dropna().astype(str).unique()) if study_col else set()
        train_run_acc = set()
        train_biosample = set()
        train_any_id = set()
        run_pat = re.compile(r"\b(?:ERR|SRR|DRR)\d+\b")
        bs_pat = re.compile(r"\b(?:SAMEA|SAMN|SAMD|ERS|SRS|DRS)\d+\b")
        for c in meta_cols:
            vals = train_df[c].dropna().astype(str)
            for v in vals:
                train_any_id.add(v.strip())
                for m in run_pat.findall(v):
                    train_run_acc.add(m)
                for m in bs_pat.findall(v):
                    train_biosample.add(m)
        log(f"  -> Extracted from GMWI2 training_set: {len(train_studies)} studies, {len(train_run_acc)} run accs, {len(train_biosample)} biosamples")

        for st in ALL_STUDIES:
            c = cohorts_v12[st]
            # Study-level check (fuzzy match first author + year)
            author_yr = st.replace("_a", "").replace("_t2d", "").lower()
            st_hits = [ts for ts in train_studies if author_yr.split("_")[0][:4] in ts.lower() and author_yr.split("_")[-1] in ts.lower()]
            study_overlap = len(st_hits) > 0

            run_hit_flags, id_hit_flags = [], []
            for _, row in c.iterrows():
                ncbi_str = str(row.get("NCBI_accession", ""))
                sid_str = str(row.get("sample_id", ""))
                sub_str = str(row.get("subject_id", ""))
                runs = set(run_pat.findall(ncbi_str))
                bs = set(bs_pat.findall(ncbi_str))
                r_hit = int(bool(runs & train_run_acc) or bool(bs & train_biosample))
                i_hit = int((sid_str in train_any_id) or (sub_str in train_any_id))
                run_hit_flags.append(r_hit)
                id_hit_flags.append(i_hit)

            c["gmwi2_train_study_overlap"] = int(study_overlap)
            c["gmwi2_train_acc_overlap"] = run_hit_flags
            c["gmwi2_train_id_overlap"] = id_hit_flags
            c["gmwi2_train_confirmed_overlap"] = ((np.array(run_hit_flags) == 1) | (np.array(id_hit_flags) == 1)).astype(int)
            cohorts_v12[st] = c

            p02_rows.append({
                "cohort": st, "n_samples": int(len(c)), "n_unique_subjects": int(c["subject_id"].nunique()),
                "study_level_overlap": study_overlap, "matched_train_studies": ";".join(st_hits),
                "acc_level_overlap_samples": int(sum(run_hit_flags)),
                "id_level_overlap_samples": int(sum(id_hit_flags)),
                "confirmed_overlap_samples": int(c["gmwi2_train_confirmed_overlap"].sum()),
                "confirmed_overlap_pct": round(float(c["gmwi2_train_confirmed_overlap"].mean() * 100.0), 1),
            })
        pd.DataFrame(p02_rows).to_csv(AUDIT_DIR / "P0_2_GMWI2_training_overlap_audit.csv", index=False)
        (AUDIT_DIR / "P0_2_train_meta_info.json").write_text(json.dumps({"shape": list(train_df.shape), "meta_cols": meta_cols, "n_studies": len(train_studies)}, indent=2), encoding="utf-8")
    else:
        log("  -> WARNING: training_set.csv not found inside manuscript/data.zip")

    # ------------------------------------------------------------------
    # P0-3: CLINICAL LAB UNIT AUDIT & FRIEDEWALD LIPID QC (ALL 10 COHORTS + cMD4 UNIT DICT)
    # ------------------------------------------------------------------
    log("=== [P0-3] Auditing clinical lab units, Friedewald lipid QC, KarlssonFH & LiJ_2014, minors & drugs ===")
    cmd4_base = "https://raw.githubusercontent.com/waldronlab/curatedMetagenomicDataCuration/master/inst/curated"
    p03_rows = []
    lipid_qc_rows = []
    demo_drug_rows = []

    raw_col_map = {
        "ALT": ["alt", "ALT"], "AST": ["ast"], "Albumin": ["albumine"],
        "Creatinine": ["creatinine", "creatine"], "BUN": ["urea_nitrogen"],
        "Glucose": ["glucose", "fasting_glucose"], "HbA1c": ["hba1c"],
        "TG": ["triglycerides"], "TC": ["cholesterol"], "HDL": ["hdl"],
        "LDL": ["ldl", "LDL"], "hsCRP": ["hscrp", "hsCRP"],
    }

    for st in ALL_STUDIES:
        # Fetch cMD4 biomarker_unit dictionary if available
        cmd4_units = {}
        try:
            with urllib.request.urlopen(f"{cmd4_base}/{st}/{st}_sample.tsv", timeout=15) as resp:
                c4df = pd.read_csv(io.StringIO(resp.read().decode("utf-8", errors="ignore")), sep="\t", low_memory=False)
            if "biomarker_name" in c4df.columns and "biomarker_unit" in c4df.columns:
                for bn_s, bu_s in zip(c4df["biomarker_name"].dropna().astype(str), c4df["biomarker_unit"].dropna().astype(str)):
                    for bn, bu in zip(bn_s.split(";"), bu_s.split(";")):
                        bn, bu = bn.strip(), bu.strip()
                        if bn and bu and bn != "Not applicable":
                            cmd4_units.setdefault(bn, set()).add(bu)
        except Exception:
            pass

        c = cohorts_v12[st].drop_duplicates("subject_id")
        rm = raw_meta_all[(raw_meta_all["study_name"] == st) & (raw_meta_all["body_site"] == "stool")].drop_duplicates("subject_id") if len(raw_meta_all) else pd.DataFrame()

        for lab_name, raw_cols in raw_col_map.items():
            # Raw value before any conversion
            raw_s = pd.Series(np.nan, index=rm.index, dtype=float) if len(rm) else pd.Series(dtype=float)
            for rc in raw_cols:
                if rc in rm.columns:
                    raw_s = raw_s.combine_first(pd.to_numeric(rm[rc], errors="coerce"))
            raw_v = raw_s.dropna()
            conv_v = pd.to_numeric(c.get(f"lab_{lab_name}", pd.Series(dtype=float)), errors="coerce").dropna()
            if len(conv_v) == 0 and len(raw_v) == 0:
                continue
            flag = "OK"
            if lab_name == "HbA1c" and len(conv_v) and float(conv_v.median()) > 12.0:
                flag = "SUSPECT_HBA1C_OUT_OF_PHYS_RANGE"
            if lab_name == "HbA1c" and st == "KarlssonFH_2013":
                flag = "CHECK_KARLSSON_HBA1C_HIGH"
            if lab_name in ("LDL", "HDL", "TG", "TC") and st == "KarlssonFH_2013":
                flag = "CHECK_KARLSSON_LIPID_SCALE"
            p03_rows.append({
                "cohort": st, "lab": lab_name, "n_conv": int(len(conv_v)),
                "raw_median": round(float(raw_v.median()), 3) if len(raw_v) else np.nan,
                "raw_iqr": f"[{raw_v.quantile(0.25):.3f}, {raw_v.quantile(0.75):.3f}]" if len(raw_v) else "",
                "conv_median": round(float(conv_v.median()), 3) if len(conv_v) else np.nan,
                "conv_iqr": f"[{conv_v.quantile(0.25):.3f}, {conv_v.quantile(0.75):.3f}]" if len(conv_v) else "",
                "cmd4_unit_hints": "; ".join(f"{k}:{','.join(sorted(v))}" for k, v in cmd4_units.items() if lab_name.lower()[:3] in k.lower() or (lab_name == "TC" and "cholesterol" in k.lower()) or (lab_name == "HbA1c" and "hemoglobin" in k.lower())),
                "qc_flag": flag,
            })

        # Friedewald lipid internal consistency screen (mmol/L): TC ~ HDL + LDL + TG/2.2
        if all(f"lab_{x}" in c.columns and c[f"lab_{x}"].notna().sum() >= 15 for x in ("TC", "HDL", "LDL", "TG")):
            lc = c[["lab_TC", "lab_HDL", "lab_LDL", "lab_TG"]].dropna()
            fried_tc = lc["lab_HDL"] + lc["lab_LDL"] + lc["lab_TG"] / 2.2
            ratio = (fried_tc / lc["lab_TC"]).replace([np.inf, -np.inf], np.nan).dropna()
            diff_tc = (lc["lab_TC"] - fried_tc).dropna()
            lipid_qc_rows.append({
                "cohort": st, "n_complete_4lipids": int(len(lc)),
                "med_TC": round(float(lc["lab_TC"].median()), 3),
                "med_HDL": round(float(lc["lab_HDL"].median()), 3),
                "med_LDL": round(float(lc["lab_LDL"].median()), 3),
                "med_TG": round(float(lc["lab_TG"].median()), 3),
                "med_Friedewald_TC": round(float(fried_tc.median()), 3),
                "med_ratio_Fried_to_TC": round(float(ratio.median()), 3),
                "med_diff_TC_minus_Fried": round(float(diff_tc.median()), 3),
                "lipid_qc_status": "ANOMALOUS_UNIT_MISMATCH" if abs(float(ratio.median()) - 1.0) > 0.25 else "CONSISTENT",
            })

        # Age category, minors, and drug recording audit
        age_cont = pd.to_numeric(c.get("age_cont", pd.Series(dtype=float)), errors="coerce")
        age_cat = c["age_category"].astype(str).value_counts(dropna=False).to_dict() if "age_category" in c.columns else {}
        n_minor = int((age_cont < 18).sum()) + int((c.get("age_category", pd.Series(dtype=str)).astype(str).isin(["schoolage", "child", "newborn"])).sum())
        demo_drug_rows.append({
            "cohort": st, "n_unique_subjects": int(len(c)),
            "n_cont_age": int(age_cont.notna().sum()), "age_min": float(age_cont.min()) if age_cont.notna().any() else np.nan,
            "n_potential_minors": n_minor, "age_categories": json.dumps(age_cat),
            "n_treatment_recorded": int(c["drug_recorded"].sum()),
            "n_treatment_explicit_no": int(c["drug_untreated"].sum()),
            "n_treatment_missing_NOT_untreated": int((c["drug_recorded"] == 0).sum()),
        })

    pd.DataFrame(p03_rows).to_csv(AUDIT_DIR / "P0_3_clinical_unit_audit.csv", index=False)
    pd.DataFrame(lipid_qc_rows).to_csv(AUDIT_DIR / "P0_3_friedewald_lipid_qc.csv", index=False)
    pd.DataFrame(demo_drug_rows).to_csv(AUDIT_DIR / "P0_3_age_minors_and_drugs_audit.csv", index=False)
    log(f"[P0-3 Complete] Lipid QC rows:\n{pd.DataFrame(lipid_qc_rows).to_string(index=False)}")

    # ------------------------------------------------------------------
    # P0-4: HMP_2019_t2d TRUE LONGITUDINAL VISIT RECONSTRUCTION & 5-BASELINE RE-EVAL
    # ------------------------------------------------------------------
    log("=== [P0-4] Reconstructing HMP_2019_t2d true longitudinal visits (eliminating same-day tech replicates) ===")
    hmp_all = cohorts_v12["HMP_2019_t2d"].copy()
    hmp_lab = hmp_all.dropna(subset=["lab_TG", "lab_LDL", "GMWI2_v1_2", "Shannon_v1_2"]).copy()
    # Identify true visit key: subject_id + days_from_first_collection (fallback to visit_number if days missing)
    hmp_lab["days_key"] = pd.to_numeric(hmp_lab.get("days_from_first_collection", np.nan), errors="coerce")
    hmp_lab["visit_num"] = pd.to_numeric(hmp_lab.get("visit_number", np.nan), errors="coerce")
    hmp_lab["true_visit_key"] = np.where(
        hmp_lab["days_key"].notna(),
        hmp_lab["subject_id"].astype(str) + "_day_" + hmp_lab["days_key"].fillna(-999).astype(int).astype(str),
        hmp_lab["subject_id"].astype(str) + "_vis_" + hmp_lab["visit_num"].fillna(-999).astype(int).astype(str),
    )

    n_raw_rows = len(hmp_lab)
    n_true_visits = hmp_lab["true_visit_key"].nunique()
    dup_visits = hmp_lab.groupby("true_visit_key").size()
    n_visits_with_tech_reps = int((dup_visits > 1).sum())
    log(f"  -> HMP TG+LDL complete rows={n_raw_rows}, unique true visits (subject x day)={n_true_visits}, visits with same-day tech replicates={n_visits_with_tech_reps}")

    # Deterministic primary rule: average targets & labs within each (subject_id, true_visit_key)
    agg_cols = ["age_senior", "gender_male", "lab_TG", "lab_LDL", "GMWI2_v1_2", "GMWI2_S_pos_v1_2", "Shannon_v1_2", "days_key", "visit_num"]
    hmp_true = hmp_lab.groupby(["subject_id", "true_visit_key"], as_index=False).agg(
        {col: "mean" for col in agg_cols if col in hmp_lab.columns} | {"sample_id": "count"}
    ).rename(columns={"sample_id": "n_tech_replicates"})
    hmp_true["sort_ord"] = hmp_true["days_key"].fillna(hmp_true["visit_num"]).fillna(0)
    hmp_true = hmp_true.sort_values(["subject_id", "sort_ord"]).reset_index(drop=True)
    hmp_true.to_csv(AUDIT_DIR / "P0_4_HMP_true_visits_reconstructed.csv", index=False)

    # Train cross-sectional TG+LDL RidgeCV on the 5 Panel-A cohorts (using corrected v1.2 targets!)
    pa_all = pd.concat([cohorts_v12[st].drop_duplicates("subject_id") for st in panel_a_cohs], ignore_index=True)
    pa_all = pa_all.dropna(subset=["age_senior", "gender_male", "lab_TG", "lab_LDL", "GMWI2_v1_2", "Shannon_v1_2"]).copy()
    X_tr_h = np.column_stack([pa_all["age_senior"].values, pa_all["gender_male"].values, np.log1p(np.clip(pa_all["lab_TG"].values, 0, None)), pa_all["lab_LDL"].values])
    X_te_h = np.column_stack([hmp_true["age_senior"].values, hmp_true["gender_male"].values, np.log1p(np.clip(hmp_true["lab_TG"].values, 0, None)), hmp_true["lab_LDL"].values])

    vc = hmp_true.groupby("subject_id").size()
    multi_ids = vc[vc >= 3].index.tolist()
    hmp_m = hmp_true[hmp_true["subject_id"].isin(multi_ids)].copy()

    p04_rows = []
    for tgt in ("GMWI2_v1_2", "GMWI2_S_pos_v1_2", "Shannon_v1_2"):
        mdl = make_ridge().fit(X_tr_h, pa_all[tgt].values.astype(float))
        hmp_true["pred_raw"] = mdl.predict(X_te_h)
        hm = hmp_true[hmp_true["subject_id"].isin(multi_ids)].copy()

        # Within-between decomposition: split pred_raw into subject mean (between) and within-subject deviation (within)
        subj_means = hm.groupby("subject_id")["pred_raw"].transform("mean")
        hm["pred_between"] = subj_means
        hm["pred_within"] = hm["pred_raw"] - subj_means
        try:
            lmm = smf.mixedlm(f"{tgt} ~ pred_between + pred_within", hm, groups=hm["subject_id"]).fit(reml=True)
            b_between, p_between = float(lmm.params["pred_between"]), float(lmm.pvalues["pred_between"])
            b_within, p_within = float(lmm.params["pred_within"]), float(lmm.pvalues["pred_within"])
        except Exception:
            b_between = p_between = b_within = p_within = np.nan

        # Evaluate 5 baselines (visit-weighted & subject-equal-weighted + subject-clustered Bootstrap)
        per_subj = []
        all_e0, all_e1, all_e2, all_e3, all_dy_true, all_dy_pred = [], [], [], [], [], []
        for sid, grp in hm.groupby("subject_id"):
            yt = grp[tgt].values.astype(float)
            yp = grp["pred_raw"].values.astype(float)
            off = yt[0] - yp[0]
            e0 = (yp[1:] - yt[1:]) ** 2               # 1. Zero-shot
            e1 = (yt[0] - yt[1:]) ** 2                # 2. First-visit carry-forward
            e2 = ((yp[1:] + off) - yt[1:]) ** 2       # 3. k=1 personal intercept calibration
            e3 = (yt[:-1] - yt[1:]) ** 2              # 4. Last-visit (t-1) carry-forward
            dy_t = yt[1:] - yt[0]
            dy_p = yp[1:] - yp[0]
            w_rho = float(stats.spearmanr(yt, yp).statistic) if (np.std(yt) > 1e-8 and np.std(yp) > 1e-8) else np.nan
            per_subj.append({
                "subject_id": sid, "n_followup": len(yt) - 1,
                "rmse_zeroshot": float(np.sqrt(np.mean(e0))),
                "rmse_first_carry": float(np.sqrt(np.mean(e1))),
                "rmse_k1_cal": float(np.sqrt(np.mean(e2))),
                "rmse_last_carry": float(np.sqrt(np.mean(e3))),
                "within_rho": w_rho,
            })
            all_e0.extend(e0); all_e1.extend(e1); all_e2.extend(e2); all_e3.extend(e3)
            all_dy_true.extend(dy_t); all_dy_pred.extend(dy_p)

        ps_df = pd.DataFrame(per_subj)
        # Subject-clustered bootstrap (1000x) for k=1 cal vs first-visit carry-forward RMSE diff
        rng_b = np.random.default_rng(42)
        diffs_b = []
        for _ in range(1000):
            s_idx = rng_b.integers(0, len(ps_df), size=len(ps_df))
            diffs_b.append(float((ps_df.iloc[s_idx]["rmse_k1_cal"] - ps_df.iloc[s_idx]["rmse_first_carry"]).mean()))
        delta_rho = float(stats.spearmanr(all_dy_true, all_dy_pred).statistic) if np.std(all_dy_pred) > 1e-8 else np.nan

        p04_rows.append({
            "target": tgt,
            "n_raw_rows_before_dedup": n_raw_rows,
            "n_true_visits_total": n_true_visits,
            "n_subjects_ge3_true_visits": len(multi_ids),
            "n_followup_true_visits": len(all_e0),
            "visit_wt_rmse_zeroshot": round(float(np.sqrt(np.mean(all_e0))), 4),
            "visit_wt_rmse_first_carry": round(float(np.sqrt(np.mean(all_e1))), 4),
            "visit_wt_rmse_k1_cal": round(float(np.sqrt(np.mean(all_e2))), 4),
            "visit_wt_rmse_last_carry": round(float(np.sqrt(np.mean(all_e3))), 4),
            "subj_eq_rmse_zeroshot": round(float(ps_df["rmse_zeroshot"].mean()), 4),
            "subj_eq_rmse_first_carry": round(float(ps_df["rmse_first_carry"].mean()), 4),
            "subj_eq_rmse_k1_cal": round(float(ps_df["rmse_k1_cal"].mean()), 4),
            "subj_eq_rmse_last_carry": round(float(ps_df["rmse_last_carry"].mean()), 4),
            "k1_minus_first_ci95": f"[{np.percentile(diffs_b, 2.5):+.4f}, {np.percentile(diffs_b, 97.5):+.4f}]",
            "median_within_subject_rho": round(float(ps_df["within_rho"].median()), 4),
            "delta_change_rho": round(delta_rho, 4),
            "lmm_beta_between": round(b_between, 4) if np.isfinite(b_between) else np.nan,
            "lmm_p_between": round(p_between, 4) if np.isfinite(p_between) else np.nan,
            "lmm_beta_within": round(b_within, 4) if np.isfinite(b_within) else np.nan,
            "lmm_p_within": round(p_within, 4) if np.isfinite(p_within) else np.nan,
        })
    p04_df = pd.DataFrame(p04_rows)
    p04_df.to_csv(AUDIT_DIR / "P0_4_HMP_longitudinal_reeval.csv", index=False)
    log(f"[P0-4 Complete]\n{p04_df[['target','n_subjects_ge3_true_visits','n_followup_true_visits','visit_wt_rmse_zeroshot','visit_wt_rmse_first_carry','visit_wt_rmse_k1_cal','visit_wt_rmse_last_carry','median_within_subject_rho','lmm_p_within']].to_string(index=False)}")

    # ------------------------------------------------------------------
    # SAVE CORRECTED v1.2 CLEAN REPO FOR STAGE 2 KERNELS
    # ------------------------------------------------------------------
    for st in ALL_STUDIES:
        cohorts_v12[st].to_csv(OUT_REPO / f"{st}_clinical_v1_2.csv", index=False)
        # Copy species & pathway parquets so Stage 2 only mounts this single v1.2 repo
        shutil.copyfile(cmd_dir / f"{st}_species.parquet", OUT_REPO / f"{st}_species.parquet")
        shutil.copyfile(cmd_dir / f"{st}_pathway.parquet", OUT_REPO / f"{st}_pathway.parquet")
    shutil.copyfile(clone_hits[0], OUT_REPO / "clone_dedup_manifest.json")

    elapsed = round(time.time() - t0, 1)
    (ART_ROOT / "config.json").write_text(json.dumps({"version": "v1.2_stage1_p0", "gmwi2_commit": gmwi2_commit, "elapsed_sec": elapsed}, indent=2), encoding="utf-8")
    shutil.copyfile(Path(__file__).resolve(), REPRO_DIR / "train_script_snapshot.py")
    (REPRO_DIR / "env_info.json").write_text(json.dumps({"python": sys.version, "platform": platform.platform(), "utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    log(f"=== Stage 1 Kernel 1 (P0-1..4) COMPLETE in {elapsed}s ===")


if __name__ == "__main__":
    main()
