"""
Paper 1 — Track A: Six-Cohort Comparable Summary, Calibration Gain Decomposition & 1,080-Scenario Monte Carlo Simulation
Runs strictly on private Kaggle CPU (no GPU/TPU, no internet needed, zero individual-level inputs).
"""
import os
import sys
import json
import time
import math
import hashlib
import platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

T0 = time.time()
SEED = 20261229
OUT_DIR = Path("/kaggle/working/track_a_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def find_input(name: str) -> Path:
    hits = list(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(f"Required frozen summary input not found in /kaggle/input: {name}")
    return hits[0]


def main():
    print(f"[Track A] Start UTC: {datetime.now(timezone.utc).isoformat()}")
    print(f"[Track A] Python={platform.python_version()}, numpy={np.__version__}, pandas={pd.__version__}")

    # 1. Locate & hash all 4 frozen aggregate inputs
    f_dev_zs = find_input("04_final_C1_A2_paired_results.csv")
    f_dev_cal = find_input("07_calibration_mean_gain_uncertainty.csv")
    f_hku_zs = find_input("hku_zeroshot_results.csv")
    f_hku_cal = find_input("hku_fewshot_calibration_results.csv")

    input_manifest = []
    for label, fp, exp_rows in [
        ("dev_zeroshot", f_dev_zs, 9),
        ("dev_calibration_k20", f_dev_cal, 27),
        ("hku_zeroshot", f_hku_zs, 8),
        ("hku_calibration", f_hku_cal, 100),
    ]:
        df_tmp = pd.read_csv(fp)
        assert len(df_tmp) == exp_rows, f"Row count mismatch for {fp.name}: {len(df_tmp)} != {exp_rows}"
        input_manifest.append({
            "role": label,
            "filename": fp.name,
            "rows": int(len(df_tmp)),
            "cols": int(df_tmp.shape[1]),
            "sha256": sha256_file(fp),
            "contains_individual_data": False,
        })
    pd.DataFrame(input_manifest).to_csv(OUT_DIR / "A0_input_manifest_verified.csv", index=False)

    dev_zs = pd.read_csv(f_dev_zs)
    dev_cal = pd.read_csv(f_dev_cal)
    hku_zs = pd.read_csv(f_hku_zs)
    hku_cal = pd.read_csv(f_hku_cal)

    # =========================================================================
    # A1.1: Zero-shot 11-row unified table (6 primary + 5 sensitivity)
    # =========================================================================
    panel_order = ["Primary_TG_LDL_5Cohorts", "Primary_Excl_Karlsson_4Cohorts"]
    cohort_order_map = {
        "Primary_TG_LDL_5Cohorts": ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"],
        "Primary_Excl_Karlsson_4Cohorts": ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "YuJ_2015"],
    }
    hku_tag_map = {
        "Primary_TG_LDL_5Cohorts": "Primary_TG_LDL_5Cohorts__Primary_All_284",
        "Primary_Excl_Karlsson_4Cohorts": "Primary_Excl_Karlsson_4Cohorts__Sens7_ExclKarlsson4Coh_Primary284",
    }

    zs_rows = []
    for panel in panel_order:
        for coh in cohort_order_map[panel]:
            sub = dev_zs[(dev_zs["panel"] == panel) & (dev_zs["holdout"] == coh)]
            assert len(sub) == 1, f"Missing dev zeroshot row: {panel}, {coh}"
            r = sub.iloc[0]
            zs_rows.append({
                "panel": panel,
                "target_cohort": coh,
                "validation_type": "LOCO_dev",
                "n": int(r["n_test"]),
                "C1_M2_rho": float(r["C1_M2_rho"]),
                "C1_M2_rho_ci_lo": np.nan,
                "C1_M2_rho_ci_hi": np.nan,
                "C1_M2_raw_R2": float(r["C1_M2_raw_R2"]),
                "C1_M2_cen_R2": float(r["C1_M2_cen_R2"]),
                "C1_M2_RMSE": float(r["C1_M2_RMSE"]),
                "C1_M1_rho": float(r["C1_M1_rho"]),
                "A2_M2_rho": float(r["A2_M2_rho"]),
                "C1M2_vs_A2M2_delta_rho": float(r["C1M2_vs_A2M2_delta_rho"]),
                "C1M2_vs_A2M2_delta_rho_ci_lo": float(r["C1M2_vs_A2M2_delta_rho_ci_lo"]),
                "C1M2_vs_A2M2_delta_rho_ci_hi": float(r["C1M2_vs_A2M2_delta_rho_ci_hi"]),
                "C1M2_vs_C1M1_delta_rho": float(r["C1M2_vs_C1M1_delta_rho"]),
                "C1M2_vs_C1M1_delta_rho_ci_lo": float(r["C1M2_vs_C1M1_delta_rho_ci_lo"]),
                "C1M2_vs_C1M1_delta_rho_ci_hi": float(r["C1M2_vs_C1M1_delta_rho_ci_hi"]),
                "source_file": f_dev_zs.name,
                "source_row_key": f"{panel}|{coh}",
            })
        # Append HKU external row for this panel
        htag = hku_tag_map[panel]
        hsub = hku_zs[hku_zs["tag"] == htag]
        assert len(hsub) == 1, f"Missing HKU zeroshot tag: {htag}"
        hr = hsub.iloc[0]
        zs_rows.append({
            "panel": panel,
            "target_cohort": "HKU_Virwani_2023",
            "validation_type": "External_HKU",
            "n": int(hr["n"]),
            "C1_M2_rho": float(hr["C1_M2_rho"]),
            "C1_M2_rho_ci_lo": float(hr["C1_M2_rho_ci_lo"]),
            "C1_M2_rho_ci_hi": float(hr["C1_M2_rho_ci_hi"]),
            "C1_M2_raw_R2": float(hr["C1_M2_raw_R2"]),
            "C1_M2_cen_R2": float(hr["C1_M2_cen_R2"]),
            "C1_M2_RMSE": float(hr["C1_M2_RMSE"]),
            "C1_M1_rho": float(hr["C1_M1_rho"]),
            "A2_M2_rho": float(hr["A2_M2_rho"]),
            "C1M2_vs_A2M2_delta_rho": float(hr["C1M2_vs_A2M2_delta_rho"]),
            "C1M2_vs_A2M2_delta_rho_ci_lo": float(hr["C1M2_vs_A2M2_delta_rho_ci_lo"]),
            "C1M2_vs_A2M2_delta_rho_ci_hi": float(hr["C1M2_vs_A2M2_delta_rho_ci_hi"]),
            "C1M2_vs_C1M1_delta_rho": float(hr["C1M2_vs_C1M1_delta_rho"]),
            "C1M2_vs_C1M1_delta_rho_ci_lo": float(hr["C1M2_vs_C1M1_delta_rho_ci_lo"]),
            "C1M2_vs_C1M1_delta_rho_ci_hi": float(hr["C1M2_vs_C1M1_delta_rho_ci_hi"]),
            "source_file": f_hku_zs.name,
            "source_row_key": htag,
        })

    df_zs11 = pd.DataFrame(zs_rows)
    assert len(df_zs11) == 11, f"Expected 11 zeroshot rows, got {len(df_zs11)}"
    df_zs11.to_csv(OUT_DIR / "A1_zeroshot_11rows.csv", index=False)

    # Separate table for the other 6 HKU sensitivity rows (never counted as independent cohorts)
    other_hku_zs = hku_zs[~hku_zs["tag"].isin(hku_tag_map.values())].copy()
    assert len(other_hku_zs) == 6
    other_hku_zs.to_csv(OUT_DIR / "A1_hku_other_sensitivity_zeroshot_6rows.csv", index=False)

    # =========================================================================
    # A1.2: k=20 paired calibration 33-row unified table (18 primary + 15 sens)
    # =========================================================================
    comp_map = [
        ("G0_InterceptCalGain", "S5_C_M2_Int", "S0_C_M2_Uncal", "S5_M2_vs_S0_C_M2_InterceptCalGain", "S5M2_vs_S0CM2"),
        ("G1_LocalMeanGain", "S5_C_M2_Int", "S1_LocalDummy", "S5_M2_vs_S1_LocalDummy", "S5M2_vs_S1"),
        ("G2_LipidGain", "S5_C_M2_Int", "S5_C_M1_Int", "S5_M2_vs_S5_M1_LipidGain", "S5M2_vs_S5M1"),
    ]
    dev_n_lookup = {(r["panel"], r["holdout"]): int(r["n_test"]) for _, r in dev_zs.iterrows()}

    cal33_rows = []
    for panel in panel_order:
        for coh in cohort_order_map[panel]:
            n_tot = dev_n_lookup[(panel, coh)]
            for gcode, strat, cmp_lbl, dev_key, _ in comp_map:
                sub = dev_cal[(dev_cal["panel"] == panel) & (dev_cal["cohort"] == coh) & (dev_cal["k"] == 20) & (dev_cal["comparison"] == dev_key)]
                assert len(sub) == 1, f"Missing dev cal row: {panel}, {coh}, {dev_key}"
                r = sub.iloc[0]
                cal33_rows.append({
                    "panel": panel,
                    "target_cohort": coh,
                    "validation_type": "LOCO_dev",
                    "n_target": n_tot,
                    "k_cal": 20,
                    "n_test": n_tot - 20,
                    "gain_code": gcode,
                    "strategy": strat,
                    "comparator": cmp_lbl,
                    "mean_rmse_gain_1000rep": float(r["A_mean_gain_1000rep"]),
                    "nested_boot_ci_lo": float(r["D_nested_boot_ci_lo"]),
                    "nested_boot_ci_hi": float(r["D_nested_boot_ci_hi"]),
                    "repeat_split_q025": float(r["B_repeat_split_q025"]),
                    "repeat_split_q975": float(r["B_repeat_split_q975"]),
                    "repeat_split_harm_pct": float(r["B_repeat_harm_pct"]),
                    "new_rmse_mean": np.nan,
                    "ref_rmse_mean": np.nan,
                    "source_file": f_dev_cal.name,
                    "source_row_key": f"{panel}|{coh}|k=20|{dev_key}",
                })
        # HKU external k=20 rows
        htag = hku_tag_map[panel]
        for gcode, strat, cmp_lbl, _, hku_key in comp_map:
            sub = hku_cal[(hku_cal["tag"] == htag) & (hku_cal["k"] == 20) & (hku_cal["comparison"] == hku_key)]
            assert len(sub) == 1, f"Missing HKU cal row: {htag}, {hku_key}"
            r = sub.iloc[0]
            cal33_rows.append({
                "panel": panel,
                "target_cohort": "HKU_Virwani_2023",
                "validation_type": "External_HKU",
                "n_target": int(r["n"]),
                "k_cal": int(r["k"]),
                "n_test": int(r["n_test"]),
                "gain_code": gcode,
                "strategy": strat,
                "comparator": cmp_lbl,
                "mean_rmse_gain_1000rep": float(r["gain_mean_1000rep"]),
                "nested_boot_ci_lo": float(r["nested_boot_mean_gain_ci_lo"]),
                "nested_boot_ci_hi": float(r["nested_boot_mean_gain_ci_hi"]),
                "repeat_split_q025": float(r["gain_repeat_q025"]),
                "repeat_split_q975": float(r["gain_repeat_q975"]),
                "repeat_split_harm_pct": float(r["harm_single_split_pct"]),
                "new_rmse_mean": float(r["new_rmse_mean"]),
                "ref_rmse_mean": float(r["ref_rmse_mean"]),
                "source_file": f_hku_cal.name,
                "source_row_key": f"{htag}|k=20|{hku_key}",
            })

    df_cal33 = pd.DataFrame(cal33_rows)
    assert len(df_cal33) == 33, f"Expected 33 calibration rows, got {len(df_cal33)}"
    df_cal33.to_csv(OUT_DIR / "A1_k20_paired_calibration_33rows.csv", index=False)

    # HKU full k=5/10/20/30/50 curve for the two overall panels (including S6 supplementary)
    hku_kcurve = hku_cal[hku_cal["tag"].isin(hku_tag_map.values())].copy()
    assert len(hku_kcurve) == 40  # 2 panels * 5 k * 4 comparisons
    hku_kcurve.to_csv(OUT_DIR / "A1_hku_calibration_k_curve_40rows.csv", index=False)

    # Equal-weight descriptive summaries for dev cohorts only (HKU kept separate)
    desc_rows = []
    for panel in panel_order:
        sub_zs = df_zs11[(df_zs11["panel"] == panel) & (df_zs11["validation_type"] == "LOCO_dev")]
        for col in ["C1_M2_rho", "C1_M2_raw_R2", "C1_M2_cen_R2", "C1_M2_RMSE", "C1M2_vs_A2M2_delta_rho", "C1M2_vs_C1M1_delta_rho"]:
            vals = sub_zs[col].to_numpy(float)
            desc_rows.append({
                "panel": panel, "group": "LOCO_dev_equal_weight", "n_cohorts": len(vals),
                "metric": f"zeroshot::{col}",
                "mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
            })
        for gcode, _, _, _, _ in comp_map:
            sub_c = df_cal33[(df_cal33["panel"] == panel) & (df_cal33["validation_type"] == "LOCO_dev") & (df_cal33["gain_code"] == gcode)]
            vals = sub_c["mean_rmse_gain_1000rep"].to_numpy(float)
            harms = sub_c["repeat_split_harm_pct"].to_numpy(float)
            desc_rows.append({
                "panel": panel, "group": "LOCO_dev_equal_weight", "n_cohorts": len(vals),
                "metric": f"k20::{gcode}::mean_rmse_gain",
                "mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals)),
            })
            desc_rows.append({
                "panel": panel, "group": "LOCO_dev_equal_weight", "n_cohorts": len(harms),
                "metric": f"k20::{gcode}::repeat_split_harm_pct",
                "mean": float(np.mean(harms)), "median": float(np.median(harms)),
                "min": float(np.min(harms)), "max": float(np.max(harms)),
            })
    pd.DataFrame(desc_rows).to_csv(OUT_DIR / "A1_dev_equal_weight_summary.csv", index=False)

    # =========================================================================
    # A2: Per-cohort calibration gain decomposition (G0, G1, G2, G0 - G1)
    # =========================================================================
    decomp_rows = []
    for panel in panel_order:
        targets = cohort_order_map[panel] + ["HKU_Virwani_2023"]
        for coh in targets:
            sub = df_cal33[(df_cal33["panel"] == panel) & (df_cal33["target_cohort"] == coh)]
            r0 = sub[sub["gain_code"] == "G0_InterceptCalGain"].iloc[0]
            r1 = sub[sub["gain_code"] == "G1_LocalMeanGain"].iloc[0]
            r2 = sub[sub["gain_code"] == "G2_LipidGain"].iloc[0]
            g0 = float(r0["mean_rmse_gain_1000rep"])
            g1 = float(r1["mean_rmse_gain_1000rep"])
            g2 = float(r2["mean_rmse_gain_1000rep"])
            decomp_rows.append({
                "panel": panel,
                "target_cohort": coh,
                "validation_type": r0["validation_type"],
                "n_target": int(r0["n_target"]),
                "k_cal": 20,
                "n_test": int(r0["n_test"]),
                "RMSE_Direct_S0CM2": r0["ref_rmse_mean"],
                "RMSE_LocalMean_S1": r1["ref_rmse_mean"],
                "RMSE_CalM1_S5M1": r2["ref_rmse_mean"],
                "RMSE_CalM2_S5M2": r0["new_rmse_mean"],
                "G0_Direct_minus_CalM2": g0,
                "G0_nested_ci_lo": float(r0["nested_boot_ci_lo"]),
                "G0_nested_ci_hi": float(r0["nested_boot_ci_hi"]),
                "G0_harm_pct": float(r0["repeat_split_harm_pct"]),
                "G1_LocalMean_minus_CalM2": g1,
                "G1_nested_ci_lo": float(r1["nested_boot_ci_lo"]),
                "G1_nested_ci_hi": float(r1["nested_boot_ci_hi"]),
                "G1_harm_pct": float(r1["repeat_split_harm_pct"]),
                "G2_CalM1_minus_CalM2": g2,
                "G2_nested_ci_lo": float(r2["nested_boot_ci_lo"]),
                "G2_nested_ci_hi": float(r2["nested_boot_ci_hi"]),
                "G2_harm_pct": float(r2["repeat_split_harm_pct"]),
                "G0_minus_G1_Direct_minus_LocalMean": g0 - g1,
                "note_no_fabricated_diff_ci": "G0-G1 computed from paired means on identical splits; no CI fabricated from endpoint subtraction.",
            })
    df_decomp = pd.DataFrame(decomp_rows)
    assert len(df_decomp) == 11
    df_decomp.to_csv(OUT_DIR / "A2_calibration_gain_decomposition_11rows.csv", index=False)

    # =========================================================================
    # A3: Independent Monte Carlo Simulation (1,080 scenarios x 1,000 reps)
    # =========================================================================
    print("[Track A] Running A3 1,080-scenario x 1,000-rep simulation (seed=20261229)...")
    t_sim0 = time.time()
    rng = np.random.default_rng(SEED)
    N_list = [150, 300, 1000]
    k_list = [5, 10, 20, 30, 50, 100]
    r_list = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
    delta_list = [0.0, 0.25, 0.5, 1.0, 2.0]
    s_list = [0.25, 0.75]
    REPS = 1000

    sim_rows = []
    # For each (N, k), draw (REPS, N) independent standard normals X, Z once per (N, k, r, delta, s)
    # Using chunked vectorized generation for exact memory safety & speed
    for N in N_list:
        for k in k_list:
            n_test = N - k
            for r in r_list:
                sqrt_1mr2 = math.sqrt(max(0.0, 1.0 - r * r))
                for delta in delta_list:
                    for s in s_list:
                        V = 1.0 + s * s - 2.0 * r * s
                        # Generate REPS x N samples (since observations are i.i.d., first k = calibration, last N-k = test)
                        # Process in 2 chunks of 500 reps to keep peak RAM < 10 MB
                        g0_rmse = np.empty(REPS, dtype=np.float64)
                        g1_rmse = np.empty(REPS, dtype=np.float64)
                        g0_mse = np.empty(REPS, dtype=np.float64)
                        g1_mse = np.empty(REPS, dtype=np.float64)
                        rmse_dir_all = np.empty(REPS, dtype=np.float64)
                        rmse_loc_all = np.empty(REPS, dtype=np.float64)
                        rmse_cal_all = np.empty(REPS, dtype=np.float64)

                        chunk = 500
                        for start in range(0, REPS, chunk):
                            m = min(chunk, REPS - start)
                            X = rng.standard_normal((m, N))
                            Z = rng.standard_normal((m, N))
                            Y = delta + r * X + sqrt_1mr2 * Z
                            P = s * X

                            Y_cal = Y[:, :k]
                            P_cal = P[:, :k]
                            Y_tst = Y[:, k:]
                            P_tst = P[:, k:]

                            y_bar_L = Y_cal.mean(axis=1, keepdims=True)
                            p_bar_L = P_cal.mean(axis=1, keepdims=True)

                            # Direct: P_tst
                            # LocalMean: y_bar_L
                            # Calibrated: P_tst + (y_bar_L - p_bar_L)
                            mse_dir = np.mean((Y_tst - P_tst) ** 2, axis=1)
                            mse_loc = np.mean((Y_tst - y_bar_L) ** 2, axis=1)
                            mse_cal = np.mean((Y_tst - (P_tst + (y_bar_L - p_bar_L))) ** 2, axis=1)

                            r_dir = np.sqrt(mse_dir)
                            r_loc = np.sqrt(mse_loc)
                            r_cal = np.sqrt(mse_cal)

                            rmse_dir_all[start:start + m] = r_dir
                            rmse_loc_all[start:start + m] = r_loc
                            rmse_cal_all[start:start + m] = r_cal
                            g0_rmse[start:start + m] = r_dir - r_cal
                            g1_rmse[start:start + m] = r_loc - r_cal
                            g0_mse[start:start + m] = mse_dir - mse_cal
                            g1_mse[start:start + m] = mse_loc - mse_cal

                        th_mse_g0 = delta * delta - V / k
                        th_mse_g1 = (1.0 + 1.0 / k) * (1.0 - V)
                        sim_g0_mse_mean = float(np.mean(g0_mse))
                        sim_g1_mse_mean = float(np.mean(g1_mse))
                        sim_g0_mse_se = float(np.std(g0_mse, ddof=1) / math.sqrt(REPS))
                        sim_g1_mse_se = float(np.std(g1_mse, ddof=1) / math.sqrt(REPS))

                        sim_rows.append({
                            "N": N,
                            "k": k,
                            "n_test": n_test,
                            "r": r,
                            "delta": delta,
                            "s": s,
                            "V_1_plus_s2_minus_2rs": V,
                            "reps": REPS,
                            "mean_rmse_direct": float(np.mean(rmse_dir_all)),
                            "mean_rmse_local_mean": float(np.mean(rmse_loc_all)),
                            "mean_rmse_calibrated": float(np.mean(rmse_cal_all)),
                            "mean_G0_rmse": float(np.mean(g0_rmse)),
                            "mc_se_G0_rmse": float(np.std(g0_rmse, ddof=1) / math.sqrt(REPS)),
                            "harm_pct_G0_rmse": float(np.mean(g0_rmse < 0.0) * 100.0),
                            "mean_G1_rmse": float(np.mean(g1_rmse)),
                            "mc_se_G1_rmse": float(np.std(g1_rmse, ddof=1) / math.sqrt(REPS)),
                            "harm_pct_G1_rmse": float(np.mean(g1_rmse < 0.0) * 100.0),
                            "theory_E_mse_G0": th_mse_g0,
                            "sim_mean_mse_G0": sim_g0_mse_mean,
                            "sim_bias_mse_G0": sim_g0_mse_mean - th_mse_g0,
                            "mc_se_mse_G0": sim_g0_mse_se,
                            "z_err_mse_G0": (sim_g0_mse_mean - th_mse_g0) / sim_g0_mse_se if sim_g0_mse_se > 0 else 0.0,
                            "theory_E_mse_G1": th_mse_g1,
                            "sim_mean_mse_G1": sim_g1_mse_mean,
                            "sim_bias_mse_G1": sim_g1_mse_mean - th_mse_g1,
                            "mc_se_mse_G1": sim_g1_mse_se,
                            "z_err_mse_G1": (sim_g1_mse_mean - th_mse_g1) / sim_g1_mse_se if sim_g1_mse_se > 0 else 0.0,
                        })

    df_sim = pd.DataFrame(sim_rows)
    assert len(df_sim) == 1080, f"Expected 1080 scenarios, got {len(df_sim)}"
    df_sim.to_csv(OUT_DIR / "A3_simulation_1080_scenarios.csv", index=False)

    theory_audit = pd.DataFrame([
        {
            "metric": "MSE_G0 = MSE(Direct) - MSE(Calibrated) vs delta^2 - V/k",
            "n_scenarios": len(df_sim),
            "mean_bias": float(df_sim["sim_bias_mse_G0"].mean()),
            "max_abs_bias": float(df_sim["sim_bias_mse_G0"].abs().max()),
            "mean_mc_se": float(df_sim["mc_se_mse_G0"].mean()),
            "pct_within_2se": float((df_sim["z_err_mse_G0"].abs() <= 2.0).mean() * 100.0),
            "pct_within_3se": float((df_sim["z_err_mse_G0"].abs() <= 3.0).mean() * 100.0),
        },
        {
            "metric": "MSE_G1 = MSE(LocalMean) - MSE(Calibrated) vs (1+1/k)*(1-V)",
            "n_scenarios": len(df_sim),
            "mean_bias": float(df_sim["sim_bias_mse_G1"].mean()),
            "max_abs_bias": float(df_sim["sim_bias_mse_G1"].abs().max()),
            "mean_mc_se": float(df_sim["mc_se_mse_G1"].mean()),
            "pct_within_2se": float((df_sim["z_err_mse_G1"].abs() <= 2.0).mean() * 100.0),
            "pct_within_3se": float((df_sim["z_err_mse_G1"].abs() <= 3.0).mean() * 100.0),
        },
    ])
    theory_audit.to_csv(OUT_DIR / "A3_simulation_theory_audit.csv", index=False)
    print(f"[Track A] A3 simulation done in {time.time() - t_sim0:.1f}s")

    # =========================================================================
    # A4: Acceptance Anchor Verification
    # =========================================================================
    hz5 = df_zs11[(df_zs11["panel"] == "Primary_TG_LDL_5Cohorts") & (df_zs11["target_cohort"] == "HKU_Virwani_2023")].iloc[0]
    hd5 = df_decomp[(df_decomp["panel"] == "Primary_TG_LDL_5Cohorts") & (df_decomp["target_cohort"] == "HKU_Virwani_2023")].iloc[0]
    hd4 = df_decomp[(df_decomp["panel"] == "Primary_Excl_Karlsson_4Cohorts") & (df_decomp["target_cohort"] == "HKU_Virwani_2023")].iloc[0]

    anchors = [
        ("HKU_5coh_zeroshot_rho", 0.0860, float(hz5["C1_M2_rho"])),
        ("HKU_5coh_zeroshot_raw_R2", -0.1665, float(hz5["C1_M2_raw_R2"])),
        ("HKU_5coh_zeroshot_cen_R2", 0.0028, float(hz5["C1_M2_cen_R2"])),
        ("HKU_5coh_zeroshot_all284_RMSE", 0.9908, float(hz5["C1_M2_RMSE"])),
        ("HKU_5coh_k20_n_test", 264.0, float(hd5["n_test"])),
        ("HKU_5coh_k20_RMSE_Direct", 0.9906, float(hd5["RMSE_Direct_S0CM2"])),
        ("HKU_5coh_k20_RMSE_LocalMean", 0.9408, float(hd5["RMSE_LocalMean_S1"])),
        ("HKU_5coh_k20_RMSE_CalM1", 0.9328, float(hd5["RMSE_CalM1_S5M1"])),
        ("HKU_5coh_k20_RMSE_CalM2", 0.9391, float(hd5["RMSE_CalM2_S5M2"])),
        ("HKU_5coh_k20_G0", 0.0515, float(hd5["G0_Direct_minus_CalM2"])),
        ("HKU_5coh_k20_G1", 0.0017, float(hd5["G1_LocalMean_minus_CalM2"])),
        ("HKU_5coh_k20_G2", -0.0063, float(hd5["G2_CalM1_minus_CalM2"])),
        ("HKU_4coh_k20_G0", -0.0125, float(hd4["G0_Direct_minus_CalM2"])),
    ]
    anchor_rows = []
    for name, exp_val, obs_val in anchors:
        obs_r4 = round(obs_val, 4)
        diff_r4 = abs(obs_r4 - exp_val)
        anchor_rows.append({
            "anchor_name": name,
            "expected_display": exp_val,
            "observed_full_precision": obs_val,
            "observed_round4": obs_r4,
            "abs_diff_vs_display": diff_r4,
            "match_display_4dp": bool(diff_r4 <= 1e-4 + 1e-12),
        })
    df_anc = pd.DataFrame(anchor_rows)
    df_anc.to_csv(OUT_DIR / "A4_anchor_verification.csv", index=False)

    # Save run metadata & output hashes
    out_hashes = {}
    for fp in sorted(OUT_DIR.glob("*.csv")):
        out_hashes[fp.name] = {"rows": int(len(pd.read_csv(fp))), "sha256": sha256_file(fp)}

    meta = {
        "track": "A",
        "status": "COMPLETE",
        "seed": SEED,
        "utc_finished": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - T0, 2),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "all_anchors_matched": bool(df_anc["match_display_4dp"].all()),
        "outputs": out_hashes,
    }
    (OUT_DIR / "A_run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Track A] COMPLETE in {meta['elapsed_sec']}s | all_anchors_matched={meta['all_anchors_matched']}")


if __name__ == "__main__":
    main()
