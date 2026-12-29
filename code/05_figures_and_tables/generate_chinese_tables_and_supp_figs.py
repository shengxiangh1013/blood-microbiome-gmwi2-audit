import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill

DATA_DIR = os.environ.get("DATA_DIR", "./data")
BASE_DIR = os.environ.get("BASE_DIR", ".")
TAB_DIR = os.path.join(BASE_DIR, "tables_zh")
FIG_DIR = os.path.join(BASE_DIR, "figures_zh")
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["figure.dpi"] = 300

C_HKU = "#0B7A5C"
C_DEV = "#1B6CA8"
C_SENS = "#C85A17"
C_GRAY = "#5C6B73"
C_DARK = "#1D2D35"

def save_fig(fig, name):
    png_p = os.path.join(FIG_DIR, f"{name}.png")
    svg_p = os.path.join(FIG_DIR, f"{name}.svg")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved figure:", png_p)

# ============================================================================
# PART 1: Generate Chinese Main Tables & Supplementary Workbook (Excel + CSV)
# ============================================================================
def style_three_line_sheet(ws, title, df, footnotes):
    thin = Side(border_style="thin", color="000000")
    thick = Side(border_style="medium", color="000000")
    none = Side(border_style=None)

    ws.cell(row=1, column=1, value=title).font = Font(name="Microsoft YaHei", size=11, bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(df.columns))

    # Header row (row 2)
    for c_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=2, column=c_idx, value=col_name)
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(top=thick, bottom=thin)

    # Data rows
    n_rows = len(df)
    for r_idx, (_, row) in enumerate(df.iterrows(), start=3):
        is_last = (r_idx == 2 + n_rows)
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = Font(name="Microsoft YaHei", size=9.5)
            cell.alignment = Alignment(horizontal="left" if c_idx <= 2 else "center", vertical="center", wrap_text=True)
            if is_last:
                cell.border = Border(bottom=thick)

    # Footnotes
    fn_row = 3 + n_rows + 1
    for fn in footnotes:
        c = ws.cell(row=fn_row, column=1, value=fn)
        c.font = Font(name="Microsoft YaHei", size=8.5, italic=True, color="444444")
        ws.merge_cells(start_row=fn_row, start_column=1, end_row=fn_row, end_column=len(df.columns))
        fn_row += 1

    # Auto width
    for col in ws.columns:
        max_len = 0
        col_letter = col[1].column_letter
        for cell in col[1:3 + n_rows]:
            val_str = str(cell.value or "")
            # Chinese chars count ~2
            w = sum(2 if ord(ch) > 127 else 1 for ch in val_str)
            max_len = max(max_len, w)
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 42)

def generate_tables():
    t1_raw = pd.read_csv(os.path.join(DATA_DIR, "Table1.csv"))
    overlap_map = {
        "CONFIRMED_INDEPENDENT": "确认独立（CONFIRMED_INDEPENDENT）",
        "CONFIRMED_OVERLAP_AND_POSSIBLE_OVERLAP": "部分确认重叠/其余可能重叠",
        "POSSIBLE_OVERLAP": "可能重叠（POSSIBLE_OVERLAP）",
        "NO_DOCUMENTED_OVERLAP": "未发现有记录重叠（NO_DOCUMENTED_OVERLAP）",
    }
    role_map = {"Development": "开发队列", "External": "独立外部验证"}

    t1 = pd.DataFrame({
        "队列名称": t1_raw["Cohort"],
        "分析角色": t1_raw["Role"].map(role_map),
        "PMID": t1_raw["PMID"].astype(str),
        "DOI": t1_raw["DOI"],
        "最终分析例数 (n)": t1_raw["Eligible n"],
        "k=20 每次测试例数": t1_raw["Test n per k20 split"],
        "原 GMWI2 训练集来源重叠审计": t1_raw["Original GMWI2 training overlap (source audit)"].map(overlap_map),
        "年龄 >65 岁 n (%)": ["[待按冻结集补填]"] * 5 + ["0 (0.0%)"],
        "男性 n (%)": ["[待按冻结集补填]"] * 5 + ["140 (49.3%)"],
    })
    t1.to_csv(os.path.join(TAB_DIR, "表1_队列来源与资格审计.csv"), index=False, encoding="utf-8-sig")

    # Table 2A
    t2a_raw = pd.read_csv(os.path.join(DATA_DIR, "Table2A.csv"))
    s4_raw = pd.read_csv(os.path.join(DATA_DIR, "S4_HKU_zero.csv"))
    hku_prim = s4_raw[s4_raw["tag"] == "Primary_TG_LDL_5Cohorts__Primary_All_284"].iloc[0]

    model_desc = {
        "C1_M2": "C1-M2（主模型：研究内中心化，基础指标+血脂）",
        "C1_M1": "C1-M1（研究内中心化，仅基础指标）",
        "A2_M2": "A2-M2（合并训练+按研究分组调参，含血脂）",
        "A1_M2": "A1-M2（常规合并 RidgeCV 参照，含血脂）",
    }
    rho_strs = []
    for _, r in t2a_raw.iterrows():
        if r["Model"] == "C1_M2":
            rho_strs.append(f"{r['rho']:.4f} ({hku_prim['C1_M2_rho_ci_lo']:+.4f} 至 {hku_prim['C1_M2_rho_ci_hi']:+.4f})")
        else:
            rho_strs.append(f"{r['rho']:.4f} (NA)")

    t2a = pd.DataFrame({
        "冻结模型": t2a_raw["Model"].map(model_desc),
        "Spearman ρ (95% CI)": rho_strs,
        "RMSE": t2a_raw["RMSE"].map(lambda x: f"{x:.4f}"),
        "MAE": t2a_raw["MAE"].map(lambda x: f"{x:.4f}"),
        "原始 R²": t2a_raw["raw_R2"].map(lambda x: f"{x:+.4f}"),
        "中心化 R²": t2a_raw["cen_R2"].map(lambda x: f"{x:+.4f}"),
        "Bias²/MSE (%)": t2a_raw["Bias_share_pct"].map(lambda x: f"{x:.2f}%"),
    })
    t2a.to_csv(os.path.join(TAB_DIR, "表2A_香港零样本绝对性能.csv"), index=False, encoding="utf-8-sig")

    # Table 2B
    t2b_raw = pd.read_csv(os.path.join(DATA_DIR, "Table2B.csv"))
    rows_2b = []
    for ref, lbl in [("A2M2", "C1-M2 减 A2-M2（中心化净效应）"), ("C1M1", "C1-M2 减 C1-M1（血脂独立增量）")]:
        sub = t2b_raw[t2b_raw["Reference"] == ref].set_index("Metric")
        def fmt_ci(m):
            r = sub.loc[m]
            return f"{r['C1M2 minus reference']:+.4f} ({r['lo95']:+.4f} 至 {r['hi95']:+.4f})"
        rows_2b.append({
            "配对比较": lbl,
            "Δρ (95% CI)": fmt_ci("rho"),
            "ΔRMSE (95% CI)": fmt_ci("RMSE"),
            "Δ原始 R² (95% CI)": fmt_ci("raw_R2"),
            "Δ中心化 R² (95% CI)": fmt_ci("cen_R2"),
        })
    t2b = pd.DataFrame(rows_2b)
    t2b.to_csv(os.path.join(TAB_DIR, "表2B_香港零样本配对比较.csv"), index=False, encoding="utf-8-sig")

    # Table S6 Exploratory (HKU)
    s6_raw = pd.read_csv(os.path.join(DATA_DIR, "S6_exploratory.csv"))
    ep_map = {
        "GMWI2_S_pos_v1_2": "GMWI2 正权重分量 (S_pos)",
        "GMWI2_S_neg_v1_2": "GMWI2 负权重贡献绝对量 (S_neg)",
        "Shannon_v1_2": "纯物种层 Shannon 多样性",
        "ASYM_Spos_minus_Sneg": "不对称配对差 (S_pos 减 S_neg)",
    }
    panel_map = {
        "Primary_TG_LDL_5Cohorts": "5 队列主模型 (n=972)",
        "Primary_Excl_Karlsson_4Cohorts": "排除 Karlsson 4 队列 (n=827)",
    }
    s6 = pd.DataFrame({
        "开发模型": s6_raw["panel"].map(panel_map),
        "探索性终点": s6_raw["endpoint_EXPLORATORY"].map(ep_map),
        "样本量": s6_raw["n"],
        "C1-M1 ρ": s6_raw["C1_M1_rho"].map(lambda x: f"{x:+.4f}"),
        "C1-M2 ρ (95% CI)": [f"{r['C1_M2_rho']:+.4f} ({r['C1_M2_rho_ci_lo']:+.4f} 至 {r['C1_M2_rho_ci_hi']:+.4f})" for _, r in s6_raw.iterrows()],
        "血脂增量 Δρ (95% CI)": [f"{r['lipid_delta_rho']:+.4f} ({r['lipid_delta_rho_ci_lo']:+.4f} 至 {r['lipid_delta_rho_ci_hi']:+.4f})" for _, r in s6_raw.iterrows()],
    })
    s6.to_csv(os.path.join(TAB_DIR, "附表S6_香港探索性终点结果.csv"), index=False, encoding="utf-8-sig")

    # Save styled Excel workbook
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "表1_队列与资格审计"
    style_three_line_sheet(ws1, "表 1　纳入队列来源、分析角色、原 GMWI2 训练集重叠审计及样本规模", t1, [
        "注：开发队列合计 n = 972（排除 Karlsson 敏感性开发集 n = 827）；香港独立外部验证队列 n = 284。",
        "临床基线待补项须严格来自各队列最终完整分析集，禁止以原论文全队列统计替代。"
    ])

    ws2 = wb.create_sheet("表2A_香港零样本绝对性能")
    style_three_line_sheet(ws2, "表 2A　独立香港验证队列（n = 284）五队列冻结模型零样本绝对性能", t2a, [
        "注：95% CI 来自 1,000 次受试者级 Bootstrap；源汇总表仅导出主模型 C1-M2 的单模型 ρ 区间。"
    ])

    ws3 = wb.create_sheet("表2B_香港零样本配对比较")
    style_three_line_sheet(ws3, "表 2B　独立香港验证队列（n = 284）配对模型差值（C1-M2 减参照模型）", t2b, [
        "注：零样本 ΔRMSE 正值表示 C1-M2 绝对误差更大，与图 3 校准收益 G0/G1/G2 的符号约定相反。"
    ])

    ws4 = wb.create_sheet("附表S6_探索性终点")
    style_three_line_sheet(ws4, "附表 S6　独立香港验证队列（n = 284）探索性微生态终点零样本表现", s6, [
        "注：全部探索性终点均使用预先冻结的对应模型评估，95% CI 未作多重比较校正。"
    ])

    xlsx_path = os.path.join(TAB_DIR, "文章一_中文主表与探索性表.xlsx")
    wb.save(xlsx_path)
    print("Saved styled Excel tables:", xlsx_path)

# ============================================================================
# PART 2: Supplementary Figures S1, S2, S3 (Chinese, Local Python)
# ============================================================================
def make_fig_s1():
    df = pd.read_csv(os.path.join(DATA_DIR, "F3_gains.csv"))
    dev5 = df[(df["panel"] == "Primary_TG_LDL_5Cohorts") & (df["validation_type"] == "LOCO_dev")].copy()
    order = ["MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]
    lbls = {
        "MetaCardis_2020_a": "MetaCardis (297)",
        "JieZ_2017": "JieZ (279)",
        "FengQ_2015": "FengQ (151)",
        "KarlssonFH_2013": "Karlsson (145)",
        "YuJ_2015": "YuJ (100)",
    }
    dev5["ord"] = dev5["target_cohort"].map({k: i for i, k in enumerate(order)})

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3), sharey=True, gridspec_kw={"wspace": 0.16})
    panels = [
        ("G0_InterceptCalGain", "A  相对未校准直接预测（G0）", (-0.25, 1.25)),
        ("G1_LocalMeanGain", "B  相对同批当地均值（G1）", (-0.04, 0.085)),
        ("G2_LipidGain", "C  相对校准基础模型（G2）", (-0.04, 0.085)),
    ]
    y_pos = np.arange(5)[::-1]

    for ax, (code, ttl, xlim) in zip(axes, panels):
        sub = dev5[dev5["gain_code"] == code].sort_values("ord").reset_index(drop=True)
        ax.axvline(0.0, color=C_GRAY, linestyle="--", lw=1.1, zorder=1)
        for idx, row in sub.iterrows():
            y = y_pos[idx]
            col = C_SENS if row["mean_rmse_gain_1000rep"] < 0 else C_DEV
            ax.plot([row["nested_boot_ci_lo"], row["nested_boot_ci_hi"]], [y, y], color=col, lw=2.0, zorder=3)
            ax.plot(row["mean_rmse_gain_1000rep"], y, marker="o", color=col, markersize=6.5, zorder=4)
        ax.set_title(ttl, fontsize=10.8, fontweight="bold", color=C_DARK, loc="left", pad=10)
        ax.set_xlabel("平均 RMSE 收益（正值更优）", fontsize=9.5, color=C_DARK)
        ax.set_xlim(*xlim)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbls[c] for c in order], fontsize=10, color=C_DARK)
    fig.suptitle("附图 S1　五个开发队列留一交叉验证（LOCO）中 k = 20 局部截距校准收益",
                 fontsize=12.5, fontweight="bold", color=C_DARK, x=0.06, ha="left", y=1.02)
    fig.text(0.06, -0.06,
             "注：面板 A（G0）单独设横轴刻度；橙色标记 FengQ 队列出现负的校准收益（G0 = -0.0382）；误差棒为 200×25 嵌套 Bootstrap 95% 区间。",
             fontsize=8.6, color=C_GRAY)
    save_fig(fig, "图S1_开发队列留一校准收益森林图")

def make_fig_s2():
    df = pd.read_csv(os.path.join(DATA_DIR, "S4_HKU_zero.csv"))
    tag_map = [
        ("Primary_TG_LDL_5Cohorts__Primary_All_284", "主分析：全体香港队列 (n=284)"),
        ("Primary_TG_LDL_5Cohorts__Sens1_NoAntihypertensive_241", "敏感性1：排除降压药 (n=241)"),
        ("Primary_TG_LDL_5Cohorts__Sens2_Age40to65_283", "敏感性2：年龄 40–65 岁 (n=283)"),
        ("Primary_TG_LDL_5Cohorts__Sens3_Age40to65_NoAHT_240", "敏感性3：年龄限制且无降压药 (n=240)"),
        ("Primary_TG_LDL_5Cohorts__Sens4_StrictHyphenID_283", "敏感性4：严格连字符匹配 (n=283)"),
        ("Primary_TG_LDL_5Cohorts__Sens5_NoStatins_260", "敏感性5：排除他汀使用 (n=260)"),
        ("Primary_TG_LDL_5Cohorts__Sens6_NoLipidLowering_257", "敏感性6：排除所有降脂药 (n=257)"),
        ("Primary_Excl_Karlsson_4Cohorts__Sens7_ExclKarlsson4Coh_Primary284", "敏感性7：排除 Karlsson 4 队列模型 (n=284)"),
    ]
    df = df.set_index("tag").loc[[t[0] for t in tag_map]].reset_index()
    y_pos = np.arange(len(df))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), sharey=True, gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.18})

    # Panel A: Spearman rho + 95% CI
    axes[0].axvline(0.0, color=C_GRAY, linestyle="--", lw=1.1)
    for idx, row in df.iterrows():
        y = y_pos[idx]
        if idx == 0:
            col, mk = C_HKU, "D"
        elif idx == 7:
            col, mk = C_SENS, "s"
        else:
            col, mk = C_DEV, "o"
        axes[0].plot([row["C1_M2_rho_ci_lo"], row["C1_M2_rho_ci_hi"]], [y, y], color=col, lw=2.0)
        axes[0].plot(row["C1_M2_rho"], y, marker=mk, color=col,
                     markerfacecolor="white" if idx == 7 else col, markeredgewidth=1.8, markersize=6.8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([t[1] for t in tag_map], fontsize=9.6, color=C_DARK)
    axes[0].set_xlim(-0.08, 0.25)
    axes[0].set_xlabel("零样本 Spearman ρ（95% Bootstrap 区间）", fontsize=9.8, color=C_DARK)
    axes[0].set_title("A  主模型（C1-M2）零样本排序表现", fontsize=11, fontweight="bold", color=C_DARK, loc="left", pad=10)

    # Panel B: Raw R2 vs Centered R2
    axes[1].axvline(0.0, color=C_GRAY, linestyle="--", lw=1.1)
    for idx, row in df.iterrows():
        y = y_pos[idx]
        axes[1].plot(row["C1_M2_raw_R2"], y + 0.12, marker="o", color=C_SENS, markersize=6.2,
                     label="原始 R²" if idx == 0 else "")
        axes[1].plot(row["C1_M2_cen_R2"], y - 0.12, marker="^", color=C_HKU, markersize=6.5,
                     label="中心化 R²" if idx == 0 else "")
    axes[1].set_xlim(-0.24, 0.05)
    axes[1].set_xlabel("决定系数 R²", fontsize=9.8, color=C_DARK)
    axes[1].set_title("B  原始 R² 与中心化 R² 对照", fontsize=11, fontweight="bold", color=C_DARK, loc="left", pad=10)
    axes[1].legend(loc="lower left", frameon=False, fontsize=9.2)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle("附图 S2　香港外部验证主分析与七项预设敏感性分析的零样本表现",
                 fontsize=12.5, fontweight="bold", color=C_DARK, x=0.05, ha="left", y=1.01)
    fig.text(0.05, -0.05,
             "注：全部子集与敏感性设定下 ρ 区间均跨零，原始 R² 均为负；排除 Karlsson 后原始 R² 负向偏离明显缩小（-0.1665 变至 -0.0151）。",
             fontsize=8.6, color=C_GRAY)
    save_fig(fig, "图S2_香港队列主分析与七项敏感性零样本对比")

def make_fig_s3():
    df = pd.read_csv(os.path.join(DATA_DIR, "S5_HKU_k.csv"))
    comps = [
        ("S5M2_vs_S0CM2", "A  相对未校准血脂模型（G0）"),
        ("S5M2_vs_S1", "B  相对同批当地均值（G1）"),
        ("S5M2_vs_S5M1", "C  相对校准基础模型（G2）"),
    ]
    t5 = "Primary_TG_LDL_5Cohorts__Primary_All_284"
    t4 = "Primary_Excl_Karlsson_4Cohorts__Sens7_ExclKarlsson4Coh_Primary284"

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.3), gridspec_kw={"wspace": 0.24})

    for ax, (comp, ttl) in zip(axes, comps):
        ax.axhline(0.0, color=C_GRAY, linestyle="--", lw=1.0)
        ax.axvline(20, color="#DCE3E8", linestyle="-", lw=6.0, zorder=0)

        g5 = df[(df["tag"] == t5) & (df["comparison"] == comp)].sort_values("k")
        g4 = df[(df["tag"] == t4) & (df["comparison"] == comp)].sort_values("k")

        ax.plot(g5["k"], g5["gain_mean_1000rep"], marker="D", color=C_HKU, lw=2.0, markersize=6.2,
                label="5 队列主模型", zorder=4)
        ax.fill_between(g5["k"], g5["gain_repeat_q025"], g5["gain_repeat_q975"], color=C_HKU, alpha=0.12, zorder=2)

        ax.plot(g4["k"], g4["gain_mean_1000rep"], marker="s", color=C_SENS, markerfacecolor="white",
                markeredgewidth=1.7, lw=1.9, markersize=6.0, label="排除 Karlsson 4 队列", zorder=4)

        ax.set_title(ttl, fontsize=10.8, fontweight="bold", color=C_DARK, loc="left", pad=10)
        ax.set_xlabel("当地校准样本量 k", fontsize=9.8, color=C_DARK)
        ax.set_xticks([5, 10, 20, 30, 50])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].set_ylabel("1,000 次划分平均 RMSE 收益", fontsize=9.8, color=C_DARK)
    axes[0].legend(loc="lower right", frameon=False, fontsize=9.0)

    fig.suptitle("附图 S3　香港外部验证队列在不同校准样本量（k = 5, 10, 20, 30, 50）下的配对收益曲线",
                 fontsize=12.5, fontweight="bold", color=C_DARK, x=0.05, ha="left", y=1.02)
    fig.text(0.05, -0.07,
             "注：浅灰竖带标示主校准规模 k = 20；浅绿阴影为 5 队列主模型 1,000 次单次划分的 2.5%–97.5% 分位范围（反映单次部署波动，非平均收益置信区间）。",
             fontsize=8.6, color=C_GRAY)
    save_fig(fig, "图S3_香港队列不同校准规模k收益曲线")

if __name__ == "__main__":
    generate_tables()
    make_fig_s1()
    make_fig_s2()
    make_fig_s3()
    print("All Chinese tables and supplementary figures generated successfully.")
