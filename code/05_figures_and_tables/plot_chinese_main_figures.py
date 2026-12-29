import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

DATA_DIR = os.environ.get("DATA_DIR", "./data")
OUT_DIR = os.environ.get("OUT_DIR", "./figures_zh")
os.makedirs(OUT_DIR, exist_ok=True)

# Configure Chinese fonts & publication style
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["figure.dpi"] = 300

C_HKU = "#0B7A5C"       # Green diamond for HKU primary
C_DEV = "#1B6CA8"       # Blue circle for dev cohorts
C_SENS = "#C85A17"      # Orange hollow square for Excl-Karlsson
C_GRAY = "#5C6B73"
C_DARK = "#1D2D35"
C_BG_HKU = "#E8F5F0"

def save_fig(fig, name):
    png_p = os.path.join(OUT_DIR, f"{name}.png")
    svg_p = os.path.join(OUT_DIR, f"{name}.svg")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png_p)

# ============================================================================
# FIGURE 1: Study Design & Evaluation Workflow (Chinese)
# ============================================================================
def make_fig1():
    fig, ax = plt.subplots(figsize=(11.4, 7.2))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, lines, edge_col, face_col, title_col=None):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.14",
                             linewidth=1.5, edgecolor=edge_col, facecolor=face_col)
        ax.add_patch(box)
        ax.text(x + 0.16, y + h - 0.24, title, fontsize=11.0, fontweight="bold",
                color=title_col or edge_col, va="top", ha="left")
        body = "\n".join(lines)
        ax.text(x + 0.16, y + h - 0.62, body, fontsize=9.2, color=C_DARK,
                va="top", ha="left", linespacing=1.48)

    # Section A label
    ax.text(0.15, 6.95, "A   开发队列建模与模型永久冻结", fontsize=12.5, fontweight="bold", color=C_DARK)

    draw_box(0.2, 5.00, 4.65, 1.65,
             "五个公开开发队列（合计 n = 972）",
             ["MetaCardis (297) · JieZ (279) · FengQ (151)",
              "Karlsson (145) · YuJ (100)",
              "外层：逐研究留出（LOCO）；内层：按研究分组调参"],
             C_DEV, "#F2F7FB")

    draw_box(5.65, 5.00, 4.75, 1.65,
             "永久冻结岭回归模型（零泄露迁移）",
             ["M1（基础模型）：年龄 >65 岁、性别、BMI",
              "M2（血脂模型）：M1 + 甘油三酯 + LDL-C",
              "全部 5 队列重拟合后冻结系数与预处理参数"],
             C_DEV, "#F2F7FB")

    # Arrow A1 -> A2
    ax.annotate("", xy=(5.50, 5.82), xytext=(4.98, 5.82),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=C_GRAY, lw=1.6))

    # Branching arrows from Frozen Models -> B left & B right (above B title)
    ax.plot([8.02, 8.02], [4.88, 4.58], color=C_GRAY, lw=1.6)
    ax.plot([2.52, 8.02], [4.58, 4.58], color=C_GRAY, lw=1.6)
    ax.annotate("", xy=(2.52, 3.88), xytext=(2.52, 4.58),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=C_GRAY, lw=1.6))
    ax.annotate("", xy=(8.02, 3.88), xytext=(8.02, 4.58),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=C_GRAY, lw=1.6))

    # Section B label (placed cleanly to the right of left arrow or centered above boxes without crossing)
    ax.text(0.15, 4.18, "B   独立香港外部验证队列", fontsize=12.0, fontweight="bold", color=C_DARK)
    ax.text(2.90, 4.18, "（Virwani 等，2023；n = 284）", fontsize=11.0, fontweight="bold", color=C_GRAY)

    draw_box(0.2, 1.72, 4.65, 2.02,
             "主要评估 · 零样本直接外推（无本地校准）",
             ["评估全部 284 名独立受试者",
              "唯一主要指标：C1-M2 与实测 GMWI2 的 Spearman ρ",
              "次要指标：RMSE、原始/中心化 R²、偏差占比及配对差",
              "全程不更新任何斜率、截距或预处理参数"],
             C_HKU, C_BG_HKU)

    draw_box(5.65, 1.72, 4.75, 2.02,
             "次要评估 · 少样本局部截距校准（k = 20）",
             ["每次无放回抽取 20 人校准截距、余下 264 人测试",
              "重复 1,000 次划分，所有策略共享同一划分",
              "三项参照：未校准 (G0)、当地均值 (G1)、校准 M1 (G2)",
              "嵌套 Bootstrap（200×25）估计平均收益 95% 区间"],
             C_SENS, "#FDF4EC")

    # Footer notes
    footer_lines = [
        ("共同微生态终点", "粪便宏基因组连续 GMWI2 评分（探索性终点：正负权重分量 S_pos、S_neg 及纯物种层 Shannon 多样性）"),
        ("预设敏感性分析", "排除 Karlsson 4 队列冻结模型（n = 827 → 香港 284 人）及香港 6 项年龄/用药/编号匹配子集"),
        ("事后统计模拟", "1,080 情景 × 1,000 次 Monte Carlo 模拟（独立于真实受试者），分离群体均值偏移与个体预测信号")
    ]
    y_f = 1.25
    for lbl, desc in footer_lines:
        ax.text(0.2, y_f, lbl, fontsize=9.6, fontweight="bold", color=C_DARK, va="top")
        ax.text(1.95, y_f, desc, fontsize=9.3, color="#33454E", va="top")
        y_f -= 0.42

    save_fig(fig, "图1_研究设计与验证流程")

# ============================================================================
# FIGURE 2: Zero-Shot Ranking & Paired Differences (Chinese)
# ============================================================================
def make_fig2():
    df = pd.read_csv(os.path.join(DATA_DIR, "F2_zero.csv"))
    sub = df[df["panel"] == "Primary_TG_LDL_5Cohorts"].copy()

    order = ["HKU_Virwani_2023", "MetaCardis_2020_a", "JieZ_2017", "FengQ_2015", "KarlssonFH_2013", "YuJ_2015"]
    labels_zh = {
        "HKU_Virwani_2023": "香港外部验证 (284)",
        "MetaCardis_2020_a": "MetaCardis (297)",
        "JieZ_2017": "JieZ (279)",
        "FengQ_2015": "FengQ (151)",
        "KarlssonFH_2013": "Karlsson (145)",
        "YuJ_2015": "YuJ (100)",
    }
    sub["ord"] = sub["target_cohort"].map({k: i for i, k in enumerate(order)})
    sub = sub.sort_values("ord").reset_index(drop=True)
    y_pos = np.arange(len(sub))[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.6), sharey=True,
                             gridspec_kw={"wspace": 0.18})

    titles = ["A  主模型（C1-M2）", "B  研究内中心化净效应", "C  增加血脂独立增量"]
    xlabels = ["Spearman ρ", "Δρ（C1-M2 减 A2-M2）", "Δρ（C1-M2 减 C1-M1）"]

    for ax, ttl, xlbl in zip(axes, titles, xlabels):
        ax.axhspan(len(sub) - 1.45, len(sub) - 0.55, color=C_BG_HKU, zorder=0)
        ax.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=1.1, zorder=1)
        ax.set_title(ttl, fontsize=11, fontweight="bold", color=C_DARK, loc="left", pad=10)
        ax.set_xlabel(xlbl, fontsize=10, color=C_DARK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", linestyle=":", alpha=0.45)

    for idx, row in sub.iterrows():
        y = y_pos[idx]
        is_hku = row["target_cohort"] == "HKU_Virwani_2023"
        col = C_HKU if is_hku else C_DEV
        mk = "D" if is_hku else "o"
        ms = 7.2 if is_hku else 6.5

        # Panel A
        val_a = row["C1_M2_rho"]
        axes[0].plot(val_a, y, marker=mk, color=col, markersize=ms, zorder=4)
        if pd.notna(row["C1_M2_rho_ci_lo"]):
            axes[0].plot([row["C1_M2_rho_ci_lo"], row["C1_M2_rho_ci_hi"]], [y, y],
                         color=col, lw=2.0, zorder=3)

        # Panel B
        val_b = row["C1M2_vs_A2M2_delta_rho"]
        axes[1].plot(val_b, y, marker=mk, color=col, markersize=ms, zorder=4)
        axes[1].plot([row["C1M2_vs_A2M2_delta_rho_ci_lo"], row["C1M2_vs_A2M2_delta_rho_ci_hi"]], [y, y],
                     color=col, lw=2.0, zorder=3)

        # Panel C
        val_c = row["C1M2_vs_C1M1_delta_rho"]
        axes[2].plot(val_c, y, marker=mk, color=col, markersize=ms, zorder=4)
        axes[2].plot([row["C1M2_vs_C1M1_delta_rho_ci_lo"], row["C1M2_vs_C1M1_delta_rho_ci_hi"]], [y, y],
                     color=col, lw=2.0, zorder=3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([labels_zh[c] for c in sub["target_cohort"]], fontsize=10, color=C_DARK)
    axes[0].set_xlim(-0.10, 0.42)
    axes[1].set_xlim(-0.26, 0.60)
    axes[2].set_xlim(-0.26, 0.60)

    fig.suptitle("GMWI2 跨队列零样本排序性能与配对比较", fontsize=13, fontweight="bold",
                 color=C_DARK, x=0.06, ha="left", y=1.01)
    fig.text(0.06, -0.05,
             "注：绿色菱形为香港独立外部验证；蓝色圆点为开发队列留一验证（LOCO）；横线为 1,000 次受试者级配对 Bootstrap 95% 区间（开发队列单模型 ρ 区间未导出）。",
             fontsize=8.8, color=C_GRAY)

    save_fig(fig, "图2_跨队列零样本排序与配对比较")

# ============================================================================
# FIGURE 3: Local Intercept Calibration & 3 Matched Comparators (Chinese)
# ============================================================================
def make_fig3():
    df = pd.read_csv(os.path.join(DATA_DIR, "F3_gains.csv"))
    hku5 = df[(df["panel"] == "Primary_TG_LDL_5Cohorts") & (df["target_cohort"] == "HKU_Virwani_2023")].copy()
    hku4 = df[(df["panel"] == "Primary_Excl_Karlsson_4Cohorts") & (df["target_cohort"] == "HKU_Virwani_2023")].copy()

    # Exact absolute RMSE values from hku5
    rmse_cal_m2 = hku5[hku5["gain_code"] == "G0_InterceptCalGain"]["new_rmse_mean"].values[0]
    rmse_uncal_m2 = hku5[hku5["gain_code"] == "G0_InterceptCalGain"]["ref_rmse_mean"].values[0]
    rmse_local_mean = hku5[hku5["gain_code"] == "G1_LocalMeanGain"]["ref_rmse_mean"].values[0]
    rmse_cal_m1 = hku5[hku5["gain_code"] == "G2_LipidGain"]["ref_rmse_mean"].values[0]

    fig = plt.figure(figsize=(9.5, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.35], hspace=0.45)

    # Panel A: Absolute RMSE lollipop
    ax1 = fig.add_subplot(gs[0])
    strat_names = ["未校准血脂模型（S0-C-M2）", "同批当地均值基线（S1）", "校准基础模型（S5-C-M1）", "校准血脂模型（S5-C-M2）"]
    strat_vals = [rmse_uncal_m2, rmse_local_mean, rmse_cal_m1, rmse_cal_m2]
    strat_cols = [C_GRAY, C_GRAY, C_DEV, C_HKU]
    strat_mks = ["o", "o", "o", "D"]
    y1 = np.arange(4)[::-1]

    for y, v, c, m in zip(y1, strat_vals, strat_cols, strat_mks):
        ax1.hlines(y, 0.925, v, color="#DCE3E8", lw=2.2, zorder=1)
        ax1.plot(v, y, marker=m, color=c, markersize=8, zorder=3)
        ax1.text(1.002, y, f"{v:.4f}", va="center", ha="left", fontsize=10,
                 fontweight="bold" if c != C_GRAY else "normal", color=c)

    ax1.set_yticks(y1)
    ax1.set_yticklabels(strat_names, fontsize=10, color=C_DARK)
    ax1.set_xlim(0.925, 1.000)
    ax1.set_xticks([0.93, 0.95, 0.97, 0.99])
    ax1.set_xlabel("香港 264 人测试集平均 RMSE（越低越好）", fontsize=10, color=C_DARK)
    ax1.set_title("A  香港队列四种预测策略平均 RMSE（5 队列冻结模型，k = 20）", fontsize=11.5,
                  fontweight="bold", color=C_DARK, loc="left", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel B: Paired gains (5-cohort vs 4-cohort)
    ax2 = fig.add_subplot(gs[1])
    codes = ["G0_InterceptCalGain", "G1_LocalMeanGain", "G2_LipidGain"]
    code_labels = ["相对未校准血脂模型（G0）", "相对同批当地均值（G1）", "相对校准基础模型（G2）"]
    y2 = np.arange(3)[::-1]
    ax2.axvline(0.0, color=C_GRAY, linestyle="--", lw=1.2, zorder=1)

    for idx, code in enumerate(codes):
        y = y2[idx]
        r5 = hku5[hku5["gain_code"] == code].iloc[0]
        r4 = hku4[hku4["gain_code"] == code].iloc[0]

        # 5-cohort (slightly above)
        y_top = y + 0.14
        ax2.plot([r5["nested_boot_ci_lo"], r5["nested_boot_ci_hi"]], [y_top, y_top], color=C_HKU, lw=2.1, zorder=3)
        ax2.plot(r5["mean_rmse_gain_1000rep"], y_top, marker="D", color=C_HKU, markersize=7.2, zorder=4)
        ax2.text(0.112, y_top,
                 f"{r5['mean_rmse_gain_1000rep']:+.4f}  [{r5['nested_boot_ci_lo']:+.4f}, {r5['nested_boot_ci_hi']:+.4f}]",
                 va="center", ha="left", fontsize=9.2, color=C_HKU, fontweight="bold")

        # 4-cohort Excl-Karlsson (slightly below)
        y_bot = y - 0.14
        ax2.plot([r4["nested_boot_ci_lo"], r4["nested_boot_ci_hi"]], [y_bot, y_bot], color=C_SENS, lw=1.9, zorder=3)
        ax2.plot(r4["mean_rmse_gain_1000rep"], y_bot, marker="s", markerfacecolor="white",
                 markeredgecolor=C_SENS, markeredgewidth=1.8, markersize=6.8, zorder=4)
        ax2.text(0.112, y_bot,
                 f"{r4['mean_rmse_gain_1000rep']:+.4f}  [{r4['nested_boot_ci_lo']:+.4f}, {r4['nested_boot_ci_hi']:+.4f}]",
                 va="center", ha="left", fontsize=9.2, color=C_SENS)

    ax2.text(0.112, 2.52, "平均收益 [95% 嵌套 Bootstrap 区间]", fontsize=9.5, fontweight="bold", color=C_DARK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(code_labels, fontsize=10, color=C_DARK)
    ax2.set_xlim(-0.055, 0.105)
    ax2.set_ylim(-0.55, 2.65)
    ax2.set_xticks([-0.04, 0.00, 0.04, 0.08])
    ax2.set_xlabel("配对平均 RMSE 收益（正值表示校准含血脂模型误差更小）", fontsize=10, color=C_DARK)
    ax2.set_title("B  校准含血脂模型相对三项公平对照的配对 RMSE 收益（5 队列 vs 排除 Karlsson 4 队列）",
                  fontsize=11.5, fontweight="bold", color=C_DARK, loc="left", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    # Legend
    h5 = plt.Line2D([0], [0], marker="D", color=C_HKU, lw=2, markersize=6.5, label="5 队列主模型（n = 972）")
    h4 = plt.Line2D([0], [0], marker="s", color=C_SENS, markerfacecolor="white", markeredgewidth=1.8,
                    lw=2, markersize=6.5, label="排除 Karlsson 4 队列模型（n = 827）")
    ax2.legend(handles=[h5, h4], loc="lower left", frameon=False, ncol=2,
               bbox_to_anchor=(0.0, -0.34), fontsize=9.5)

    save_fig(fig, "图3_香港队列当地截距校准与三项对照")

# ============================================================================
# FIGURE 4: Post Hoc Simulation (Chinese)
# ============================================================================
def make_fig4():
    df = pd.read_csv(os.path.join(DATA_DIR, "F4_simulation.csv"))
    sub = df[(df["N"] == 300) & (df["k"] == 20) & (np.isclose(df["s"], 0.25)) & (df["r"].isin([0.0, 0.2, 0.5]))].copy()
    sub = sub.sort_values(["r", "delta"])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"wspace": 0.28})
    styles = {
        0.0: (C_SENS, "o", "r = 0.0（无个体信号）"),
        0.2: (C_DEV, "s", "r = 0.2（弱个体信号）"),
        0.5: (C_HKU, "^", "r = 0.5（中等个体信号）"),
    }

    for r_val, (col, mk, lbl) in styles.items():
        g = sub[np.isclose(sub["r"], r_val)]
        axes[0].errorbar(g["delta"], g["mean_G0_rmse"], yerr=1.96 * g["mc_se_G0_rmse"],
                         color=col, marker=mk, markersize=6.2, lw=2.0, capsize=3, label=lbl)
        axes[1].errorbar(g["delta"], g["mean_G1_rmse"], yerr=1.96 * g["mc_se_G1_rmse"],
                         color=col, marker=mk, markersize=6.2, lw=2.0, capsize=3, label=lbl)

    axes[0].axhline(0.0, color=C_GRAY, linestyle="--", lw=1.0)
    axes[1].axhline(0.0, color=C_GRAY, linestyle="--", lw=1.0)

    axes[0].set_title("A  相对未校准直接预测的收益（G0）", fontsize=11, fontweight="bold", color=C_DARK, loc="left", pad=10)
    axes[1].set_title("B  相对同批当地均值基线的收益（G1）", fontsize=11, fontweight="bold", color=C_DARK, loc="left", pad=10)

    axes[0].set_ylabel("模拟平均 RMSE 收益（正值表示校准更优）", fontsize=10, color=C_DARK)
    for ax in axes:
        ax.set_xlabel("目标人群均值偏移（δ）", fontsize=10, color=C_DARK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].legend(loc="upper left", frameon=False, fontsize=9.2)
    axes[1].set_ylim(-0.055, 0.145)

    fig.suptitle("事后统计模拟：固定预测尺度（s = 0.25）与校准规模（N = 300, k = 20）",
                 fontsize=12.5, fontweight="bold", color=C_DARK, x=0.06, ha="left", y=1.02)
    fig.text(0.06, -0.07,
             "注：每点为 1,000 次独立重复均值，误差棒为 ±1.96 倍 Monte Carlo 标准误（多数小于符号尺寸）。注意两子图纵轴刻度不同；r 为总体 Pearson 相关系数。",
             fontsize=8.8, color=C_GRAY)

    save_fig(fig, "图4_事后模拟均值偏移与个体预测分离")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 Chinese main figures generated successfully.")
