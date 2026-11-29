import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import spearmanr
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# 板块 1: 全局配置与参数设定
# =============================================================================
# 绘图字体与字号
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['axes.titlesize']  = 16
plt.rcParams['axes.labelsize']  = 15
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

# 实验条件与分组设定 
GROUP_COL = 'Type'
TARGET_CONDITIONS = ['IC', 'IP']
COLOR_PALETTE = {'IC': '#377483', 'IP': '#B83945'} 

# 变量分类表
BEHAVIOR_VARS = ["ACC", "RT"]
WM_VARS = ["Ospan", "color_shape", "corsi"]
L2_USE_VARS = ["L2_listening", "L2_speaking", "L2_reading", "L2_writing",
               "personal", "academic", "business", "Proficiency"]

# 名称映射字典 (用于美化图表标签)
LABEL_MAP = {
    'L2_listening': 'L2 listening', 'L2_speaking': 'L2 speaking',
    'L2_reading': 'L2 reading', 'L2_writing': 'L2 writing',
    'color_shape': 'Color-Shape', 'corsi': 'Corsi',
    'Ospan': 'OSpan', 'Proficiency': 'Proficiency',
}

# =============================================================================
# 板块 2: 辅助函数 (显著性转换、标签美化)
# =============================================================================
def p_to_star(p):
    """将 p 值转换为显著性星号"""
    if p < 0.001: return '***'
    elif p < 0.01: return '**'
    elif p < 0.05: return '*'
    else: return ''

def pretty_label(name):
    """将变量名转换为图表上的美观标签"""
    return LABEL_MAP.get(name, name.replace('_', ' '))

# =============================================================================
# 板块 3: 数据读取、清洗与聚合
# =============================================================================
print("1. 正在读取和清理数据...")
df = pd.read_csv("data_preprocessed.csv")
df.columns = df.columns.str.strip()

# 清理目标列的空格
if GROUP_COL in df.columns:
    df[GROUP_COL] = df[GROUP_COL].str.strip()


print(f"2. 正在按 Participant 和 {GROUP_COL} 聚合数据...")
# 定义聚合函数：行为数据求均值，个体差异数据取第一个值
agg_funcs = {var: 'mean' for var in BEHAVIOR_VARS if var in df.columns}
for var in WM_VARS + L2_USE_VARS:
    if var in df.columns:
        agg_funcs[var] = 'first'

# 聚合数据并仅保留 IC 和 IP 两个条件
df_subj = df.groupby(['Participant', GROUP_COL]).agg(agg_funcs).reset_index()
df_subj = df_subj[df_subj[GROUP_COL].isin(TARGET_CONDITIONS)].copy()

# 保存被试层面聚合数据
df_subj.to_csv("subject_level_data_aggregated.csv", index=False, encoding='utf-8')
print("   ✅ 已保存: subject_level_data_aggregated.csv")

# 对 RT 进行 z-score 标准化
rt_sd = df_subj['RT'].std(ddof=0)
if rt_sd > 0:
    df_subj['RT'] = (df_subj['RT'] - df_subj['RT'].mean()) / rt_sd

# =============================================================================
# 板块 4: 核心绘图函数 (散点图矩阵、相关性热力图、图例)
# =============================================================================
def plot_scatter_grid(data, y_vars, x_vars, title_text, output_filename):
    """绘制散点图矩阵：对角线为分布图，非对角线为散点与回归线"""
    print(f"3. 正在生成散点图: {output_filename} ...")
    y_vars = [c for c in y_vars if c in data.columns]
    x_vars = [c for c in x_vars if c in data.columns]

    # 对预测变量进行 Z-score 标准化 (排除部分无需标准化的变量)
    exclude_from_zscore = ['ACC', 'RT', 'F13', 'F46']
    for var in x_vars:
        if var in exclude_from_zscore: continue
        col = pd.to_numeric(data[var], errors='coerce')
        sd = col.std(ddof=0)
        if sd > 0: data[var] = (col - col.mean()) / sd

    all_cols = y_vars + x_vars
    n_rows, n_cols = len(y_vars), len(all_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows), squeeze=False)

    for i, y_var in enumerate(y_vars):
        for j, x_var in enumerate(all_cols):
            ax = axes[i, j]
            # 对角线：画核密度分布图
            if x_var == y_var:
                for cond in TARGET_CONDITIONS:
                    sub = data[data[GROUP_COL] == cond][[y_var]].apply(pd.to_numeric, errors='coerce').dropna()
                    if len(sub) > 2 and sub[y_var].std() > 0:
                        sns.kdeplot(data=sub, x=y_var, ax=ax, color=COLOR_PALETTE[cond], fill=True, alpha=0.4, linewidth=2)
            # 非对角线：画散点图与回归线
            else:
                for k, cond in enumerate(TARGET_CONDITIONS):
                    sub = data[data[GROUP_COL] == cond][[x_var, y_var]].apply(pd.to_numeric, errors='coerce').dropna()
                    if len(sub) > 2 and sub[x_var].std() > 0 and sub[y_var].std() > 0:
                        sns.regplot(data=sub, x=x_var, y=y_var, ax=ax, color=COLOR_PALETTE[cond],
                                    scatter_kws={'alpha': 0.6, 's': 30}, line_kws={'linewidth': 2})
                        r, p = spearmanr(sub[x_var], sub[y_var])
                        label = f"r = {r:.2f} {p_to_star(p)}".strip()
                        ax.text(0.95, 0.95 - k * 0.20, label, transform=ax.transAxes,
                                fontsize=12, fontweight='bold', color=COLOR_PALETTE[cond], ha='right', va='top')

            # 设置行列标签
            ax.set_ylabel(pretty_label(y_var) if j == 0 else "")
            ax.set_xlabel(pretty_label(x_var) if i == n_rows - 1 else "")

    fig.suptitle(title_text, y=1.02, fontsize=20, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_corr_matrix(data, cols, title_text, output_filename):
    """计算并绘制单条件下的 Spearman 相关性下三角热力图，同时导出 CSV"""
    cols = [c for c in cols if c in data.columns]
    sub = data[cols].apply(pd.to_numeric, errors='coerce')
    n = len(cols)
    r_mat, p_mat = np.full((n, n), np.nan), np.full((n, n), np.nan)
    annot = np.empty((n, n), dtype=object)

    for a in range(n):
        for b in range(n):
            xa, xb = sub[cols[a]], sub[cols[b]]
            valid = xa.notna() & xb.notna()
            if valid.sum() > 2 and xa[valid].std() > 0 and xb[valid].std() > 0:
                r, p = spearmanr(xa[valid], xb[valid])
                r_mat[a, b], p_mat[a, b] = r, p
                annot[a, b] = "1.00" if a == b else f"{r:.2f}\n{p_to_star(p)}".strip()
            else:
                annot[a, b] = ""

    # 导出相关系数与 P 值 CSV
    labels = [pretty_label(c) for c in cols]
    pd.DataFrame(r_mat, index=labels, columns=labels).to_csv(output_filename.replace('.png', '_r.csv'), encoding='utf-8')
    pd.DataFrame(p_mat, index=labels, columns=labels).to_csv(output_filename.replace('.png', '_p.csv'), encoding='utf-8')

    # 绘制下三角热力图
    mask = np.triu(np.ones_like(r_mat, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(0.9 * n + 3, 0.9 * n + 2))
    sns.heatmap(r_mat, mask=mask, annot=annot, fmt="", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                square=True, linewidths=1, linecolor='white', xticklabels=labels, yticklabels=labels,
                cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"fontsize": 11})

    ax.set_title(title_text, fontsize=16, fontweight='bold', pad=20)
    plt.setp(ax.get_xticklabels(), rotation=90)
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

def save_legend(output_filename):
    """独立生成并保存图例"""
    fig, ax = plt.subplots(figsize=(3, 1))
    handles = [mpatches.Patch(color=COLOR_PALETTE[c], label=c) for c in TARGET_CONDITIONS]
    ax.legend(handles=handles, loc='center', ncol=2, frameon=False, fontsize=14)
    ax.axis('off')
    fig.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

# =============================================================================
# 板块 5: 比较同一预测变量与 IC / IP 表现的相关 (相关样本、共享一个变量)
# =============================================================================
from scipy.stats import norm, rankdata

WM_FAMILY = ["corsi", "color_shape", "Ospan"]
L2_FAMILY = ["L2_speaking", "L2_listening", "L2_reading", "L2_writing", "Proficiency"]
N_BOOT    = 5000
SEED      = 2026
SPEARMAN_VAR_CORR = 1.06      # 用 Pearson 时改成 1.0

def fast_spearman(x, y):
    """Spearman rho = 对秩求 Pearson r; 任一变量无变异时返回 nan"""
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return np.corrcoef(rx, ry)[0, 1]

def steiger_z(r_jk, r_jh, r_kh, n, var_corr=1.0):
    """Steiger (1980) Z1*: j 为共享变量 (预测变量), k = IC 表现, h = IP 表现"""
    rbar = (r_jk + r_jh) / 2
    psi  = r_kh * (1 - 2 * rbar**2) - 0.5 * rbar**2 * (1 - 2 * rbar**2 - r_kh**2)
    c    = psi / (1 - rbar**2) ** 2
    z    = (np.arctanh(r_jk) - np.arctanh(r_jh)) * np.sqrt(n - 3) / np.sqrt((2 - 2 * c) * var_corr)
    return z, 2 * norm.sf(abs(z))

def meng_z(r_jk, r_jh, r_kh, n, var_corr=1.0):
    """Meng, Rosenthal & Rubin (1992) Z"""
    r2bar = (r_jk**2 + r_jh**2) / 2
    f = min((1 - r_kh) / (2 * (1 - r2bar)), 1.0)
    h = (1 - f * r2bar) / (1 - r2bar)
    z = (np.arctanh(r_jk) - np.arctanh(r_jh)) * np.sqrt((n - 3) / (2 * (1 - r_kh) * h * var_corr))
    return z, 2 * norm.sf(abs(z))

def bh_fdr(p):
    """Benjamini–Hochberg 校正 (忽略 nan)"""
    p = np.asarray(p, dtype=float); out = np.full_like(p, np.nan)
    ok = ~np.isnan(p); m = ok.sum()
    if m == 0: return out
    pv = p[ok]; order = np.argsort(pv)
    adj = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m); res[order] = np.minimum(adj, 1)
    out[ok] = res
    return out

def compare_ic_ip_correlations(data, families, dvs=("ACC", "RT"), output_csv="corr_diff_IC_vs_IP.csv"):
    print("\n4. 正在比较 IC 与 IP 的相关 (Steiger / Meng Z + bootstrap CI)...")
    # 宽格式: 每行一名被试, 列 = ACC_IC, ACC_IP, RT_IC, RT_IP + 个体差异变量
    dv_wide = data.pivot(index="Participant", columns=GROUP_COL, values=list(dvs))
    dv_wide.columns = [f"{dv}_{cond}" for dv, cond in dv_wide.columns]
    all_ids = [v for fam in families.values() for v in fam]
    id_wide = data.groupby("Participant")[[v for v in all_ids if v in data.columns]].first()
    wide = dv_wide.join(id_wide).apply(pd.to_numeric, errors="coerce")

    rng  = np.random.default_rng(SEED)
    rows = []
    for fam_name, fam_vars in families.items():
        for dv in dvs:
            for x in fam_vars:
                if x not in wide.columns: continue
                d = wide[[x, f"{dv}_IC", f"{dv}_IP"]].dropna()
                n = len(d)
                xv, ic, ip = d[x].values, d[f"{dv}_IC"].values, d[f"{dv}_IP"].values
                r_ic, r_ip, r_icip = fast_spearman(xv, ic), fast_spearman(xv, ip), fast_spearman(ic, ip)
                zs, ps = steiger_z(r_ic, r_ip, r_icip, n, SPEARMAN_VAR_CORR)
                zm, pm = meng_z(r_ic, r_ip, r_icip, n, SPEARMAN_VAR_CORR)

                # bootstrap: 对被试重抽样
                diffs = np.empty(N_BOOT)
                for b in range(N_BOOT):
                    i = rng.integers(0, n, n)
                    diffs[b] = fast_spearman(xv[i], ic[i]) - fast_spearman(xv[i], ip[i])
                valid = diffs[~np.isnan(diffs)]
                lo, hi = np.percentile(valid, [2.5, 97.5])
                p_boot = min(1.0, 2 * min((valid <= 0).mean(), (valid >= 0).mean()))

                rows.append(dict(family=fam_name, DV=dv, predictor=pretty_label(x), n=n,
                                 rho_IC=r_ic, rho_IP=r_ip, rho_IC_IP=r_icip, diff=r_ic - r_ip,
                                 steiger_z=zs, steiger_p=ps, meng_z=zm, meng_p=pm,
                                 boot_CI_low=lo, boot_CI_high=hi, boot_p=p_boot,
                                 boot_valid=len(valid)))
    res = pd.DataFrame(rows)
    # 每个检验族 × DV 内做 FDR
    for col in ["steiger_p", "boot_p"]:
        res[col.replace("_p", "_FDR")] = res.groupby(["family", "DV"])[col].transform(lambda s: bh_fdr(s.values))
    res["CI_excludes_0"] = (res["boot_CI_low"] > 0) | (res["boot_CI_high"] < 0)

    res.to_csv(output_csv, index=False, encoding="utf-8")
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.float_format", "{:.3f}".format):
        print(res[["family", "DV", "predictor", "rho_IC", "rho_IP", "rho_IC_IP", "diff",
                   "steiger_z", "steiger_p", "steiger_FDR", "boot_CI_low", "boot_CI_high", "CI_excludes_0"]])
    print(f"   ✅ 已保存: {output_csv}")
    print("   注: diff = rho(X, IC) - rho(X, IP); RT 为负相关时, diff < 0 表示与 IC 的负相关更强。")
    print("       boot_valid < N_BOOT 表示部分重抽样中某列无变异 (如 IC ACC 全为满分), 已剔除。")
    return res


# =============================================================================
# 板块 6: 批量执行与图表生成
# =============================================================================
if __name__ == "__main__":
    print("\n--- 开始生成图表与相关性数据 ---")

    # 0. ★ 比较 IC 与 IP 的相关 (在散点图函数修改数据之前, 用副本计算)
    compare_ic_ip_correlations(df_subj.copy(),
                               families={"WM": WM_FAMILY, "L2": L2_FAMILY},
                               output_csv="corr_diff_IC_vs_IP.csv")

    # 1. 保存单独的图例
    save_legend('legend_IC_IP.png')

    # 2. 工作记忆 (WM) 散点图与相关性矩阵
    plot_scatter_grid(df_subj, BEHAVIOR_VARS, WM_VARS,
                      title_text='Behavior (ACC, RT) vs Working Memory',
                      output_filename='scatter_behavior_vs_WM_IC_IP.png')
    for cond in TARGET_CONDITIONS:
        plot_corr_matrix(df_subj[df_subj[GROUP_COL] == cond], BEHAVIOR_VARS + WM_VARS,
                         title_text=f'Correlation (Spearman) - {cond}',
                         output_filename=f'corrmatrix_WM_{cond}.png')

    # 3. L2 使用 (L2 Use) 散点图与相关性矩阵
    plot_scatter_grid(df_subj, BEHAVIOR_VARS, L2_USE_VARS,
                      title_text='Behavior (ACC, RT) vs L2 Use',
                      output_filename='scatter_behavior_vs_L2use_IC_IP.png')
    for cond in TARGET_CONDITIONS:
        plot_corr_matrix(df_subj[df_subj[GROUP_COL] == cond], BEHAVIOR_VARS + L2_USE_VARS,
                         title_text=f'L2 Use Correlation (Spearman) - {cond}',
                         output_filename=f'corrmatrix_L2use_{cond}.png')

    print("\n🎉 所有图表及 CSV 数据结果绘制/保存完毕！请在当前目录下查看。")
