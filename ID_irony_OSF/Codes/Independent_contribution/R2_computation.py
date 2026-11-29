#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde, zscore
import warnings
import os
import time

warnings.filterwarnings('ignore')

# ============================================================
# 参数设置
# ============================================================
np.random.seed(2024)
N_PERM = 1000
N_BOOT = 1000
MIN_N  = 12          # 最小样本量

# ============================================================
# L2 认知变量分组配置 (包含自动名称匹配与展示标签)
# ============================================================
MODEL_GROUPS = {
    'L2_prof_quantity': {
        'title': 'L2 Proficiency and Use Quantity',
        'candidate_vars': [
            'Proficiency', 
            'L2_speaking', 
            'L2_listening', 
            'L2_reading',
            'L2_writing', 
        ],
        'labels': {
            'Proficiency': 'Proficiency', 
            'L2_speaking': 'L2 Speaking', 
            'L2_listening': 'L2 Listening', 
            'L2_reading': 'L2 Reading', 
            'L2_writing': 'L2 Writing',
        },
        'suffix': 'L2prof_quantity'
    },
    'L2_context': {
        'title': 'L2 Use Context',
        'candidate_vars': [
            'personal', 
            'academic', 
            'business',
        ],
        'labels': {
            'personal': 'Personal',
            'academic': 'Academic', 
            'business': 'Business', 
        },
        'suffix': 'L2use_context'
    },
    'working_memory': {
        'title': 'Working Memory',
        'candidate_vars': [
            'corsi', 
            'color_shape',
            'Ospan', 
        ],
        'labels': {
            'corsi': 'Corsi',
            'color_shape': 'Color-Shape', 
            'Ospan': 'Ospan', 
        },
        'suffix': 'working_memory'
    }
}

# 收集所有潜在变量用于数据预处理
ALL_L2_CANDIDATES = list({
    var for group in MODEL_GROUPS.values() for var in group['candidate_vars']
})

# ★ 新增：需要先进行 log1p(x) 消除右偏态，再进行 Z 标准化的变量列表
LOG_Z_VARS = {
    'L2_listening', 'L2_speaking', 'L2_reading', 'L2_writing',
    'personal', 'academic', 'business'
}

# ============================================================
# 路径设置
# ============================================================
BASE_DIR = "/Users/###/Documents/###"

INPUT_FILES = {
    'Type':     os.path.join(BASE_DIR, "agg_by_Type_zscored_test.csv"),
    'Modality': os.path.join(BASE_DIR, "agg_by_Modality_zscored_test.csv"),
}

OUTPUT_CSV_BASE = os.path.join(BASE_DIR, "delta_r2_bootstrap_results_py")


def _add_suffix(path, suffix, ext_override=None):
    """追加文件名后缀。"""
    root, ext = os.path.splitext(path)
    if ext_override:
        ext = ext_override
    return f"{root}_{suffix}{ext}"


# ============================================================
# 1. 数据读取 & 预处理
# ============================================================
print("=" * 60)
print("  1. 读取数据 & 预处理 (仅保留 IP 与 IC 数据)")
print("=" * 60)

grouping_config = {
    'Type':     ['IP', 'IC'],                        # 仅保留 IP, IC
    'Modality': ['textual', 'audio', 'audiovisual'],
}

DataDict = {}
for factor, path in INPUT_FILES.items():
    df = pd.read_csv(path)
    
    # 彻底排除 LP 和 LC 数据
    if 'Type' in df.columns:
        df = df[df['Type'].isin(['IP', 'IC'])].reset_index(drop=True)
    
    # ★ 修改：自变量预处理（对右偏态变量先做 log1p，再做 Z 标准化；正态变量直接做 Z 标准化）
    for v in ALL_L2_CANDIDATES:
        if v in df.columns:
            if v in LOG_Z_VARS:
                # 针对偏态变量：先做 log(x + 1) 消除右偏，再做 Z 标准化
                log_vals = np.log1p(df[v].values)
                df[v] = zscore(log_vals, nan_policy='omit')
            else:
                # 针对对称/正态变量：直接做 Z 标准化
                df[v] = zscore(df[v].values, nan_policy='omit')
            
    DataDict[factor] = df
    print(f"  {factor}: 读取 {os.path.basename(path)}  清洗后维度 {df.shape}")

dependent_vars_candidates = ['ACC', 'RT']
available_cols = set().union(*[df.columns for df in DataDict.values()])
dependent_vars = [dv for dv in dependent_vars_candidates if dv in available_cols]
print(f"可用因变量: {dependent_vars}")


# ============================================================
# 2. 核心计算函数
# ============================================================

def compute_r2(X, y):
    """OLS R²（含截距）"""
    n = len(y)
    if n < 2:
        return 0.0
    X_int = np.column_stack([np.ones(n), X])
    beta, _, _, _ = np.linalg.lstsq(X_int, y, rcond=None)
    y_pred = X_int @ beta
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot < 1e-15:
        return 0.0
    return 1.0 - ss_res / ss_tot


def get_delta_r2_with_bootstrap(data, dv, target_vars, n_perm=N_PERM, n_boot=N_BOOT):
    """ΔR² + Bootstrap 分布 + 置换检验 p 值"""
    cols_needed = [dv] + target_vars
    existing_cols = [c for c in cols_needed if c in data.columns]

    available_inputs = [c for c in target_vars if c in data.columns]
    if len(available_inputs) < 1 or dv not in data.columns:
        return {'results': None, 'boot_dist': None}

    data_clean = data.dropna(subset=existing_cols).reset_index(drop=True)
    n_obs = len(data_clean)

    if n_obs < MIN_N or data_clean[dv].var() < 1e-10:
        print(f"    ⚠️ 数据不足 (n={n_obs}) 或方差为零，跳过")
        return {'results': None, 'boot_dist': None}

    y = data_clean[dv].values.astype(float)
    X_full = data_clean[available_inputs].values.astype(float)
    p_full = X_full.shape[1]

    r2_full = compute_r2(X_full, y)
    denom = n_obs - p_full - 1
    adj_r2_full = (1 - (1 - r2_full) * (n_obs - 1) / denom) if denom > 0 else np.nan

    results_list = []
    boot_dist_list = []

    # 针对当前模型组内的每一个变量自动构建 Leave-One-Out 对比配置
    for var in available_inputs:
        kept_vars = [v for v in available_inputs if v != var]
        removed_col_idx = [available_inputs.index(var)]
        kept_col_idx = [available_inputs.index(v) for v in kept_vars]

        if len(kept_col_idx) > 0:
            X_reduced = X_full[:, kept_col_idx]
        else:
            X_reduced = np.ones((n_obs, 1))

        r2_reduced = compute_r2(X_reduced, y)
        obs_delta_r2 = r2_full - r2_reduced

        df1_val = 1
        df2_val = n_obs - p_full - 1
        if df2_val > 0 and r2_full < 1.0:
            f_val = (obs_delta_r2 / df1_val) / ((1 - r2_full) / df2_val)
        else:
            f_val = np.nan

        # ----- Bootstrap -----
        boot_delta_r2 = np.full(n_boot, np.nan)
        for b in range(n_boot):
            idx = np.random.choice(n_obs, size=n_obs, replace=True)
            y_b = y[idx]
            Xf_b = X_full[idx]
            Xr_b = X_reduced[idx]
            try:
                boot_delta_r2[b] = compute_r2(Xf_b, y_b) - compute_r2(Xr_b, y_b)
            except Exception:
                pass

        valid_boot = boot_delta_r2[~np.isnan(boot_delta_r2)]
        boot_ci_lo = np.percentile(valid_boot, 2.5) if len(valid_boot) > 0 else np.nan
        boot_ci_hi = np.percentile(valid_boot, 97.5) if len(valid_boot) > 0 else np.nan
        boot_mean = np.mean(valid_boot) if len(valid_boot) > 0 else np.nan

        # ----- Permutation -----
        perm_count = 0
        for _ in range(n_perm):
            perm_idx = np.random.permutation(n_obs)
            X_full_perm = X_full.copy()
            for ci_idx in removed_col_idx:
                X_full_perm[:, ci_idx] = X_full[perm_idx, ci_idx]
            try:
                perm_dr2 = compute_r2(X_full_perm, y) - r2_reduced
                if perm_dr2 >= obs_delta_r2:
                    perm_count += 1
            except Exception:
                pass

        p_perm = (perm_count + 1) / (n_perm + 1)
        if p_perm < 0.001:
            sig = "***"
        elif p_perm < 0.01:
            sig = "**"
        elif p_perm < 0.05:
            sig = "*"
        elif p_perm < 0.10:
            sig = "+"
        else:
            sig = ""

        results_list.append({
            'cognitive_type': var,
            'n_obs': n_obs,
            'R2_full': r2_full,
            'Adj_R2_full': adj_r2_full,
            'Delta_R2': obs_delta_r2,
            'Boot_mean': boot_mean,
            'Boot_CI_lo': boot_ci_lo,
            'Boot_CI_hi': boot_ci_hi,
            'F_value': f_val,
            'df1': df1_val,
            'df2': df2_val,
            'p_perm': p_perm,
            'sig': sig,
        })
        boot_dist_list.append(pd.DataFrame({
            'cognitive_type': var,
            'boot_delta_r2': boot_delta_r2,
        }))

    if not results_list:
        return {'results': None, 'boot_dist': None}
    return {
        'results': pd.DataFrame(results_list),
        'boot_dist': pd.concat(boot_dist_list, ignore_index=True),
    }


# ============================================================
# 3. 可视化绘制辅助函数
# ============================================================

LEVEL_LABELS = {
    'IP': 'ironic praise',
    'IC': 'ironic criticism',
    'textual': 'textual',
    'audio': 'audio',
    'audiovisual': 'audiovisual'
}

TYPE_COLORS = {
    'IP': {'violin': '#B83945', 'scatter': '#B83945', 'median': '#B83945', 'alpha': 0.4},
    'IC': {'violin': '#377483', 'scatter': '#377483', 'median': '#377483', 'alpha': 0.4},
}

MODALITY_COLORS = {
    'textual':     {'violin': '#FBEDE3', 'scatter': '#EF7F29', 'median': '#EF7F29', 'alpha': 0.85},
    'audio':       {'violin': '#E3EFFB', 'scatter': '#5C8DC7', 'median': '#5C8DC7', 'alpha': 0.85},
    'audiovisual': {'violin': '#F4E2EE', 'scatter': '#A64294', 'median': '#A64294', 'alpha': 0.85},
}
FACTOR_COLORS = {'Type': TYPE_COLORS, 'Modality': MODALITY_COLORS}

dv_labels = {
    "ACC": "Accuracy",
    "RT":  "Reaction Time",
}

VIOLIN_WIDTH   = 0.18
BOX_WIDTH      = 0.08
SCATTER_LEFT   = 0.12
SCATTER_SIZE   = 4
SCATTER_ALPHA  = 0.07
JITTER_SPREAD  = 0.020
COND_STEP      = 0.42


def draw_half_violin(ax, data_vals, position, color_info, direction='right', width=VIOLIN_WIDTH):
    data_vals = np.asarray(data_vals, dtype=float)
    data_vals = data_vals[~np.isnan(data_vals)]
    if len(data_vals) < 3:
        return
    try:
        kde = gaussian_kde(data_vals)
        y_min, y_max = np.percentile(data_vals, 1), np.percentile(data_vals, 99)
        yr = y_max - y_min
        if yr < 1e-12:
            return
        y_plot = np.linspace(y_min - 0.05 * yr, y_max + 0.05 * yr, 300)
        dens = kde(y_plot)
        dens = dens / dens.max() * width

        if direction == 'right':
            ax.fill_betweenx(y_plot, position, position + dens,
                             alpha=color_info['alpha'], color=color_info['violin'], zorder=2)
            ax.plot(position + dens, y_plot, color=color_info['scatter'], lw=1.0, zorder=3)
        else:
            ax.fill_betweenx(y_plot, position - dens, position,
                             alpha=color_info['alpha'], color=color_info['violin'], zorder=2)
            ax.plot(position - dens, y_plot, color=color_info['scatter'], lw=1.0, zorder=3)
    except Exception:
        pass


def draw_boxplot_custom(ax, data_vals, position, color_info, box_width=BOX_WIDTH):
    data_vals = np.asarray(data_vals, dtype=float)
    data_vals = data_vals[~np.isnan(data_vals)]
    if len(data_vals) < 3:
        return

    q1, med, q3 = np.percentile(data_vals, [25, 50, 75])
    iqr = q3 - q1

    lower_w = data_vals[data_vals >= q1 - 1.5 * iqr]
    lower_w = lower_w.min() if len(lower_w) > 0 else q1
    upper_w = data_vals[data_vals <= q3 + 1.5 * iqr]
    upper_w = upper_w.max() if len(upper_w) > 0 else q3

    c_line = color_info.get('median', color_info['scatter'])
    c_box  = color_info['scatter']
    hw = box_width / 2

    rect = Rectangle((position - hw, q1), box_width, q3 - q1,
                      fill=False, edgecolor=c_box, linewidth=1.5, zorder=5)
    ax.add_patch(rect)

    ax.plot([position - hw, position + hw], [med, med], color=c_line, lw=2.5, zorder=6)
    ax.plot([position, position], [lower_w, q1], color=c_box, lw=1.2, zorder=4)
    ax.plot([position, position], [q3, upper_w], color=c_box, lw=1.2, zorder=4)

    cap_hw = box_width * 0.3
    ax.plot([position - cap_hw, position + cap_hw], [lower_w, lower_w], color=c_box, lw=1.2, zorder=4)
    ax.plot([position - cap_hw, position + cap_hw], [upper_w, upper_w], color=c_box, lw=1.2, zorder=4)


def draw_single_dv(factor_name, dv, levels, level_colors,
                   cog_vars_list, cog_positions, offsets, span,
                   boot_f, res_f, out_plot, group_labels, group_title):
    """为单个因变量与指定模型组绘制主图。"""
    boot_sub = boot_f[boot_f['DV'] == dv]
    obs_sub = res_f[res_f['DV'] == dv]

    x_lo = min(cog_positions.values()) - (span / 2 + 0.65)
    x_hi = max(cog_positions.values()) + (span / 2 + 0.65)
    fig_w = float(np.clip((x_hi - x_lo) * 0.95, 6.5, 16.0))
    fig, ax = plt.subplots(figsize=(fig_w, 5.5))

    for cog_type in cog_vars_list:
        pos = cog_positions[cog_type]
        for li, level in enumerate(levels):
            sub_pos = pos + offsets[li]
            ci = level_colors[level]

            mask = ((boot_sub['cognitive_type'] == cog_type) &
                    (boot_sub['Level'] == level))
            vals = boot_sub.loc[mask, 'boot_delta_r2'].dropna().values
            if len(vals) < 3:
                continue

            # ① 散点抖动
            scatter_center = sub_pos - SCATTER_LEFT
            seed_val = abs(hash(dv + cog_type + str(level))) % 100000
            rng = np.random.default_rng(seed_val)
            jitter_x = rng.normal(scatter_center, JITTER_SPREAD, len(vals))
            ax.scatter(jitter_x, vals, s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
                       c=ci['scatter'], edgecolors='none', zorder=1)

            # ② 箱线图
            draw_boxplot_custom(ax, vals, sub_pos, ci, box_width=BOX_WIDTH)

            # ③ 半小提琴
            draw_half_violin(ax, vals, sub_pos, ci, direction='right', width=VIOLIN_WIDTH)

            # ④ 显著性标记
            obs_row = obs_sub[(obs_sub['cognitive_type'] == cog_type) &
                              (obs_sub['Level'] == level)]
            if len(obs_row) > 0 and obs_row['sig'].values[0] != '':
                y_top = np.percentile(vals, 99.5)
                y_range = vals.max() - vals.min() if len(vals) > 0 else 0.1
                ax.text(sub_pos, y_top + y_range * 0.06,
                        obs_row['sig'].values[0],
                        ha='center', va='bottom',
                        fontsize=14, fontweight='bold',
                        color=ci['scatter'], zorder=10)

    ax.axhline(0, ls='--', color='grey', lw=0.8, alpha=0.5, zorder=0)
    xtick_labels = [group_labels.get(v, v) for v in cog_vars_list]
    ax.set_xticks(list(cog_positions.values()))
    ax.set_xticklabels(xtick_labels, fontsize=11, fontweight='bold', rotation=0)

    ax.set_xlim(x_lo, x_hi)
    ax.set_title(f"{dv_labels.get(dv, dv)} ({group_title})",
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel(r'$\Delta R^2$', fontsize=16, fontweight='bold')
    ax.tick_params(axis='y', labelsize=11)
    ax.grid(axis='y', ls='--', alpha=0.3, zorder=0)
    ax.set_axisbelow(True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_plot, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"    📊 已保存主图: {os.path.basename(out_plot)}")
    plt.show()
    plt.close(fig)


# ============================================================
# 4. 主流程循环 (针对每个模型组分别计算与出图)
# ============================================================

try:
    import statsmodels.api as sm
    HAS_SM = True
except ImportError:
    HAS_SM = False

for group_key, group_info in MODEL_GROUPS.items():
    print(f"\n{'='*70}")
    print(f"  正在处理模型组: {group_info['title']}")
    print(f"{'='*70}")

    all_results = []
    all_boot_dist = []

    # 1. 计算 ΔR² 与 Bootstrap/Permutation
    for factor_name, levels in grouping_config.items():
        if factor_name not in DataDict:
            continue
        df_factor = DataDict[factor_name]
        
        target_vars = [v for v in group_info['candidate_vars'] if v in df_factor.columns]
        if not target_vars:
            print(f"  ⚠️ {factor_name} 数据中未包含 {group_info['title']} 相关的变量，跳过")
            continue

        for level in levels:
            sub = df_factor[df_factor[factor_name] == level].copy().reset_index(drop=True)
            for dv in dependent_vars:
                print(f"  Factor={factor_name} Level={level} | DV={dv} | Vars={target_vars}")
                res = get_delta_r2_with_bootstrap(sub, dv, target_vars)
                if res['results'] is not None:
                    r = res['results'].copy()
                    r['DV'] = dv
                    r['Factor'] = factor_name
                    r['Level'] = level
                    all_results.append(r)

                    bd = res['boot_dist'].copy()
                    bd['DV'] = dv
                    bd['Factor'] = factor_name
                    bd['Level'] = level
                    all_boot_dist.append(bd)

    if not all_results:
        print(f"❌ 模型组 {group_info['title']} 没有产生有效结果。")
        continue

    results_df = pd.concat(all_results, ignore_index=True)
    boot_dist_df = pd.concat(all_boot_dist, ignore_index=True)

    # 保存组结果 CSV
    out_csv = _add_suffix(OUTPUT_CSV_BASE, group_info['suffix'], '.csv')
    results_df.to_csv(out_csv, index=False)
    print(f"\n✅ {group_info['title']} 结果已保存至 {out_csv}")

    # 2. OLS 全模型回归分析输出
    if HAS_SM:
        print(f"\n--- {group_info['title']} Statsmodels 全模型回归评估 ---")
        for factor_name, levels in grouping_config.items():
            if factor_name not in DataDict:
                continue
            df_factor = DataDict[factor_name]
            target_vars = [v for v in group_info['candidate_vars'] if v in df_factor.columns]
            
            for level in levels:
                sub = df_factor[df_factor[factor_name] == level]
                for dv in dependent_vars:
                    tmp = sub.dropna(subset=[dv] + target_vars)
                    if len(tmp) < MIN_N:
                        continue
                    X = sm.add_constant(tmp[target_vars].astype(float))
                    y = tmp[dv].astype(float)
                    try:
                        model = sm.OLS(y, X).fit()
                        print(f"[{factor_name}={level} | DV={dv}] n={len(tmp)} R²={model.rsquared:.4f} "
                              f"F({int(model.df_model)},{int(model.df_resid)})={model.fvalue:.3f} p={model.f_pvalue:.4f}")
                    except Exception:
                        pass

    # 3. 绘图与图例保存
    print(f"\n--- 绘制 {group_info['title']} 独立图形 ---")
    for factor_name, levels in grouping_config.items():
        if factor_name not in DataDict:
            continue
        
        boot_f = boot_dist_df[boot_dist_df['Factor'] == factor_name]
        res_f = results_df[results_df['Factor'] == factor_name]
        valid_dvs = [dv for dv in dependent_vars if dv in boot_f['DV'].unique()]

        if not valid_dvs:
            continue

        target_vars = [v for v in group_info['candidate_vars'] if v in DataDict[factor_name].columns]
        n_levels = len(levels)
        offsets = (np.arange(n_levels) - (n_levels - 1) / 2) * COND_STEP
        span = offsets[-1] - offsets[0] if n_levels > 1 else 0

        COG_SPACING = max(2.0, span + 1.2)
        cog_positions = {var: i * COG_SPACING for i, var in enumerate(target_vars)}

        # 主图输出
        for dv in valid_dvs:
            out_plot_base = os.path.join(BASE_DIR, f"delta_r2_violin_{factor_name}.png")
            out_plot = _add_suffix(out_plot_base, f"{group_info['suffix']}_{dv}")
            
            draw_single_dv(factor_name, dv, levels, FACTOR_COLORS[factor_name],
                           target_vars, cog_positions, offsets, span,
                           boot_f, res_f, out_plot,
                           group_info['labels'], group_info['title'])

        # 图例独立保存
        out_legend_base = os.path.join(BASE_DIR, f"delta_r2_legend_{factor_name}.png")
        out_legend = _add_suffix(out_legend_base, group_info['suffix'])
        
        legend_elements = [
            Line2D([0], [0], 
                   color=FACTOR_COLORS[factor_name][lv]['scatter'],
                   lw=8, alpha=0.85, 
                   label=LEVEL_LABELS.get(lv, lv))
            for lv in levels
        ]
        fig_leg, ax_leg = plt.subplots(figsize=(6, 1.0))
        ax_leg.axis('off')
        ax_leg.legend(handles=legend_elements, loc='center', ncol=n_levels, frameon=False, fontsize=14)
        plt.savefig(out_legend, dpi=300, bbox_inches='tight')
        print(f"    📊 已保存图例: {os.path.basename(out_legend)}")
        plt.show()
        plt.close(fig_leg)

print(f"\n{'='*60}")
print("  ✅ 所有分组分析与绘图流程执行完毕！")
print(f"{'='*60}")