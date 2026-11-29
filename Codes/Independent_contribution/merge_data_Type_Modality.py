import pandas as pd
import numpy as np

# ============================================================================
# 1. 读取
# ============================================================================
INPUT = "/Users/###/Data/data_preprocessed.csv"
df = pd.read_csv(INPUT)

# ============================================================================
# 2. 定义列
# ============================================================================
# 要保留的输出列（顺序固定；分组键 Modality / Type 单独处理）
keep_cols = [
    "Participant", "ACC", "RT", "Age", "Gender",
    "L2_listening", "L2_speaking", "L2_reading", "L2_writing",
    "personal", "academic", "business", "Proficiency",
    "Ospan", "color_shape", "switchcost", "corsi",
]

# 需要 z-score 的数值变量（Age 不标准化，Participant / Gender / 分组键除外）
zscore_cols = [
    "ACC", "RT",
    "L2_listening", "L2_speaking", "L2_reading", "L2_writing",
    "personal", "academic", "business", "Proficiency",
    "Ospan", "color_shape", "switchcost", "corsi",
]

# 保留原值、聚合时取均值的数值列（不做 z-score）
raw_mean_cols = ["Age"]

# ============================================================================
# 3. 在试次层（全体行）先做 z-score（Age 除外）
#    z = (x - mean) / std ，用样本标准差 ddof=1
# ============================================================================
df_z = df.copy()
for col in zscore_cols:
    df_z[col] = pd.to_numeric(df_z[col], errors="coerce")  # 保险转数值
    m = df_z[col].mean()
    s = df_z[col].std(ddof=1)
    if s == 0 or np.isnan(s):
        df_z[col] = 0.0  # 常数列则全部置 0，避免除以 0
    else:
        df_z[col] = (df_z[col] - m) / s

# ============================================================================
# 4. 通用聚合函数：按 Participant × <group_var> 求均值
# ============================================================================
def aggregate_by(group_var):
    agg_dict = {c: "mean" for c in zscore_cols}
    for c in raw_mean_cols:
        agg_dict[c] = "mean"
    agg_dict["Gender"] = "first"

    out = (
        df_z.groupby(["Participant", group_var], as_index=False)
            .agg(agg_dict)
    )

    # 重新排列列顺序：Participant, <group_var>, 其余按 keep_cols 顺序
    ordered = ["Participant", group_var] + [
        c for c in keep_cols if c not in ("Participant",)
    ]
    out = out[ordered]
    return out

# ============================================================================
# 5. 分别聚合并导出（BOM 便于 Excel 打开中文/编码）
# ============================================================================
agg_modality = aggregate_by("Modality")
agg_type     = aggregate_by("Type")

agg_modality.to_csv("agg_by_Modality_zscored_test.csv",
                    index=False, encoding="utf-8-sig")
agg_type.to_csv("agg_by_Type_zscored_test.csv",
                index=False, encoding="utf-8-sig")

# ============================================================================
# 6. 检查信息
# ============================================================================
n_part = df["Participant"].nunique()
print(f"被试数: {n_part}")
print(f"Modality 水平: {sorted(df['Modality'].dropna().unique())}")
print(f"Type     水平: {sorted(df['Type'].dropna().unique())}")
print(f"agg_by_Modality 形状: {agg_modality.shape} "
      f"(应约为 {n_part} × 3 = {n_part*3} 行)")
print(f"agg_by_Type     形状: {agg_type.shape} "
      f"(应约为 {n_part} × 4 = {n_part*4} 行)")
print("\n--- agg_by_Modality 预览 ---")
print(agg_modality.head(6))
print("\n--- agg_by_Type 预览 ---")
print(agg_type.head(8))