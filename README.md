# Individual differences in L2 irony comprehension: The roles of L2 experience and cognitive abilities across irony type and input modality

This repository contains the materials, data, and analysis code for the study above.

## Repository structure

```
.
├── Codes/
│   ├── 2way_interaction.R
│   ├── Spearman_corr.py
│   ├── Independent_contribution/
│   │   ├── merge_data_Type_Modality.py
│   │   └── R2_computation.py
│   └── Moderation_effect/
│       ├── ACC_BGLMM_updated.R
│       └── RT_LME_updated.R
├── Data/
│   ├── data_preprocessed.csv
│   ├── agg_by_Type_zscored_test.csv
│   └── agg_by_Modality_zscored_test.csv
└── Materials/
    ├── Irony_comprehension_task_list.docx
    ├── Language_history_questionnaire.docx
    └── Oxford_quick_placement_test.docx
```

## Materials

- **Irony_comprehension_task_list.docx**: stimulus list for the irony comprehension task
- **Language_history_questionnaire.docx**: questionnaire on L2 experience
- **Oxford_quick_placement_test.docx**: L2 proficiency test

## Data

| File | Description |
|---|---|
| `data_preprocessed.csv` | Trial-level data after preprocessing. RT outliers beyond ±2.5 SD were removed. |
| `agg_by_Type_zscored_test.csv` | Participant-level data aggregated by **irony type** (IC = ironic criticism, IP = ironic praise). |
| `agg_by_Modality_zscored_test.csv` | Participant-level data aggregated by **input modality** (textual, audio, audiovisual). |

In the aggregated files, RT, L2-related, and cognitive measures are z-scored. 

**Main variables**
- **Outcomes:** `ACC` (response accuracy), `RT` (response time)
- **Experimental factors:** `Type` (Ironic criticism / Ironic praise), `Modality` (textual / audio / audiovisual)
- **L2-related factors:** `L2_listening`, `L2_speaking`, `L2_reading`, `L2_writing` (quantity of L2 experience), `personal`, `academic`, `business` (quality of L2 experience: L2 use by context), `Proficiency`(L2 proficiency)
- **Cognitive factors:** `Ospan` (verbal working memory), `color_shape`(shifting), `corsi` (visuospatial short-term memory)

## Analyses

| Analysis | Script(s) | Description |
|---|---|---|
| 1. Group-level performance | `Codes/2way_interaction.R` | **Type × Modality** interaction on ACC and RT. |
| 2. Correlation | `Codes/Spearman_corr.py` | Spearman correlations of L2-related and cognitive factors with ACC and RT, run separately for the **ironic praise** and **ironic criticism** conditions. |
| 3. Independent contribution | `Codes/Independent_contribution/` | Hierarchical regression (**ΔR²**) testing the unique contribution of each L2-related and cognitive factor to ACC and RT at the **Type level** and the **Modality level**. These analyses are participant-level. |
| 4. Moderation | `Codes/Moderation_effect/` | Moderating effects of L2-related and cognitive factors on how irony type and input modality affect ACC and RT. **ACC:** Bayesian GLMM (BGLMM, `ACC_BGLMM_updated.R`); **RT:** LMM (`RT_LME_updated.R`). |

### Independent contribution workflow

1. `merge_data_Type_Modality.py` aggregates `Data/data_preprocessed.csv` to the participant level by Type or by Modality, and writes `agg_by_Type_zscored_test.csv` and `agg_by_Modality_zscored_test.csv`. Both output files are already in `Data/`, so you can skip this step.
2. `R2_computation.py` reads the two aggregated files from `Data/`, fits the hierarchical regression models, and computes ΔR² for each factor.

## Requirements

**R:** `lme4`, `lmerTest`, `blme`, `emmeans`, `car`, `ggplot2`

**Python:** `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`

## Usage

The file paths in the scripts are placeholders (e.g., `/Users/###/Data/...`). Change them to your local paths before running the scripts. For example, set `BASE_DIR` in `R2_computation.py` to your local `Data/` folder.
