options(contrasts = c("contr.sum", "contr.poly"))
suppressPackageStartupMessages({
  library(lme4); library(lmerTest); library(emmeans); library(car); library(ggplot2)
})
emm_options(lmerTest.limit = 1e6, pbkrtest.limit = 1e6, lmer.df = "satterthwaite")
hr <- function(ch = "=", n = 78) cat(strrep(ch, n), "\n")

# ---------------------------- 参数 --------------------------------------------
file_name <- "/Users/###/data_preprocessed.csv"
out_dir   <- "lme_results_base"
ITEM_COL  <- "Item"        
LOG_RT    <- TRUE          
CTRL_L    <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
CTRL_G    <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ==================== 开启 txt 文本输出 ====================
txt_file <- file.path(out_dir, "model_results_summary.txt")
sink(txt_file, split = TRUE)  
# split = TRUE 表示：控制台继续正常显示，同时在后台写进 txt 文件
# ===================================================================
# ------------------------------------------------------------------------------

# ---- 1. 读取与因子设定 -------------------------------------------------------
raw <- read.csv(file_name, stringsAsFactors = FALSE)
raw$Type        <- factor(trimws(raw$Type),     levels = c("IC", "IP", "LC", "LP"))
raw$Modality    <- factor(trimws(raw$Modality), levels = c("textual", "audio", "audiovisual"))
raw$Participant <- factor(raw$Participant)
raw$ACC         <- as.numeric(raw$ACC)
raw$RT          <- as.numeric(raw$RT)

# Item 列:存在则用交叉随机效应,不存在则退化为只含 Participant
has_item <- ITEM_COL %in% names(raw)
if (has_item) raw$Item <- factor(raw[[ITEM_COL]]) else
  warning("未找到列 '", ITEM_COL, "',将只使用 (1|Participant)")
RE <- if (has_item) "(1 | Participant) + (1 | Item)" else "(1 | Participant)"
# RE <- if (has_item) "(1 + Type | Participant) + (1 | Item)" else "(1 | Participant) + (1|Item)"


hr(); cat("数据概况\n"); hr()
cat(sprintf("总试次 = %d | 被试 = %d | 项目 = %s\n",
            nrow(raw), nlevels(raw$Participant),
            if (has_item) nlevels(raw$Item) else "NA"))
print(xtabs(~ Type + Modality, raw))

# ---- 2. 描述统计(单元格均值)------------------------------------------------
desc <- aggregate(cbind(RT, ACC) ~ Type + Modality,
                  data = transform(raw, RT = ifelse(ACC == 1, RT, NA)),
                  FUN = function(x) mean(x, na.rm = TRUE), na.action = na.pass)
hr("-"); cat("描述统计: 正确反应 RT 均值 / 正确率\n"); hr("-")
print(desc, digits = 4)

# ==============================================================================
# 3. RT 模型(仅正确反应)
# ==============================================================================
dRT <- raw[!is.na(raw$ACC) & raw$ACC == 1 & !is.na(raw$RT), ]
dRT <- droplevels(dRT)

f_rt <- as.formula(paste0(if (LOG_RT) "log(RT)" else "RT",
                          " ~ Type * Modality + ", RE))
m_rt <- lmer(f_rt, data = dRT, REML = TRUE, control = CTRL_L)

hr(); cat("RT 模型\n"); hr()
print(summary(m_rt))
cat("\nSingular:", isSingular(m_rt), "\n")

hr("-"); cat("RT: ANOVA (Type III, Satterthwaite)\n"); hr("-")
print(anova(m_rt, type = 3, ddf = "Satterthwaite"))

# --- 估计边际均值与两两比较(log 模型先 regrid 回 ms 尺度)---
emm_rt <- emmeans(m_rt, ~ Modality | Type)
if (LOG_RT) emm_rt <- regrid(emm_rt, "response")
hr("-"); cat("RT: Modality within Type (Tukey)\n"); hr("-")
print(emm_rt); print(pairs(emm_rt, adjust = "tukey"))

emm_rt2 <- emmeans(m_rt, ~ Type | Modality)
if (LOG_RT) emm_rt2 <- regrid(emm_rt2, "response")
hr("-"); cat("RT: Type within Modality (Tukey)\n"); hr("-")
print(pairs(emm_rt2, adjust = "tukey"))

# ==============================================================================
# 4. ACC 模型(全部试次,logistic)
# ==============================================================================

#RE <- if (has_item) "(1 + Modality | Participant) + (1 | Item)" else "(1 | Participant) + (1|Item)" 
RE <- if (has_item) "(1 | Participant) + (1 | Item)" else "(1 | Participant)" 

dAC <- raw[!is.na(raw$ACC), ]
dAC <- droplevels(dAC)

f_ac <- as.formula(paste0("ACC ~ Type * Modality + ", RE))
m_ac <- glmer(f_ac, data = dAC, family = binomial, control = CTRL_G)

hr(); cat("ACC 模型 (binomial logit)\n"); hr()
print(summary(m_ac))
cat("\nSingular:", isSingular(m_ac), "\n")

hr("-"); cat("ACC: Type III Wald chi-square (car::Anova)\n"); hr("-")
print(Anova(m_ac, type = 3))   

emm_ac <- emmeans(m_ac, ~ Modality | Type, type = "response") 
hr("-"); cat("ACC: Modality within Type (Tukey, odds ratio)\n"); hr("-")
print(emm_ac); print(pairs(emm_ac, adjust = "tukey"))

hr("-"); cat("ACC: Type within Modality (Tukey, odds ratio)\n"); hr("-")
print(pairs(emmeans(m_ac, ~ Type | Modality, type = "response"), adjust = "tukey"))

###compare models###
RE1 <- if (has_item) "(1 + Type | Participant) + (1 | Item)" else "(1 | Participant) + (1|Item)" 


dAC <- raw[!is.na(raw$ACC), ]
dAC <- droplevels(dAC)

f_ac1 <- as.formula(paste0("ACC ~ Type * Modality + ", RE1))
m_ac1 <- glmer(f_ac1, data = dAC, family = binomial, control = CTRL_G)

hr(); cat("ACC 模型 (binomial logit)\n"); hr()
print(summary(m_ac1))
cat("\nSingular:", isSingular(m_ac1), "\n")

hr("-"); cat("ACC: Type III Wald chi-square (car::Anova)\n"); hr("-")
print(Anova(m_ac1, type = 3))   # GLMM 无 Satterthwaite,用 Wald 检验

##ANOVA
anova(m_ac, m_ac1)


###POSTHOC ANALYSIS ###
emm_ac <- emmeans(m_ac1, ~ Modality | Type, type = "response")  # 回到概率尺度
hr("-"); cat("ACC: Modality within Type (Tukey, odds ratio)\n"); hr("-")
print(emm_ac); print(pairs(emm_ac, adjust = "tukey"))

hr("-"); cat("ACC: Type within Modality (Tukey, odds ratio)\n"); hr("-")
print(pairs(emmeans(m_ac1, ~ Type | Modality, type = "response"), adjust = "tukey"))

# ==============================================================================
# 5. 交互作用图(与模型同源的估计边际均值)
# ==============================================================================
plot_emm <- function(emm_df, ylab, ttl) {
  ggplot(emm_df, aes(Modality, y, colour = Type, group = Type)) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = .12,
                  position = position_dodge(.25)) +
    geom_line(position = position_dodge(.25), linewidth = .9) +
    geom_point(position = position_dodge(.25), size = 2.4) +
    scale_colour_brewer(palette = "Set1") +
    labs(title = ttl, x = "Modality", y = ylab) +
    theme_bw(base_size = 11) +
    theme(panel.grid.minor = element_blank(), legend.position = "bottom")
}

# RT
dfr <- as.data.frame(emmeans(m_rt, ~ Type * Modality))
if (LOG_RT) dfr <- as.data.frame(regrid(emmeans(m_rt, ~ Type * Modality), "response"))
names(dfr)[names(dfr) %in% c("emmean", "response")] <- "y"
dfr$lo <- dfr$lower.CL; dfr$hi <- dfr$upper.CL
p_rt <- plot_emm(dfr, "Predicted RT (ms)", "RT: Type × Modality")

# ACC
dfa <- as.data.frame(emmeans(m_ac, ~ Type * Modality, type = "response"))
names(dfa)[names(dfa) == "prob"] <- "y"
dfa$lo <- dfa$asymp.LCL; dfa$hi <- dfa$asymp.UCL
p_ac <- plot_emm(dfa, "Predicted accuracy", "ACC: Type × Modality")

ggsave(file.path(out_dir, "RT_Type_by_Modality.png"),  p_rt, width = 6.5, height = 4.5, dpi = 300)
ggsave(file.path(out_dir, "ACC_Type_by_Modality.png"), p_ac, width = 6.5, height = 4.5, dpi = 300)
print(p_rt); print(p_ac)

hr(); cat("输出目录: ", normalizePath(out_dir), "\n"); hr()
