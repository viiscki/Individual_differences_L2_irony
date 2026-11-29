
options(contrasts = c("contr.sum", "contr.poly"))
suppressPackageStartupMessages({
  library(lme4); library(blme); library(emmeans); library(ggplot2); library(car)
})
emm_options(lmerTest.limit = 1e6, pbkrtest.limit = 1e6)
hr <- function(ch = "=", n = 78) cat(strrep(ch, n), "\n")

# ---------------------------- parameters ----------------------------
file_name <- "data_preprocessed.csv"
out_dir   <- "moderation_results_ACC"

TYPE_KEEP       <- c("IC", "IP")
type_colors     <- c("ironic criticism" = "#377483", "ironic praise" = "#B83945")
modality_colors <- c("textual" = "#EF7F29", "audio" = "#5C8DC7", "audiovisual" = "#A64294")

ID_VARS  <- c("personal", "business", "academic",
              "L2_speaking", "L2_listening", "L2_reading", "L2_writing",
              "color_shape", "corsi", "Ospan", "Proficiency")
LOG_VARS <- c("L2_listening", "L2_speaking", "L2_reading", "L2_writing",
              "personal", "academic", "business")          # log1p -> z; others raw -> z

## Figures in the manuscript (ACC panels): variable -> facet(s)
FIG_PLOTS <- list(L2_speaking = "Type", corsi = "Type",
                  color_shape = "Modality", Ospan = "Modality")
PRETTY <- c(L2_speaking = "L2 Speaking", business = "Business", corsi = "Corsi",
            color_shape = "Color-Shape", Ospan = "OSpan")

TEST_ONLY <- NULL            # e.g. "L2_speaking" to test one variable

FIXED <- "ID_z*Type + ID_z*Modality + Type*Modality"
RE_LADDER <- c(
  "(1 + Type + Modality | Participant) + (1 | Item)",
  "(1 + Type | Participant) + (1 | Item)",
  "(1 | Participant) + (1 | Item)",
  "(1 | Participant)")
CTRL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
# priors: intercept N(0, 10^2), other fixed effects N(0, 2.5^2) on the logit scale; Wishart on RE covariance
# ---------------------------------------------------------------------

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
star <- function(p) ifelse(is.na(p), "",
                    ifelse(p < .001, "***", ifelse(p < .01, "**",
                    ifelse(p < .05, "*", ifelse(p < .10, "\u2020", "")))))
pretty_name <- function(v) if (v %in% names(PRETTY)) PRETTY[[v]] else v
tidy_emm <- function(obj) {
  s <- as.data.frame(obj)
  for (nm in c("prob", "response", "rate", "emmean", "yvar"))
    if (nm %in% names(s)) { names(s)[names(s) == nm] <- "fit"; break }
  for (nm in c("asymp.LCL", "lower.CL", "LCL")) if (nm %in% names(s)) names(s)[names(s) == nm] <- "LCL"
  for (nm in c("asymp.UCL", "upper.CL", "UCL")) if (nm %in% names(s)) names(s)[names(s) == nm] <- "UCL"
  s
}

# ------------------------------------------------------------------------------
# 1. Data: IC / IP only
# ------------------------------------------------------------------------------
raw <- read.csv(file_name, stringsAsFactors = FALSE)
raw$Type     <- trimws(raw$Type)
raw$Modality <- trimws(raw$Modality)
raw$ACC      <- as.numeric(raw$ACC)
raw <- raw[raw$Type %in% TYPE_KEEP, ]
raw$Type        <- factor(raw$Type, levels = TYPE_KEEP, labels = c("ironic criticism", "ironic praise"))
raw$Modality    <- factor(raw$Modality, levels = c("textual", "audio", "audiovisual"))
raw$Participant <- droplevels(factor(raw$Participant))
if ("Item" %in% names(raw)) raw$Item <- droplevels(factor(raw$Item))
if (nlevels(raw$Type) != 2) stop("Type should have 2 levels (IC / IP).")
miss <- setdiff(ID_VARS, names(raw))
if (length(miss)) stop("Missing columns: ", paste(miss, collapse = ", "))

# ------------------------------------------------------------------------------
# 2. Analysis per individual-difference variable
# ------------------------------------------------------------------------------
analyze <- function(v) {

  t0 <- Sys.time()
  d <- raw[!is.na(raw$ACC), ]
  d$IDraw <- suppressWarnings(as.numeric(d[[v]]))
  is_logged <- v %in% LOG_VARS
  if (is_logged) {
    if (any(d$IDraw < 0, na.rm = TRUE)) stop(sprintf("%s has negative values; log1p not applicable.", v))
    d$IDraw <- log1p(d$IDraw)
  }
  d <- d[complete.cases(d[, c("ACC", "IDraw", "Type", "Modality", "Participant")]), ]
  d$Participant <- droplevels(d$Participant)
  if ("Item" %in% names(d)) d$Item <- droplevels(d$Item)
  pp <- tapply(d$IDraw, d$Participant, mean); M <- mean(pp); S <- sd(pp)
  d$ID_z <- (d$IDraw - M) / S

  hr(); cat("### ", v, if (is_logged) "  [log1p -> z]" else "  [raw -> z]", "\n"); hr()
  cat(sprintf("N trials = %d | Participants = %d\n", nrow(d), nlevels(d$Participant)))

  ## model: step down RE_LADDER until non-singular
  lhs <- paste0("ACC ~ ", FIXED, " + ")
  fit_b <- function(f) bglmer(as.formula(f), data = d, family = binomial(link = "logit"),
                              control = CTRL, fixef.prior = normal(sd = c(10, 2.5)), cov.prior = wishart)
  m <- NULL; re_used <- NA
  for (re in RE_LADDER) {
    fit <- suppressWarnings(try(fit_b(paste0(lhs, re)), silent = TRUE))
    if (!inherits(fit, "try-error") && !isSingular(fit)) { m <- fit; re_used <- re; break }
    cat(sprintf("  [skip] %-55s %s\n", re, if (inherits(fit, "try-error")) "failed" else "singular"))
  }
  if (is.null(m)) { m <- fit_b(paste0(lhs, "(1 | Participant)")); re_used <- "(1 | Participant)  [forced]" }
  cat("Random effects:", re_used, "\n")

  ## Type III Wald chi-square (Table 4)
  hr("-"); cat("ANOVA (Type III Wald chi-square)\n"); hr("-")
  a  <- car::Anova(m, type = 3); print(a)
  ad <- as.data.frame(a)

  ## [1] ID x Type
  hr("-"); cat("[1] ID x Type\n"); hr("-")
  trT <- emtrends(m, ~ Type, var = "ID_z")
  sT  <- as.data.frame(summary(trT, infer = c(TRUE, TRUE)))
  sT$OddsRatio <- exp(sT$ID_z.trend)
  cat("Simple slopes (log-odds per +1 SD) + OR:\n"); print(sT)
  cat("\nIC vs IP slope contrast:\n"); print(pairs(trT))

  ## [2] ID x Modality
  hr("-"); cat("[2] ID x Modality\n"); hr("-")
  trM <- emtrends(m, ~ Modality, var = "ID_z")
  sM  <- as.data.frame(summary(trM, infer = c(TRUE, TRUE)))
  sM$OddsRatio <- exp(sM$ID_z.trend)
  cat("Simple slopes:\n"); print(sM)
  cat("\nPairwise slope comparisons (Holm):\n"); print(pairs(trM, adjust = "holm"))

  ## [3] overall ID slope (main effect)
  hr("-"); cat("[3] Overall ID slope\n"); hr("-")
  s0 <- as.data.frame(summary(emtrends(m, ~ 1, var = "ID_z"), infer = c(TRUE, TRUE)))
  s0$OddsRatio <- exp(s0$ID_z.trend); print(s0)

  ## [4] predicted accuracy at -1 SD / Mean / +1 SD
  hr("-"); cat("[4] Predicted accuracy at -1 SD / Mean / +1 SD\n"); hr("-")
  id_pts <- c(-1, 0, 1)
  pred_at <- function(fac) {
    e <- tidy_emm(regrid(emmeans(m, as.formula(paste("~", fac, "| ID_z")), at = list(ID_z = id_pts)), "response"))
    data.frame(facet = fac, level = e[[1]], ID_z = e$ID_z, prob = e$fit, LCL = e$LCL, UCL = e$UCL)
  }
  pred_tab <- rbind(pred_at("Type"), pred_at("Modality"))
  print(format(pred_tab, digits = 3), row.names = FALSE)

  write.csv(rbind(cbind(facet = "Type",     setNames(sT, c("level", names(sT)[-1]))),
                  cbind(facet = "Modality", setNames(sM, c("level", names(sM)[-1])))),
            file.path(out_dir, sprintf("slopes_ACC_%s.csv", v)), row.names = FALSE)
  write.csv(pred_tab, file.path(out_dir, sprintf("predicted_ACC_at_IDlevels_%s.csv", v)), row.names = FALSE)

  ## figures (Figures 4-6): x = ID_z, lines = Type or Modality
  if (v %in% names(FIG_PLOTS)) {
    grid <- seq(min(d$ID_z), max(d$ID_z), length.out = 60)
    xlab <- sprintf(if (is_logged) "%s (z, log-transformed hours)" else "%s (z-score)", pretty_name(v))
    mk <- function(fac, tr) {
      ep <- tidy_emm(emmip(m, as.formula(paste(fac, "~ ID_z")), at = list(ID_z = grid),
                           CIs = TRUE, plotit = FALSE, type = "response"))
      s <- as.data.frame(summary(tr, infer = c(FALSE, TRUE)))
      names(s)[1] <- "g"
      s$lab <- sprintf("%s: b = %.2f%s", s$g, s$ID_z.trend, star(s$p.value))
      s$x <- max(grid) - 0.02 * diff(range(grid))
      s$y <- 0.05 + (seq_len(nrow(s)) - 1) * 0.06
      names(s)[1] <- fac
      obs <- aggregate(list(ACC = d$ACC), by = setNames(list(d$Participant, d[[fac]]), c("Participant", fac)),
                       FUN = mean)
      obs$ID_z <- tapply(d$ID_z, d$Participant, mean)[as.character(obs$Participant)]
      cols <- if (fac == "Type") type_colors else modality_colors
      ggplot(ep, aes(ID_z, fit, colour = .data[[fac]], fill = .data[[fac]])) +
        geom_vline(xintercept = id_pts, linetype = "dotted", colour = "grey55") +
        geom_point(data = obs, aes(y = ACC), alpha = .25, size = 1.4, show.legend = FALSE) +
        geom_ribbon(aes(ymin = LCL, ymax = UCL), alpha = .15, colour = NA) +
        geom_line(linewidth = .9) +
        geom_text(data = s, aes(x, y, label = lab), hjust = 1, vjust = 0, size = 3.1, show.legend = FALSE) +
        scale_colour_manual(values = cols) + scale_fill_manual(values = cols) +
        coord_cartesian(ylim = c(0, 1)) +
        labs(title = sprintf("ACC: %s \u00d7 %s", fac, pretty_name(v)),
             x = xlab, y = "Predicted Accuracy (Probability)", colour = NULL, fill = NULL) +
        theme_bw(base_size = 11) +
        theme(panel.grid.minor = element_blank(), legend.position = "bottom",
              plot.title = element_text(hjust = 0.5))
    }
    for (fac in FIG_PLOTS[[v]]) {
      p <- mk(fac, if (fac == "Type") trT else trM)
      ggsave(file.path(out_dir, sprintf("ACC_%s_by%s.png", v, fac)), p, width = 6.5, height = 5, dpi = 300)
    }
  }

  el <- round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 2)
  cat(sprintf("\n>> done %s | %.2f min\n\n", v, el))
  list(var = v, logged = is_logged, anova = ad, re = re_used, mins = el,
       pIDT = ad["ID_z:Type", "Pr(>Chisq)"], pIDM = ad["ID_z:Modality", "Pr(>Chisq)"])
}

# ==============================================================================
# 3. Test mode / full loop
# ==============================================================================
if (!is.null(TEST_ONLY)) {
  while (sink.number() > 0) sink()
  invisible(analyze(TEST_ONLY))
} else {
  res_file <- file.path(out_dir, sprintf("BGLMM_ACC_moderation_ICIP_%s.txt",
                                         format(Sys.time(), "%Y%m%d_%H%M%S")))
  con <- file(res_file, "wt"); sink(con); sink(con, type = "message")
  hr(); cat("Priors: fixef ~ normal(sd = c(10, 2.5)); cov ~ wishart\n")
  cat("log1p -> z:", paste(LOG_VARS, collapse = ", "), "\n"); hr()
  RES <- tryCatch(lapply(ID_VARS, analyze),
                  error = function(e) { cat("\n!! ERROR:", conditionMessage(e), "\n"); NULL })
  if (!is.null(RES)) { hr(); cat("SESSION INFO\n"); hr(); print(sessionInfo()) }
  sink(type = "message"); sink(); close(con)
  if (is.null(RES)) stop("Analysis stopped; see ERROR at the end of ", res_file)

  hr(); cat("RANDOM-EFFECTS STRUCTURE USED\n"); hr()
  for (r in RES) cat(sprintf("  %-14s %-5s %s\n", r$var, if (r$logged) "[log]" else "", r$re))

  hr(); cat("FIXED EFFECTS (all variables - Type III Wald chi-square)\n"); hr()
  for (r in RES) {
    cat("\n---", r$var, if (r$logged) "(log1p -> z)" else "(raw -> z)", "---\n"); a <- r$anova
    for (t in rownames(a))
      cat(sprintf("  %-22s Chisq(%.0f) = %7.2f, p = %.4f%s\n", t,
                  a[t, "Df"], a[t, "Chisq"], a[t, "Pr(>Chisq)"], ifelse(a[t, "Pr(>Chisq)"] < .05, " *", "")))
  }
  sm <- data.frame(var = sapply(RES, `[[`, "var"), logged = sapply(RES, `[[`, "logged"),
                   p_ID_Type = sapply(RES, `[[`, "pIDT"), p_ID_Mod = sapply(RES, `[[`, "pIDM"))
  write.csv(sm, file.path(out_dir, "moderation_summary_ACC.csv"), row.names = FALSE)
  hr(); cat("Results file:", res_file, "\n"); hr()
}
