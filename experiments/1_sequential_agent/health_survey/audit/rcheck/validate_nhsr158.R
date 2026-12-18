# O3: reproduce NHSR 158 (Stierman et al., National Health Statistics Reports 158, 2021) Table 8: total diabetes among
# adults >= 20, NHANES 2017-March 2020 pre-pandemic files, morning fasting subsample weights (WTSAFPRP, selected by our
# builder), Taylor linearisation, Korn-Graubard 95% CIs, age adjustment to the 2000 projected US population (direct
# method; 20-39 / 40-59 / 60+ = 0.3966 / 0.3718 / 0.2316). Definition (report): told diabetes (DIQ010 = 1) or fasting
# plasma glucose >= 126 mg/dL or HbA1c >= 6.5%; pregnant women 20-44 excluded; non-answer to DIQ010 and missing HbA1c
# excluded. Prints aggregates only.
suppressMessages(library(survey))
options(survey.lonely.psu = "adjust")
A <- "experiments/1_sequential_agent/health_survey/audit"
d <- read.csv(file.path(A, "rcheck/work/nhsr158.csv"))
d$diab <- as.numeric(d$DIQ010 == 1 | d$LBXGLU >= 126 | d$LBXGH >= 6.5)
d$inA <- d$in_pop == 1 & d$wt_final > 0 & !(d$RIDEXPRG %in% 1 & d$RIDAGEYR <= 44) & d$DIQ010 %in% c(1, 2, 3) &
  !is.na(d$LBXGH) & !is.na(d$LBXGLU)
if (Sys.getenv("FAST_RULE") == "1") d$inA <- d$inA & !is.na(d$PHAFSTHR) & d$PHAFSTHR >= 8 & d$PHAFSTHR < 24
cat("inclusion rule:", ifelse(Sys.getenv("FAST_RULE") == "1", "WTSAFPRP > 0 AND fasting 8-<24 h (PHAFSTHR)", "WTSAFPRP > 0"), "\n")
d$diab[!d$inA] <- NA
d$sex <- factor(d$RIAGENDR, 1:2, c("men", "women"))
d$ag <- cut(d$RIDAGEYR, c(19, 39, 59, Inf), labels = c("20-39", "40-59", "60+"))
des <- subset(svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~wt_final, nest = TRUE, data = d), inA)
pub <- read.table(header = TRUE, text = "
group n pct lo hi
all 3757 16.2 14.2 18.3
all_20-39 1100 4.4 2.9 6.2
all_40-59 1279 16.4 13.4 19.9
all_60+ 1378 30.0 27.2 32.9
men 1817 17.7 15.5 20.2
men_20-39 520 4.0 1.7 7.9
men_40-59 594 17.1 12.8 22.1
men_60+ 703 36.3 30.8 42.1
women 1940 14.8 12.2 17.7
women_20-39 580 4.7 3.1 6.9
women_40-59 685 15.9 10.9 21.9
women_60+ 675 24.4 19.4 30.1")
kg <- function(ds) { r <- svyciprop(~diab, ds, method = "beta")
  c(100 * coef(r)[[1]], 100 * confint(r)[1, ], sum(is.finite(ds$prob) & !is.na(ds$variables$diab))) }
est <- list(all = kg(des))
for (a in levels(d$ag)) est[[paste0("all_", a)]] <- kg(subset(des, ag == a))
for (s in c("men", "women")) {
  est[[s]] <- kg(subset(des, sex == s))
  for (a in levels(d$ag)) est[[paste0(s, "_", a)]] <- kg(subset(des, sex == s & ag == a))
}
ok <- 0
for (i in seq_len(nrow(pub))) {
  g <- est[[pub$group[i]]]
  m <- round(g[1], 1) == pub$pct[i] && round(g[2], 1) == pub$lo[i] && round(g[3], 1) == pub$hi[i] && g[4] == pub$n[i]
  ok <- ok + m
  cat(sprintf("  %-12s published n %4d  %4.1f (%4.1f-%4.1f) | ours n %4d  %6.3f (%6.3f-%6.3f) %s\n", pub$group[i], pub$n[i],
              pub$pct[i], pub$lo[i], pub$hi[i], g[4], g[1], g[2], g[3], ifelse(m, "MATCH", "DIFF")))
}
cat(sprintf("crude estimates: %d/%d match n, percent and Korn-Graubard CI to one decimal\n", ok, nrow(pub)))
std <- c(0.3966, 0.3718, 0.2316)
pubaa <- c(all = 14.8, men = 16.3, women = 13.4)
okaa <- 0
for (s in names(pubaa)) {
  ds <- if (s == "all") des else subset(des, sex == s)
  sd <- svystandardize(ds, by = ~ag, over = ~1, population = std)
  e <- 100 * coef(svymean(~diab, sd))[[1]]
  m <- round(e, 1) == pubaa[[s]]; okaa <- okaa + m
  cat(sprintf("  age-adjusted %-6s published %4.1f | ours %6.3f %s\n", s, pubaa[[s]], e, ifelse(m, "MATCH", "DIFF")))
}
cat(sprintf("age-adjusted point estimates: %d/3 match to one decimal\n", okaa))
