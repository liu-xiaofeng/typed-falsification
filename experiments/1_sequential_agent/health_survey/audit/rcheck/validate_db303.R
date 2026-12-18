# D4 engine validation: reproduce NCHS Data Brief 303 (Brody, Pratt, Hughes 2018) depression prevalence among adults
# >= 20 (PHQ-9 >= 10), Figure 1 (2013-2016, by sex and age) and Figure 5 (per cycle 2007-2016), percent (SE), with the
# R survey package. Path A: CDC tutorial logic (DB303_R.r, sha256 c7e2bea5...) on our local XPT copies.
# Path B: our Python builder's analytic files (rcheck/work/*.csv) -> same design. Prints aggregates only.
suppressMessages(library(survey))
options(survey.lonely.psu = "adjust")
A <- "experiments/1_sequential_agent/health_survey/audit"
cat("R", R.version.string, "| survey", as.character(packageVersion("survey")), "from", find.package("survey"), "\n")

pub1 <- data.frame(group = c("all", "all 20-39", "all 40-59", "all 60+", "men", "men 20-39", "men 40-59", "men 60+",
                             "women", "women 20-39", "women 40-59", "women 60+"),
                   pct = c(8.1, 7.7, 8.4, 8.0, 5.5, 5.5, 5.2, 6.1, 10.4, 10.1, 11.5, 9.6),
                   se = c(0.4, 0.5, 0.6, 0.8, 0.4, 0.6, 0.8, 0.8, 0.6, 0.8, 1.2, 1.1))
pub5 <- data.frame(group = c("2007", "2009", "2011", "2013", "2015"),
                   pct = c(8.1, 7.7, 7.9, 8.7, 7.4), se = c(0.8, 0.4, 0.8, 0.6, 0.4))

xpt <- function(cyc, f) foreign::read.xport(file.path(A, "data/raw", cyc, f))
prep_raw <- function(cycles, demo_files, dpq_files, div) {
  d <- do.call(rbind, lapply(seq_along(cycles), function(i) {
    de <- xpt(cycles[i], demo_files[i])[, c("SEQN", "RIAGENDR", "RIDAGEYR", "SDMVSTRA", "SDMVPSU", "WTMEC2YR")]
    dp <- xpt(cycles[i], dpq_files[i])
    m <- merge(de, dp, by = "SEQN", all.x = TRUE)
    items <- paste0("DPQ0", 1:9, "0")
    for (v in items) m[[v]] <- ifelse(m[[v]] >= 7, NA, m[[v]])
    m$score <- rowSums(m[, items])
    m[, c("SEQN", "RIAGENDR", "RIDAGEYR", "SDMVSTRA", "SDMVPSU", "WTMEC2YR", "score")]
  }))
  d$dep <- ifelse(d$score >= 10, 100, 0)
  d$w <- d$WTMEC2YR / div
  d$inA <- d$RIDAGEYR >= 20 & !is.na(d$score)
  d
}
prep_builder <- function(label) {
  d <- read.csv(file.path(A, "rcheck/work", paste0("db303_", label, ".csv")))
  d$dep <- 100 * d$depression_phq9
  d$w <- d$wt_final
  d$inA <- d$in_pop == 1 & !is.na(d$depression_phq9)
  d
}
est <- function(d) {
  d$sex <- factor(d$RIAGENDR, levels = 1:2, labels = c("men", "women"))
  d$ag <- cut(d$RIDAGEYR, c(-Inf, 19, 39, 59, Inf), labels = c("<20", "20-39", "40-59", "60+"))
  des <- subset(svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w, nest = TRUE, data = d), inA)
  one <- function(ds) { r <- svymean(~dep, ds); c(coef(r)[[1]], SE(r)[[1]]) }
  out <- list(all = one(des))
  for (a in c("20-39", "40-59", "60+")) out[[paste("all", a)]] <- one(subset(des, ag == a))
  for (s in c("men", "women")) {
    out[[s]] <- one(subset(des, sex == s))
    for (a in c("20-39", "40-59", "60+")) out[[paste(s, a)]] <- one(subset(des, sex == s & ag == a))
  }
  out
}
cmp <- function(pub, got, label) {
  ok <- 0
  for (i in seq_len(nrow(pub))) {
    g <- got[[pub$group[i]]]
    match <- round(g[1], 1) == pub$pct[i] && round(g[2], 1) == pub$se[i]
    ok <- ok + match
    cat(sprintf("  %-6s %-12s published %4.1f (%.1f) | ours %6.3f (%.3f) %s\n", label, pub$group[i], pub$pct[i], pub$se[i],
                g[1], g[2], ifelse(match, "MATCH", "DIFF")))
  }
  cat(sprintf("  %s: %d/%d estimates match published percent AND SE to one decimal\n", label, ok, nrow(pub)))
  ok
}

cat("\nFigure 1 (2013-2016), path A (CDC tutorial logic on local XPT):\n")
a1 <- cmp(pub1, est(prep_raw(c("2013", "2015"), c("DEMO_H.xpt", "DEMO_I.xpt"), c("DPQ_H.xpt", "DPQ_I.xpt"), 2)), "A")
cat("\nFigure 1 (2013-2016), path B (our builder -> R):\n")
b1 <- cmp(pub1, est(prep_builder("2013_2016")), "B")
cat("\nFigure 5 (per cycle, all adults):\n")
f5a <- list(); f5b <- list()
dem <- c("2007" = "DEMO_E.xpt", "2009" = "DEMO_F.xpt", "2011" = "DEMO_G.xpt", "2013" = "DEMO_H.xpt", "2015" = "DEMO_I.xpt")
dpq <- sub("DEMO", "DPQ", dem)
for (y in names(dem)) {
  f5a[[y]] <- est(prep_raw(y, dem[[y]], dpq[[y]], 1))$all
  f5b[[y]] <- est(prep_builder(y))$all
}
a5 <- cmp(pub5, f5a, "A"); b5 <- cmp(pub5, f5b, "B")
cat(sprintf("\nSUMMARY: path A %d/%d, path B %d/%d (Figure 1 + Figure 5)\n", a1 + a5, 17, b1 + b5, 17))
