# Runs the synthetic plans of tests/test_exec_synthetic.py through run_plan() and recomputes the decision statistic of
# slope / contrast / interaction / level kinds with direct survey calls (independent code path). Aggregates only.
suppressMessages({library(survey); library(jsonlite)})
A <- "experiments/1_sequential_agent/health_survey/audit"
source(file.path(A, "scripts/nh_svy_execute.R"))
plans <- lapply(readLines(file.path(A, "dry/exec_synth/plans.jsonl")), fromJSON, simplifyVector = FALSE)
ok <- 0; tot <- 0
for (p in plans) {
  d <- read.csv(p$csv, stringsAsFactors = FALSE)
  r <- run_plan(p, d)
  chk <- NA
  if (p$kind %in% c("slope", "contrast", "interaction")) {
    need <- c("y", unlist(p$x), unlist(p$adjust_num), unlist(p$adjust_cat), if (p$kind == "interaction") "m")
    cc <- d$dom == 1 & complete.cases(d[, need]) & d$wt_final > 0
    w <- d$wt_final
    for (v in unlist(p$x)) { m <- sum(w[cc] * d[cc, v]) / sum(w[cc]); s <- sqrt(sum(w[cc] * (d[cc, v] - m)^2) / sum(w[cc])); d[[v]] <- (d[[v]] - m) / s }
    for (v in unlist(p$adjust_cat)) d[[v]] <- factor(d[[v]])
    des <- subset(svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~wt_final, nest = TRUE, data = d), cc)
    rhs <- if (p$kind == "interaction") "x0 * m" else paste(unlist(p$x), collapse = " + ")
    f <- as.formula(paste("y ~", paste(c(rhs, unlist(p$adjust_num), unlist(p$adjust_cat)), collapse = " + ")))
    fit <- svyglm(f, des, family = if (p$family == "quasibinomial") quasibinomial() else gaussian())
    if (p$kind == "slope") { e <- coef(fit)[["x0"]]; s <- SE(fit)[["x0"]]; st <- p$s[[1]] * e / s }
    if (p$kind == "contrast") { sc <- svycontrast(fit, setNames(c(p$s[[1]], -p$s[[2]]), c("x0", "x1"))); st <- coef(sc)[[1]] / SE(sc)[[1]] }
    if (p$kind == "interaction") { e <- coef(fit)[["x0:m"]]; s <- SE(fit)[["x0:m"]]; st <- p$h1 * e / s }
    chk <- abs(st - r$stat) < 1e-8
  } else if (p$kind == "level") {
    cc <- d$dom == 1 & !is.na(d$y)
    des <- subset(svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~wt_final, nest = TRUE, data = d), cc)
    m <- svymean(~y, des); st <- p$side * (coef(m)[[1]] - p$reference) / SE(m)[[1]]
    chk <- abs(st - r$stat) < 1e-8
  }
  tot <- tot + 1; if (identical(r$status, "ok") && (is.na(chk) || chk)) ok <- ok + 1
  if (!identical(r$status, "ok")) cat("   note:", r$note, "\n")
  cat(sprintf("%-11s %-15s status %-13s n %5s  p_one %8.5f  independent recomputation %s\n", p$plan_id, p$kind, r$status,
              r$n, ifelse(is.null(r$p_one), NA, r$p_one), ifelse(is.na(chk), "n/a (kind)", ifelse(chk, "EQUAL", "DIFFERENT"))))
}
cat(sprintf("synthetic plan test: %d/%d ok (status ok and, where recomputed, identical statistic)\n", ok, tot))
