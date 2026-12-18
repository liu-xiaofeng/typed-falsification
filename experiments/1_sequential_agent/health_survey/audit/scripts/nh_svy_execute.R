# NH-AUDIT design-based executor (prereg §8b). Runs "plans" written by scripts/nh_execute.py: one plan = one compiled
# typed record on one analysis CSV (columns SDMVSTRA, SDMVPSU, wt_final, dom, y, x0.., m, adjustment columns).
# survey::svyglm on subset(design, domain & complete cases); one-sided Wald t in the claimed direction with the design
# degrees of freedom of the fitted model; two-sided p reported for Benjamini-Hochberg. Prints aggregate counts only.
# usage: Rscript nh_svy_execute.R <plans.jsonl> <results.jsonl>        (or source() for run_plan())
suppressMessages({library(survey); library(jsonlite)})
options(survey.lonely.psu = "adjust")

wstd <- function(x, w) { m <- sum(w * x) / sum(w); s <- sqrt(sum(w * (x - m)^2) / sum(w)); (x - m) / s }

make_design <- function(d, unweighted) {
  if (isTRUE(unweighted)) svydesign(ids = ~1, data = d)
  else svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~wt_final, nest = TRUE, data = d)
}

res <- function(.status, ...) c(list(status = .status), list(...))  # .status: no partial matching with stat=

run_plan <- function(p, d) {
  fam <- if (identical(p$family, "quasibinomial")) quasibinomial() else gaussian()
  xs <- unlist(p$x); adjn <- unlist(p$adjust_num); adjc <- unlist(p$adjust_cat)
  need <- unique(c("y", xs, if (identical(p$kind, "interaction")) "m", adjn, adjc, unlist(p$extra_cols)))
  need <- need[need %in% names(d)]
  cc <- d$dom == 1 & stats::complete.cases(d[, need, drop = FALSE]) & d$wt_final > 0
  if (isTRUE(p$unweighted)) cc <- d$dom == 1 & stats::complete.cases(d[, need, drop = FALSE])
  n <- sum(cc)
  if (n < 10) return(res("not_estimable", note = sprintf("n %d", n), n = n))
  for (v in c("y", xs, if (identical(p$kind, "interaction")) "m")) {
    if (v %in% names(d) && length(unique(d[cc, v])) < 2) return(res("not_estimable", note = paste(v, "constant"), n = n))
  }
  adjn <- adjn[vapply(adjn, function(a) length(unique(d[cc, a])) >= 2, TRUE)]
  adjc <- adjc[vapply(adjc, function(a) length(unique(d[cc, a])) >= 2, TRUE)]
  for (a in adjc) d[[a]] <- factor(d[[a]])
  w <- if (isTRUE(p$unweighted)) rep(1, nrow(d)) else d$wt_final
  std <- function(v) { out <- rep(NA_real_, nrow(d)); out[cc] <- wstd(d[cc, v], w[cc]); out }
  k <- p$kind
  if (k %in% c("slope", "contrast", "interaction", "equivalence", "rank_exposures")) {
    for (v in xs) d[[v]] <- std(v)
    if (k == "equivalence" && identical(p$family, "gaussian")) d$y <- std("y")
  }
  if (k == "trend") {
    d$x0 <- std("x0")
    if (p$shape %in% c("U", "inverted_U")) { q <- d$x0^2; d$x0sq <- q - sum(w[cc] * q[cc]) / sum(w[cc]) }
  }
  des <- subset(make_design(d, p$unweighted), cc)
  rhs_adj <- c(adjn, adjc)
  fit_glm <- function(rhs) {
    f <- stats::as.formula(paste("y ~", paste(c(rhs, rhs_adj), collapse = " + ")))
    suppressWarnings(svyglm(f, design = des, family = fam))
  }
  one <- function(est, se, df, sign) {
    st <- sign * est / se
    list(stat = st, p_one = pt(st, df, lower.tail = FALSE), p_two = 2 * pt(-abs(est / se), df))
  }
  out <- tryCatch({
    if (k %in% c("slope", "contrast", "interaction")) {
      rhs <- if (k == "interaction") c("x0", "m", "x0:m") else xs
      fit <- fit_glm(rhs); df <- fit$df.residual; cf <- coef(fit); V <- vcov(fit)
      if (k == "slope") { L <- setNames(rep(0, length(cf)), names(cf)); L["x0"] <- 1; sg <- p$s[[1]] }
      if (k == "contrast") { L <- setNames(rep(0, length(cf)), names(cf)); L["x0"] <- p$s[[1]]; L["x1"] <- -p$s[[2]]; sg <- 1 }
      if (k == "interaction") { L <- setNames(rep(0, length(cf)), names(cf)); L["x0:m"] <- 1; sg <- p$h1 }
      est <- sum(L * cf); se <- sqrt(as.numeric(t(L) %*% V %*% L))
      c(res("ok", n = n, df = df, est = est, se = se), one(est, se, df, sg))
    } else if (k == "level") {
      m <- svymean(~y, des); est <- coef(m)[[1]] - p$reference; se <- SE(m)[[1]]; df <- degf(des)
      c(res("ok", n = n, df = df, est = est, se = se), one(est, se, df, p$side))
    } else if (k == "trend") {
      rhs <- if (p$shape %in% c("U", "inverted_U")) c("x0", "x0sq") else "x0"
      fit <- fit_glm(rhs); df <- fit$df.residual; term <- rhs[length(rhs)]
      sg <- c(increasing = 1, decreasing = -1, U = 1, inverted_U = -1)[[p$shape]]
      est <- coef(fit)[[term]]; se <- sqrt(vcov(fit)[term, term])
      c(res("ok", n = n, df = df, est = est, se = se), one(est, se, df, sg))
    } else if (k == "equivalence") {
      fit <- fit_glm("x0"); df <- fit$df.residual; b <- coef(fit)[["x0"]]; se <- sqrt(vcov(fit)["x0", "x0"])
      m <- p$margin
      pv <- max(pt((b + m) / se, df, lower.tail = FALSE), pt((m - b) / se, df, lower.tail = FALSE))
      res("ok", n = n, df = df, est = b, se = se, stat = NA, p_one = pv, p_two = pv)
    } else if (k == "rank_exposures") {
      fit <- fit_glm(xs); df <- fit$df.residual; cf <- coef(fit); V <- vcov(fit); nf <- length(p$s); ps <- c()
      for (i in seq_len(nf)) for (j in (nf + 1):length(xs)) for (sj in c(1, -1)) {
        L <- setNames(rep(0, length(cf)), names(cf)); L[xs[i]] <- p$s[[i]]; L[xs[j]] <- -sj
        e <- sum(L * cf); s <- sqrt(as.numeric(t(L) %*% V %*% L)); ps <- c(ps, pt(e / s, df, lower.tail = FALSE))
      }
      res("ok", n = n, df = df, est = NA, se = NA, stat = NA, p_one = max(ps), p_two = NA)
    } else if (k %in% c("rank_groups", "rank_columns")) {
      ps <- c(); dfs <- c()
      for (cmp in unlist(p$competitors)) {
        if (k == "rank_groups") {
          foc <- p$focal
          dd <- subset(des, grp %in% c(foc, cmp))
          if (sum(dd$variables$grp == cmp, na.rm = TRUE) < 5) next
          dd <- update(dd, isfocal = as.numeric(grp == foc))
          ff <- suppressWarnings(svyglm(y ~ isfocal, design = dd))
          e <- coef(ff)[[2]]; s <- sqrt(vcov(ff)[2, 2]); df <- ff$df.residual
        } else {
          des2 <- update(des, dif = get(p$focal) - get(cmp)); mm <- svymean(~dif, des2, na.rm = TRUE)
          e <- coef(mm)[[1]]; s <- SE(mm)[[1]]; df <- degf(des2)
        }
        ps <- c(ps, pt(p$side * e / s, df, lower.tail = FALSE)); dfs <- c(dfs, df)
      }
      if (!length(ps)) res("not_estimable", note = "no competitor with n >= 5", n = n)
      else res("ok", n = n, df = min(dfs), est = NA, se = NA, stat = NA, p_one = max(ps), p_two = NA)
    } else res("not_supported", note = k, n = n)
  }, error = function(e) res("error", note = conditionMessage(e), n = n))
  if (identical(out$status, "ok") && !is.finite(out$p_one)) out$p_one <- 1
  out
}

if (sys.nframe() == 0) {
  a <- commandArgs(trailingOnly = TRUE)
  plans <- lapply(readLines(a[1]), fromJSON, simplifyVector = FALSE)
  con <- file(a[2], "w"); cache <- list(); tab <- c()
  for (p in plans) {
    if (is.null(cache[[p$csv]])) cache <- setNames(list(read.csv(p$csv, stringsAsFactors = FALSE)), p$csv)
    r <- run_plan(p, cache[[p$csv]])
    writeLines(toJSON(c(list(plan_id = p$plan_id), r), auto_unbox = TRUE, digits = NA, na = "null"), con)
    tab <- c(tab, r$status)
  }
  close(con)
  cat("plans", length(plans), "| status:", paste(names(table(tab)), table(tab), sep = "=", collapse = " "), "\n")
}
