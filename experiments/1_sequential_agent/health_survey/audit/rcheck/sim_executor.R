# O2: validation of scripts/nh_svy_execute.R run_plan() on synthetic survey data with known (census) parameters.
# Finite population: 15 strata x 20 PSUs x 2,000 persons; PSU random effects; an oversampled group g; selection:
# 2 PSUs per stratum (SRS), persons within PSU at rate 0.06 (g = 1) or 0.02 (g = 0) -> unequal weights, ~1,700 per draw.
# Targets = census coefficients per population SD of x (the executor standardises x by its weighted SD).
# Reports aggregates only: bias, SE ratio (mean SE / empirical SD), 95% CI coverage, one-sided rejection rates.
suppressMessages({library(survey); library(jsonlite)})
A <- "experiments/1_sequential_agent/health_survey/audit"
source(file.path(A, "scripts/nh_svy_execute.R"))
set.seed(20261119)
R <- as.integer(Sys.getenv("SIM_R", "400"))
H <- 15; P <- 20; M <- 2000

make_pop <- function(b1, b1l, bint) {
  h <- rep(1:H, each = P * M); psu <- rep(rep(1:P, each = M), H)
  sh <- rnorm(H)[h]; u <- rnorm(H * P, 0, 0.5)[(h - 1) * P + psu]
  z <- rnorm(length(h)) + 0.5 * sh
  g <- rbinom(length(h), 1, 0.2 + 0.1 * (sh > 0))
  x <- 0.5 * z + 0.3 * g + rnorm(H * P, 0, 0.3)[(h - 1) * P + psu] + rnorm(length(h))
  y <- 1 + b1 * x + bint * x * g + 0.5 * z + 0.4 * g + u + rnorm(length(h), 0, 2)
  yb <- rbinom(length(h), 1, plogis(-1 + b1l * x + 0.3 * z + u))
  data.frame(h, psu, z, g, x, y, yb)
}
census <- function(pop) {
  sx <- sd(pop$x); sxg <- sd(pop$x[pop$g == 1])
  list(slope = coef(lm(y ~ x + z + g, pop))[["x"]] * sx,
       logit = coef(glm(yb ~ x + z + g, binomial(), pop))[["x"]] * sx,
       dom = coef(lm(y ~ x + z, pop[pop$g == 1, ]))[["x"]] * sxg,
       inter = coef(lm(y ~ x * g + z, pop))[["x:g"]] * sx,
       mean = mean(pop$y))
}
draw <- function(pop) {
  keep <- unlist(lapply(1:H, function(hh) sample(1:P, 2)))
  sel <- pop$psu == 0
  for (hh in 1:H) sel <- sel | (pop$h == hh & pop$psu %in% keep[(2 * hh - 1):(2 * hh)])
  s <- pop[sel, ]
  r <- ifelse(s$g == 1, 0.06, 0.02)
  s <- s[runif(nrow(s)) < r, ]
  s$wt_final <- 1 / ((2 / P) * ifelse(s$g == 1, 0.06, 0.02))
  s$SDMVSTRA <- s$h; s$SDMVPSU <- match(s$psu, unique(s$psu))
  s$SDMVPSU <- ave(s$psu, s$h, FUN = function(v) match(v, sort(unique(v))))
  s$dom <- 1; s$x0 <- s$x; s$m <- s$g
  s
}
plans <- list(
  slope = list(kind = "slope", family = "gaussian", x = list("x0"), s = list(1), adjust_num = list("z", "g"), ycol = "y"),
  logit = list(kind = "slope", family = "quasibinomial", x = list("x0"), s = list(1), adjust_num = list("z", "g"), ycol = "yb"),
  dom = list(kind = "slope", family = "gaussian", x = list("x0"), s = list(1), adjust_num = list("z"), ycol = "y", domain = "g"),
  inter = list(kind = "interaction", family = "gaussian", x = list("x0"), s = list(1), h1 = 1, adjust_num = list("z"), ycol = "y"),
  mean = list(kind = "level", family = "gaussian", reference = NA, side = 1, ycol = "y"))
run_scenario <- function(label, b1, b1l, bint) {
  pop <- make_pop(b1, b1l, bint); cen <- census(pop)
  out <- lapply(names(plans), function(k) matrix(NA, R, 4))
  names(out) <- names(plans)
  for (r in 1:R) {
    s <- draw(pop)
    for (k in names(plans)) {
      p <- plans[[k]]; d <- s; d$y <- s[[p$ycol]]
      if (!is.null(p$domain)) d$dom <- as.integer(s[[p$domain]] == 1)
      if (k == "mean") p$reference <- cen$mean
      o <- run_plan(p, d)
      out[[k]][r, ] <- c(o$est, o$se, o$p_one, o$df)
    }
  }
  for (k in names(plans)) {
    tru <- if (k == "mean") 0 else cen[[k]]
    e <- out[[k]][, 1]; se <- out[[k]][, 2]; pv <- out[[k]][, 3]
    q <- qt(0.975, out[[k]][, 4])
    cat(sprintf("%-5s %-6s truth %8.4f | mean est %8.4f | bias %7.4f (rel %6.3f) | SE ratio %5.3f | 95%% CI coverage (design df) %5.3f | one-sided reject@0.025 %5.3f | fails %d\n",
                label, k, tru, mean(e, na.rm = TRUE), mean(e, na.rm = TRUE) - tru,
                ifelse(abs(tru) > 0.05, (mean(e, na.rm = TRUE) - tru) / abs(tru), NA),
                mean(se, na.rm = TRUE) / sd(e, na.rm = TRUE), mean(abs(e - tru) <= q * se, na.rm = TRUE),
                mean(pv < 0.025, na.rm = TRUE), sum(is.na(e))))
  }
}
cat("replicates per scenario:", R, "\n")
run_scenario("ALT", b1 = 0.3, b1l = 0.25, bint = 0.3)
run_scenario("NULL", b1 = 0, b1l = 0, bint = 0)
cat("note: 'mean' truth = 0 is (estimate - census mean); in NULL the slope/logit/dom/inter truths are ~0 by construction\n")
