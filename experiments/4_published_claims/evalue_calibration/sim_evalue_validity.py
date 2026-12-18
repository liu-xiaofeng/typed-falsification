"""When is POPPER-style e-value aggregation valid on a single static imaging dataset?

Global null: an image phenotype X is independent of outcome Y (n people). Each 'falsification
experiment' tests corr(X, Y) in some subgroup / variant; p -> e via the calibrator e = k p^(k-1)
(k = 0.5); evidence is the running product, reject when it reaches 1/alpha (alpha = 0.1), at most
K = 8 experiments, optional stopping.  Schemes:
  S1 same data, 8 fixed overlapping subgroups (70% of people each)
  S2 same data, 8 correlated outcome variants (Y_j = Y + 0.5 eps_j), all people
  S3 same data, ADAPTIVE: each step tests the not-yet-used subgroup (pool of 20, 50% each) with the
     smallest p on the same data  -- mimics an agent following the signal
  S4 disjoint chunks: step j uses chunk j only (n/8 people), fixed test
  S5 disjoint chunks + ADAPTIVE: subgroup chosen on earlier chunks, tested on the fresh chunk
  S6 same data, fixed 8 subgroups, MEAN of e-values at K = 8 (valid under any dependence, no optional stopping)
  S7 explore on half A (pick best of pool + 'everyone'), ONE classical test on half B
  S8 disjoint chunks + plug-in likelihood-ratio e-value: e_j = exp(-t^2/2) cosh(t z_j), t estimated on
     earlier chunks (predictable), z_j the Fisher-z statistic on chunk j (exact e-value under the null)
Writes figures/fig_evalue_validity.png and figures/evalue_validity.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
import matplotlib.pyplot as plt

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "shared/paths.py").exists()) / "shared"))  # path map
from paths import resolve, resolve_str  # noqa: E402
import vizstyle as vs

OUT = resolve("figures")
N, K, ALPHA, KAPPA, NSIM, POOL = 2000, 8, 0.1, 0.5, 4000, 20
rng = np.random.default_rng(20261108)


def pval(x, y, w):
    """two-sided p for Pearson r within mask w (rows = sims). Fisher z approximation."""
    n = w.sum(1)
    xm = (x * w).sum(1, keepdims=True) / n[:, None]
    ym = (y * w).sum(1, keepdims=True) / n[:, None]
    xc, yc = (x - xm) * w, (y - ym) * w
    r = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
    z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(n - 3)
    return 2 * norm.sf(np.abs(z))


def e_of(p):
    return KAPPA * p ** (KAPPA - 1)


def run(rho, nsim=NSIM):
    x = rng.standard_normal((nsim, N))
    y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal((nsim, N))
    res = {}
    # S1 fixed overlapping subgroups
    E = np.ones(nsim); rej = np.zeros(nsim, bool)
    subs = [rng.random((nsim, N)) < 0.7 for _ in range(K)]
    for j in range(K):
        E *= e_of(pval(x, y, subs[j])); rej |= E >= 1 / ALPHA
    res["S1 same data · fixed overlapping subgroups"] = rej
    # S6 mean of e-values, fixed K
    Em = np.mean([e_of(pval(x, y, subs[j])) for j in range(K)], axis=0)
    res["S6 same data · fixed subgroups · e-mean"] = Em >= 1 / ALPHA
    # S2 correlated outcome variants
    E = np.ones(nsim); rej = np.zeros(nsim, bool); allw = np.ones((nsim, N), bool)
    for j in range(K):
        yj = y + 0.5 * rng.standard_normal((nsim, N))
        E *= e_of(pval(x, yj, allw)); rej |= E >= 1 / ALPHA
    res["S2 same data · correlated outcome variants"] = rej
    # S3 adaptive on same data
    pool = [rng.random((nsim, N)) < 0.5 for _ in range(POOL)]
    P = np.stack([pval(x, y, w) for w in pool], 1)  # nsim x POOL
    order = np.argsort(P, 1)
    E = np.ones(nsim); rej = np.zeros(nsim, bool)
    for j in range(K):
        pj = P[np.arange(nsim), order[:, j]]
        E *= e_of(pj); rej |= E >= 1 / ALPHA
    res["S3 same data · ADAPTIVE (follow the signal)"] = rej
    # S4 disjoint chunks, fixed
    chunk = rng.permuted(np.tile(np.arange(K), N // K), axis=0) if False else None
    lab = np.stack([rng.permutation(np.repeat(np.arange(K), N // K)) for _ in range(nsim)])
    E = np.ones(nsim); rej = np.zeros(nsim, bool)
    for j in range(K):
        E *= e_of(pval(x, y, lab == j)); rej |= E >= 1 / ALPHA
    res["S4 disjoint chunks · fixed test"] = rej
    # S5 disjoint chunks, adaptive: choose subgroup with smallest p on chunks < j, test on chunk j
    E = np.ones(nsim); rej = np.zeros(nsim, bool)
    for j in range(K):
        cur = lab == j
        if j == 0:
            choice = np.zeros(nsim, int)
        else:
            past = lab < j
            Pp = np.stack([pval(x, y, w & past) for w in pool], 1)
            choice = Pp.argmin(1)
        w = np.stack([pool[c][i] for i, c in enumerate(choice)]) & cur
        E *= e_of(pval(x, y, w)); rej |= E >= 1 / ALPHA
    res["S5 disjoint chunks · ADAPTIVE (choose on past)"] = rej
    # S7 explore half / confirm half
    half = rng.random((nsim, N)) < 0.5
    cand = pool + [np.ones((nsim, N), bool)]
    Pa = np.stack([pval(x, y, w & half) for w in cand], 1)
    ch = Pa.argmin(1)
    wb = np.stack([cand[c][i] for i, c in enumerate(ch)]) & ~half
    res["S7 explore half A · one confirmatory test on half B"] = pval(x, y, wb) < ALPHA
    # S8 disjoint chunks, plug-in LR e-values (two-sided mixture), optional stopping
    E = np.ones(nsim); rej = np.zeros(nsim, bool); zs = []
    for j in range(K):
        w = lab == j
        n = w.sum(1)
        xm = (x * w).sum(1, keepdims=True) / n[:, None]; ym = (y * w).sum(1, keepdims=True) / n[:, None]
        xc, yc = (x - xm) * w, (y - ym) * w
        r = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
        z = np.arctanh(r) * np.sqrt(n - 3)
        t = np.full(nsim, 1.0) if j == 0 else np.clip(np.abs(np.mean(zs, 0)), 0.5, 3.0)
        E *= np.exp(-t ** 2 / 2) * np.cosh(t * z); rej |= E >= 1 / ALPHA
        zs.append(z)
    res["S8 disjoint chunks · plug-in LR e-value"] = rej
    # S9 directional hypothesis (X positively associated with Y): one-sided plug-in LR e-value
    E = np.ones(nsim); rej = np.zeros(nsim, bool); zs = []
    for j in range(K):
        w = lab == j
        n = w.sum(1)
        xm = (x * w).sum(1, keepdims=True) / n[:, None]; ym = (y * w).sum(1, keepdims=True) / n[:, None]
        xc, yc = (x - xm) * w, (y - ym) * w
        r = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
        z = np.arctanh(r) * np.sqrt(n - 3)
        t = np.full(nsim, 0.8) if j == 0 else np.clip(np.mean(zs, 0), 0.3, 3.0)
        E *= np.exp(t * z - t ** 2 / 2); rej |= E >= 1 / ALPHA
        zs.append(z)
    res["S9 disjoint chunks · one-sided plug-in LR (directional H)"] = rej
    zall = np.arctanh(np.clip(((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).sum(1) /
                              np.sqrt(((x - x.mean(1, keepdims=True)) ** 2).sum(1) * ((y - y.mean(1, keepdims=True)) ** 2).sum(1)),
                              -0.999999, 0.999999)) * np.sqrt(N - 3)
    res["ref one-sided pre-specified test, all data"] = norm.sf(zall) < ALPHA
    # reference: one pre-specified test on all data, p < alpha
    res["ref single pre-specified test, all data"] = pval(x, y, allw) < ALPHA
    return res


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

rows = []
for rho in (0.0, 0.03, 0.05, 0.08):
    for name, rej in run(rho).items():
        k = int(rej.sum()); lo, hi = wilson(k, len(rej))
        rows.append(dict(rho=rho, scheme=name, rate=k / len(rej), lo=lo, hi=hi))
        print(f"rho={rho:.2f}  {name:48s} {k/len(rej):.3f} [{lo:.3f}, {hi:.3f}]")
df = pd.DataFrame(rows)
df.to_csv(OUT / "evalue_validity.csv", index=False)

vs.apply()
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.55))
ax = axes[0]
d0 = df[df.rho == 0].iloc[::-1].reset_index(drop=True)
GUAR = ("S4", "S5", "S6", "S7", "S8", "S9")
cols = []
for _, r in d0.iterrows():
    if r.scheme.startswith("ref"):
        cols.append(vs.MUTED)
    elif r.scheme[:2] in GUAR:
        cols.append(vs.CAT[2])
    elif r.lo > ALPHA:
        cols.append(vs.CAT[7])
    else:
        cols.append(vs.CAT[3])
yy = np.arange(len(d0))
ax.barh(yy, d0.rate, color=cols, height=0.62)
ax.errorbar(d0.rate, yy, xerr=[d0.rate - d0.lo, d0.hi - d0.rate], fmt="none", ecolor=vs.INK, lw=1, capsize=2.5)
ax.axvline(ALPHA, color=vs.INK, lw=1.2, ls="--")
ax.text(ALPHA + 0.004, len(d0) - 0.45, "α = 0.1", fontsize=8.5, color=vs.INK)
ax.set_yticks(yy, d0.scheme)
ax.set_xlabel("Type-I error under the global null (4,000 simulations, 95% Wilson CI)")
ax.set_title("a  Same-data reuse breaks the e-value guarantee", loc="left")
for v, hi, yv in zip(d0.rate, d0.hi, yy):
    ax.text(hi + 0.006, yv, f"{v:.3f}", va="center", fontsize=8, color=vs.INK2)
ax.set_xlim(0, max(0.2, d0.hi.max() + 0.05))
for k, (c, t) in enumerate([(vs.CAT[7], "inflated (CI above α)"), (vs.CAT[3], "no guarantee, not detectably inflated"),
                            (vs.CAT[2], "valid by construction"), (vs.MUTED, "classical reference")]):
    ax.text(0.40 if k < 2 else 0.40, 0.30 - 0.065 * k, "■ " + t, transform=ax.transAxes, fontsize=8.2, color=vs.INK2)
    ax.text(0.40, 0.30 - 0.065 * k, "■", transform=ax.transAxes, fontsize=8.2, color=c)
ax = axes[1]
valid = [("ref single pre-specified test, all data", "two-sided test on all data (no adaptivity)", vs.MUTED, "--"),
         ("ref one-sided pre-specified test, all data", "one-sided test on all data (no adaptivity)", vs.INK2, ":"),
         ("S9 disjoint chunks · one-sided plug-in LR (directional H)", "S9 chunks · one-sided plug-in LR e-value", vs.CAT[0], "-"),
         ("S7 explore half A · one confirmatory test on half B", "S7 explore half / confirm half", vs.CAT[1], "-"),
         ("S4 disjoint chunks · fixed test", "S4 chunks · calibrated p→e (POPPER-style)", vs.CAT[2], "-")]
for s_, lab, col, ls in valid:
    g = df[(df.scheme == s_) & (df.rho > 0)]
    ax.plot(g.rho, g.rate, marker="o", ms=7, color=col, label=lab, ls=ls)
ax.set_xlabel("true correlation between phenotype and outcome (n = 2,000)")
ax.set_ylabel("power (rejection rate)")
ax.set_ylim(0, 1.02); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_xticks([0.03, 0.05, 0.08])
ax.set_title("b  The price of validity", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)
fig.savefig(OUT / "fig_evalue_validity.png")
print("saved")
