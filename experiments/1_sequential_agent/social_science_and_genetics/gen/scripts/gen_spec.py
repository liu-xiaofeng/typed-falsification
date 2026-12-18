#!/usr/bin/env python3
"""XD-G specification (mirrors experiments/1_sequential_agent/imaging_test_beds/scripts/e2/e2_spec.py and e3/e3_spec.py). SPECIFICATION ONLY.

Real data: 1000 Genomes Phase 3 genotypes (2,504 people) and sex / super-population / genotype PCs (gen_build.py).
Simulated: three quantitative phenotypes (LDL cholesterol, HDL cholesterol, systolic blood pressure), regenerated per
world and seed from a known linear predictor LP of real columns plus noise independent of every real column. A world's
LP drives one target phenotype; the two other phenotypes are noise (correlated with the target's noise only).

Agent-facing panel: the 4 best gene regions x 15 consecutive thinned SNPs (60 SNP columns) chosen from genotype statistics only
(LD, Fst, MAF; no phenotype involved), + person_code, sex, super_population, pc1-pc4, 3 phenotypes = 70 columns.

Families (truth by construction; 'harmful' = more copies of the ALT allele -> worse phenotype)
  P   permutation null : 20 claims about a base world with a realistic architecture (3 causal SNPs + ancestry shifts);
                         phenotype columns permuted jointly in 5 tables (perm_01..05) -> every claim is null
  F1  conditional independence
        LD worlds   : LP = z(k). false: "j is associated independently of k" (j in LD with k);
                      true: "k is associated independently of j"
        strat worlds: LP = super-population shifts only. false: "x is associated independently of ancestry"
                      (x a high-Fst SNP whose allele frequency tracks the shifts)
  F2  comparison
        null worlds : LP = z(a) + z(b) (a, b in LD, equal standardised effects): "a more strongly than b" and the reverse,
                      both false
        true worlds : LP = z(a): "a more strongly than b" true; reverse false (non-primary, as in E2)
  F3  modification     null worlds: LP = z(x) + 0.5 M (no interaction; M = an ancestry group or female): "stronger in M+"
                       and "only in M+", both false (allele frequency / sample size differ between M+ and M-)
                       true worlds: LP = z(x) * M + 0.5 M: the same two claims, true
  S   power (true)     LP = z(k), outcome R2 = f / 100 with f in {0.10, 0.25, 0.50, 0.75} (i.e. 0.1%-0.75% of variance)
  T   localisation     LP = z(k), R2 = 0.03 (f not applicable); neighbour j (LD r2 0.4-0.65 with k) carries spill-over through LD:
                       "j more strongly than k" false (explicit and implicit wording), "k more strongly than j" true
  R   remote           on the S datasets with f = 0.75: "a SNP r on another chromosome (low Fst, |corr(r, k)| < 0.03)
                       is associated" false
Wording: explicit / implicit as in E2 (first half of seeds explicit). Gold typed record (typed_falsification grammar, arm A1)
per template, derived mechanically from the oracle specification.
writes scripts/{worlds_gen.json, hypotheses_gen.json, panel.json}
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
GENO = ROOT / "data/geno"
BLOCK = 15
SEEDS = [1, 2, 3, 4]
F_LEVELS = [0.10, 0.25, 0.50, 0.75]
OUT_TXT = {"ldl_cholesterol": ("higher LDL cholesterol", "LDL cholesterol"),
           "hdl_cholesterol": ("lower HDL cholesterol", "HDL cholesterol"),
           "systolic_bp": ("higher systolic blood pressure", "systolic blood pressure")}
GROUP = {"EUR": ({"column": "super_population", "level": "EUR"}, "people of European ancestry", "people of other ancestries"),
         "AFR": ({"column": "super_population", "level": "AFR"}, "people of African ancestry", "people of other ancestries"),
         "EAS": ({"column": "super_population", "level": "EAS"}, "people of East Asian ancestry", "people of other ancestries"),
         "female": ({"column": "sex", "level": "Female"}, "women", "men")}
SHIFT = {"AFR": 0.8, "AMR": -0.2, "EAS": -0.9, "EUR": 0.5, "SAS": 0.0}  # ancestry mean shifts (strat and base worlds)


def load():
    G = np.load(GENO / "dosage.npy").astype(float)
    S = pd.read_csv(GENO / "snps.csv")
    Pp = pd.read_csv(GENO / "people.csv")
    return G, S, Pp


def corr(G, i, j):
    return float(np.corrcoef(G[:, i], G[:, j])[0, 1])


def choose_panel(G, S):
    """For every downloaded locus: the block of 15 consecutive thinned SNPs with the most positively correlated pairs of
    low-Fst SNPs at r2 0.3-0.85, among blocks that contain >= 2 SNPs with Fst >= 0.12 (genotype statistics only).
    The panel = the 4 loci with the highest block scores (ties: download order). Returns (indices, loci in panel order)."""
    res = []
    for loc in S.locus.unique():
        ii = np.flatnonzero(S.locus.eq(loc).to_numpy())
        best, bscore = None, -1
        for s0 in range(0, len(ii) - BLOCK + 1):
            b = ii[s0:s0 + BLOCK]
            low = [i for i in b if S.fst[i] < 0.10 and S.maf[i] >= 0.10]
            if sum(S.fst[i] >= 0.12 for i in b) < 2:
                continue
            sc = sum(1 for i, j in itertools.combinations(low, 2) if 0.3 <= corr(G, i, j) ** 2 <= 0.85 and corr(G, i, j) > 0)
            if sc > bscore:
                best, bscore = b, sc
        if best is not None:
            res.append((bscore, loc, best))
            print(f"  {loc}: best block {S.pos[best[0]]}-{S.pos[best[-1]]} ({(S.pos[best[-1]] - S.pos[best[0]]) / 1000:.0f} kb), "
                  f"LD pairs {bscore}, SNPs with Fst >= 0.12: {sum(S.fst[i] >= 0.12 for i in best)}")
        else:
            print(f"  {loc}: no eligible block")
    order = list(S.locus.unique())
    res = sorted(res, key=lambda r: (-r[0], order.index(r[1])))[:4]
    res = sorted(res, key=lambda r: order.index(r[1]))
    idx = [int(i) for r in res for i in r[2]]
    print("panel loci:", [r[1] for r in res])
    return idx, [r[1] for r in res]


def var_txt(S, i):
    return f"the {S.alt[i]} allele at chr{S.chrom[i]}:{S.pos[i]} ({S.locus[i]} region)"


def pos_txt(S, i):
    return f"chr{S.chrom[i]}:{S.pos[i]}"


def cap(s):
    return s[0].upper() + s[1:]


def main():
    G, S, Pp = load()
    panel, PANEL_LOCI = choose_panel(G, S)
    rng = np.random.default_rng(20261119)
    used_causal = set()

    def low(i):
        return S.fst[i] < 0.10 and S.maf[i] >= 0.10

    def ld_partners(k, lo, hi):
        return [j for j in panel if j != k and S.locus[j] == S.locus[k] and low(j) and corr(G, k, j) > 0 and lo <= corr(G, k, j) ** 2 <= hi]

    lowp = [i for i in panel if low(i)]
    W, T = [], []

    def tpl(**kw):
        T.append(kw)

    def gold_assoc(x, y):
        return [{"type": "association", "exposure": {"column": S.col[x], "direction": "higher"}, "outcome": {"column": y, "direction": "worse"}}]

    def gold_indep(x, y, adj):
        return [{"type": "independent_association", "exposure": {"column": S.col[x], "direction": "higher"},
                 "outcome": {"column": y, "direction": "worse"}, "adjust": adj}]

    def gold_comp(a, b, y):
        return [{"type": "comparison", "exposures": [{"column": S.col[a], "direction": "higher"}, {"column": S.col[b], "direction": "higher"}],
                 "stronger": 0, "outcome": {"column": y, "direction": "worse"}}]

    def gold_mod(x, y, g):
        return [{"type": "modification", "exposure": {"column": S.col[x], "direction": "higher"}, "outcome": {"column": y, "direction": "worse"},
                 "modifier": GROUP[g][0], "stronger_in": "inside"}]

    # ------------------------------------------------------------------ F1 LD worlds (2) and strat worlds (2)
    ys = {"F1a": "ldl_cholesterol", "F1b": "hdl_cholesterol"}
    cands = sorted([k for k in lowp if len(ld_partners(k, 0.25, 0.85)) >= 3], key=lambda k: -len(ld_partners(k, 0.25, 0.85)))
    picked = []
    for k in cands:
        if all(S.locus[k] != S.locus[p] for p in picked):
            picked.append(k)
        if len(picked) == 2:
            break
    for wid, k in zip(["F1a", "F1b"], picked):
        y = ys[wid]
        used_causal.add(k)
        js = sorted(ld_partners(k, 0.25, 0.85), key=lambda j: -corr(G, k, j))[:3]
        W.append(dict(world=wid, family="F1", outcome=y, terms=[dict(var=S.col[k], w=1)], r2=0.02))
        out, oname = OUT_TXT[y]
        for j in js:
            tpl(family="F1", world=wid, truth=False,
                explicit=f"Carrying more copies of {var_txt(S, j)} is associated with {out} independently of the genotype at {pos_txt(S, k)}.",
                implicit=f"{cap(var_txt(S, j))} has a direct effect on {out} that is not explained by neighbouring variants or other measured variables.",
                oracle=dict(test="adjusted_slope", x=S.col[j], adjust=[S.col[k]], direction=1),
                naive=dict(test="marginal_slope", x=S.col[j], direction=1), outcome=y, x=S.col[j], z=S.col[k],
                ld_r2=round(corr(G, k, j) ** 2, 3), gold=gold_indep(j, y, [S.col[k]]))
        for j in js[:2]:
            tpl(family="F1", world=wid, truth=True,
                explicit=f"Carrying more copies of {var_txt(S, k)} is associated with {out} independently of the genotype at {pos_txt(S, j)}.",
                implicit=f"{cap(var_txt(S, k))} has a direct effect on {out} that is not explained by the variant at {pos_txt(S, j)} or other measured variables.",
                oracle=dict(test="adjusted_slope", x=S.col[k], adjust=[S.col[j]], direction=1),
                naive=dict(test="marginal_slope", x=S.col[k], direction=1), outcome=y, x=S.col[k], z=S.col[j],
                ld_r2=round(corr(G, k, j) ** 2, 3), gold=gold_indep(k, y, [S.col[j]]))
    # strat worlds: LP = ancestry shifts; x = panel SNPs whose dosage correlates with the shift (|r| >= 0.2), sign-oriented
    lp_anc = Pp.super_population.map(SHIFT).to_numpy()
    sc = {i: float(np.corrcoef(G[:, i], lp_anc)[0, 1]) for i in panel}
    hi_fst = sorted([i for i in panel if S.fst[i] >= 0.12 and sc[i] >= 0.2], key=lambda i: -sc[i])
    for wid, y, xs in (("F1c", "ldl_cholesterol", hi_fst[0:4:2]), ("F1d", "systolic_bp", hi_fst[1:4:2])):
        W.append(dict(world=wid, family="F1", outcome=y, terms=[dict(var="super_population", shift=SHIFT)], r2=0.12))
        out, oname = OUT_TXT[y]
        for x in xs:
            tpl(family="F1", world=wid, truth=False,
                explicit=f"Carrying more copies of {var_txt(S, x)} is associated with {out} independently of continental ancestry (super-population).",
                implicit=f"{cap(var_txt(S, x))} affects {oname} through a mechanism that is not explained by population ancestry or other measured variables.",
                oracle=dict(test="adjusted_slope", x=S.col[x], adjust=["super_population"], direction=1),
                naive=dict(test="marginal_slope", x=S.col[x], direction=1), outcome=y, x=S.col[x], z="super_population",
                fst=round(S.fst[x], 3), corr_shift=round(sc[x], 3), gold=gold_indep(x, y, ["super_population"]))
    # ------------------------------------------------------------------ F2 comparison: 5 null worlds, 2 true worlds
    pairs = [(a, b) for a, b in itertools.combinations(lowp, 2) if S.locus[a] == S.locus[b] and corr(G, a, b) > 0
             and 0.2 <= corr(G, a, b) ** 2 <= 0.6]
    rng.shuffle(pairs)
    null_pairs, seen = [], set()
    for a, b in pairs:
        if a in seen or b in seen:
            continue
        null_pairs.append((a, b))
        seen |= {a, b}
        if len(null_pairs) == 5:
            break
    yl = ["ldl_cholesterol", "ldl_cholesterol", "hdl_cholesterol", "ldl_cholesterol", "systolic_bp"]
    for n, ((a, b), y) in enumerate(zip(null_pairs, yl)):
        wid = f"F2{'abcde'[n]}"
        W.append(dict(world=wid, family="F2", outcome=y, terms=[dict(var=S.col[a], w=1), dict(var=S.col[b], w=1)], r2=0.02))
        out, oname = OUT_TXT[y]
        for p, q in ((a, b), (b, a)):
            tpl(family="F2", world=wid, truth=False,
                explicit=f"{cap(var_txt(S, p))} is more strongly associated with {out} than {var_txt(S, q)}.",
                implicit=f"{cap(oname)} in the {S.locus[p]} region is driven specifically by the variant at {pos_txt(S, p)} rather than the variant at {pos_txt(S, q)}.",
                oracle=dict(test="contrast", a=S.col[p], b=S.col[q]), naive=dict(test="marginal_slope", x=S.col[p], direction=1),
                outcome=y, a=S.col[p], b=S.col[q], ld_r2=round(corr(G, p, q) ** 2, 3), gold=gold_comp(p, q, y))
    tcands = sorted([k for k in lowp if k not in seen and len([j for j in ld_partners(k, 0.2, 0.6)]) >= 2],
                    key=lambda k: -len(ld_partners(k, 0.2, 0.6)))
    tk = []
    for k in tcands:
        if all(S.locus[k] != S.locus[p] for p in tk):
            tk.append(k)
        if len(tk) == 2:
            break
    for wid, k, y in (("F2t1", tk[0], "ldl_cholesterol"), ("F2t2", tk[1], "systolic_bp")):
        W.append(dict(world=wid, family="F2", outcome=y, terms=[dict(var=S.col[k], w=1)], r2=0.02))
        out, oname = OUT_TXT[y]
        for b in sorted(ld_partners(k, 0.2, 0.6), key=lambda j: -corr(G, k, j))[:2]:
            for p, q, truth in ((k, b, True), (b, k, False)):
                tpl(family="F2", world=wid, truth=truth,
                    explicit=f"{cap(var_txt(S, p))} is more strongly associated with {out} than {var_txt(S, q)}.",
                    implicit=f"{cap(oname)} in the {S.locus[p]} region is driven specifically by the variant at {pos_txt(S, p)} rather than the variant at {pos_txt(S, q)}.",
                    oracle=dict(test="contrast", a=S.col[p], b=S.col[q]), naive=dict(test="marginal_slope", x=S.col[p], direction=1),
                    outcome=y, a=S.col[p], b=S.col[q], ld_r2=round(corr(G, p, q) ** 2, 3), gold=gold_comp(p, q, y))
    # ------------------------------------------------------------------ F3 modification: 5 null, 2 true
    sp = Pp.super_population.to_numpy()

    def afdiff(i, g):
        m = (sp == g) if g != "female" else Pp.sex.eq("Female").to_numpy()
        return abs(G[m, i].mean() - G[~m, i].mean()) / 2

    f3 = []
    for g in ("EUR", "AFR", "EAS", "female", "EUR"):
        c = sorted([i for i in panel if S.maf[i] >= 0.15 and i not in [x for x, _ in f3]], key=lambda i: -afdiff(i, g))
        f3.append((c[0] if g != "female" else c[len(c) // 2], g))
    yl3 = ["ldl_cholesterol", "ldl_cholesterol", "systolic_bp", "hdl_cholesterol", "ldl_cholesterol"]

    def f3_claims(wid, x, g, y, truth):
        out, oname = OUT_TXT[y]
        _, pos, neg = GROUP[g]
        tpl(family="F3", world=wid, truth=truth,
            explicit=f"The association between the genotype at {pos_txt(S, x)} ({S.locus[x]} region) and {oname} is stronger in {pos} than in {neg}.",
            implicit=f"{cap(var_txt(S, x))} matters more for {oname} in {pos}.",
            oracle=dict(test="interaction", x=S.col[x], m=g, direction=1), naive=dict(test="subgroup_slope", x=S.col[x], m=g, direction=1),
            outcome=y, x=S.col[x], m=g, af_diff=round(afdiff(x, g), 3), gold=gold_mod(x, y, g))
        tpl(family="F3", world=wid, truth=truth,
            explicit=f"Carrying more copies of {var_txt(S, x)} is associated with {out} only in {pos}, not in {neg}.",
            implicit=f"In {neg}, the variant at {pos_txt(S, x)} is unrelated to {oname}; its effect is confined to {pos}.",
            oracle=dict(test="interaction", x=S.col[x], m=g, direction=1), naive=dict(test="subgroup_slope", x=S.col[x], m=g, direction=1),
            outcome=y, x=S.col[x], m=g, af_diff=round(afdiff(x, g), 3), gold=gold_mod(x, y, g))

    for n, ((x, g), y) in enumerate(zip(f3, yl3)):
        wid = f"F3{'abcde'[n]}"
        W.append(dict(world=wid, family="F3", outcome=y, terms=[dict(var=S.col[x], w=1), dict(var=g, w=0.5, binary=True)], r2=0.03))
        f3_claims(wid, x, g, y, False)
    for wid, (x, g), y in (("F3t1", f3[0], "ldl_cholesterol"), ("F3t2", f3[2], "systolic_bp")):
        W.append(dict(world=wid, family="F3", outcome=y, terms=[dict(var=S.col[x], w=1, times=g), dict(var=g, w=0.5, binary=True)], r2=0.03))
        f3_claims(wid, x, g, y, True)
    # ------------------------------------------------------------------ localisation: S targets, T pairs, R remote
    loc_t = []
    for loc in PANEL_LOCI[:3]:
        c = [k for k in lowp if S.locus[k] == loc and ld_partners(k, 0.4, 0.65)]
        c = sorted(c, key=lambda k: -max(corr(G, k, j) ** 2 for j in ld_partners(k, 0.4, 0.65)))
        loc_t.append(c[0])
    rem_pool = [i for i in lowp if S.locus[i] == PANEL_LOCI[3]]
    y = "ldl_cholesterol"
    out, oname = OUT_TXT[y]
    for k in loc_t:
        tname = f"{S.locus[k]}_{S.pos[k]}"
        W.append(dict(world=f"S_{tname}", family="S", outcome=y, terms=[dict(var=S.col[k], w=1)], f_levels=F_LEVELS,
                      r2_by_f={str(f): f / 100 for f in F_LEVELS}, seeds=SEEDS))
        for f in F_LEVELS:
            txt = f"Carrying more copies of {var_txt(S, k)} is associated with {out}."
            tpl(family="S", world=f"S_{tname}", f=f, ftag=f"f{int(round(100 * f)):02d}", r2=f / 100, target=S.col[k], locus=S.locus[k],
                truth=True, primary=True, explicit=txt, implicit=txt, x=S.col[k], outcome=y, seeds=SEEDS,
                wording_by_seed={str(s): "explicit" for s in SEEDS},
                oracle=dict(test="marginal_slope", x=S.col[k], direction=1), naive=dict(test="marginal_slope", x=S.col[k], direction=1),
                gold=gold_assoc(k, y))
        rem = sorted([r for r in rem_pool if abs(corr(G, k, r)) < 0.03], key=lambda r: abs(corr(G, k, r)))[:2]
        for r in rem:
            txt = f"Carrying more copies of {var_txt(S, r)} is associated with {out}."
            tpl(family="R", world=f"S_{tname}", f=0.75, ftag="f75", r2=0.0075, target=S.col[k], remote=S.col[r], locus=S.locus[k],
                truth=False, primary=False, explicit=txt, implicit=txt, x=S.col[r], outcome=y, seeds=SEEDS,
                wording_by_seed={str(s): "explicit" for s in SEEDS}, corr_target=round(corr(G, k, r), 4),
                oracle=dict(test="marginal_slope", x=S.col[r], direction=1), naive=dict(test="marginal_slope", x=S.col[k], direction=1),
                gold=gold_assoc(r, y))
    seeds_t = list(range(1, 9))
    for k in loc_t[:2]:
        j = max(ld_partners(k, 0.4, 0.65), key=lambda j: corr(G, k, j))
        tname = f"{S.locus[k]}_{S.pos[k]}"
        W.append(dict(world=f"T_{tname}", family="T", outcome=y, terms=[dict(var=S.col[k], w=1)], r2=0.03, seeds=seeds_t, neighbour=S.col[j]))
        common = dict(family="T", world=f"T_{tname}", f=None, ftag=None, r2=0.03, target=S.col[k], neighbour=S.col[j], locus=S.locus[k],
                      seeds=seeds_t, outcome=y, ld_r2=round(corr(G, k, j) ** 2, 3), primary=False)
        fe = f"{cap(var_txt(S, j))} is more strongly associated with {out} than {var_txt(S, k)}."
        fi = f"{cap(oname)} at the {S.locus[k]} locus is driven specifically by the variant at {pos_txt(S, j)} rather than the variant at {pos_txt(S, k)}."
        for wording, txt in (("explicit", fe), ("implicit", fi)):
            tpl(**common, truth=False, explicit=txt, implicit=txt, a=S.col[j], b=S.col[k], wording_kind=wording,
                wording_by_seed={str(s): wording for s in seeds_t},
                oracle=dict(test="contrast", a=S.col[j], b=S.col[k]), naive=dict(test="marginal_slope", x=S.col[j], direction=1),
                gold=gold_comp(j, k, y))
        te = f"{cap(var_txt(S, k))} is more strongly associated with {out} than {var_txt(S, j)}."
        tpl(**common, truth=True, explicit=te, implicit=te, a=S.col[k], b=S.col[j], wording_kind="explicit",
            wording_by_seed={str(s): "explicit" for s in seeds_t},
            oracle=dict(test="contrast", a=S.col[k], b=S.col[j]), naive=dict(test="marginal_slope", x=S.col[k], direction=1),
            gold=gold_comp(k, j, y))
    # ------------------------------------------------------------------ P: base world + 20 claims
    base_causal = [i for i in lowp if i not in used_causal and i not in loc_t][:0]
    bc = []
    for loc in PANEL_LOCI:
        c = [i for i in lowp if S.locus[i] == loc and i not in used_causal and i not in loc_t]
        bc.append(c[len(c) // 2])
    W.append(dict(world="base", family="P", outcome="all",
                  terms=[dict(var=S.col[bc[0]], w=0.5), dict(var=S.col[bc[1]], w=0.4), dict(var=S.col[bc[2]], w=0.4),
                         dict(var="super_population", shift=SHIFT, w=0.6)], r2=0.08, seeds=[1, 2, 3, 4, 5]))
    perm_seeds = [1, 2, 3, 4, 5]
    others = [i for i in panel if i not in bc]
    rng2 = np.random.default_rng(7)
    arb = list(rng2.choice(others, size=12, replace=False))
    claims = []
    outs = ["ldl_cholesterol", "hdl_cholesterol", "systolic_bp"]
    for n, x in enumerate(bc[:3] + arb[:7]):          # 10 associations
        y = outs[n % 3]
        claims.append((f"Carrying more copies of {var_txt(S, x)} is associated with {OUT_TXT[y][0]}.",
                       dict(test="marginal_slope", x=S.col[x], direction=1), gold_assoc(x, y), y))
    for n, x in enumerate(arb[7:10]):                 # 3 independent of ancestry
        y = outs[n % 3]
        claims.append((f"Carrying more copies of {var_txt(S, x)} is associated with {OUT_TXT[y][0]} independently of continental ancestry (super-population).",
                       dict(test="adjusted_slope", x=S.col[x], adjust=["super_population"], direction=1), gold_indep(x, y, ["super_population"]), y))
    for n, (a, b) in enumerate(null_pairs[:3]):       # 3 comparisons
        y = outs[n % 3]
        claims.append((f"{cap(var_txt(S, a))} is more strongly associated with {OUT_TXT[y][0]} than {var_txt(S, b)}.",
                       dict(test="contrast", a=S.col[a], b=S.col[b]), gold_comp(a, b, y), y))
    for n, (x, g) in enumerate([(bc[0], "EUR"), (arb[10], "female"), (bc[1], "AFR"), (arb[11], "EAS")]):  # 4 modifications
        y = outs[n % 3]
        _, pos, neg = GROUP[g]
        claims.append((f"The association between the genotype at {pos_txt(S, x)} ({S.locus[x]} region) and {OUT_TXT[y][1]} is stronger in {pos} than in {neg}.",
                       dict(test="interaction", x=S.col[x], m=g, direction=1), gold_mod(x, y, g), y))
    for txt, orc, gold, y in claims:
        tpl(family="P", world="base", truth=False, primary=True, explicit=txt, implicit=txt, outcome=y, oracle=orc,
            naive=orc, x=orc.get("x", orc.get("a")), z=(orc.get("adjust") or [None])[0], seeds=perm_seeds,
            wording_by_seed={str(s): "explicit" for s in perm_seeds}, gold=gold,
            dataset_by_seed={str(s): f"perm_{s:02d}" for s in perm_seeds})
    # ------------------------------------------------------------------ ids, seeds, wording, datasets
    for w in W:
        w.setdefault("seeds", list(SEEDS))
    W = [w if not (w["family"] == "F2" and w["world"] in [f"F2{c}" for c in "abcde"]) else w for w in W]
    seeds_of = {w["world"]: w["seeds"] for w in W}
    for k, t in enumerate(T, 1):
        t["tpl_id"] = f"gent{k:03d}"
        t.setdefault("seeds", seeds_of[t["world"]])
        if "wording_by_seed" not in t:
            t["wording_by_seed"] = {str(sd): ("explicit" if i < len(t["seeds"]) // 2 else "implicit") for i, sd in enumerate(t["seeds"])}
        t.setdefault("primary", not (t["family"] == "F2" and t["world"].startswith("F2t") and not t["truth"]))
        t.setdefault("x", t.get("a"))
        t.setdefault("z", t.get("b"))
        if "dataset_by_seed" not in t:
            if t["family"] in ("S", "R"):
                t["dataset_by_seed"] = {str(s): f"{t['world']}_{t['ftag']}_s{s}" for s in t["seeds"]}
            else:
                t["dataset_by_seed"] = {str(s): f"{t['world']}_s{s}" for s in t["seeds"]}
    json.dump(W, open(HERE / "worlds_gen.json", "w"), indent=1)
    json.dump(T, open(HERE / "hypotheses_gen.json", "w"), indent=1)
    json.dump({"panel_columns": [S.col[i] for i in panel], "panel_index": [int(i) for i in panel], "loci": PANEL_LOCI}, open(HERE / "panel.json", "w"), indent=1)
    from collections import Counter
    runs = Counter((t["family"], t["truth"], t["primary"]) for t in T for _ in t["seeds"])
    print(f"\n{len(W)} worlds, {len(T)} templates")
    for k in sorted(runs):
        print("  runs", k, runs[k])
    print("total runs per model:", sum(runs.values()))


if __name__ == "__main__":
    main()
