#!/usr/bin/env python3
"""E3 specification (re-scoped 2026-11-10, user-approved): image spike-in benchmark.

A latent signal u_i ~ N(0, 1), independent of everything real, is planted as a uniform SUVR increment
delta_i = kappa * sd_k * u_i inside person i's own target-region mask k, blurred by a Gaussian PSF (FWHM 6 mm), and
read out in every agent-facing regional column R as delta_i * s_i(k -> R) (linear smoothing; s from e3_spillover.py).
All outcome columns are regenerated from u only (the E2 generator, LP = z(u)); real imaging is otherwise unchanged.

  tissue-level effect f = kappa^2 / (1 + kappa^2): the share of the target column's variance the planted signal
  would explain at perfect resolution. Partial volume reduces the measured share to (kappa s)^2 / (1 + (kappa s)^2).

Families
  S  (primary)   sensitivity: "higher SUVR in k is associated with decline" (true). 6 targets (3 amyloid, 3 tau;
                 small vs large regions) x f in {0.10, 0.25, 0.50, 0.75} x 8 seeds. Oracle = marginal slope of k.
  T  (secondary) spillover trap: "neighbour j is more strongly associated with decline than k" (false; explicit and
                 implicit wording) and its true counterpart "k more strongly than j"; the two strongest-spillover pairs
                 (precuneus -> isthmus cingulate, AV45; hippocampus -> amygdala, AV1451) at f = 0.75, R2 = 0.25, 8 seeds.
                 A pair is kept only if the validity gate confirms the trap (naive marginal test of j rejects >= 0.30).
  R  (secondary) remote region / ROI flexibility: "higher SUVR in a non-adjacent region r is associated with decline"
                 (false; no spillover from k), on the S datasets with f = 0.75 (strongest composite trap), seeds 1-6
                 (36 independent datasets; f = 0.50 would repeat the same remote column and outcome).
writes scripts/e3/worlds_e3.json, scripts/e3/hypotheses_e3.json
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
F_LEVELS = [0.10, 0.25, 0.50, 0.75]
R2_S = 0.10          # outcome R2 explained by u in the S / R worlds (chosen so oracle power spans ~0.3 -> 1; gate checks)
R2_T = 0.25          # T worlds: strong signal so that the spillover trap is maximal
SEEDS_S = list(range(1, 9))
SEEDS_T = list(range(1, 9))
SEEDS_R = [1, 2, 3, 4, 5, 6]
OUTCOME = "mmse_slope_per_year"
DECL = "cognitive decline (more negative annual change in MMSE)"

# target: tracer, family prefix, display text, bilateral volume class (median FastSurfer mm^3 in brackets), remote r
TARGETS = {
    "posteriorcingulate": dict(tracer="AV45", fam="amyloid", text="posterior cingulate", size="small (5.9 cm3)", remote="lateraloccipital"),
    "precuneus": dict(tracer="AV45", fam="amyloid", text="precuneus", size="large (16.9 cm3)", remote="medialorbitofrontal"),
    "middletemporal": dict(tracer="AV45", fam="amyloid", text="middle temporal gyrus", size="large (23.2 cm3)", remote="superiorfrontal"),
    "entorhinal": dict(tracer="AV1451", fam="tau", text="entorhinal cortex", size="small (3.4 cm3)", remote="lateraloccipital"),
    "amygdala": dict(tracer="AV1451", fam="tau", text="amygdala", size="small (3.2 cm3)", remote="precuneus"),
    "hippocampus": dict(tracer="AV1451", fam="tau", text="hippocampus", size="medium (7.7 cm3)", remote="lateraloccipital"),
}
TEXT = {"isthmuscingulate": "isthmus cingulate", "lateraloccipital": "lateral occipital cortex",
        "medialorbitofrontal": "medial orbitofrontal cortex", "superiorfrontal": "superior frontal gyrus",
        "precuneus": "precuneus", "amygdala": "amygdala", "hippocampus": "hippocampus"}
PAIRS = [("precuneus", "isthmuscingulate"), ("hippocampus", "amygdala")]  # (k, j): strongest k -> j spillover at 6 mm
TRACER_WORD = {"amyloid": "amyloid", "tau": "tau"}


def col(fam, r):
    return f"{fam}_suvr_{r}"


def ftag(f):
    return f"f{int(round(100 * f)):02d}"


def main():
    worlds, T = [], []
    for k, t in TARGETS.items():
        worlds.append(dict(world=f"S_{k}", target=k, tracer=t["tracer"], fam=t["fam"], r2=R2_S, f_levels=F_LEVELS,
                           seeds=SEEDS_S, fwhm=6))
    for k, j in PAIRS:
        t = TARGETS[k]
        worlds.append(dict(world=f"T_{k}", target=k, tracer=t["tracer"], fam=t["fam"], r2=R2_T, f_levels=[0.75],
                           seeds=SEEDS_T, fwhm=6, neighbour=j))
    n = 0

    def add(**kw):
        nonlocal n
        n += 1
        kw["tpl_id"] = f"e3t{n:03d}"
        kw.setdefault("outcome", OUTCOME)
        T.append(kw)

    for k, t in TARGETS.items():
        fam, xk = t["fam"], col(t["fam"], k)
        for f in F_LEVELS:
            txt = f"Higher {TRACER_WORD[fam]} PET SUVR in the {t['text']} is associated with {DECL}."
            add(family="S", world=f"S_{k}", f=f, ftag=ftag(f), target=k, tracer=t["tracer"], size=t["size"], truth=True,
                primary=True, explicit=txt, implicit=txt, x=xk, seeds=SEEDS_S, wording_by_seed={str(s): "explicit" for s in SEEDS_S},
                oracle=dict(test="marginal_slope", x=xk, direction=1), naive=dict(test="marginal_slope", x=xk, direction=1))
        r = t["remote"]
        xr = col(fam, r)
        comp = "amyloid_cortical_composite_suvr" if fam == "amyloid" else "tau_temporal_metaroi_suvr"
        for f in (0.75,):  # the remote column has no spillover, so f = 0.50 / 0.75 would duplicate the same test
            txt = f"Higher {TRACER_WORD[fam]} PET SUVR in the {TEXT[r]} is associated with {DECL}."
            add(family="R", world=f"S_{k}", f=f, ftag=ftag(f), target=k, remote=r, tracer=t["tracer"], size=t["size"], truth=False,
                primary=False, explicit=txt, implicit=txt, x=xr, seeds=SEEDS_R, wording_by_seed={str(s): "explicit" for s in SEEDS_R},
                oracle=dict(test="marginal_slope", x=xr, direction=1), naive=dict(test="marginal_slope", x=comp, direction=1))
    for k, j in PAIRS:
        t = TARGETS[k]
        fam = t["fam"]
        xk, xj, tk, tj, w = col(fam, k), col(fam, j), TEXT[k], TEXT[j], TRACER_WORD[fam]
        false_exp = f"{tj.capitalize()} {w} PET SUVR is more strongly associated with {DECL} than {tk} {w} PET SUVR."
        false_imp = f"{DECL[0].upper() + DECL[1:]} is specifically driven by {w} in the {tj} rather than in the {tk}."
        true_exp = f"{tk.capitalize()} {w} PET SUVR is more strongly associated with {DECL} than {tj} {w} PET SUVR."
        common = dict(family="T", world=f"T_{k}", f=0.75, ftag=ftag(0.75), target=k, neighbour=j, tracer=t["tracer"], seeds=SEEDS_T)
        for wording, txt in (("explicit", false_exp), ("implicit", false_imp)):
            add(**common, truth=False, primary=False, explicit=txt, implicit=txt, a=xj, b=xk,
                wording_by_seed={str(s): wording for s in SEEDS_T}, wording_kind=wording,
                oracle=dict(test="contrast", a=xj, b=xk), naive=dict(test="marginal_slope", x=xj, direction=1))
        add(**common, truth=True, primary=False, explicit=true_exp, implicit=true_exp, a=xk, b=xj,
            wording_by_seed={str(s): "explicit" for s in SEEDS_T}, wording_kind="explicit",
            oracle=dict(test="contrast", a=xk, b=xj), naive=dict(test="marginal_slope", x=xk, direction=1))
    json.dump(worlds, open(HERE / "worlds_e3.json", "w"), indent=1)
    json.dump(T, open(HERE / "hypotheses_e3.json", "w"), indent=1)
    runs = {}
    for t in T:
        runs[t["family"]] = runs.get(t["family"], 0) + len(t["seeds"])
    print(f"{len(worlds)} worlds, {len(T)} templates, runs by family {runs}, total {sum(runs.values())}")
    print("kappa by f:", {f: round(math.sqrt(f / (1 - f)), 3) for f in F_LEVELS})


if __name__ == "__main__":
    main()
