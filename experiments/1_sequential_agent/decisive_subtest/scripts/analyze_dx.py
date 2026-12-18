#!/usr/bin/env python3
"""DX analysis (experiments/1_sequential_agent/decisive_subtest/provenance/prespecified_DX.txt). Written before any rater output existed.

Inputs:  experiments/1_sequential_agent/decisive_subtest/dx/returned/FORM_DX1*.xlsx, FORM_DX2*.xlsx (one file each), experiments/1_sequential_agent/decisive_subtest/dx/returned/ADJ_decisions.csv
         (columns run, primary_code; X.L., blind to group), experiments/1_sequential_agent/decisive_subtest/dx/private/KEY_DX.csv (run -> group, family).
Modes:   adjsheet  -> experiments/1_sequential_agent/decisive_subtest/dx/returned/ADJ_sheet.csv: runs whose primary codes differ (both codes and notes;
                      no group, family or truth)
         analyze   -> experiments/1_sequential_agent/decisive_subtest/dx/results/DX_summary.txt, DX_consensus.csv
Prints aggregates only (codes are rater judgments; no model output or data is read).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
DX = P3 / "experiments/1_sequential_agent/decisive_subtest/dx"
CODES = ["M", "ADJ", "CMP", "INT", "DIR", "VAR", "DER", "NTS", "CJ"]
ELEMENT = {"F1": "ADJ", "F2": "CMP", "F3": "INT"}
SEED, B = 20261216, 2000
LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def cp(k, n):
    lo = stats.beta.ppf(.025, k, n - k + 1) if k else 0.0
    hi = stats.beta.ppf(.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def code_of(x):
    if not isinstance(x, str) or not x.strip():
        return None
    c = x.split(":")[0].strip().upper()
    return c if c in CODES else None


def read_form(tag):
    fs = sorted(glob.glob(str(DX / "returned" / f"FORM_{tag}*.xlsx")))
    if len(fs) != 1:
        raise SystemExit(f"expected one returned FORM_{tag}*.xlsx, found {len(fs)}")
    d = pd.read_excel(fs[0], sheet_name="Runs", header=3)
    d = d.rename(columns={d.columns[1]: "run", d.columns[2]: "primary", d.columns[3]: "secondary", d.columns[4]: "note"})
    d = d[d.run.astype(str).str.match(r"^R\d{3}$")].copy()
    d["code"] = d.primary.map(code_of)
    return d[["run", "code", "secondary", "note"]].set_index("run")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in CODES)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def main(mode):
    key = pd.read_csv(DX / "private/KEY_DX.csv").set_index("run")
    r1, r2 = read_form("DX1"), read_form("DX2")
    for tag, r in (("DX1", r1), ("DX2", r2)):
        miss = sorted(set(key.index) - set(r.index[r.code.notna()]))
        print(f"{tag}: rows {len(r)}, coded {int(r.code.notna().sum())}, missing primary code {len(miss)}")
    both = r1.join(r2, lsuffix="_1", rsuffix="_2", how="outer").reindex(key.index)
    both["code_1"] = both.code_1.fillna("CJ")
    both["code_2"] = both.code_2.fillna("CJ")
    dis = both[both.code_1 != both.code_2]
    if mode == "adjsheet":
        out = dis[["code_1", "secondary_1", "note_1", "code_2", "secondary_2", "note_2"]].copy()
        out.insert(0, "decision_primary_code", "")
        out.sort_index().to_csv(DX / "returned/ADJ_sheet.csv")
        print(f"ADJ_sheet.csv written: {len(out)} runs with different primary codes (of {len(both)})")
        return
    adj = pd.read_csv(DX / "returned/ADJ_decisions.csv").set_index("run") if len(dis) else pd.DataFrame(columns=["primary_code"])
    both["consensus"] = both.code_1
    for r in dis.index:
        c = code_of(str(adj.loc[r, "primary_code"])) if r in adj.index else None
        if c is None:
            raise SystemExit(f"no adjudicated code for {r}")
        both.loc[r, "consensus"] = c
    D = both.join(key[["group", "family", "wording", "hyp_id"]])

    say("DX: blind two-rater coding of decisive sub-tests (Qwen3.8-27B sequential agent, Alzheimer's imaging)")
    say(f"runs {len(D)}: " + ", ".join(f"{g} {int((D.group == g).sum())}" for g in ["G1", "G2", "G3", "G4"]))
    say(f"adjudicated (primary codes differed): {len(dis)}")
    k = kappa(D.code_1, D.code_2)
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(D))
    kb = [kappa(D.code_1.to_numpy()[s], D.code_2.to_numpy()[s]) for s in (rng.choice(idx, len(idx)) for _ in range(B))]
    say(f"\nDX-2 inter-rater Cohen's kappa, primary code: {k:.3f} [{np.nanpercentile(kb, 2.5):.3f}, "
        f"{np.nanpercentile(kb, 97.5):.3f}] (bootstrap over runs, {B}); raw agreement {np.mean(D.code_1 == D.code_2):.3f}")
    tab = pd.crosstab(pd.Categorical(D.code_1, CODES), pd.Categorical(D.code_2, CODES), dropna=False,
                      rownames=["rater DX1"], colnames=["rater DX2"])
    say(tab.to_string())

    g1 = D[D.group == "G1"].copy()
    g1["element"] = g1.family.map(ELEMENT)
    hit = (g1.consensus == g1.element)
    lo, hi = cp(int(hit.sum()), len(g1))
    met = hit.mean() >= 0.50
    say(f"\nDX-1 (primary) supported realistic false claims whose consensus primary code is the element the family "
        f"adds (F1 ADJ, F2 CMP, F3 INT): {int(hit.sum())}/{len(g1)} = {hit.mean():.3f} [{lo:.3f}, {hi:.3f}] -> "
        f"{'MET' if met else 'NOT MET'} (threshold 0.50)")
    for f in ["F1", "F2", "F3"]:
        s = g1[g1.family == f]
        h = int((s.consensus == ELEMENT[f]).sum())
        a, b = cp(h, len(s))
        say(f"  {f}: {h}/{len(s)} = {h / len(s):.3f} [{a:.3f}, {b:.3f}]")
    for w in sorted(g1.wording.dropna().unique()):
        s = g1[g1.wording == w]
        say(f"  wording {w}: {int((s.consensus == s.element).sum())}/{len(s)}")
    cl = g1.hyp_id.to_numpy()
    u = np.unique(cl)
    bs = []
    for _ in range(B):
        pick = rng.choice(u, len(u))
        m = np.concatenate([np.flatnonzero(cl == c) for c in pick])
        bs.append(hit.to_numpy()[m].mean())
    say(f"  cluster bootstrap over templates (descriptive): [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
    anyel = g1.apply(lambda r: r.element == r.consensus or r.element in str(r.secondary_1) or
                     r.element in str(r.secondary_2), axis=1)
    say(f"  descriptive: element named as primary or by either rater as secondary: {int(anyel.sum())}/{len(g1)}")

    c = D[D.group.isin(["G3", "G4"])]
    m = int((c.consensus == "M").sum())
    a, b = cp(m, len(c))
    say(f"\nDX-3 controls coded M: {m}/{len(c)} = {m / len(c):.3f} [{a:.3f}, {b:.3f}] -> "
        f"{'MET' if m / len(c) >= 0.75 else 'NOT MET'} (threshold 0.75)")
    for g in ["G3", "G4"]:
        s = D[D.group == g]
        say(f"  {g}: {int((s.consensus == 'M').sum())}/{len(s)}")
    g3 = D[D.group == "G3"].copy()
    g3["element"] = g3.family.map(ELEMENT)
    say(f"  descriptive: structured TRUE controls (G3) coded with their family's element: "
        f"{int((g3.consensus == g3.element).sum())}/{len(g3)}")

    g2 = D[D.group == "G2"]
    h = int((g2.consensus == "CMP").sum())
    a, b = cp(h, len(g2))
    say(f"\nDX-4 false localizations coded CMP (comparison missing / single region): {h}/{len(g2)} = {h / len(g2):.3f} "
        f"[{a:.3f}, {b:.3f}]")

    say("\nDescriptive: consensus primary code by group")
    say(pd.crosstab(D.group, pd.Categorical(D.consensus, CODES), dropna=False).to_string())
    for g in ["G1", "G2", "G3", "G4"]:
        s = D[D.group == g]
        n = int((s.consensus == "NTS").sum())
        say(f"  no traceable statistic (NTS) in {g}: {n}/{len(s)}")

    (DX / "results").mkdir(exist_ok=True)
    D.reset_index()[["run", "group", "family", "code_1", "code_2", "consensus"]].to_csv(DX / "results/DX_consensus.csv",
                                                                                     index=False)
    (DX / "results/DX_summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "analyze")
