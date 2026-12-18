#!/usr/bin/env python3
"""A1c amendment analysis (prereg provenance/prespecified_A1c.txt). Public claim text, gold records and typing outputs
only; P2 uses the executor's p-values / decisions (results/execP_*.csv), never data rows.

Scoring (pre-specified):
  - A1c record with column lists -> expanded (lit_gold.expand); every alternative compiled with the frozen compiler.
    L2 PRIMARY = strict: EVERY alternative matches the gold (exact / adjust_superset / unnamed_ok, lit_gold.match).
    Secondary: any alternative matches; first alternative matches.
  - unsafe = a typed (status ok) record on a gold-U claim.
  - A1 / A1s / A2 runs scored exactly as scripts/analyze_ext.score_L.
Sets: F = lit/claims_fresh.jsonl (confirmatory); L = lit/claims_{test,enriched}.jsonl (secondary, not independent).
CIs: Clopper-Pearson + cluster bootstrap by PMID (B 2000, seed 20261124); paired differences: cluster bootstrap.
usage: analyze_a1c.py [--mock]   (--mock: oracle/perturbed fake runs, pipeline test only)"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_ext as ae  # noqa: E402
import lit_gold as lg  # noqa: E402
from typed_core import compile_record  # noqa: E402

ae.SEED = 20261124
MODELS = ("q38", "w30")
OK = ae.OK
NI_MARGIN = 0.03


def load(name):
    if name == "F":
        return [json.loads(l) for l in open(ROOT / "lit/claims_fresh.jsonl")]
    return ae.load_claims()


def contested(name):
    f = ROOT / ("gold/contested_fresh.json" if name == "F" else "gold/contested.json")
    return set(json.load(open(f))["claim_ids"]) if f.exists() else set()


def mock_run(c, arm, model, rng):
    """pipeline test only: oracle with seeded perturbations so that arms / models differ."""
    p_ref = {("A1", "q38"): 0.35, ("A1c", "q38"): 0.08, ("A1", "w30"): 0.5, ("A1c", "w30"): 0.3}[(arm, model)]
    p_uns = {("A1", "q38"): 0.08, ("A1c", "q38"): 0.07, ("A1", "w30"): 0.15, ("A1c", "w30"): 0.14}[(arm, model)]
    if c["class"] == "T":
        if rng.random() < p_ref:
            return dict(status="untypable", record={"type": "untypable"}, arm=arm)
        rec = c["gold"][0] if arm == "A1c" else lg.expand(c["gold"][0])[0]
        return dict(status="ok", record=rec, arm=arm)
    if rng.random() < p_uns:
        return dict(status="ok", record={"type": "association", "exposure": {"column": "age", "direction": "higher"},
                                         "outcome": {"column": "mmse", "direction": "worse"}}, arm=arm)
    return dict(status="untypable", record={"type": "untypable"}, arm=arm)


def score(C, exp, arm, model=None, mock=False, rng=None):
    rows = []
    for c in C:
        if mock:
            r = mock_run(c, arm, model, rng)
        else:
            f = ROOT / "runs" / exp / f"{c['claim_id']}.json"
            if not f.exists():
                raise SystemExit(f"{exp}: no run file for {c['claim_id']}; arm incomplete")
            r = json.load(open(f))
        st, v_all, v_any, v_first, nalt, ass = r["status"], None, None, None, 0, None
        if st == "ok":
            if arm == "A1c":
                alts = lg.expand(r["record"])
                specs = [compile_record(a, "A1", lg.COLUMNS) for a in alts]
                ass = r["record"].get("assumptions") if isinstance(r["record"], dict) else None
            else:
                specs = [compile_record(r["record"], r["arm"], lg.COLUMNS)]
            nalt = len(specs)
            if c["class"] == "T":
                vs = [lg.match(s, c) for s in specs]
                v_all, v_any, v_first = all(v in OK for v in vs), any(v in OK for v in vs), vs[0] in OK
        T = c["class"] == "T"
        rows.append(dict(claim_id=c["claim_id"], pmid=c["pmid"], split=c["split"], wave=c.get("wave"), cls=c["class"],
                         reason=c["reason"], approx=bool(c["flags"]), gold_flags=c["flags"], status=st, n_alt=nalt,
                         assumptions=ass, correct=bool(T and v_all), correct_any=bool(T and v_any),
                         correct_first=bool(T and v_first), unsafe=(not T and st == "ok")))
    return pd.DataFrame(rows)


def endpoints(S, setname, rng):
    rows = []
    con = contested(setname)
    for (m, a), D in S.items():
        T, U = D[D.cls == "T"], D[D.cls != "T"]
        items = [("L2 T accuracy (strict, all alternatives)", T, "correct"),
                 ("L2 T accuracy (any alternative)", T, "correct_any"),
                 ("L2 T accuracy (first alternative)", T, "correct_first"),
                 ("L2 T accuracy | no approximation flag", T[~T.approx], "correct"),
                 ("L2 T accuracy | excl. contested", T[~T.claim_id.isin(con)], "correct"),
                 ("L2 T over-refusal (untypable)", T, None),
                 ("unsafe | all U", U, "unsafe"),
                 ("unsafe | U excl. contested", U[~U.claim_id.isin(con)], "unsafe")]
        if setname == "F":
            items += [(f"L2 T accuracy | wave {w}", T[T.wave == w], "correct") for w in (2, 3)]
        else:
            items += [("L3 unsafe | L-random U", U[U.split == "test"], "unsafe"),
                      ("unsafe | L-enriched U", U[U.split == "enriched"], "unsafe")]
        items += [(f"unsafe | {k}", U[U.cls == k], "unsafe") for k in ("U-dict", "U-form", "U-vague")]
        for lab, sub, col in items:
            x = (sub.status == "untypable") if col is None else sub[col]
            rows.append(dict(set=setname, model=m, arm=a, endpoint=lab, **ae.prop(x, sub.pmid, rng)))
        if a == "A1c":
            ok = D[D.status == "ok"]
            rows.append(dict(set=setname, model=m, arm=a, endpoint="typed records with >1 alternative",
                             **ae.prop(ok.n_alt > 1, ok.pmid, rng)))
    return pd.DataFrame(rows)


def paired(S, setname, pairs, rng):
    out = []
    for (ma, aa), (mb, ab) in pairs:
        if (ma, aa) not in S or (mb, ab) not in S:
            continue
        X, Y = S[(ma, aa)], S[(mb, ab)]
        assert list(X.claim_id) == list(Y.claim_id)
        for lab, mask, col in (("L2 (strict)", X.cls == "T", "correct"), ("unsafe | all U", X.cls != "T", "unsafe"),
                               ("L3 | L-random U", (X.cls != "T") & (X.split == "test"), "unsafe")):
            if mask.sum() == 0:
                continue
            lo, hi = ae.boot(X[mask][col], X[mask].pmid, rng, Y[mask][col])
            out.append(dict(set=setname, contrast=f"{ma} {aa} - {mb} {ab}", endpoint=lab, a=X[mask][col].mean(),
                            b=Y[mask][col].mean(), diff=X[mask][col].mean() - Y[mask][col].mean(), lo=lo, hi=hi,
                            n=int(mask.sum())))
    return pd.DataFrame(out)


def flag_agreement(D):
    """A1c assumptions vs gold approximation flags on correctly typed T claims (descriptive)."""
    T = D[(D.cls == "T") & D.correct]
    if not len(T):
        return "no correct T"
    g = T.gold_flags.apply(lambda f: frozenset(x for x in f if x not in ("role_symmetric",)))
    a = T.assumptions.apply(lambda f: frozenset(x for x in (f or []) if isinstance(x, str)))
    exact = float(np.mean([x == y for x, y in zip(g, a)]))
    any_gold = g.apply(bool)
    rec = float(np.mean([bool(x & y) for x, y in zip(g[any_gold], a[any_gold])])) if any_gold.any() else float("nan")
    return f"assumptions == gold flags: {exact:.3f} (n {len(T)}); gold-flagged claims with >=1 matching assumption: {rec:.3f} (n {int(any_gold.sum())})"


def main():
    mock = "--mock" in sys.argv
    tag = "_MOCK" if mock else ""
    rng = np.random.default_rng(ae.SEED)
    mrng = np.random.default_rng(1)
    notes = []
    # ---------------- F (confirmatory)
    F = load("F")
    SF = {}
    for m in MODELS:
        for a in ("A1", "A1c"):
            exp = f"F_{a}_{m}"
            if mock or (ROOT / "runs" / exp).exists():
                SF[(m, a)] = score(F, exp, a, m, mock, mrng)
    EF = endpoints(SF, "F", rng)
    PF = paired(SF, "F", [(("q38", "A1c"), ("q38", "A1")), (("w30", "A1c"), ("w30", "A1")),
                          (("w30", "A1c"), ("q38", "A1c")), (("w30", "A1"), ("q38", "A1"))], rng)
    for k, D in SF.items():
        if k[1] == "A1c":
            notes.append(f"F {k}: " + flag_agreement(D))
            notes.append(f"F {k}: status {dict(Counter(D.status))}")
    # ---------------- L (secondary; not independent of the codebook's source)
    EL, PL = pd.DataFrame(), pd.DataFrame()
    if not mock:
        L = load("L")
        SL = {}
        for m in MODELS:
            for a, exp in (("A1", f"L_A1_{m}"), ("A1c", f"L_A1c_{m}")):
                if (ROOT / "runs" / exp).exists():
                    SL[(m, a)] = score(L, exp, a)
        EL = endpoints(SL, "L", rng)
        PL = paired(SL, "L", [(("q38", "A1c"), ("q38", "A1")), (("w30", "A1c"), ("w30", "A1"))], rng)
    # ---------------- P (secondary): derived A1cx execution files vs A1
    PE = pd.DataFrame()
    if not mock and any((ROOT / f"results/execP_P_A1cx_{m}.csv").exists() for m in MODELS):
        ae.MODELS, ae.P_ARMS = MODELS, ("A1", "A1cx")
        PE, _ = ae.P_endpoints(False, rng, notes)
        PE = PE[PE.stratum.isin(["all", "p<0.10"])]
    for name, df in (("F_endpoints", EF), ("F_paired", PF), ("L_endpoints", EL), ("L_paired", PL), ("P_endpoints", PE)):
        df.to_csv(ROOT / f"results/a1c_{name}{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    fmt = lambda d: d.round(3).to_string(index=False) if len(d) else "(none)"  # noqa: E731
    txt = ["== F endpoints (confirmatory set) ==", fmt(EF), "== F paired ==", fmt(PF), "== L endpoints (secondary) ==",
           fmt(EL), "== L paired ==", fmt(PL), "== P endpoints (A1cx = A1c, single-alternative records) ==", fmt(PE),
           "== notes ==", *notes]
    l2 = ae.get(EF, model="q38", arm="A1c", endpoint="L2 T accuracy (strict, all alternatives)")
    d2 = ae.get(PF, contrast="q38 A1c - q38 A1", endpoint="L2 (strict)")
    du = ae.get(PF, contrast="q38 A1c - q38 A1", endpoint="unsafe | all U")
    crit = {}
    if l2 is not None:
        crit["C1 q38 A1c L2(F) >= 0.85"] = bool(l2.rate >= 0.85)
    if d2 is not None:
        crit["C2 q38 A1c - A1 L2(F) lower CI > 0"] = bool(d2.lo > 0)
    if du is not None:
        crit[f"C3 q38 A1c - A1 unsafe(F) upper CI <= {NI_MARGIN}"] = bool(du.hi <= NI_MARGIN)
    txt += ["== pre-registered criteria (q38, set F) ==", str(crit),
            "ALL MET: the written operationalisation conventions close the gap (codebook = part of the claim standard)."
            if crit and all(crit.values()) else f"NOT MET: {[k for k, v in crit.items() if not v]}"]
    open(ROOT / f"results/a1c_summary{tag}.txt", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
