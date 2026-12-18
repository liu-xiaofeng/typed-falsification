#!/usr/bin/env python3
"""experiments/4_published_claims/full_text_analyses (S1) gold subset: the adjudicated original analysis (transcribed into typed records by two models, gold_client.py)
versus our readings, executability, and the model drafts. Public text, model outputs and claim/reading-level audit
results only. Consensus rule (fixed before reading any transcription): both transcribers typable and sharing >= 1 compiled
key -> original analysis = the shared keys; both untypable -> not executable with the harmonised columns; otherwise
'transcribers disagree' (reported separately; sensitivity with each transcriber alone).
Writes results/gold_claims.csv and results/gold_summary.txt."""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
FT = Path(__file__).resolve().parents[1]
P3 = FT.parents[2]
sys.path.insert(0, str(P3 / "experiments/4_published_claims/literature_typing/scripts"))
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compile_record, spec_key  # noqa: E402

G = pd.read_csv(FT / "gold/gold_subset.csv")
claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(P3 / "fig3_audit_sv/lit/t_claims.jsonl")}
reads = {json.loads(l)["claim_id"]: json.loads(l) for l in open(P3 / "fig3_audit_sv/lit/t_claim_readings.jsonl")}
S6 = pd.read_csv(P3 / "paper/supplementary/ST6_readings.csv")
S5 = pd.read_csv(P3 / "paper/supplementary/ST5_claims.csv").set_index("claim_id")


def load(path):
    return json.load(open(path)) if path.exists() else None


def keys_of(run):
    if run is None or run.get("status") != "ok":
        return None
    return sorted({spec_key(compile_record(a, "A1", lg.COLUMNS)) for a in lg.expand(run["record"])})


rows = []
for cid in G.claim_id:
    c = claims[cid]
    tr = {t: load(FT / f"runs/GOLD_A1c_{t}/{cid}.json") for t in ("q38", "gemini_fw")}
    st = {t: (tr[t] or {}).get("status") for t in tr}
    ks = {t: keys_of(tr[t]) for t in tr}
    if st["q38"] == "ok" and st["gemini_fw"] == "ok" and set(ks["q38"]) & set(ks["gemini_fw"]):
        cons, orig = "executable", sorted(set(ks["q38"]) & set(ks["gemini_fw"]))
    elif st["q38"] == "untypable" and st["gemini_fw"] == "untypable":
        cons, orig = "not executable", []
    else:
        cons, orig = "transcribers disagree", []
    gold = {x["spec_key"]: x["k"] for x in reads[cid]["readings"] if "spec_key" in x}
    rv = S6[S6.claim_id == cid].set_index("reading")
    match = sorted({gold[k] for k in orig if k in gold})
    mt = [k for k in match if k in rv.index and str(rv.loc[k, "testable"]) == "yes"]
    msup = [str(rv.loc[k, "discovered_reading_parametric"]) for k in mt]
    row = dict(claim_id=cid, stratum=G.set_index("claim_id").loc[cid, "stratum"], discordant=S5.loc[cid, "discordant_readings"],
               audit_supported=S5.loc[cid, "discovered_parametric"], status_q38=st["q38"], status_gemini_fw=st["gemini_fw"],
               keys_q38=len(ks["q38"] or []), keys_gemini_fw=len(ks["gemini_fw"] or []), consensus=cons, n_orig_keys=len(orig),
               orig_in_readings=bool(match), orig_readings=",".join(map(str, match)), orig_testable_readings=len(mt),
               orig_supported=msup.count("yes"), orig_unsupported=msup.count("no"), orig_keys=json.dumps(orig))
    for tag in ("q38", "gemini_fw"):
        ab = load(P3 / "experiments/4_published_claims/literature_typing/runs" / (f"F_A1c_{tag}" if c["set"] == "F" else f"L_A1c_{tag}") / f"{cid}.json")
        ft = load(FT / f"runs/FT_A1c_{tag}/{cid}.json")
        for lab, run in (("abs", ab), ("ft", ft)):
            k = keys_of(run)
            row[f"{lab}_{tag}_status"] = (run or {}).get("status")
            row[f"{lab}_{tag}_has_orig"] = bool(k and orig and set(k) & set(orig))
            row[f"{lab}_{tag}_only_orig"] = bool(k and orig and set(k) <= set(orig))
            row[f"{lab}_{tag}_n"] = len(k or [])
    rows.append(row)
D = pd.DataFrame(rows)
D.to_csv(FT / "results/gold_claims.csv", index=False)

L = [f"S1 gold subset: {len(D)} claims (discordant {int((D.stratum == 'discordant').sum())})"]
L.append(f"transcription status q38 {dict(Counter(D.status_q38))}; gemini_fw {dict(Counter(D.status_gemini_fw))}")
L.append(f"consensus {dict(Counter(D.consensus))}")
ex = D[D.consensus == "executable"]
L.append(f"executable original analyses {len(ex)}: among our readings {int(ex.orig_in_readings.sum())}; "
         f"not among our readings {int((~ex.orig_in_readings).sum())}")
for tag in ("q38", "gemini_fw"):
    for lab in ("abs", "ft"):
        L.append(f"  {tag} {lab} draft: contains the original analysis {int(ex[f'{lab}_{tag}_has_orig'].sum())}/{len(ex)}, "
                 f"only the original analysis {int(ex[f'{lab}_{tag}_only_orig'].sum())}/{len(ex)}, "
                 f"typable {int((ex[f'{lab}_{tag}_status'] == 'ok').sum())}")
dd = ex[ex.discordant == "yes"]
L.append(f"discordant claims with an executable original analysis {len(dd)}: original among readings {int(dd.orig_in_readings.sum())}; "
         f"its testable readings all supported {int(((dd.orig_testable_readings > 0) & (dd.orig_unsupported == 0)).sum())}, "
         f"all unsupported {int(((dd.orig_testable_readings > 0) & (dd.orig_supported == 0)).sum())}, "
         f"both {int(((dd.orig_supported > 0) & (dd.orig_unsupported > 0)).sum())}, no testable {int((dd.orig_testable_readings == 0).sum())}")
(FT / "results/gold_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))

# sensitivity (prespecified in the docstring): each transcriber alone defines the original analysis
S = ["", "sensitivity: one transcriber alone defines the original analysis (all its typable transcriptions)"]
for t in ("gemini_fw", "q38"):
    rows = []
    for cid in G.claim_id:
        c = claims[cid]
        run = load(FT / f"runs/GOLD_A1c_{t}/{cid}.json")
        orig = keys_of(run)
        if not orig:
            continue
        gold = {x["spec_key"]: x["k"] for x in reads[cid]["readings"] if "spec_key" in x}
        r = dict(claim_id=cid, in_readings=bool(set(orig) & set(gold)))
        for tag in ("q38", "gemini_fw"):
            ab = load(P3 / "experiments/4_published_claims/literature_typing/runs" / (f"F_A1c_{tag}" if c["set"] == "F" else f"L_A1c_{tag}") / f"{cid}.json")
            ft = load(FT / f"runs/FT_A1c_{tag}/{cid}.json")
            for lab, rr in (("abs", ab), ("ft", ft)):
                k = keys_of(rr)
                r[f"{lab}_{tag}"] = bool(k and set(k) & set(orig))
        rows.append(r)
    X = pd.DataFrame(rows)
    S.append(f" transcriber {t}: executable {len(X)}; among our readings {int(X.in_readings.sum())}; drafts containing it: "
             + ", ".join(f"{c} {int(X[c].sum())}" for c in ("abs_q38", "ft_q38", "abs_gemini_fw", "ft_gemini_fw")))
print("\n".join(S))
with open(FT / "results/gold_summary.txt", "a") as f:
    f.write("\n".join(S) + "\n")
