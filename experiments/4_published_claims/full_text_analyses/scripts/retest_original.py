#!/usr/bin/env python3
"""experiments/4_published_claims/full_text_analyses (S1) measure 3: re-test the executable original analyses (consensus transcription, results/gold_claims.csv) with the
audit's own executor and aggregation (fig3_audit_sv/scripts/audit/run_audit.run + analyze_audit.readings): every eligible
non-source chunk of the CONF tables, mixture-LR e-values, reading e = product over chunks, claim e = minimum over the
original analysis's alternatives. Verdict: e-BH (q 0.10) over the audit's testable claims with each re-tested claim's e
replaced by its original-analysis e (all replacements at once). Individual-level tables are read in this process only;
output is claim-level aggregates. Run on a compute node. Writes results/retest_original_claims.csv and _summary.txt."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
FT = Path(__file__).resolve().parents[1]
P3 = FT.parents[2]
A3 = P3 / "fig3_audit_sv/scripts"
for d in ("audit", "harmonise", "stats", ""):
    sys.path.insert(0, str(A3 / d))
sys.path.insert(0, str(P3 / "experiments/4_published_claims/literature_typing/scripts"))
sys.path.insert(0, str(P3 / "typed_falsification/scripts"))
import run_audit as RA  # noqa: E402
import analyze_audit as AA  # noqa: E402
import evalues as ev  # noqa: E402
import lit_gold as lg  # noqa: E402
from typed_core import compile_record, spec_key  # noqa: E402

files = sorted((P3 / "experiments/4_published_claims/imaging_audit/data/C2").glob("*.csv")) + sorted((P3 / "experiments/4_published_claims/imaging_audit/data/E").glob("*.csv"))
D = pd.concat([pd.read_csv(f, low_memory=False) for f in files if not f.name.endswith("_key.csv")], ignore_index=True)
gc = pd.read_csv(FT / "results/gold_claims.csv")
src = pd.read_csv(P3 / "fig3_audit_sv/lit/t_claims_sources.csv", dtype=str).fillna("")
srcmap = dict(zip(src.claim_id, src.source_cohorts.str.split(";")))
claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(P3 / "fig3_audit_sv/lit/t_claims.jsonl")}
items = []
for r in gc[gc.consensus == "executable"].itertuples():
    keep = set(json.loads(r.orig_keys))
    run = json.load(open(FT / f"runs/GOLD_A1c_gemini_fw/{r.claim_id}.json"))
    seen = set()
    for i, a in enumerate(lg.expand(run["record"])):
        k = spec_key(compile_record(a, "A1", lg.COLUMNS))
        if k in keep and k not in seen:
            seen.add(k)
            items.append((r.claim_id, str(claims[r.claim_id]["pmid"]), f"orig{i}", a, srcmap.get(r.claim_id, [])))
T = RA.run(D, items)
R, ok = AA.readings(T)
Co = R.groupby("claim_id").agg(e_orig=("e", "min"), n_orig_testable=("reading", "nunique"), n_total_orig=("n_total", "min")).reset_index()
A = pd.read_csv(P3 / "fig3_audit_sv/results/audit/CONF_confirmed_claims.csv", dtype={"pmid": str})
A = A.merge(Co, on="claim_id", how="left")
e_mix = np.where(A.e_orig.notna(), A.e_orig, A.e)
A["disc_orig_ebh"] = ev.ebh(e_mix, AA.Q)
out = gc[gc.consensus == "executable"][["claim_id", "discordant", "orig_in_readings"]].merge(
    A[["claim_id", "e", "disc", "e_orig", "n_orig_testable", "n_total_orig", "disc_orig_ebh"]], on="claim_id", how="left")
out["orig_testable"] = out.e_orig.notna()
out.to_csv(FT / "results/retest_original_claims.csv", index=False)
t = out[out.orig_testable & out.disc.notna()]
L = [f"executable original analyses {len(out)}; testable in external cohorts {int(out.orig_testable.sum())}; "
     f"of these with an audit verdict {len(t)}",
     f"audit verdict vs original-analysis verdict (e-BH q 0.10 with replacements): "
     f"{pd.crosstab(t.disc.astype(bool), t.disc_orig_ebh.astype(bool)).to_dict()}",
     f"agreement {int((t.disc.astype(bool) == t.disc_orig_ebh.astype(bool)).sum())}/{len(t)}"]
d = t[t.discordant == "yes"]
L.append(f"discordant claims re-tested {len(d)}: original analysis discovered {int(d.disc_orig_ebh.sum())}; audit discovered {int(d.disc.astype(bool).sum())}")
(FT / "results/retest_original_summary.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
