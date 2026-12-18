#!/usr/bin/env python3
"""GOLD-FINAL step of the Fig 3 prereg (written before the stage-1 freeze; run once, after the check by rater 1).
Input: gold/user_adjudication.json, written from the adjudicator's (X.L.) decisions on every checked claim where rater 1's class or
record differs from the gold and the claim is (or rater 1 calls it) testable:
  {"<claim_id>": {"decision": "keep_gold"} | {"decision": "use_user", "class": "T" | "U-...", "gold": [record, ...]}}
Effect (on Fig 3's own copy; Fig 2 files are never modified):
  use_user with class T    -> the claim's gold records are replaced (or the claim is added to lit/t_claims.jsonl)
  use_user with class U-*  -> the claim is removed from lit/t_claims.jsonl
Then lit/t_claim_readings.jsonl and lit/t_claim_records.jsonl are regenerated (claim_specs.py, records.py) and the
source cohorts of any added claim's paper are taken from lit/source_cohorts.csv (rule of phase A; a paper not yet in
the table is reviewed with detect_cohorts.py and the same rules, logged). Every change is listed in
provenance/sec_GOLD_FINAL_log.txt. If the file is absent or empty, nothing changes (the check is then reported only as
a reliability estimate)."""
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
FX = F3.parents[2] / "experiments/4_published_claims/literature_typing"
PY = [sys.executable, "-B"]


def main():
    f = F3 / "gold/user_adjudication.json"
    dec = json.load(open(f)) if f.exists() else {}
    claims = [json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")]
    by_id = {c["claim_id"]: c for c in claims}
    pool = {}
    for name, fn in (("L_random", "lit/claims_test.jsonl"), ("L_enriched", "lit/claims_enriched.jsonl"),
                     ("F", "lit/claims_fresh.jsonl")):
        for l in open(FX / fn):
            r = json.loads(l)
            pool[r["claim_id"]] = {"set": name, **r}
    log = []
    for cid, d in dec.items():
        if d.get("decision") != "use_user":
            log.append(f"{cid}: keep gold")
            continue
        if d["class"] == "T":
            base = by_id.get(cid) or pool[cid]
            by_id[cid] = {**base, "class": "T", "gold": d["gold"], "reason": None, "user_adjudicated": True}
            log.append(f"{cid}: {'gold replaced' if cid in {c['claim_id'] for c in claims} else 'added as T'} (adjudicator)")
        elif cid in by_id:
            del by_id[cid]
            log.append(f"{cid}: removed (rater 1 class {d['class']})")
    with open(F3 / "lit/t_claims.jsonl", "w") as fo:
        for c in by_id.values():
            fo.write(json.dumps(c) + "\n")
    for s in ("claim_specs.py", "records.py"):
        subprocess.run(PY + [str(F3 / "scripts/claims" / s)], check=True)
    srcs = {l.split(",")[0] for l in open(F3 / "lit/source_cohorts.csv")}
    missing = {str(c["pmid"]) for c in by_id.values()} - srcs
    if missing:
        log.append(f"papers without a source review (run detect_cohorts.py + review, then source_cohorts.py): {sorted(missing)}")
    else:
        subprocess.run(PY + [str(F3 / "scripts/claims/source_cohorts.py")], check=True)
    (F3 / "provenance/sec_GOLD_FINAL_log.txt").write_text("\n".join(log or ["no user adjudication: no change"]) + "\n")
    print("\n".join(log or ["no change"]))


if __name__ == "__main__":
    main()
