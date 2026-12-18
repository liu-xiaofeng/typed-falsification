#!/usr/bin/env python3
"""Fig 3 records (public text + frozen model outputs only; no data): "the agent drafts, the written standard decides".
Draft     = the q38 A1c run of Fig 2 external / amendment B (runs/L_A1c_q38 for the L claims, runs/F_A1c_q38 for F),
            produced before any Fig 3 work; every column-list alternative compiled with the frozen compiler.
Confirmed = the double-coded gold readings (lit/t_claim_readings.jsonl). Each claim's confirmation is logged:
              confirmed       every draft alternative matches a gold reading (exact / adjust_superset / unnamed_ok)
                              and the draft covers every gold reading
              narrower        every draft alternative matches, but the gold admits more readings (readings added)
              differs         >= 1 draft alternative matches no gold reading (gold substituted)
              refused         the draft is 'untypable' (gold substituted)
              invalid         the draft did not compile (gold substituted)
Raw (sensitivity arm) = the draft's own compiled alternatives as the readings; refused / invalid drafts are not tested.
Writes lit/t_claim_records.jsonl and results/records_confirmation.txt (counts)."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
F3 = Path(__file__).resolve().parents[2]
FX = F3.parents[2] / "experiments/4_published_claims/literature_typing"
sys.path.insert(0, str(FX / "scripts"))
import lit_gold as lg  # noqa: E402
from typed_core import compare_to_gold, compile_record, spec_key  # noqa: E402

OK = {"exact", "adjust_superset", "unnamed_ok"}


def main():
    claims = {json.loads(l)["claim_id"]: json.loads(l) for l in open(F3 / "lit/t_claims.jsonl")}
    reads = {json.loads(l)["claim_id"]: json.loads(l) for l in open(F3 / "lit/t_claim_readings.jsonl")}
    out, cnt = [], Counter()
    for cid, c in claims.items():
        run = FX / "runs" / ("F_A1c_q38" if c["set"] == "F" else "L_A1c_q38") / f"{cid}.json"
        r = json.load(open(run))
        gold_keys = {x["spec_key"] for x in reads[cid]["readings"] if "spec_key" in x}
        raw, verdicts, status, dspecs = [], [], r["status"], []
        if status == "ok":
            try:
                for a in lg.expand(r["record"]):
                    s = compile_record(a, "A1", lg.COLUMNS)
                    dspecs.append(s)
                    raw.append({"record": a, "spec_key": spec_key(s)})
                    verdicts.append(lg.match(s, c))
            except Exception as e:  # noqa: BLE001
                status, raw, verdicts = "invalid", [], [str(e)[:120]]
        if status == "untypable":
            conf = "refused"
        elif status != "ok":
            conf = "invalid"
        elif not all(v in OK for v in verdicts):
            conf = "differs"
        else:
            gspecs = lg.gold_specs(c)
            unnamed = "unnamed_covariates" in (c.get("flags") or [])

            def covers(sp, g):
                if compare_to_gold(sp, g) in ("exact", "adjust_superset"):
                    return True
                if unnamed and sp["kind"] == "slope" and sp["adjust"] and set(sp["adjust"]) <= lg.UNNAMED_OK:
                    return spec_key({**sp, "adjust": []}) == spec_key(g)
                return False
            # every gold reading must be covered by some draft alternative (role swaps are the same test)
            unc = [g for g in gspecs if not any(covers(sp, g) for sp in dspecs)]
            unc = {spec_key(g) for g in unc} & gold_keys
            conf = "confirmed" if not unc else "narrower"
        cnt[conf] += 1
        out.append({"claim_id": cid, "set": c["set"], "pmid": str(c["pmid"]), "draft_status": status,
                    "draft_n_alternatives": len(raw), "draft_match": verdicts, "draft_assumptions":
                    (r.get("record") or {}).get("assumptions") if isinstance(r.get("record"), dict) else None,
                    "confirmation": conf, "n_gold_readings": len(gold_keys), "raw_readings": raw})
    with open(F3 / "lit/t_claim_records.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    by_set = Counter((o["set"], o["confirmation"]) for o in out)
    txt = (f"claims {len(out)}; confirmation {dict(cnt)}\nby set {dict(sorted(by_set.items()))}\n"
           f"raw arm testable records (draft typed and compiled): {sum(o['draft_status'] == 'ok' for o in out)}\n"
           f"draft alternatives per typed claim: {Counter(o['draft_n_alternatives'] for o in out if o['draft_status'] == 'ok')}\n")
    (F3 / "results/records_confirmation.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
