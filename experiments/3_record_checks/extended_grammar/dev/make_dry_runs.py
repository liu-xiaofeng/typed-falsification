"""DEV dry test: write gold-as-reply run files (runs/extended_dry/) for dev units, using the worked-example records."""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
import typed_core_xg as tc
from xg_examples import EXAMPLES, _dictionary
UNIT = {"X1": "DB242", "X2": "DB196", "X3": "DB176", "X4": "DB164", "X5": "DB210", "X6": "DB004", "X7": "DB033", "X8": "DB000", "X9": "DB191"}
split = json.load(open(XG / "split.json"))
out = XG / "runs" / "extended_dry"
out.mkdir(parents=True, exist_ok=True)
for ex in EXAMPLES:
    uid = UNIT[ex["id"]]
    assert uid in split["dev_unit_ids"]
    cols = tc.configure(_dictionary(*ex["src"]))
    spec = tc.compile_record(ex["record"], "A1", cols)
    claim = {"text": ex["claim"], "class": "T", "reason": None, "table": ex["src"][1], "record": ex["record"]}
    run = {"unit_id": uid, "arm": "extended", "model": "GOLD-AS-REPLY", "attempts": [{"finish": "stop"}],
           "final": {"parsed": {"atomic_claims": [claim]}, "checks": [{"k": 0, "class": "T", "ok": True, "spec_key": tc.spec_key(spec)}], "errors": []}}
    json.dump(run, open(out / f"{uid}.json", "w"), indent=1)
print("dry runs written:", len(EXAMPLES))
