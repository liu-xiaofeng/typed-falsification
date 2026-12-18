"""Dry test of scripts/nh_analyze.py on a SYNTHETIC output tree (dry/analyze_synth/): random fake extraction, typing,
execution and POPPER outputs for the real frame paper ids (metadata only). Checks that the analysis runs end to end and
that its counting rules hold on known inputs. Nothing here is a result. Run: python -I -B tests/test_analyze_synthetic.py"""
import json
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.abspath(os.path.join(HERE, ".."))
S = os.path.join(AUD, "dry", "analyze_synth")
shutil.rmtree(S, ignore_errors=True)
os.makedirs(os.path.join(S, "corpus"))
for f in ("nh_prescreen.jsonl", "nh_corpus.jsonl"):
    shutil.copy(os.path.join(AUD, "corpus", f), os.path.join(S, "corpus", f))
pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(os.path.join(S, "corpus", "nh_prescreen.jsonl"))}
frame = sorted(p for p, v in pre.items() if v["prescreen_class"] not in ("not_continuous_nhanes", "retracted"))
rng = random.Random(1)


def w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"))


ex_rec = lambda pid: {"paper_id": pid, "errors": [], "extraction": {  # noqa: E731
    "primary_claim": {"direction": rng.choice(["positive", "negative"]), "exposure": {"coding": "continuous"},
                      "outcome": {"coding": "binary"}, "subgroup_restriction": None,
                      "covariates": {"status": rng.choice(["listed", "unspecified"]), "list": []}},
    "flags": {"mortality": False, "mixture": False}, "n_analysed": 1000}}
for m in ("q38", "gemma4"):
    for p in frame:
        w(os.path.join(S, "runs", f"extract_{m}", f"{p}.json"), ex_rec(p))
        for arm in ("original", "extended"):
            t = rng.random() < 0.6
            w(os.path.join(S, "runs", f"typing_{arm}_{m}", f"{p}.json"),
              {"unit_id": p, "final": {"checks": [{"class": "T" if t else "U-form", "ok": True if t else None}]}})
exec_set = [p for p in frame if pre[p]["prescreen_class"] == "executable_standard"]
for v in ("b", "c", "b_unw", "c_unw"):
    d = os.path.join(S, "runs", f"exec_extended_q38_{v}")
    os.makedirs(d)
    with open(os.path.join(d, "plans.jsonl"), "w") as fp, open(os.path.join(d, "results.jsonl"), "w") as fr:
        for p in exec_set:
            fp.write(json.dumps({"paper_id": p, "plan_id": f"{p}_0"}) + "\n")
            pv = rng.random() ** 2
            fr.write(json.dumps({"plan_id": f"{p}_0", "status": "ok", "p_one": pv / 2, "p_two": pv, "stat": 1.0,
                                 "n": 1000}) + "\n")
for p in exec_set:
    w(os.path.join(S, "results", "nh_pp_q38", f"{p}_s1.json"), {"paper_id": p, "res": rng.random() < 0.7, "error": None})
r = subprocess.run([sys.executable, "-I", "-B", os.path.join(AUD, "scripts", "nh_analyze.py"), "--xg2", "met",
                    "--root", S], capture_output=True, text=True)
ok = r.returncode == 0 and os.path.exists(os.path.join(S, "results", "NH_audit_summary.txt"))
tsv = open(os.path.join(S, "results", "NH_audit_supplement.tsv")).read() if ok else ""
ok = ok and "false" not in tsv.lower() and len(tsv.strip().splitlines()) == len(frame) + 1
print("analyze synthetic dry test:", "PASS" if ok else "FAIL", "| return code", r.returncode)
print(r.stdout[-1500:] if ok else r.stderr[-3000:])
sys.exit(0 if ok else 1)
