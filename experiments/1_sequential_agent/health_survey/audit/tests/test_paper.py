"""Structural dry test of lib/nh_paper.py + nh_table.py on the 5 manual dry-test extraction records: builds each
paper's analysis table and dictionary and checks structure only (cycles, weight family, presence of the claim's
exposure/outcome candidate columns, dictionary size). No test, no estimate, no comparison with reported numbers.
Run: python -I -B tests/test_paper.py   (from experiments/1_sequential_agent/health_survey/audit)"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import nh_paper as NP  # noqa: E402
import nh_table as T  # noqa: E402

corpus = {json.loads(x)["paper_id"]: json.loads(x) for x in open("corpus/nh_corpus.jsonl")}
pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open("corpus/nh_prescreen.jsonl")}
recs = [json.loads(x) for x in open("dry/dry_extraction_manual.jsonl")]
# candidate columns the typer would need for each dry-test claim (exposure, outcome) - structural presence only
NEED = {"NH222": (["sii"], ["kidney_stones"]), "NH235": (["tyg_bmi"], ["any_ui", "stress_ui", "urge_ui"]),
        "NH278": (["DUQ200", "DUQ211"], ["kidney_stones"]), "NH324": (["BMXBMI", "BMXWAIST"], ["DXXOFBMD", "DXXOSBMD"]),
        "NH330": (["sii"], ["KIQ044", "KIQ480"])}
FAILS = []
for r in recs:
    pid = r["paper_id"]
    spec = NP.paper_spec(corpus[pid], pre[pid], r)
    df, meta = T.build_table(spec)
    dic = NP.dictionary(spec, meta)
    cols = set(df.columns)
    miss = [c for c in NEED[pid][0] + NEED[pid][1] if c not in cols]
    print(f"{pid}: cycles {spec['cycles']}, modules {len(spec['modules'])}, raw {len(spec['raw_vars'])}, "
          f"derived {len(spec['derived'])}, dictionary {len(dic)}, weight {meta['weight']['family']} "
          f"{[(c['label'], c['col'], c['factor']) for c in meta['weight']['components']]}, "
          f"population {spec['population']}, cond '{spec['population_condition_text']}', missing candidates {miss}")
    if miss:
        FAILS.append(f"{pid} missing {miss}")
print(f"paper tests: {'ALL PASS' if not FAILS else 'FAIL'}")
for f in FAILS:
    print("  ", f)
sys.exit(1 if FAILS else 0)
