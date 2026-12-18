"""Claim extraction client (prereg §2): renders prompts/extract_claim.txt per paper (str.replace), sends it to a local
OpenAI-compatible vLLM endpoint, parses one JSON object, validates it (validate_extraction.check) and writes one file per
paper to runs/<exp>/<paper_id>.json (restartable: existing files are skipped). Abstracts are public text; the model is
local. Prints aggregate counts only.
usage: python -B scripts/nh_extract.py --exp <name> --port <p> --model <served name> [--ids NH001,NH002] [--workers 8]
       (run from experiments/1_sequential_agent/health_survey/audit with the popper env, which has the openai client)
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_extraction import check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--ids", default="")
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=16384)
a = ap.parse_args()

from openai import OpenAI  # noqa: E402

tpl = open("prompts/extract_claim.txt").read()
TPL_SHA = hashlib.sha256(tpl.encode()).hexdigest()
corpus = [json.loads(x) for x in open("corpus/nh_corpus.jsonl")]
ids = [x for x in a.ids.split(",") if x]
pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open("corpus/nh_prescreen.jsonl")}
frame = {k for k, v in pre.items() if v["prescreen_class"] not in ("not_continuous_nhanes", "retracted")}
todo = [o for o in corpus if (o["paper_id"] in ids if ids else o["paper_id"] in frame)]  # default: eligible frame (335)
out_dir = f"runs/{a.exp}"
os.makedirs(out_dir, exist_ok=True)
client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="EMPTY", timeout=1800, max_retries=2)


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("no JSON object")
    return json.loads(text[i:j + 1])


def one(o):
    path = f"{out_dir}/{o['paper_id']}.json"
    if os.path.exists(path):
        return json.load(open(path))
    prompt = tpl.replace("{paper_id}", o["paper_id"]).replace("{title}", o["title"]).replace("{abstract}", o["abstract"])
    t0 = time.time()
    r = client.chat.completions.create(model=a.model, messages=[{"role": "user", "content": prompt}],
                                       max_tokens=a.max_tokens, temperature=0.0)
    msg = r.choices[0].message
    txt = msg.content or ""
    rec = {"paper_id": o["paper_id"], "model": a.model, "template_sha256": TPL_SHA,
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "finish_reason": r.choices[0].finish_reason,
           "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens}, "seconds": round(time.time() - t0, 1),
           "raw": txt}
    try:
        ext = parse_json(txt)
        ext["paper_id"] = o["paper_id"]
        ext_chk = dict(ext, _title=o["title"])
        rec["extraction"] = ext
        rec["errors"] = check(ext_chk, o["abstract"])
    except Exception as e:  # noqa: BLE001
        rec["extraction"] = None
        rec["errors"] = [f"parse:{type(e).__name__}"]
    json.dump(rec, open(path, "w"))
    return rec


with cf.ThreadPoolExecutor(a.workers) as ex:
    recs = list(ex.map(one, todo))
ok = sum(1 for r in recs if r["extraction"] is not None and not r["errors"])
print(f"exp {a.exp}: papers {len(recs)}, valid {ok}, parse failures {sum(r['extraction'] is None for r in recs)}, "
      f"schema/verbatim errors {sum(1 for r in recs if r['extraction'] is not None and r['errors'])}, "
      f"truncated {sum(r['finish_reason'] == 'length' for r in recs)}")
print("error kinds:", sorted({e for r in recs for e in r["errors"]}))
print("median seconds", sorted(r["seconds"] for r in recs)[len(recs) // 2] if recs else None,
      " median out tokens", sorted(r["usage"]["out"] for r in recs)[len(recs) // 2] if recs else None)
