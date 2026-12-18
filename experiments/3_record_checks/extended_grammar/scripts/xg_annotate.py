#!/usr/bin/env python3
"""XG typing client: one LOCAL model (vLLM, OpenAI-compatible port) annotates XD-C units with
  arm 'original'  prompts/system_original.txt (= XD-C system_cov.txt, verbatim) + the XD-C compiler (typed_core_db.py), or
  arm 'extended'  prompts/system_XG.txt + the XG compiler (typed_core_xg.py).
Everything else as XD-C cov_annotate.py: one unit per request, same user message, T records compiled on the named table,
compile errors returned once. Sampling as the AD / XD local typing clients: temperature 0, max_tokens 16384, server-side
chat template (thinking setting of the serving profile). Restartable (one file per unit in runs/<arm>_<key>/).
Units: --split dev | heldout | all (experiments/3_record_checks/extended_grammar/split.json). Prints progress counts only.
usage: xg_annotate.py --arm extended --key q38 --port P --model NAME [--split dev] [--workers 16] [--limit 8] [--only ids]"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
XG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XG / "scripts"))
sys.path.insert(0, str(XG.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/coverage/scripts"))
import typed_core_db as tc_orig  # noqa: E402  (XD-C compiler, read-only import)
import typed_core_xg as tc_xg  # noqa: E402
from openai import OpenAI  # noqa: E402
from xg_units import units  # noqa: E402

MAX_TOKENS = 16384
PROMPT = {"original": XG / "prompts/system_original.txt", "extended": XG / "prompts/system_XG.txt"}
COMPILER = {"original": tc_orig, "extended": tc_xg}
_LOCK = threading.Lock()


def user_message(u):
    """identical to XD-C cov_annotate.user_message"""
    lines = [f"Domain: {u['domain']}", f"Dataset: {u['dataset']}", "", "DATA DICTIONARY"]
    for t in u["dictionary"]:
        lines.append(f"Table {t['name']} ({t.get('n_rows')} rows): {t.get('description', '')}")
        for c in t["columns"]:
            extra = c.get("type", "")
            if c.get("levels"):
                extra += "; levels: " + ", ".join(c["levels"])
            elif c.get("n_levels"):
                extra += f"; {c['n_levels']} distinct text values"
            lines.append(f"- {c['name']} ({extra}): {c.get('description', '')}")
        lines.append("")
    lines += ["HYPOTHESIS", u["hypothesis"]]
    return "\n".join(lines)


def parse(text):
    m = re.findall(r"```json\s*(.*?)```", text or "", flags=re.S)
    cand = m[-1] if m else text
    try:
        return json.loads(cand)
    except Exception:  # noqa: BLE001
        i, j = (text or "").find("{"), (text or "").rfind("}")
        try:
            return json.loads(text[i:j + 1]) if i >= 0 else None
        except Exception:  # noqa: BLE001
            return None


def validate(u, obj, tc):
    errs, out = [], []
    if not isinstance(obj, dict) or not isinstance(obj.get("atomic_claims"), list) or not obj["atomic_claims"]:
        return [], ["the reply must be one JSON object with a non-empty list 'atomic_claims'"]
    tabs = {t["name"]: t for t in u["dictionary"]}
    for k, c in enumerate(obj["atomic_claims"]):
        if not isinstance(c, dict):
            errs.append(f"claim {k}: must be an object")
            out.append({"k": k, "class": None, "reason": None, "table": None, "ok": False, "spec_key": None, "err": "not an object"})
            continue
        r = {"k": k, "class": c.get("class"), "reason": c.get("reason"), "table": c.get("table"), "ok": None, "spec_key": None}
        if c.get("class") not in ("T", "U-dict", "U-form", "U-vague"):
            errs.append(f"claim {k}: class must be T, U-dict, U-form or U-vague")
        elif c.get("class") == "T":
            if c.get("table") not in tabs:
                errs.append(f"claim {k}: 'table' must be one of {list(tabs)}")
                r["ok"], r["err"] = False, "table"
            else:
                with _LOCK:
                    cols = tc.configure(tabs[c["table"]])
                    try:
                        spec = tc.compile_record(c.get("record"), "A1", cols)
                        r["ok"], r["spec_key"] = True, tc.spec_key(spec)
                        r["type"] = (c.get("record") or {}).get("type")
                    except tc.Invalid as e:
                        r["ok"], r["err"] = False, str(e)
                        errs.append(f"claim {k} (table {c['table']}): {e}")
        out.append(r)
    return out, errs


def process(u, client, model, outdir, arm):
    tc = COMPILER[arm]
    msgs = [{"role": "system", "content": PROMPT[arm].read_text()}, {"role": "user", "content": user_message(u)}]
    rec = {"unit_id": u["unit_id"], "item_ids": u["item_ids"], "dataset": u["dataset"], "domain": u["domain"],
           "hypothesis": u["hypothesis"], "in_popper_subset": u["in_popper_subset"], "model": model, "arm": arm, "attempts": []}
    for attempt in range(2):
        r = client.chat.completions.create(model=model, messages=msgs, temperature=0.0, max_tokens=MAX_TOKENS)
        text = r.choices[0].message.content or ""
        obj = parse(text)
        checks, errs = validate(u, obj, tc)
        rec["attempts"].append({"reply": text, "parsed": obj, "checks": checks, "errors": errs,
                                "finish": r.choices[0].finish_reason, "usage": r.usage.model_dump() if r.usage else None})
        if not errs:
            break
        if attempt == 0:
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "These parts of your reply do not compile:\n- " + "\n- ".join(errs) +
                      "\nReturn the corrected complete JSON object in the same format. If a claim cannot be expressed in the "
                      "grammar, give its U class and reason instead."}]
    rec["final"] = rec["attempts"][-1]
    tmp = outdir / f"{u['unit_id']}.json.tmp"
    json.dump(rec, open(tmp, "w"), indent=1)
    tmp.replace(outdir / f"{u['unit_id']}.json")
    return "ok" if not rec["final"]["errors"] else "invalid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(PROMPT), required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--exp-suffix", default="")
    a = ap.parse_args()
    S = json.load(open(XG / "split.json"))
    keep = {"dev": set(S["dev_unit_ids"]), "heldout": set(S["heldout_unit_ids"]),
            "all": set(S["dev_unit_ids"]) | set(S["heldout_unit_ids"])}[a.split]
    U = [u for u in units() if u["unit_id"] in keep]
    if a.only:
        U = [u for u in U if u["unit_id"] in set(a.only.split(","))]
    out = XG / "runs" / f"{a.arm}_{a.key}{a.exp_suffix}"
    out.mkdir(parents=True, exist_ok=True)
    todo = [u for u in U if not (out / f"{u['unit_id']}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="EMPTY", timeout=3600, max_retries=1)
    print(f"[{time.strftime('%H:%M:%S')}] {out.name}: split {a.split}, {len(U)} units, {len(todo)} to do", flush=True)
    st, t0 = Counter(), time.time()

    def job(u):
        try:
            return process(u, client, a.model, out, a.arm)
        except Exception as e:  # noqa: BLE001
            print(f"  {u['unit_id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, s in enumerate(ex.map(job, todo), start=1):
            st[s] += 1
            if k % 20 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)}", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] {out.name} done: {dict(st)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
