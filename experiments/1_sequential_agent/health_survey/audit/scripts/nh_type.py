#!/usr/bin/env python3
"""NH-AUDIT typing client (§16 O1; D3, D6). One unit = one paper's primary claim. Grammar arms use the FROZEN XG copies
in typed/ (hash-identical to the experiments/3_record_checks/extended_grammar FREEZE block):
  original  typed/system_original.txt + typed/typed_core_db.py
  extended  typed/system_XG.txt       + typed/typed_core_xg.py
user_message / parse / validate / one-retry protocol copied verbatim from typed/xg_annotate.py (functions below are
identical apart from the dictionary source). Sampling as XG: temperature 0, max_tokens 16384, server-side template.
Dictionary = metadata only (lib/nh_paper.paper_spec columns + builder columns, typed by lib/nh_typedview from the CDC
codebooks); no data value is read. Claim = Qwen3.8 extraction record (primary for BOTH typers, D6) + one context line
(cycles and population as extracted). Restartable (one file per paper in runs/typing_<arm>_<key>/).
usage: nh_type.py --arm extended --key q38 --port P --model NAME [--extraction runs/extract_q38] [--workers 16]
       nh_type.py --arm original --key gold --gold dry/gold_typing_original.jsonl --extraction dry/dry_extraction_manual.jsonl
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
AUD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUD / "typed"))
sys.path.insert(0, str(AUD / "lib"))
import typed_core_db as tc_orig  # noqa: E402
import typed_core_xg as tc_xg  # noqa: E402
import nh_paper as NP  # noqa: E402
import nh_typedview as TV  # noqa: E402

MAX_TOKENS = 16384
PROMPT = {"original": AUD / "typed/system_original.txt", "extended": AUD / "typed/system_XG.txt"}
COMPILER = {"original": tc_orig, "extended": tc_xg}
_LOCK = threading.Lock()
DOMAIN = "Public health survey (NHANES, US National Health and Nutrition Examination Survey, public-use files)"


def user_message(u):
    """identical to XD-C cov_annotate.user_message / xg_annotate.user_message"""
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


def context_line(pc):
    pop = pc.get("population") or {}
    bits = []
    if pop.get("age_min") is not None or pop.get("age_max") is not None:
        bits.append(f"age {pop.get('age_min') if pop.get('age_min') is not None else '?'}"
                    f"-{pop.get('age_max') if pop.get('age_max') is not None else '?'} years")
    if pop.get("sex") in ("female", "male"):
        bits.append(pop["sex"] + "s")
    if pop.get("condition"):
        bits.append(str(pop["condition"]))
    cyc = pc.get("cycles_stated")
    return f"(Context from the abstract: NHANES {cyc or 'cycles not stated'}; population: {', '.join(bits) or 'not stated'}.)"


def load_extractions(src):
    out = {}
    p = Path(src)
    if p.is_dir():
        for f in p.glob("*.json"):
            r = json.load(open(f))
            if r.get("extraction") and not r.get("errors"):
                out[r["paper_id"]] = r["extraction"]
    else:
        for x in open(p):
            r = json.loads(x)
            out[r["paper_id"]] = r
    return out


def build_units(extr, only=None):
    corpus = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_corpus.jsonl")}
    pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_prescreen.jsonl")}
    units = []
    for pid in sorted(extr):
        if only and pid not in only:
            continue
        if pre[pid]["prescreen_class"] in ("not_continuous_nhanes", "retracted"):
            continue
        e = extr[pid]
        spec = NP.paper_spec(corpus[pid], pre[pid], e)
        cols = spec["raw_vars"] + spec["derived"] + ["marital", "crp", "cycle"]
        cols = list(dict.fromkeys(c for c in cols if c not in ("SEQN",)))
        desc = (f"One row per NHANES participant, cycles {', '.join(map(str, spec['cycles']))}; variables of the "
                f"modules this study used, NHANES coded answers as labelled categories, refusals and don't-know as missing.")
        tab = TV.dictionary(cols, spec["cycles"], f"nhanes_{pid}", desc)
        units.append({"unit_id": pid, "item_ids": [pid], "dataset": f"nhanes_{pid}", "domain": DOMAIN,
                      "dictionary": [tab], "hypothesis": e["primary_claim"]["claim_text_verbatim"] + "\n" +
                      context_line(e["primary_claim"]), "in_popper_subset": None, "cycles": spec["cycles"]})
    return units


class _Gold:
    """--gold: the hand-coded reply is returned as the model reply (dry test, no model)."""

    def __init__(self, path):
        self.replies = {json.loads(x)["paper_id"]: json.loads(x)["reply"] for x in open(path)}


def process(u, client, model, outdir, arm, gold=None):
    tc = COMPILER[arm]
    msgs = [{"role": "system", "content": PROMPT[arm].read_text()}, {"role": "user", "content": user_message(u)}]
    rec = {"unit_id": u["unit_id"], "dataset": u["dataset"], "hypothesis": u["hypothesis"], "model": model, "arm": arm,
           "n_dictionary_columns": len(u["dictionary"][0]["columns"]), "attempts": []}
    for attempt in range(2):
        if gold is not None:
            text, finish, usage = json.dumps(gold.replies[u["unit_id"]]), "gold", None
        else:
            r = client.chat.completions.create(model=model, messages=msgs, temperature=0.0, max_tokens=MAX_TOKENS)
            text, finish = r.choices[0].message.content or "", r.choices[0].finish_reason
            usage = r.usage.model_dump() if r.usage else None
        obj = parse(text)
        checks, errs = validate(u, obj, tc)
        rec["attempts"].append({"reply": text, "parsed": obj, "checks": checks, "errors": errs, "finish": finish,
                                "usage": usage})
        if not errs or gold is not None:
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
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--model", default="gold")
    ap.add_argument("--extraction", default=str(AUD / "runs/extract_q38"))
    ap.add_argument("--gold", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    extr = load_extractions(a.extraction)
    U = build_units(extr, set(a.only.split(",")) if a.only else None)
    out = AUD / "runs" / f"typing_{a.arm}_{a.key}"
    out.mkdir(parents=True, exist_ok=True)
    todo = [u for u in U if not (out / f"{u['unit_id']}.json").exists()]
    print(f"arm {a.arm} key {a.key}: units {len(U)}, to do {len(todo)}; median dictionary columns "
          f"{sorted(len(u['dictionary'][0]['columns']) for u in U)[len(U) // 2] if U else 0}")
    gold = _Gold(a.gold) if a.gold else None
    client = None
    if gold is None:
        from openai import OpenAI
        client = OpenAI(base_url=f"http://127.0.0.1:{a.port}/v1", api_key="EMPTY", timeout=3600, max_retries=2)
    cnt = Counter()
    with cf.ThreadPoolExecutor(1 if gold else a.workers) as ex:
        for st in ex.map(lambda u: process(u, client, a.model, out, a.arm, gold), todo):
            cnt[st] += 1
    cls = Counter()
    for f in out.glob("*.json"):
        r = json.load(open(f))
        for c in r["final"]["checks"]:
            cls[(c["class"], c["ok"])] += 1
    print("done:", dict(cnt), "| atomic claims (class, compiled):", dict(cls))


if __name__ == "__main__":
    main()
