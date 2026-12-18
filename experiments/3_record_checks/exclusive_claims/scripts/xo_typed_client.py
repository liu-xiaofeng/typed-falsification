#!/usr/bin/env python3
"""XO copy of experiments/1_sequential_agent/social_science_and_genetics/typed/scripts/xd_typed_client.py (2026-12-13; prespecified_XO.txt). Identical request, parsing,
validation and retry logic (one single-turn request per unit at temperature 0; a reply that does not compile is returned
once with the error message). Changes, all for the XO arm:
  * the compiler used for validation is the unit's field copy with the added type "exclusive"
    (experiments/3_record_checks/exclusive_claims/scripts/cores, via xo_core.core; fields ad, soc, gen, nh and the development dictionary "dev");
  * the system prompt is the file given by --system (A1: typed_falsification/prompts/system_A1.txt, read in place;
    A1x: experiments/3_record_checks/exclusive_claims/prompts/system_A1x.txt); its sha256 is recorded in every run file; records are compiled as arm A1;
  * the dataset directory of a unit is its absolute "ds_dir" (only metadata.json is read: column names and descriptions);
  * results go to experiments/3_record_checks/exclusive_claims/typed/runs/<exp>/<unit_id>.json.
Restartable: units with a result file are skipped. Prints progress counts and throughput only.

usage: xo_typed_client.py --exp A1x_q38_new --system experiments/3_record_checks/exclusive_claims/prompts/system_A1x.txt --units experiments/3_record_checks/exclusive_claims/units/units_new.jsonl
                          --per-unit --ports 20001 --model local-qwen3.8-27b [--workers 32] [--domains ad,soc,gen,nh]
                          [--only id1,id2] [--limit N] [--gold-as-reply] [--deadline-epoch T]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import sys  # noqa: E402
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402

TY = X.XO / "typed"                                # experiments/3_record_checks/exclusive_claims/typed
core = X.core                                      # patched field copies (type "exclusive" added)
MAX_TOKENS = 16384
_DICT = {}


def render_dictionary(dom: str, ds_dir: Path, arm: str) -> str:
    """identical to typed_falsification typed_client.render_dictionary, with the domain's POLARITY / SUBGROUPS / CATEGORICAL"""
    key = (dom, str(ds_dir), arm)
    if key in _DICT:
        return _DICT[key]
    c = core(dom)
    md = json.load(open(ds_dir / "metadata.json"))
    d = md["datasets"][0]
    lines = [f"DATA DICTIONARY (dataset {d['name']}): {d['description']}", "", "Columns:"]
    for col in d["columns"]["raw"]:
        tag = " [worse/better]" if (arm == "A1" and col["name"] in c.POLARITY) else ""
        lines.append(f"- {col['name']}{tag}: {col['description']}")
    lines += ["", "Named subgroups:"] + [f"- {k}: {v}" for k, v in c.SUBGROUPS.items()]
    lines += ["", "Categorical columns and their levels: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in c.CATEGORICAL.items())]
    _DICT[key] = "\n".join(lines)
    return _DICT[key]


def parse_record(text: str, Invalid) -> dict:
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.S)
    cand = blocks[-1] if blocks else None
    if cand is None:
        i, j = (text or "").find("{"), (text or "").rfind("}")
        if i < 0 or j <= i:
            raise Invalid("no JSON object found in the reply")
        cand = text[i:j + 1]
    try:
        return json.loads(cand)
    except json.JSONDecodeError as e:
        raise Invalid(f"the JSON could not be parsed ({e.msg})")


def call(client, model, messages, retries=3):
    last = None
    for k in range(retries):
        try:
            t0 = time.time()
            r = client.chat.completions.create(model=model, messages=messages, temperature=0.0, max_tokens=MAX_TOKENS,
                                               timeout=1800)
            m = r.choices[0].message
            extra = getattr(m, "model_extra", None) or {}
            reasoning = getattr(m, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning") or ""
            u = r.usage
            return dict(content=m.content or "", reasoning=reasoning, finish_reason=r.choices[0].finish_reason,
                        prompt_tokens=getattr(u, "prompt_tokens", None), completion_tokens=getattr(u, "completion_tokens", None),
                        seconds=round(time.time() - t0, 2))
        except Exception as e:  # network / server errors: back off and retry
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"request failed after {retries} tries: {type(last).__name__}: {last}")


def gold_reply(u):
    return dict(content="```json\n" + json.dumps(u["gold"][0]) + "\n```", reasoning="", finish_reason="stop",
                prompt_tokens=0, completion_tokens=0, seconds=0.0)


def write(out_dir, out):
    tmp = out_dir / f".{out['unit_id']}.json.tmp"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, out_dir / f"{out['unit_id']}.json")


def process(u, arm, system, sys_hash, client, model, out_dir, gold_as_reply):
    c = core(u["dom"])
    ds = Path(u["ds_dir"])
    cols = c.dictionary_columns(ds)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": render_dictionary(u["dom"], ds, arm) + f"\n\nCLAIM: \"{u['claim']}\"\n\nReturn the typed record."}]
    attempts, record, status, key, err = [], None, "invalid", None, None
    t0 = time.time()
    for a in range(2):
        res = gold_reply(u) if gold_as_reply else call(client, model, messages)
        try:
            rec = parse_record(res["content"], c.Invalid)
            if isinstance(rec, dict) and rec.get("type") == "untypable":
                record, status, err = rec, "untypable", None
                attempts.append({**res, "error": None})
                break
            spec = c.compile_record(rec, arm, cols)
            record, status, key, err = rec, "ok", c.spec_key(spec), None
            attempts.append({**res, "error": None})
            break
        except c.Invalid as e:
            err = str(e)
            attempts.append({**res, "error": err})
            if res["finish_reason"] == "length":
                err = "reply truncated at max_tokens; " + err
            messages = messages + [{"role": "assistant", "content": res["content"]},
                                   {"role": "user", "content": f"The record could not be compiled: {err}. Return a corrected "
                                                               f"record (one JSON object in a ```json code block)."}]
    out = dict(unit_id=u["unit_id"], dom=u["dom"], arm=arm, model=("gold-as-reply" if gold_as_reply else model), status=status,
               record=record, spec_key=key, error=err, n_attempts=len(attempts), attempts=attempts,
               seconds=round(time.time() - t0, 2), system_sha256=sys_hash, shared_from=None,
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    write(out_dir, out)
    return out


def copy_to(out, u, out_dir):
    o = dict(out, unit_id=u["unit_id"], shared_from=out["unit_id"], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if o["status"] == "ok":   # recompute the key with the unit's own dictionary (identical within a domain, checked anyway)
        c = core(u["dom"])
        o["spec_key"] = c.spec_key(c.compile_record(o["record"], o["arm"], c.dictionary_columns(Path(u["ds_dir"]))))
    write(out_dir, o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--arm", default="A1", choices=["A1", "A2"])
    ap.add_argument("--units", required=True)
    ap.add_argument("--system", required=True, help="system prompt file")
    ap.add_argument("--ports", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--domains", default="ad,soc,gen,nh,dev")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0, help="at most N typing requests (groups) in this call")
    ap.add_argument("--per-unit", action="store_true", help="one request per unit (AD behaviour) instead of per unique input")
    ap.add_argument("--gold-as-reply", action="store_true", help="dry test: no model; the reply is the gold record")
    ap.add_argument("--deadline-epoch", type=float, default=0, help="do not START new requests after this time")
    a = ap.parse_args()
    if not a.gold_as_reply and not (a.ports and a.model):
        raise SystemExit("--ports and --model are required (or --gold-as-reply)")
    out_dir = TY / "runs" / a.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    system = open(a.system).read()
    sys_hash = hashlib.sha256(system.encode()).hexdigest()
    doms = set(a.domains.split(","))
    U = [u for u in map(json.loads, open(a.units)) if u["dom"] in doms]
    if a.only:
        keep = set(a.only.split(","))
        U = [u for u in U if u["unit_id"] in keep]
    groups = defaultdict(list)          # typing input -> units (sorted by unit id; the first is typed)
    for u in sorted(U, key=lambda x: x["unit_id"]):
        groups[(u["unit_id"],) if a.per_unit else (u["dom"], u["claim"], u["dict_id"])].append(u)
    done = lambda u: (out_dir / f"{u['unit_id']}.json").exists()  # noqa: E731
    # complete copies of groups whose typed unit already exists
    n_copied = 0
    for g in groups.values():
        rep = next((u for u in g if done(u) and json.load(open(out_dir / f"{u['unit_id']}.json")).get("shared_from") is None), None)
        if rep is not None:
            out = json.load(open(out_dir / f"{rep['unit_id']}.json"))
            for u in g:
                if not done(u):
                    copy_to(out, u, out_dir)
                    n_copied += 1
    todo = [g for g in groups.values() if not all(done(u) for u in g)]
    if a.limit:
        todo = todo[:a.limit]
    clients = []
    if not a.gold_as_reply:
        from openai import OpenAI
        clients = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="EMPTY", max_retries=0) for p in a.ports.split(",")]
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {len(U)} units in {len(groups)} typing inputs; {len(todo)} inputs to do; "
          f"{n_copied} copies completed from earlier replies; {len(clients)} server(s); {a.workers} workers"
          f"{' [GOLD-AS-REPLY DRY TEST]' if a.gold_as_reply else ''}", flush=True)
    st, tok = Counter(), Counter()
    lock = threading.Lock()
    t0 = time.time()

    def job(i, g):
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            return "skipped", 0
        try:
            out = process(g[0], a.arm, system, sys_hash, clients[i % len(clients)] if clients else None, a.model, out_dir,
                          a.gold_as_reply)
            for u in g[1:]:
                copy_to(out, u, out_dir)
            return out["status"], sum((x.get("completion_tokens") or 0) for x in out["attempts"])
        except Exception as e:  # leave the group undone (no result file) so a later run retries it
            print(f"  unit {g[0]['unit_id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error", 0

    with cf.ThreadPoolExecutor(max(1, a.workers)) as ex:
        futs = [ex.submit(job, i, g) for i, g in enumerate(todo)]
        last = 0
        for f in cf.as_completed(futs):
            s, k = f.result()
            with lock:
                st[s] += 1
                tok["c"] += k
                n = sum(st.values())
            if time.time() - last > 60 or n == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {n}/{len(todo)} inputs done {dict(st)}; {el / 60:.1f} min; "
                      f"{tok['c'] / max(el, 1):.0f} completion tok/s", flush=True)
                last = time.time()
    n_files = sum(done(u) for u in U)
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp} finished: inputs {dict(st)}; unit result files {n_files}/{len(U)}", flush=True)


if __name__ == "__main__":
    main()
