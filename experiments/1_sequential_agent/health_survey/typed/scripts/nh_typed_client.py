#!/usr/bin/env python3
"""[NH copy of experiments/1_sequential_agent/social_science_and_genetics/typed/scripts/xd_typed_client.py, 2026-11-19: one domain "nh" (experiments/1_sequential_agent/health_survey; compiler
experiments/1_sequential_agent/health_survey/scripts/typed_core_nh.py); dataset paths relative to experiments/1_sequential_agent/health_survey; results in experiments/1_sequential_agent/health_survey/typed/runs/<exp>/; otherwise
unchanged, incl. the AD system prompt read in place.]
XD copy of typed_falsification/scripts/typed_client.py (2026-11-19). Identical request, parsing, validation and retry logic;
changes, all for the XD domains:
  * the typed_core used for compilation / validation / the retry message is the unit's DOMAIN copy
    (soc: experiments/1_sequential_agent/social_science_and_genetics/soc/scripts/typed_core.py; gen: experiments/1_sequential_agent/social_science_and_genetics/gen/scripts/typed_core_gen.py), loaded per domain;
  * the dictionary block is rendered exactly as in the AD client, from the unit's metadata.json and the domain's
    grammar (polarity tags, named subgroups, categorical levels);
  * the system prompt is the AD file typed_falsification/prompts/system_<arm>.txt itself (read, not copied; sha256 recorded in
    every run file) - it contains no subgroup list (subgroups come with the dictionary), so no domain variant is needed;
  * dataset paths are relative to experiments/1_sequential_agent/social_science_and_genetics; results go to experiments/1_sequential_agent/social_science_and_genetics/typed/runs/<exp>/<unit_id>.json;
  * by default ONE request per unique (claim, dictionary) input; every unit sharing that input gets a copy of the reply
    (field "shared_from" = the unit that was typed). --per-unit sends one request per unit (the AD behaviour);
  * --gold-as-reply (dry test, no model): the reply is the unit's first gold record in a ```json block, then the normal
    parsing / compilation path; nothing is sent anywhere.
Restartable: units with a result file are skipped; a group whose typed unit exists but whose copies are missing is
completed without a new request. Prints progress counts and throughput only.

usage: xd_typed_client.py --exp A1_q38 [--arm A1] [--units experiments/1_sequential_agent/social_science_and_genetics/typed/units/units.jsonl] --ports 20001 --model local-qwen3.8-27b
                          [--workers 32] [--domains soc,gen] [--only id1,id2] [--limit N] [--per-unit] [--gold-as-reply]
                          [--deadline-epoch T]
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

TY = Path(__file__).resolve().parents[1]          # experiments/1_sequential_agent/health_survey/typed
XD = TY.parent                                     # experiments/1_sequential_agent/health_survey
PROMPTS = XD.parents[2] / "typed_falsification" / "prompts"     # AD prompts, read only
CORES = {"nh": XD / "scripts/typed_core_nh.py"}             # NH copy: one domain (experiments/1_sequential_agent/health_survey)
MAX_TOKENS = 16384
_CORE, _DICT = {}, {}


def core(dom):
    if dom not in _CORE:
        spec = importlib.util.spec_from_file_location(f"typed_core_{dom}", CORES[dom])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CORE[dom] = mod
    return _CORE[dom]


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
    ds = XD / u["dataset"]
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
        o["spec_key"] = c.spec_key(c.compile_record(o["record"], o["arm"], c.dictionary_columns(XD / u["dataset"])))
    write(out_dir, o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--arm", default="A1", choices=["A1", "A2"])
    ap.add_argument("--units", default=str(TY / "units/units.jsonl"))
    ap.add_argument("--ports", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--domains", default="nh")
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
    system = open(PROMPTS / f"system_{a.arm}.txt").read()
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
