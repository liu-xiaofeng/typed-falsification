#!/usr/bin/env python3
"""Fig 2 typing client: for every unit, ONE single-turn request (claim + data dictionary, no data) to a local vLLM
server; the reply must be one typed record; the system validates/compiles it (typed_core.compile_record) and, if it
does not compile, sends the error back once (one retry). Untypable -> no retry.
Restartable: a unit whose runs/<exp>/<unit_id>.json exists is skipped. Results are written atomically.
Sampling as in the POPPER runs: temperature 0.0, server-side chat template (thinking setting of the serving profile).
Prints progress counts and throughput only.

usage: typed_client.py --exp A1_q38 --arm A1 --units units/units.jsonl --ports 20001,20002 --model local-qwen3.8-27b
                       [--workers 64] [--only id1,id2] [--limit N] [--deadline-epoch T]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = ROOT.parent / "experiments/1_sequential_agent/imaging_test_beds"
sys.path.insert(0, str(ROOT / "scripts"))
from typed_core import CATEGORICAL, POLARITY, SUBGROUPS, Invalid, compile_record, dictionary_columns, spec_key  # noqa: E402

from openai import OpenAI  # noqa: E402

MAX_TOKENS = 16384
_DICT = {}


def render_dictionary(ds_dir: Path, arm: str) -> str:
    key = (str(ds_dir), arm)
    if key in _DICT:
        return _DICT[key]
    md = json.load(open(ds_dir / "metadata.json"))
    d = md["datasets"][0]
    lines = [f"DATA DICTIONARY (dataset {d['name']}): {d['description']}", "", "Columns:"]
    for c in d["columns"]["raw"]:
        tag = " [worse/better]" if (arm == "A1" and c["name"] in POLARITY) else ""
        lines.append(f"- {c['name']}{tag}: {c['description']}")
    lines += ["", "Named subgroups:"] + [f"- {k}: {v}" for k, v in SUBGROUPS.items()]
    lines += ["", "Categorical columns and their levels: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in CATEGORICAL.items())]
    _DICT[key] = "\n".join(lines)
    return _DICT[key]


def parse_record(text: str) -> dict:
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


def process(u, arm, system, client, model, out_dir):
    ds = G / u["dataset"]
    cols = dictionary_columns(ds)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": render_dictionary(ds, arm) + f"\n\nCLAIM: \"{u['claim']}\"\n\nReturn the typed record."}]
    attempts, record, status, key, err = [], None, "invalid", None, None
    t0 = time.time()
    for a in range(2):
        res = call(client, model, messages)
        try:
            rec = parse_record(res["content"])
            if isinstance(rec, dict) and rec.get("type") == "untypable":
                record, status, err = rec, "untypable", None
                attempts.append({**res, "error": None})
                break
            spec = compile_record(rec, arm, cols)
            record, status, key, err = rec, "ok", spec_key(spec), None
            attempts.append({**res, "error": None})
            break
        except Invalid as e:
            err = str(e)
            attempts.append({**res, "error": err})
            if res["finish_reason"] == "length":
                err = "reply truncated at max_tokens; " + err
            messages = messages + [{"role": "assistant", "content": res["content"]},
                                   {"role": "user", "content": f"The record could not be compiled: {err}. Return a corrected "
                                                               f"record (one JSON object in a ```json code block)."}]
    out = dict(unit_id=u["unit_id"], arm=arm, model=model, status=status, record=record, spec_key=key, error=err,
               n_attempts=len(attempts), attempts=attempts, seconds=round(time.time() - t0, 2),
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = out_dir / f".{u['unit_id']}.json.tmp"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, out_dir / f"{u['unit_id']}.json")
    return status, sum((x.get("completion_tokens") or 0) for x in attempts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--arm", required=True, choices=["A1", "A2"])
    ap.add_argument("--units", default=str(ROOT / "units/units.jsonl"))
    ap.add_argument("--ports", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--deadline-epoch", type=float, default=0, help="do not START new units after this time")
    a = ap.parse_args()
    out_dir = ROOT / "runs" / a.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    system = open(ROOT / f"prompts/system_{a.arm}.txt").read()
    U = [json.loads(l) for l in open(a.units)]
    if a.only:
        keep = set(a.only.split(","))
        U = [u for u in U if u["unit_id"] in keep]
    todo = [u for u in U if not (out_dir / f"{u['unit_id']}.json").exists()]
    if a.limit:
        todo = todo[:a.limit]
    clients = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="EMPTY", max_retries=0) for p in a.ports.split(",")]
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {len(U)} units, {len(todo)} to do, {len(clients)} server(s), "
          f"{a.workers} workers", flush=True)
    lock, stats = threading.Lock(), dict(done=0, tok=0, err=0)
    from collections import Counter
    st = Counter()
    t0 = time.time()

    def job(i, u):
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            return "skipped", 0
        try:
            return process(u, a.arm, system, clients[i % len(clients)], a.model, out_dir)
        except Exception as e:  # leave the unit undone (no result file) so a later run retries it
            print(f"  unit {u['unit_id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error", 0

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i, u) for i, u in enumerate(todo)]
        last = 0
        for f in cf.as_completed(futs):
            s, tok = f.result()
            with lock:
                st[s] += 1
                stats["tok"] += tok
                n = sum(st.values())
            if time.time() - last > 60 or n == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {n}/{len(todo)} done {dict(st)}; {el / 60:.1f} min; "
                      f"{stats['tok'] / max(el, 1):.0f} completion tok/s; {n / max(el, 1) * 60:.1f} units/min", flush=True)
                last = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp} finished: {dict(st)}", flush=True)


if __name__ == "__main__":
    main()
