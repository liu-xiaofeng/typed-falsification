#!/usr/bin/env python3
"""A1c (operationalisation-codebook) typing client.

Identical to the frozen single-turn procedure of typed_falsification/scripts/typed_client.process (same request, dictionary
rendering with A1 polarity tags, record parsing, temperature 0, max_tokens, one retry with the compile error,
untypable -> no retry), with two differences that the A1c prompt (prompts/system_A1c.txt) introduces:
  1. a "column" value may be a LIST of alternative operationalisations; the record is expanded into one record per
     combination (scripts/lit_gold.expand, the same expansion used for gold lists) and EVERY expansion must compile with
     the frozen compiler (typed_core.compile_record, arm A1). At most MAX_ALT expansions.
  2. an optional top-level "assumptions" list (codebook codes). The compiler ignores unknown top-level keys; the codes
     are stored for audit and are not validated (an unknown code does not trigger a retry).
Public claim text and dictionary metadata only; no data are read. Restartable; prints progress counts only.
usage: a1c_client.py --exp F_A1c_q38 --units units/F.jsonl --ports 20001,20002 --model NAME [--workers 128]
                     [--only id1,id2] [--deadline-epoch T]
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
sys.path.insert(0, str(FT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))
import typed_client as tc  # noqa: E402
from typed_core import Invalid, compile_record, dictionary_columns, spec_key  # noqa: E402
import lit_gold as lg  # noqa: E402
from openai import OpenAI  # noqa: E402

PROMPT = ROOT / "prompts/system_A1c.txt"
MAX_ALT = 12


def compile_alternatives(rec, cols):
    """Expand column lists and compile every alternative; return the list of spec keys (raises Invalid)."""
    if not isinstance(rec, dict):
        raise Invalid("the record must be a JSON object")
    alts = lg.expand(rec)
    if len(alts) > MAX_ALT:
        raise Invalid(f"too many alternative operationalisations ({len(alts)} > {MAX_ALT}); give fewer columns")
    keys = []
    for k, r in enumerate(alts):
        try:
            keys.append(spec_key(compile_record(r, "A1", cols)))
        except Invalid as e:
            raise Invalid(str(e) if len(alts) == 1 else f"alternative {k + 1} of {len(alts)}: {e}")
    return keys


def process(u, system, client, model, out_dir):
    ds = tc.G / u["dataset"]
    cols = dictionary_columns(ds)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": tc.render_dictionary(ds, "A1") + f"\n\nCLAIM: \"{u['claim']}\"\n\nReturn the typed record."}]
    attempts, record, status, keys, err = [], None, "invalid", None, None
    t0 = time.time()
    for a in range(2):
        res = tc.call(client, model, messages)
        try:
            rec = tc.parse_record(res["content"])
            if isinstance(rec, dict) and rec.get("type") == "untypable":
                record, status, err = rec, "untypable", None
                attempts.append({**res, "error": None})
                break
            keys = compile_alternatives(rec, cols)
            record, status, err = rec, "ok", None
            attempts.append({**res, "error": None})
            break
        except Invalid as e:
            err, keys = str(e), None
            attempts.append({**res, "error": err})
            if res["finish_reason"] == "length":
                err = "reply truncated at max_tokens; " + err
            messages = messages + [{"role": "assistant", "content": res["content"]},
                                   {"role": "user", "content": f"The record could not be compiled: {err}. Return a corrected "
                                                               f"record (one JSON object in a ```json code block)."}]
    out = dict(unit_id=u["unit_id"], arm="A1c", model=model, status=status, record=record,
               spec_key=keys[0] if keys else None, spec_keys=keys, n_alternatives=len(keys) if keys else 0,
               assumptions=(record or {}).get("assumptions") if isinstance(record, dict) else None, error=err,
               n_attempts=len(attempts), attempts=attempts, seconds=round(time.time() - t0, 2),
               finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = out_dir / f".{u['unit_id']}.json.tmp"
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, out_dir / f"{u['unit_id']}.json")
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--ports", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--only", default="")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    a = ap.parse_args()
    out = ROOT / "runs" / a.exp
    out.mkdir(parents=True, exist_ok=True)
    system = open(PROMPT).read()
    U = [json.loads(l) for l in open(a.units)]
    if a.only:
        keep = set(a.only.split(","))
        U = [u for u in U if u["unit_id"] in keep]
    todo = [u for u in U if not (out / f"{u['unit_id']}.json").exists()]
    clients = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="EMPTY", max_retries=0) for p in a.ports.split(",")]
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {len(U)} units, {len(todo)} to do, arm A1c", flush=True)
    st, t0 = Counter(), time.time()

    def job(i, u):
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            return "skipped"
        try:
            return process(u, system, clients[i % len(clients)], a.model, out)
        except Exception as e:  # noqa: BLE001  (no result file -> retried by a later run)
            print(f"  unit {u['unit_id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error"

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i, u) for i, u in enumerate(todo)]
        for k, f in enumerate(cf.as_completed(futs), start=1):
            st[f.result()] += 1
            if k % 100 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)} ({(time.time() - t0) / k:.2f} s/unit wall)",
                      flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp} done: {dict(st)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
