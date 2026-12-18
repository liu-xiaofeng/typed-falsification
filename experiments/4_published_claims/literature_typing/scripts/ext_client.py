#!/usr/bin/env python3
"""Fig 2 external-validity typing client: the FROZEN Fig 2 single-turn typing procedure (typed_falsification/scripts/
typed_client.process, imported read-only: same request, parsing, compile check, one retry, temperature 0), with this
experiment's units, output directory and arm prompt. Arms: A1, A2 (frozen typed_falsification prompts) and A1s (A1 + one scope
rule, prompts/system_A1s.txt; compiled and rendered exactly as A1). Restartable; prints progress counts only.
usage: ext_client.py --exp L_A1_q38 --arm A1|A2|A1s --units units/L_test.jsonl --ports 20001,20002 --model NAME
                     [--workers 128] [--only id1,id2] [--deadline-epoch T]
"""
import argparse
import concurrent.futures as cf
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
FT = ROOT.parents[2] / "typed_falsification"
sys.path.insert(0, str(FT / "scripts"))
import typed_client as tc  # noqa: E402
from openai import OpenAI  # noqa: E402

PROMPT = {"A1": FT / "prompts/system_A1.txt", "A2": FT / "prompts/system_A2.txt", "A1s": ROOT / "prompts/system_A1s.txt"}
BASE_ARM = {"A1": "A1", "A2": "A2", "A1s": "A1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--arm", required=True, choices=sorted(PROMPT))
    ap.add_argument("--units", required=True)
    ap.add_argument("--ports", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--only", default="")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    a = ap.parse_args()
    out = ROOT / "runs" / a.exp
    out.mkdir(parents=True, exist_ok=True)
    system = open(PROMPT[a.arm]).read()
    U = [json.loads(l) for l in open(a.units)]
    if a.only:
        keep = set(a.only.split(","))
        U = [u for u in U if u["unit_id"] in keep]
    todo = [u for u in U if not (out / f"{u['unit_id']}.json").exists()]
    clients = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="EMPTY", max_retries=0) for p in a.ports.split(",")]
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {len(U)} units, {len(todo)} to do, arm {a.arm}", flush=True)
    st, t0 = Counter(), time.time()

    def job(i, u):
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            return "skipped", 0
        try:
            return tc.process(u, BASE_ARM[a.arm], system, clients[i % len(clients)], a.model, out)
        except Exception as e:  # noqa: BLE001  (no result file -> retried by a later run)
            print(f"  unit {u['unit_id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error", 0

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i, u) for i, u in enumerate(todo)]
        for k, f in enumerate(cf.as_completed(futs), start=1):
            s, _ = f.result()
            st[s] += 1
            if k % 100 == 0 or k == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(todo)} {dict(st)} ({(time.time() - t0) / k:.2f} s/unit wall)",
                      flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp} done: {dict(st)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
