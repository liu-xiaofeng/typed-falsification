#!/usr/bin/env python3
"""M4 occlusion typing client: the FROZEN Fig 2 single-turn typing procedure (typed_falsification/scripts/typed_client.process,
imported read-only: same request, data dictionary, parsing, compile check, one retry, temperature 0) with the frozen
primary prompt (typed_falsification/prompts/system_A1.txt, system-owned sign) on the occluded units of units/oc_units.jsonl.
Restartable (a unit whose runs/<exp>/<unit_id>.json exists is skipped). Prints progress counts only.
usage: oc_client.py --exp oc_q38 --ports 20001 --model local-qwen3.8-27b [--workers 64] [--only-file ids.txt]
                    [--deadline-epoch T]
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
FT = ROOT.parents[3] / "typed_falsification"
sys.path.insert(0, str(FT / "scripts"))
import typed_client as tc  # noqa: E402
from openai import OpenAI  # noqa: E402

SYSTEM = FT / "prompts/system_A1.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--units", default=str(ROOT / "units/oc_units.jsonl"))
    ap.add_argument("--ports", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--only-file", default="")
    ap.add_argument("--deadline-epoch", type=float, default=0)
    a = ap.parse_args()
    out = ROOT / "runs" / a.exp
    out.mkdir(parents=True, exist_ok=True)
    system = open(SYSTEM).read()
    U = [json.loads(l) for l in open(a.units)]
    if a.only_file:
        keep = set(open(a.only_file).read().split())
        U = [u for u in U if u["unit_id"] in keep]
    todo = [u for u in U if not (out / f"{u['unit_id']}.json").exists()]
    clients = [OpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="EMPTY", max_retries=0) for p in a.ports.split(",")]
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {len(U)} units, {len(todo)} to do, {a.workers} workers", flush=True)
    st, tok, t0 = Counter(), [0], time.time()

    def job(i, u):
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            return "skipped", 0
        try:
            return tc.process(u, "A1", system, clients[i % len(clients)], a.model, out)
        except Exception as e:  # noqa: BLE001  (no result file -> retried by a later run)
            print(f"  unit {u['unit_id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return "error", 0

    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i, u) for i, u in enumerate(todo)]
        last = 0
        for f in cf.as_completed(futs):
            s, k = f.result()
            st[s] += 1
            tok[0] += k
            n = sum(st.values())
            if time.time() - last > 60 or n == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {a.exp}: {n}/{len(todo)} {dict(st)}; {el / 60:.1f} min; "
                      f"{tok[0] / max(el, 1):.0f} completion tok/s; {n / max(el, 1) * 60:.1f} units/min", flush=True)
                last = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {a.exp} finished: {dict(st)}", flush=True)


if __name__ == "__main__":
    main()
