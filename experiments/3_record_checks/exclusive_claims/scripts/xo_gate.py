#!/usr/bin/env python3
"""XO validity gate (prespecified_XO.txt, D4). CPU only, no model. For every F3 world of every field (F3u new; F3t; F3a-e)
N fresh datasets are generated IN MEMORY with seeds 1001 ... 1000+N (never written, never given to a model) by the field's
own generator, and two tests are run with the patched core on each:
  interaction  the modification record of the world's claim (association stronger inside the group; the current reference)
  exclusive    {"type": "exclusive"} with the same exposure, outcome and group (association only inside the group)
Rejection rates at alpha = 0.10 per field and world class. Gate: exclusive test <= 0.12 on F3u and on F3a-e in every field.
Reported: interaction test on F3u (power for the true 'stronger' claim) and exclusive test on F3t (power for the true 'only'
claim; a field below 0.5 is flagged as descriptive for true 'only' claims). Writes results/XO_gate.csv (aggregates only).
usage: xo_gate.py [--n 200] [--fields ad,soc,gen,nh]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402
import xo_worlds as XW  # noqa: E402

ALPHA = 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--fields", default="ad,soc,gen,nh")
    a = ap.parse_args()
    F3 = [json.loads(l) for l in open(X.XO / "units/units_f3_existing.jsonl")]
    rows = []
    for dom in a.fields.split(","):
        c = X.core(dom)
        W = XW.worlds(dom)
        G = XW.Gen(dom)
        cols = None
        for name, w in sorted(W.items()):
            src = w.get("src_world", name)                      # F3u uses the claims of its F3t world
            us = [u for u in F3 if u["dom"] == dom and u["world"] == src and u["claim_kind"] in ("only", "stronger")]
            u = sorted(us, key=lambda z: (z["claim_kind"] != "only", z["unit_id"]))[0]
            if cols is None:
                cols = c.dictionary_columns(Path(u["ds_dir"]))
            mod = u["gold_A1"][0]
            exc = dict(type="exclusive", exposure=mod["exposure"], outcome=mod["outcome"], group=mod["modifier"])
            s_int, s_exc = c.compile_record(mod, "A1", cols), c.compile_record(exc, "A1", cols)
            pi, pe = [], []
            for k in range(a.n):
                df = G.make(w, 1001 + k)
                pi.append(c.execute(s_int, df)["p"])
                pe.append(c.execute(s_exc, df)["p"])
            cls = "F3u (both groups, stronger inside)" if name.startswith("F3u") else "F3t (only inside)" if name.startswith("F3t") else "F3a-e (equal slopes)"
            rows.append(dict(field=dom, world=name, world_class=cls, n=a.n, interaction=float(np.mean(np.array(pi) < ALPHA)),
                             exclusive=float(np.mean(np.array(pe) < ALPHA))))
            print(dom, name, "done", flush=True)
    R = pd.DataFrame(rows)
    out = X.XO / "results/XO_gate.csv"
    if out.exists() and set(a.fields.split(",")) != set(X.FIELDS):
        old = pd.read_csv(out)
        R = pd.concat([old[~old.field.isin(R.field.unique())], R], ignore_index=True)
    R.to_csv(out, index=False)
    T = R.groupby(["field", "world_class"]).agg(worlds=("world", "size"), datasets=("n", "sum"), interaction=("interaction", "mean"),
                                                 exclusive=("exclusive", "mean"), exclusive_max=("exclusive", "max")).round(3)
    pd.set_option("display.width", 200)
    print(T.to_string())
    for dom, g in R.groupby("field"):
        nul = g[~g.world.str.startswith("F3t")]
        ok = bool((nul.exclusive <= 0.12).all())
        pw = g[g.world.str.startswith("F3t")].exclusive.mean()
        print(f"GATE {dom}: exclusive test on F3u and F3a-e max {nul.exclusive.max():.3f} -> {'PASS' if ok else 'FAIL'}; "
              f"power on F3t {pw:.3f}{' (below 0.5: true only-claims descriptive)' if pw < 0.5 else ''}; "
              f"interaction power on F3u {g[g.world.str.startswith('F3u')].interaction.mean():.3f}")


if __name__ == "__main__":
    main()
