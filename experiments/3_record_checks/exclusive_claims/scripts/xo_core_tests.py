#!/usr/bin/env python3
"""XO unit tests of the patched cores (no model; aggregates only).
T1 identity: for EVERY existing unit of the four fields (2,202), the unit's gold records compile to the same canonical key
   under the patched copy and the frozen core, and the gold test executed on the unit's own dataset returns the same P
   value, statistic and n (exact float equality), or raises NotEstimable in both.
T2 exclusive test on synthetic data (n = 400, two groups of 200, x ~ N(0,1), y = b_g x + 0.3 g + e): rejection rate at
   alpha = 0.10 over 400 simulated datasets for slopes (in, out) = (1,0) [true], (2,1), (1,1), (0,1), (1,1/3) [boundary],
   (1,-1/3) [boundary], (0,0), and with the claimed group on the indicator-0 side and with a negative claimed sign.
T3 a record of type exclusive compiles in every field's copy and is rejected by the frozen core.
usage: xo_core_tests.py [--skip-identity]
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xo_core as X  # noqa: E402


def t1():
    tot = Counter()
    for dom in X.FIELDS:
        c, o = X.core(dom), X.orig(dom)
        U = X.load_units(dom)
        cache = {}
        for u in sorted(U, key=lambda z: z["dataset"]):
            d = X.ds_dir(u)
            if str(d) not in cache:
                cache = {str(d): (o.load_dataset(d), o.dictionary_columns(d))}
            df, cols = cache[str(d)]
            for g in u["gold"]:
                so, sc = o.compile_record(g, "A1", cols), c.compile_record(g, "A1", cols)
                assert o.spec_key(so) == c.spec_key(sc), u["unit_id"]
                try:
                    ro = o.execute(so, df)
                except o.NotEstimable:
                    ro = None
                try:
                    rc = c.execute(sc, df)
                except c.NotEstimable:
                    rc = None
                assert (ro is None) == (rc is None), u["unit_id"]
                if ro is not None:
                    assert ro["p"] == rc["p"] and ro["stat"] == rc["stat"] and ro["n"] == rc["n"], u["unit_id"]
                tot[(dom, so["kind"])] += 1
        print(f"T1 {dom}: {len(U)} units, gold tests identical under the copy and the frozen core")
    print("T1 gold tests by field and kind:", dict(sorted(tot.items())))


def t2():
    c = X.core("soc")
    spec0 = dict(type="exclusive", y="y", y_mode="numeric", population=None, adjust=[], kind="exclusive",
                 x=[("col", "x", None)], modifier=("female", None))
    rng = np.random.default_rng(20261213)
    rows = []
    for b_in, b_out, side, s in [(1, 0, 1, 1), (2, 1, 1, 1), (1, 1, 1, 1), (0, 1, 1, 1), (1, 1 / 3, 1, 1), (1, -1 / 3, 1, 1),
                                 (0, 0, 1, 1), (1, 0, -1, 1), (2, 1, -1, 1), (-1, 0, 1, -1), (-2, -1, 1, -1), (1, 0, 1, -1)]:
        rej = 0
        for _ in range(400):
            g = np.repeat([1.0, 0.0], 200)
            x = rng.standard_normal(400)
            inside = (g == 1) if side > 0 else (g == 0)
            y = np.where(inside, b_in, b_out) * x * 0.35 + 0.3 * g + rng.standard_normal(400)
            df = pd.DataFrame({"x": x, "y": y, "sex": np.where(g == 1, "Female", "Male")})
            r = c.execute(dict(spec0, s=[s], h1_interaction=side), df)
            assert abs(r["p"] - max(r["parts"])) < 1e-12
            rej += r["p"] < 0.10
        rows.append(dict(slope_in=round(b_in, 3), slope_out=round(b_out, 3), claimed_side=side, claimed_sign=s, reject=rej / 400))
    print("T2 exclusive test, rejection rate at 0.10 (400 simulated datasets each; slopes x 0.35):")
    print(pd.DataFrame(rows).to_string(index=False))


def t3():
    for dom in X.FIELDS:
        c, o = X.core(dom), X.orig(dom)
        u = next(z for z in X.load_units(dom) if z["family"] == "F3" and z["gold"][0]["type"] == "modification")
        g = u["gold"][0]
        rec = dict(type="exclusive", exposure=g["exposure"], outcome=g["outcome"], group=g["modifier"])
        cols = c.dictionary_columns(X.ds_dir(u))
        sp = c.compile_record(rec, "A1", cols)
        assert sp["kind"] == "exclusive" and sp["s"] and sp["h1_interaction"] in (1, -1)
        try:
            o.compile_record(rec, "A1", cols)
            raise AssertionError("frozen core accepted an exclusive record")
        except o.Invalid:
            pass
    print("T3 exclusive records compile in the four copies and are invalid in the frozen cores")


if __name__ == "__main__":
    t3()
    t2()
    if "--skip-identity" not in sys.argv:
        t1()
