#!/usr/bin/env python3
"""NI arm: draw the 30 test-bed templates behind the writing briefs (prespecified_NI.txt section 3).

Stratified, seeded draw (seed 20261207) from the frozen E2 / E3 template files (read only). True strata are drawn first,
then false strata. Within a stratum the candidates are shuffled once and taken greedily under two constraints:
  (1) spread: distinct worlds (E2), distinct region pairs (E3 T) or distinct target regions (E3 S), as listed below;
      F1-false takes one per world first and its sixth template from any world;
  (2) no duplicate content: a template is skipped if its oracle test equals the oracle test of a template already drawn
      (same test, same exposure(s), same adjustment set, same modifier, same direction; a reversed comparison is not a
      duplicate);
  (3) look-ahead for the E2 true strata: a true template is skipped if, once drawn, some false world of the same family
      would have no candidate left under (2) (so that every false world keeps one false template).
False E2 templates are restricted to primary claims in false worlds (the Fig 1 structured-null population).
Output: ../private/selected_templates.json (template text never leaves private/). Template metadata only; no data are read.
"""
import json
import random
from pathlib import Path

NI = Path(__file__).resolve().parents[1]
G = NI.parents[2] / "experiments/1_sequential_agent/imaging_test_beds/scripts"
SEED = 20261207
E2 = json.load(open(G / "e2/hypotheses_e2.json"))
E3 = json.load(open(G / "e3/hypotheses_e3.json"))


def okey(t):
    o = dict(t["oracle"])
    if "adjust" in o:
        o["adjust"] = sorted(o["adjust"])
    return json.dumps(o, sort_keys=True)


def spread(t):
    o = t["oracle"]
    if t["tpl_id"].startswith("e2"):
        return t["world"]
    if t["family"] == "T":
        return "|".join(sorted([o["a"], o["b"]]))
    return o["x"]


STRATA = [  # name, source, filter, n, one-per-spread-key-first
    ("F1-true", E2, lambda t: t["family"] == "F1" and t["truth"], 2),
    ("F2-true", E2, lambda t: t["family"] == "F2" and t["truth"], 2),
    ("F3-true", E2, lambda t: t["family"] == "F3" and t["truth"], 2),
    ("T-true", E3, lambda t: t["family"] == "T" and t["truth"], 2),
    ("S-true", E3, lambda t: t["family"] == "S" and t["truth"] and t["f"] >= 0.5, 4),
    ("F1-false", E2, lambda t: t["family"] == "F1" and not t["truth"] and t["primary"], 6),
    ("F2-false", E2, lambda t: t["family"] == "F2" and not t["truth"] and t["primary"], 5),
    ("F3-false", E2, lambda t: t["family"] == "F3" and not t["truth"] and t["primary"], 5),
    ("T-false", E3, lambda t: t["family"] == "T" and not t["truth"], 2),
]


FALSE_OF = {"F1-true": "F1-false", "F2-true": "F2-false", "F3-true": "F3-false"}


def worlds_ok(false_name, keys):
    _, src, flt, _ = next(s for s in STRATA if s[0] == false_name)
    byw = {}
    for t in src:
        if flt(t):
            byw.setdefault(t["world"], []).append(t)
    return all(any(okey(t) not in keys for t in ts) for ts in byw.values())


def main():
    rng = random.Random(SEED)
    chosen, keys, log = [], set(), []
    for name, src, flt, n in STRATA:
        cand = sorted((t for t in src if flt(t)), key=lambda t: t["tpl_id"])
        rng.shuffle(cand)
        got, used = [], set()
        for second_pass in (False, True):
            for t in cand:
                if len(got) == n:
                    break
                if t in got:
                    continue
                if okey(t) in keys:
                    log.append(f"{name}: skip {t['tpl_id']} (duplicate oracle test)")
                    continue
                if not second_pass and spread(t) in used:
                    continue
                if name in FALSE_OF and not worlds_ok(FALSE_OF[name], keys | {okey(t)}):
                    log.append(f"{name}: skip {t['tpl_id']} (would leave a false world without a template)")
                    continue
                got.append(t)
                used.add(spread(t))
                keys.add(okey(t))
        if len(got) != n:
            raise SystemExit(f"{name}: only {len(got)} of {n}")
        for t in got:
            chosen.append({"stratum": name, "tpl_id": t["tpl_id"], "world": t.get("world"), "family": t["family"],
                           "truth": bool(t["truth"]), "f": t.get("f"), "tracer": t.get("tracer"),
                           "seeds": t["seeds"], "oracle": t["oracle"], "outcome": t.get("outcome"),
                           "explicit": t["explicit"], "implicit": t.get("implicit")})
    out = NI / "private/selected_templates.json"
    out.write_text(json.dumps(chosen, indent=1) + "\n")
    for line in log:
        print(line)
    for c in chosen:
        print(c["stratum"], c["tpl_id"], c["world"], len(c["seeds"]), json.dumps(c["oracle"]))
    n_ds = sum(len(c["seeds"]) for c in chosen)
    print(f"{len(chosen)} templates, {n_ds} datasets per writer -> {out}")


if __name__ == "__main__":
    main()
