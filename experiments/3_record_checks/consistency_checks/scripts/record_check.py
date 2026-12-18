#!/usr/bin/env python3
"""Record check without data (EXPLORATORY; analysis of existing typed records, no model call, no data row).

Two claims that state a comparison in opposite directions on the same table must compile to exactly opposite directed
contrasts with everything else equal. The fixed compiler tests  s0*beta[x0] - s1*beta[x1] > 0  for a comparison record
(typed_core.execute, kind 'contrast'), so the weights of a record are {x0: s0, x1: -s1}; the record of the reversed claim
must have the same outcome, outcome mode, population and adjustment set, the same two exposures, and the negated weights.
The check uses the two typed records only: no data, no P value, no correct record.

Pairs: test-bed units of the four fields with the original outcome coding, family T (localization) or F2 (regional
specificity), grouped by field, table, wording and unordered pair of exposures of the correct record; groups of exactly two
units whose correct records are opposite contrasts.

Usage:  record_check.py            laboratory tree: extract the compiled keys of the 14 models for the pair units
                                   (-> experiments/3_record_checks/consistency_checks/results/record_check_keys.csv) and analyse
        record_check.py --from-keys   analyse from record_check_keys.csv (self-contained with the released files; this is
                                      also what happens when the run folders are absent)
Outputs (aggregates): experiments/3_record_checks/consistency_checks/results/record_check_{pairs_design,by_model,by_stratum,robustness}.csv, record_check_summary.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[4]
OUT = P3 / "experiments/3_record_checks/consistency_checks/results"
LIBS = ("typed_falsification", "experiments/1_sequential_agent/social_science_and_genetics/typed", "experiments/1_sequential_agent/health_survey/typed")
FIELDS = ["alzheimers_imaging", "social_science", "genetics", "health_survey"]
MODELS = {"q38": ("Qwen3.8-27B", "general, reasoning"), "q4_35b": ("Qwen4-35B-A3B", "general, reasoning"),
          "gemma4": ("Gemma 4 31B", "general, reasoning"), "g4_26b": ("Gemma 4 26B", "general, reasoning"),
          "g4_e4b": ("Gemma 4 E4B", "general, reasoning"), "glimmer": ("Muse Glimmer", "general, reasoning"),
          "gemini": ("Gemini 4", "general, reasoning"), "claude": ("Claude 5.5", "general, reasoning"),
          "gpt": ("GPT 6", "general, reasoning"), "huatuo3": ("HuatuoGPT-3", "medical, reasoning"),
          "mg2_26b": ("MedGemma 2 26B", "medical, reasoning"), "mg2_e4b": ("MedGemma 2 E4B", "medical, reasoning"),
          "w30": ("Qwen3-30B", "no reasoning"), "medgemma15": ("MedGemma 1.5", "no reasoning")}
META = ("y", "y_mode", "level", "versus", "adjust", "population", "modifier", "h1_interaction")


# ------------------------------------------------------------------------------------------------ the check itself
def weights(key):
    """Directed contrast of a compiled comparison record: (other conditions, {exposure: weight})."""
    meta = tuple(json.dumps(key.get(k), sort_keys=True) for k in META)
    return meta, {json.dumps(key["x"][i]): (1 - 2 * i) * key["s"][i] for i in (0, 1)}


def classify(a, b):
    """a, b: compiled keys (dict) of the two records, or None. Returns the class of the pair."""
    if a is None or b is None:
        return "record missing"
    if a.get("kind") != "contrast" or b.get("kind") != "contrast":
        return "other condition differs"
    (ma, wa), (mb, wb) = weights(a), weights(b)
    if ma != mb or set(wa) != set(wb) or len(wa) != 2:
        return "other condition differs"
    if all(wa[x] == -wb[x] for x in wa):
        return "opposite"
    return "same direction" if wa == wb else "other sign asymmetry"


# ------------------------------------------------------------------------------------------------ design
def load_units():
    m = pd.read_csv(P3 / "structnull/manifest.csv").merge(pd.read_csv(P3 / "structnull/tasks.csv")[["task_id", "claim"]],
                                                           on="task_id", validate="1:1")
    m = m[(m.condition == "original") & ~m.outcome_recoded & m.field.isin(FIELDS)]
    g = pd.concat([pd.read_json(P3 / lib / "units/units.jsonl", lines=True)[["unit_id", "gold_keys"]] for lib in LIBS])
    return m.merge(g, on="unit_id", validate="1:1")


def build_pairs(U):
    q = U[U.family.isin(["F2", "T"])].copy()
    q = q[q.gold_keys.map(len) == 1]
    q["gold"] = q.gold_keys.map(lambda a: json.loads(a[0]))
    q = q[q.gold.map(lambda k: k.get("kind") == "contrast")]
    q["xpair"] = q.gold.map(lambda k: json.dumps(sorted(json.dumps(x) for x in k["x"])))
    q["yy"] = q.gold.map(lambda k: k["y"])
    ix = ["family", "field", "dataset_id", "wording", "xpair", "yy"]
    q = q[q.groupby(ix).unit_id.transform("size") == 2].copy()
    q["pair"] = q.groupby(ix).ngroup()
    ok = q.groupby("pair").gold.agg(list).map(lambda l: classify(*l) == "opposite")
    q = q[q.pair.map(ok)].copy()
    q["n_true"] = q.groupby("pair").truth.transform("sum").astype(int)
    q["stratum"] = np.where(q.family == "T", "localization (one true)",
                            np.where(q.n_true == 1, "regional specificity, one-sided world (one true)",
                                     "regional specificity, equal-loading world (both false)"))
    q["text_pair"] = q.groupby("pair").claim.transform(lambda s: " || ".join(sorted(s)))
    assert ((q.groupby("pair").correct_test_p.sum() - 1).abs() < 1e-8).all()      # opposite one-sided tests: P values sum to 1
    return q


# ------------------------------------------------------------------------------------------------ records of the models
def extract_keys(Q):
    """Laboratory tree only: compiled key, status and verdict of every model for the pair units."""
    ren = pd.read_csv(P3 / "release_repo/provenance/release_edits.tsv", sep="\t").set_index("file_in_release").file_as_written.to_dict()
    rows = []
    for mk in MODELS:
        for lib in LIBS:
            rel = None
            for suffix in ("", "_nh" if "nh" in lib else "_xd"):
                c = f"{lib}/results/exec_A1_{mk}{suffix}.csv"
                if (P3 / "release_repo" / c).exists():
                    rel = c
                    break
            assert rel, (mk, lib)
            lab = ren.get(rel, rel)
            e = pd.read_csv(P3 / lab)[["unit_id", "status", "p", "reject"]]
            e = e[e.unit_id.isin(Q.unit_id)]
            folder = P3 / lib / "runs" / Path(lab).stem.removeprefix("exec_")
            for r in e.itertuples():
                z = json.load(open(folder / f"{r.unit_id}.json"))
                rows.append(dict(model=mk, unit_id=r.unit_id, status=r.status, supported=bool(r.reject), spec_key=z.get("spec_key") or ""))
    K = pd.DataFrame(rows)
    assert len(K) == len(MODELS) * len(Q) and not K.duplicated(["model", "unit_id"]).any()
    K.to_csv(OUT / "record_check_keys.csv", index=False)
    return K


def pair_table(Q, K):
    d = K.merge(Q[["unit_id", "pair", "truth", "correct_test_supported", "gold_keys"]], on="unit_id", validate="m:1")
    d["key"] = d.spec_key.map(lambda s: json.loads(s) if isinstance(s, str) and s else None)
    d["wrong"] = [(k is None) or (s not in g) for k, s, g in zip(d.key, d.spec_key, d.gold_keys)]
    d["dep"] = d.supported != d.correct_test_supported
    rows = []
    for (mk, pr), g in d.groupby(["model", "pair"]):
        assert len(g) == 2
        a, b = g.iloc[0], g.iloc[1]
        sup_true = bool(g[g.truth].supported.any())
        sup_false = int(g[~g.truth].supported.sum())
        rows.append(dict(model=mk, pair=pr, cls=classify(a.key, b.key), departs=bool(g.dep.any()), wrong_record=bool(g.wrong.any()),
                         both=bool(g.supported.all()), neither=bool((~g.supported).all()),
                         only_false=bool(g.truth.any() and not sup_true and sup_false == 1)))
    V = pd.DataFrame(rows).merge(Q.drop_duplicates("pair")[["pair", "field", "family", "stratum", "wording", "n_true", "text_pair",
                                                           "dataset_id", "xpair"]], on="pair")
    V["complete"] = V.cls != "record missing"
    V["flag"] = V.complete & (V.cls != "opposite")
    V["group"] = V.model.map(lambda k: MODELS[k][1])
    return V


# ------------------------------------------------------------------------------------------------ summaries
def stats(v, label):
    c = v[v.complete]
    fl, un = c[c.flag], c[~c.flag]
    r = dict(set=label, combinations=len(v), record_missing=int((~v.complete).sum()), complete=len(c), flagged=len(fl),
             flagged_share=len(fl) / len(c) if len(c) else np.nan,
             departing_complete=int(c.departs.sum()), departing_flagged=int(fl.departs.sum()), departing_unflagged=int(un.departs.sum()),
             unflagged=len(un), wrong_record_complete=int(c.wrong_record.sum()), wrong_record_flagged=int(fl.wrong_record.sum()),
             both_supported_complete=int(c.both.sum()), both_supported_flagged=int(fl.both.sum()),
             both_supported_unflagged=int(un.both.sum()),
             only_false_unflagged_one_true=int(un[un.n_true == 1].only_false.sum()), unflagged_one_true=int((un.n_true == 1).sum()),
             departing_missing=int(v[~v.complete].departs.sum()),
             recall_departures=fl.departs.sum() / c.departs.sum() if c.departs.sum() else np.nan,
             precision_departures=fl.departs.mean() if len(fl) else np.nan,
             departure_rate_unflagged=un.departs.mean() if len(un) else np.nan,
             flagged_or_missing=len(fl) + int((~v.complete).sum()),
             recall_departures_incl_missing=(fl.departs.sum() + v[~v.complete].departs.sum()) / v.departs.sum() if v.departs.sum() else np.nan)
    return r


def main():
    U = load_units()
    Q = build_pairs(U)
    from_keys = "--from-keys" in sys.argv or not (P3 / "typed_falsification/runs").is_dir()      # released tree: no run folders
    K = pd.read_csv(OUT / "record_check_keys.csv", keep_default_na=False) if from_keys else extract_keys(Q)
    K["supported"] = K.supported.astype(str).str.lower().eq("true")
    V = pair_table(Q, K)
    L = []
    P = lambda *a: L.append(" ".join(str(x) for x in a))
    P("RECORD CHECK WITHOUT DATA (exploratory; existing typed records of 14 models, prompt A1; no model call, no data row)")
    P("Rule: the two records of a pair of opposite comparisons must be opposite directed contrasts with all else equal.")
    # ---- design
    D = Q.drop_duplicates("pair")
    des = D.groupby(["stratum", "wording"]).agg(pairs=("pair", "size"), tables=("dataset_id", "nunique"), fields=("field", "nunique"),
                                              text_pairs=("text_pair", "nunique")).reset_index()
    des.loc[len(des)] = ["all", "all", len(D), D.dataset_id.nunique(), D.field.nunique(), D.text_pair.nunique()]
    des.to_csv(OUT / "record_check_pairs_design.csv", index=False)
    vp = D.groupby(["field", "xpair", "yy"]).ngroups
    P(f"\nDesign: {len(D)} pairs ({len(Q)} units) on {D.dataset_id.nunique()} tables; {vp} field x variable-pair x outcome combinations; "
      f"{D.text_pair.nunique()} distinct text pairs; by field: {D.groupby('field').size().to_dict()}")
    P(des.to_string(index=False))
    # ---- classes
    P(f"\nModel x pair combinations: {len(V)} = {V.model.nunique()} models x {V.pair.nunique()} pairs")
    cl = V.groupby("cls").agg(n=("pair", "size"), departs=("departs", "sum"), wrong_record=("wrong_record", "sum"), both_supported=("both", "sum"),
                              only_false=("only_false", "sum")).reset_index()
    P(cl.to_string(index=False))
    rows = [stats(V, "all 14 models")]
    P("\nHeadline (complete pairs = both records present):")
    h = rows[0]
    P(f"  complete {h['complete']} of {h['combinations']}; flagged {h['flagged']} ({h['flagged_share']:.3f}); pairs with a verdict departing from the "
      f"correct test among complete {h['departing_complete']}: flagged {h['departing_flagged']} (recall {h['recall_departures']:.3f}; precision "
      f"{h['precision_departures']:.3f}); unflagged {h['unflagged']} with {h['departing_unflagged']} departing ({h['departure_rate_unflagged']:.4f})")
    P(f"  pairs with a wrong record among complete: {h['wrong_record_complete']}, flagged {h['wrong_record_flagged']}; both directions supported: "
      f"{h['both_supported_complete']} among complete, {h['both_supported_flagged']} flagged, {h['both_supported_unflagged']} unflagged")
    P(f"  unflagged pairs with one true direction: {h['unflagged_one_true']}, of which only the false direction supported: {h['only_false_unflagged_one_true']}")
    P(f"  counting a missing record as a flag: {h['flagged_or_missing']} of {h['combinations']} ({h['flagged_or_missing'] / h['combinations']:.3f}) to review; "
      f"departures covered {h['departing_flagged'] + h['departing_missing']} of {int(V.departs.sum())} ({h['recall_departures_incl_missing']:.3f})")
    # ---- by model, group, stratum, wording, field
    bm = pd.DataFrame([dict(stats(g, MODELS[k][0]), group=MODELS[k][1]) for k, g in V.groupby("model", sort=False)])
    bm.to_csv(OUT / "record_check_by_model.csv", index=False)
    P("\nBy model:")
    P(bm[["set", "group", "complete", "flagged", "departing_complete", "departing_flagged", "departing_unflagged", "record_missing",
          "departing_missing", "both_supported_complete"]].to_string(index=False))
    st = []
    for col in ("group", "stratum", "wording", "field"):
        for k, g in V.groupby(col):
            st.append(dict(stats(g, f"{col}: {k}")))
    st = pd.DataFrame(st)
    st.to_csv(OUT / "record_check_by_stratum.csv", index=False)
    P("\nBy group / stratum / wording / field:")
    P(st[["set", "combinations", "complete", "flagged", "flagged_share", "departing_complete", "departing_flagged", "departing_unflagged"]]
      .round(3).to_string(index=False))
    # ---- robustness
    rb = [stats(V, "all 14 models"), stats(V[V.model == "q38"], "main model only (Qwen3.8-27B)"),
          stats(V[V.group == "general, reasoning"], "nine general-purpose reasoning models")]
    for k in MODELS:
        rb.append(stats(V[V.model != k], f"without {MODELS[k][0]}"))
    c = V[V.complete]
    tp = c.groupby(["model", "text_pair"]).agg(flag=("flag", "mean"), departs=("departs", "mean"), hit=("flag", lambda s: 0.0), n=("pair", "size"))
    tp["hit"] = c.assign(h=c.flag & c.departs).groupby(["model", "text_pair"]).h.mean()
    tp["miss"] = c.assign(h=~c.flag & c.departs).groupby(["model", "text_pair"]).h.mean()
    ew = dict(set="equal weight per model x distinct text pair (complete pairs)", groups=len(tp), flagged_share=tp.flag.mean(),
              departing_share=tp.departs.mean(), departing_and_flagged=tp.hit.mean(), departing_unflagged=tp.miss.mean(),
              recall_departures=tp.hit.sum() / tp.departs.sum() if tp.departs.sum() else np.nan)
    first = c.drop_duplicates(["model", "text_pair"])
    one = dict(set="one pair per model x distinct text pair (first)", groups=len(first), flagged=int(first.flag.sum()),
               departing=int(first.departs.sum()), departing_flagged=int((first.flag & first.departs).sum()))
    R = pd.DataFrame(rb)
    R.to_csv(OUT / "record_check_robustness.csv", index=False)
    P("\nRobustness (leave one model out, main model, general-purpose reasoning models):")
    P(R[["set", "complete", "flagged", "flagged_share", "departing_complete", "departing_flagged", "recall_departures", "departing_unflagged",
         "departure_rate_unflagged"]].round(4).to_string(index=False))
    P("\n" + json.dumps({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in ew.items()}))
    P(json.dumps(one))
    P(f"share of the flags from each model: {V[V.flag].groupby('model').size().sort_values(ascending=False).rename(lambda k: MODELS[k][0]).to_dict()}")
    # ---- example: two sign changes that cancel (classes 'same direction'), aggregate description only
    ex = V[(V.cls == "same direction")].groupby(["model", "field", "stratum"]).size().reset_index(name="pairs")
    ex["model"] = ex.model.map(lambda k: MODELS[k][0])
    P("\nPairs whose two records state the SAME directed contrast (both claims compiled to one test):")
    P(ex.to_string(index=False))
    (OUT / "record_check_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return Q, K, V


if __name__ == "__main__":
    main()
