#!/usr/bin/env python3
"""Two further data-free checks on existing typed records (EXPLORATION ONLY; laboratory tree; aggregates only).
(a) Rewording consistency: the 320 paraphrases of 80 test-bed claims (experiments/4_published_claims/literature_typing, set P). A paraphrase is flagged when
    its compiled record differs from the model's own record of the source claim (same model, prompt A1), or from the modal
    record among the source claim and its paraphrases. Does the flag find the wrongly typed paraphrases?
(b) Second reader: on the 2,202 test-bed units a record is flagged when it differs from the record of a second model.
Output: experiments/3_record_checks/consistency_checks/results/record_check_explore.txt"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[4]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_check import MODELS, LIBS  # noqa: E402

LAB = (P3 / "typed_falsification/runs").is_dir()          # laboratory tree (run folders present); otherwise the released tree
REN = (pd.read_csv(P3 / "release_repo/provenance/release_edits.tsv", sep="\t").set_index("file_in_release").file_as_written.to_dict()
       if LAB else {})
TYPINGS = P3 / "experiments/3_record_checks/consistency_checks/results/record_check_rewording_typings.csv"
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))


def lab_key(mk, lib):
    if not LAB:
        return mk
    for suffix in ("", "_nh" if "nh" in lib else "_xd"):
        c = f"{lib}/results/exec_A1_{mk}{suffix}.csv"
        if (P3 / "release_repo" / c).exists():
            return Path(REN.get(c, c)).stem.removeprefix("exec_A1_")
    raise KeyError((mk, lib))


def key_of(f):
    if not f.exists():
        return None
    return json.load(open(f)).get("spec_key") or None


# ------------------------------------------------------------------------------------------------ (a) paraphrases
def paraphrases():
    if not LAB:
        return paraphrases_report(pd.read_csv(TYPINGS))
    S = pd.read_json(P3 / "experiments/4_published_claims/literature_typing/para/sources.jsonl", lines=True).set_index("src_id")
    rows = []
    for mk in MODELS:
        ik = lab_key(mk, "typed_falsification")
        e = pd.read_csv(P3 / f"experiments/4_published_claims/literature_typing/results/execP_P_A1_{ik}.csv")
        v = e.groupby("para_id").agg(src_id=("src_id", "first"), op=("op", "first"), verdict=("verdict", "first")).reset_index()
        for r in v.itertuples():
            k = key_of(P3 / f"experiments/4_published_claims/literature_typing/runs/P_A1_{ik}/{r.para_id}.json")
            src_keys = {key_of(P3 / f"typed_falsification/runs/A1_{ik}/{u}.json") for u in S.loc[r.src_id].unit_ids}
            rows.append(dict(model=mk, para_id=r.para_id, src_id=r.src_id, op=r.op, verdict=r.verdict, key=k,
                             src_one=len(src_keys) == 1, src_key=next(iter(src_keys)) if len(src_keys) == 1 else None))
    D = pd.DataFrame(rows)
    D["has"] = D.key.notna()
    modal = {}
    for (mk, s), g in D.groupby(["model", "src_id"]):
        ks = [k for k in g.key if k] + ([g.src_key.iloc[0]] if g.src_key.iloc[0] else [])
        c = Counter(ks).most_common()
        modal[(mk, s)] = c[0][0] if c and (len(c) == 1 or c[0][1] > c[1][1]) else None
    D["modal"] = [modal[(m, s)] for m, s in zip(D.model, D.src_id)]
    D["flag_src"] = D.has & D.src_key.notna() & (D.key != D.src_key)
    D["flag_modal"] = D.has & ((D.modal.isna()) | (D.key != D.modal))
    D["src_one"] = D.src_key.notna()
    T = D.assign(model_name=D.model.map(lambda k: MODELS[k][0]), group=D.model.map(lambda k: MODELS[k][1]))
    T = T[["model", "model_name", "group", "para_id", "src_id", "op", "verdict", "has", "src_one", "flag_src", "flag_modal"]]
    T.to_csv(TYPINGS, index=False)
    return paraphrases_report(T)


def exec_table(mk):
    f = P3 / f"experiments/4_published_claims/literature_typing/results/execP_P_A1_{mk}.csv"
    return pd.read_csv(f if f.exists() else P3 / f"experiments/4_published_claims/literature_typing/results/execP_P_A1_{lab_key(mk, 'typed_falsification')}.csv")


def paraphrases_report(D):
    """D: one row per model x paraphrase with has (a compiled record), src_one (the model has one record for the source claim),
    flag_src, flag_modal and the scored verdict of the paraphrase."""
    D = D.copy()
    D["ok"] = D.verdict.isin(["exact", "adjust_superset"])
    D["exact"] = D.verdict.eq("exact")
    P("(a) REWORDING CONSISTENCY: 320 paraphrases of 80 claims x 14 models =", len(D), "typings")
    P(f"    with a compiled record {int(D.has.sum())}; scored correct {int(D.ok.sum())} (exact {int(D.exact.sum())}); "
      f"source claim with one record in the same model {int(D.src_one.sum())}")
    for name, flag, base in (("differs from the model's record of the source claim", "flag_src", D[D.has & D.src_one]),
                             ("differs from the modal record of the claim and its paraphrases", "flag_modal", D[D.has])):
        f = base[base[flag]]
        w = base[~base.ok]
        P(f"    flag = {name}: complete {len(base)}; flagged {len(f)} ({len(f) / len(base):.3f}); wrongly typed among complete {len(w)}, "
          f"of which flagged {int(w[flag].sum())} (recall {w[flag].mean():.3f}); flagged that are wrongly typed {int((~f.ok).sum())} "
          f"(precision {(~f.ok).mean():.3f}); wrongly typed among unflagged {int((~base[~base[flag]].ok).sum())} of {int((~base[flag]).sum())}")
        g9 = base[base.model.map(lambda k: MODELS[k][1] == 'general, reasoning')]
        f9, w9 = g9[g9[flag]], g9[~g9.ok]
        P(f"        nine general-purpose reasoning models: complete {len(g9)}, flagged {len(f9)}, wrongly typed {len(w9)}, of which flagged "
          f"{int(w9[flag].sum())}; main model: complete {int((base.model == 'q38').sum())}, flagged {int(base[base.model == 'q38'][flag].sum())}, "
          f"wrongly typed {int((~base[base.model == 'q38'].ok).sum())}")
    # verdict level: executions (paraphrase x source dataset) whose verdict departs from the correct test (for shuffled data,
    # the test compiled from the correct record), and the share of them that belong to flagged paraphrases
    man = pd.read_csv(P3 / "structnull/manifest.csv")
    man = man[man.condition == "original"].set_index("unit_id")
    ref = man.gold_record_test_supported.where(man.kind == "shuffled", man.correct_test_supported).astype(bool)
    ex = []
    for mk in MODELS:
        e = exec_table(mk)[["para_id", "unit_id", "reject"]]
        ex.append(e.assign(model=mk, dep=e.reject.astype(bool).values != e.unit_id.map(ref).values))
    E = pd.concat(ex).merge(D[["model", "para_id", "has", "src_one", "flag_src"]], on=["model", "para_id"])
    Ec = E[E.has & E.src_one]
    for name, x in (("all 14 models", Ec), ("nine general-purpose reasoning models", Ec[Ec.model.map(lambda k: MODELS[k][1] == "general, reasoning")]),
                    ("main model", Ec[Ec.model == "q38"])):
        P(f"    executions, {name}: {len(x)}; departing from the correct test {int(x.dep.sum())}, of which under a flagged paraphrase "
          f"{int((x.dep & x.flag_src).sum())}; departing among unflagged {int((x.dep & ~x.flag_src).sum())} of {int((~x.flag_src).sum())}")
    bm = []
    for mk, g in D[D.has & D.src_one].groupby("model", sort=False):
        bm.append(dict(model=MODELS[mk][0], group=MODELS[mk][1], complete=len(g), flagged=int(g.flag_src.sum()), wrongly_typed=int((~g.ok).sum()),
                       wrongly_typed_flagged=int((~g.ok & g.flag_src).sum()), wrongly_typed_unflagged=int((~g.ok & ~g.flag_src).sum())))
    pd.DataFrame(bm).to_csv(P3 / "experiments/3_record_checks/consistency_checks/results/record_check_rewording_by_model.csv", index=False)
    P("    by operator (flag = differs from source record): " + json.dumps(
        {op: [int(g.flag_src.sum()), int((~g.ok).sum()), len(g)] for op, g in D[D.has & D.src_one].groupby("op")}) + "  [flagged, wrongly typed, n]")
    # how often is the SOURCE record itself wrong when the paraphrase is flagged?
    return D


# ------------------------------------------------------------------------------------------------ (b) second reader
def second_reader():
    U = pd.concat([pd.read_json(P3 / lib / "units/units.jsonl", lines=True)[["unit_id", "gold_keys"]].assign(lib=lib) for lib in LIBS])
    K = {}
    V = {}
    for mk in MODELS:
        ks, vs = {}, {}
        for lib in LIBS:
            ik = lab_key(mk, lib)
            e = pd.read_csv(P3 / lib / f"results/exec_A1_{ik}.csv")
            for r in e.itertuples():
                ks[r.unit_id] = key_of(P3 / lib / "runs" / f"A1_{ik}" / f"{r.unit_id}.json")
                vs[r.unit_id] = bool(r.reject)
        K[mk], V[mk] = ks, vs
    man = pd.read_csv(P3 / "structnull/manifest.csv")
    man = man[man.condition == "original"].set_index("unit_id")
    U = U[U.unit_id.isin(man.index)]
    ref = U.unit_id.map(man.correct_test_supported)
    P(f"\n(b) SECOND READER: {len(U)} test-bed units; flag = the record differs from the record of a second model (missing record on either side reported separately)")
    out = []
    for mk in MODELS:
        for ck in ("q38", "gemma4", "claude"):
            if ck == mk:
                continue
            a = U.unit_id.map(K[mk])
            b = U.unit_id.map(K[ck])
            wrong = [(k is None) or (k not in g) for k, g in zip(a, U.gold_keys)]
            dep = (U.unit_id.map(V[mk]).values != ref.values)
            comp = a.notna().values & b.notna().values
            flag = comp & (a.values != b.values)
            w = pd.Series(wrong).values
            out.append(dict(model=MODELS[mk][0], checker=MODELS[ck][0], complete=int(comp.sum()), flagged=int(flag.sum()),
                            wrong_complete=int((w & comp).sum()), wrong_flagged=int((w & flag).sum()),
                            departing_complete=int((dep & comp).sum()), departing_flagged=int((dep & flag).sum()),
                            no_record_model=int(a.isna().sum())))
    O = pd.DataFrame(out)
    O["flagged_share"] = (O.flagged / O.complete).round(3)
    O["recall_wrong"] = (O.wrong_flagged / O.wrong_complete).round(3)
    O["recall_departing"] = (O.departing_flagged / O.departing_complete).round(3)
    P(O.to_string(index=False))
    O.to_csv(P3 / "experiments/3_record_checks/consistency_checks/results/record_check_second_reader.csv", index=False)


if __name__ == "__main__":
    paraphrases()
    if LAB:
        second_reader()
    (P3 / "experiments/3_record_checks/consistency_checks/results/record_check_explore.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
