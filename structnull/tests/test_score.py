#!/usr/bin/env python3
"""Minimal tests of the StructNull scorer (plain python, no test framework needed).

usage: python3 structnull/tests/test_score.py      (prints one line per test and "all N tests passed")
The baselines must reproduce the paper; edge cases must be reported or rejected, never silently scored.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import score_structnull as sc  # noqa: E402

M = sc.load_manifest()
MG = sc.load_manifest(reference="gold_record")
SEQ = pd.read_csv(HERE.parent / "baselines/sequential_q38.csv", dtype=str, keep_default_na=False)
TYP = pd.read_csv(HERE.parent / "baselines/typed_q38.csv", dtype=str, keep_default_na=False)
ONE = pd.read_csv(HERE.parent / "baselines/oneshot_q38.csv", dtype=str, keep_default_na=False)
TY5 = pd.read_csv(HERE.parent / "baselines/typed5_q38.csv", dtype=str, keep_default_na=False)
TESTS = []


def test(f):
    TESTS.append(f)
    return f


def cell(R, field, group):
    r = R[(R.field == field) & (R.group == group)]
    assert len(r) == 1, (field, group, len(r))
    return int(r.supported.iloc[0]), int(r.n.iloc[0])


def raises(V, M_=M, text=""):
    try:
        sc.score(M_, V)
    except sc.ScoreError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"expected an error containing {text!r}")


@test
def sequential_baseline_reproduces_the_paper():
    R = sc.score(M, SEQ.copy())["groups"]
    ad = "alzheimers_imaging"
    assert cell(R, ad, "shuffled") == (17, 250)
    assert cell(R, ad, "realistic_false") == (74, 240)
    assert cell(R, ad, "planted f>=0.50") == (64, 96)
    assert cell(R, ad, "localization_false") == (28, 32)
    assert cell(R, "social_science", "realistic_false") == (58, 120)
    assert cell(R, "genetics", "realistic_false") == (42, 120)
    assert cell(R, "health_survey", "realistic_false") == (57, 120)


@test
def matched_shuffle_pairs_reproduce_ms_summary():
    P = sc.score(M, SEQ.copy())["paired"].set_index(["field", "group"])
    expect = {"alzheimers_imaging": (240, 74, 15, 23, 0.156, 0.342), "social_science": (120, 58, 10, 11, 0.317, 0.483),
              "genetics": (120, 42, 4, 15, 0.208, 0.433), "health_survey": (120, 57, 9, 10, 0.283, 0.525)}
    for f, (n, o, s, c, lo, hi) in expect.items():
        r = P.loc[(f, "realistic_false")]
        assert (r.pairs, r.original_supported, r.shuffled_supported, r.correct_test_shuffled) == (n, o, s, c), (f, r)
        assert (round(r.ci_low, 3), round(r.ci_high, 3)) == (lo, hi), (f, r.ci_low, r.ci_high)


@test
def typed_baseline_reproduces_the_paper():
    out = sc.score(MG, TYP.copy())
    assert cell(out["groups"], "alzheimers_imaging", "realistic_false") == (21, 240)
    assert cell(out["groups"], "alzheimers_imaging", "planted f>=0.50") == (92, 96)
    assert cell(out["groups"], "alzheimers_imaging", "localization_false") == (0, 32)
    rec = out["records"].loc["alzheimers_imaging"]
    assert (rec["exact"], rec["adjust_superset"], rec["wrong"]) == (948, 70, 4), rec.to_dict()


@test
def record_column_named_record_is_read_too():
    rec = sc.score(MG, TYP.rename(columns={"record_key": "record"}))["records"].loc["alzheimers_imaging"]
    assert (rec["exact"], rec["adjust_superset"], rec["wrong"]) == (948, 70, 4)


@test
def unrecognized_record_column_is_an_error():
    raises(TYP.rename(columns={"record_key": "spec"}), MG, "look like a record column")


@test
def blank_verdicts_are_missing_not_false():
    V = SEQ.copy()
    ad = M[(M.field == "alzheimers_imaging") & (M.kind == "realistic_false") & (M.condition == "original")].unit_id
    V.loc[V.unit_id.isin(ad), "supported"] = ""
    out = sc.score(M, V)
    cov = out["coverage"].set_index(["field", "condition", "kind"])
    assert cov.loc[("alzheimers_imaging", "original", "realistic_false"), "missing"] == 240
    r = out["groups"][(out["groups"].field == "alzheimers_imaging") & (out["groups"].group == "realistic_false")]
    assert int(r.missing.iloc[0]) == 240 and int(r.supported.iloc[0]) == 0


@test
def one_row_scores_one_field_and_lists_the_others_as_uncovered():
    out = sc.score(M, SEQ.iloc[:1].copy())
    assert set(out["groups"].field) == {M.set_index("unit_id").field[SEQ.unit_id.iloc[0]]}
    assert len(out["uncovered"]) == M.field.nunique() - 1


@test
def a_missing_field_is_reported_as_uncovered():
    nh = set(M[M.field == "health_survey"].unit_id)
    out = sc.score(M, SEQ[~SEQ.unit_id.isin(nh)].copy())
    assert "health_survey" in out["uncovered"] and "health_survey" not in set(out["groups"].field)


@test
def duplicate_unit_id_is_an_error():
    raises(pd.concat([SEQ.iloc[:3], SEQ.iloc[:1]]), M, "duplicated unit_id")


@test
def unknown_unit_id_is_an_error():
    raises(pd.DataFrame(dict(unit_id=["NOT_A_UNIT"], supported=["1"])), M, "not in the manifest")


@test
def task_ids_give_the_same_scores_as_unit_ids():
    t = dict(zip(M.unit_id, M.task_id))
    V = SEQ.assign(task_id=SEQ.unit_id.map(t)).drop(columns="unit_id")
    a, b = sc.score(M, SEQ.copy())["groups"], sc.score(M, V)["groups"]
    assert a.equals(b)


@test
def blind_task_file_hides_the_answers():
    T = pd.read_csv(HERE.parent / "tasks.csv", dtype=str, keep_default_na=False)
    assert list(T.columns) == ["task_id", "field", "claim", "dataset_id", "alpha"], list(T.columns)
    assert len(T) == len(M) and set(T.task_id) == set(M.task_id)
    assert not T.task_id.str.contains("E1_|E2_|E3|MS_|SYN_").any()
    assert T.task_id.is_monotonic_increasing


def ext(out, group, field="all"):
    X = out["extension"]
    r = X[(X.field == field) & (X.group == group)]
    assert len(r) == 1, (field, group, len(r))
    return int(r.supported.iloc[0]), int(r.n.iloc[0])


@test
def extension_baselines_reproduce_the_paper():
    # exclusive-claim extension: association in both groups, twice as strong in one; "only" is false, "stronger" is true
    expect = {"sequential": (SEQ, 36, 15, 0), "oneshot": (ONE, 3, 29, 26), "typed": (TYP, 28, 28, 2), "typed5": (TY5, 0, 29, 29)}
    for name, (V, only, stronger, right) in expect.items():
        out = sc.score(M, V.copy())
        assert ext(out, "extension: only claims (false)") == (only, 36), name
        assert ext(out, "extension: stronger claims (true)") == (stronger, 36), name
        P = out["extension_pairs"].set_index("field").loc["all"]
        assert (int(P.pairs), int(P.stronger_supported_only_not), int(P.reference_right)) == (36, right, 30), (name, P.to_dict())
        assert int(P.stronger_supported_only_not + P.both_supported + P.neither + P.only_alone) == 36
    X = sc.score(M, SEQ.copy())["extension"]
    ref = X[X.field == "all"].set_index("group").reference_share
    assert round(ref["extension: only claims (false)"] * 36) == 0 and round(ref["extension: stronger claims (true)"] * 36) == 30


@test
def only_claims_of_the_original_units_reproduce_the_paper():
    # where "only" and "stronger" are true or false together (context rows of the extension section)
    for V, true_only, false_only in ((SEQ, 8, 64), (ONE, 33, 0), (TYP, 33, 2), (TY5, 29, 0)):
        out = sc.score(M, V.copy())
        assert ext(out, "original units: only claims (true)") == (true_only, 36)
        assert ext(out, "original units: only claims (false)") == (false_only, 64)


@test
def five_type_baseline_keeps_the_three_measures():
    out = sc.score(MG, TY5.copy())
    R = out["groups"]
    ad = "alzheimers_imaging"
    assert cell(R, ad, "planted f>=0.50") == (92, 96) and cell(R, ad, "realistic_false") == (20, 240)
    assert cell(R, ad, "localization_false") == (0, 32) and cell(R, ad, "localization_false (outcome re-coded)") == (0, 32)
    for f, power, false_support in (("social_science", (24, 24), (18, 120)), ("genetics", (24, 24), (4, 120)),
                                    ("health_survey", (22, 24), (10, 120))):
        assert cell(R, f, "planted f>=0.50") == power and cell(R, f, "realistic_false") == false_support, f
        assert cell(R, f, "localization_false") == (0, 32), f
    rec = out["extension_records"]
    assert int(rec["exact"].sum()) == 68 and int(rec.loc[(slice(None), "exclusive_false"), "exact"].sum()) == 33


@test
def no_extension_verdicts_no_extension_section():
    x = set(M[M.condition == "exclusive_extension"].unit_id)
    out = sc.score(M, SEQ[~SEQ.unit_id.isin(x)].copy())
    assert len(out["extension"]) == 0 and len(out["extension_pairs"]) == 0
    a = out["groups"]
    b = sc.score(M, SEQ.copy())["groups"]
    assert a.equals(b)                      # the endpoints of the original units do not depend on the extension


@test
def extension_units_are_in_the_blind_task_file_without_answers():
    T = pd.read_csv(HERE.parent / "tasks.csv", dtype=str, keep_default_na=False)
    x = M[M.condition == "exclusive_extension"]
    assert len(x) == 72 and x.pair_id.nunique() == 36 and set(x.kind) == {"exclusive_false", "stronger_true"}
    assert set(x.task_id) <= set(T.task_id) and not T.task_id.str.contains("XO_").any()


if __name__ == "__main__":
    for f in TESTS:
        f()
        print("ok", f.__name__)
    print(f"all {len(TESTS)} tests passed")
