#!/usr/bin/env python3
"""Supplementary Table 2 (Supplementary Table 7 before the renumbering of 2026-12-13): the typed records and verdicts of every
model and field, in the terms of the paper.
Reads the GT-a tabulation typed_falsification/results/GT_tables.csv (gt_tables.py, NOTE GT-a of prespecified_Fig2.txt) and writes
paper/supplementary/ST2_typed_cells.csv (renamed columns and values only; no new computation). The file keeps its name
because the release documentation and the builder refer to it."""
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[2]
G = pd.read_csv(P3 / "typed_falsification/results/GT_tables.csv")

MODEL = {"claude": "Claude 5.5", "gemini": "Gemini 4", "gpt": "GPT 6", "q38": "Qwen3.8-27B", "q4_35b": "Qwen4-35B-A3B",
         "gemma4": "Gemma-4-31B", "g4_26b": "Gemma-4-26B", "g4_e4b": "Gemma-4-E4B", "glimmer": "Muse-Glimmer-30B",
         "huatuo3": "HuatuoGPT-3-27B", "medgemma15": "MedGemma-1.5-4B", "mg2_26b": "MedGemma-2-26B", "mg2_e4b": "MedGemma-2-E4B",
         "w30": "Qwen3-30B"}
FIELD = {"ad": "Alzheimer's imaging", "soc": "social science", "gen": "genetics", "nh": "health survey"}
COLS = [("units", "units"), ("rec_exact", "records_identical"), ("rec_adjust_superset", "records_added_covariates"),
        ("rec_wrong", "records_wrong"), ("rec_other", "no_compilable_record"),
        ("departures", "verdicts_departing_from_reference_test"), ("dep_exact", "departing_identical"),
        ("dep_adjust_superset", "departing_added_covariates"), ("dep_wrong", "departing_wrong"),
        ("dep_other", "departing_no_record"), ("false_typed", "realistic_false_supported"),
        ("false_ref", "realistic_false_reference_test"), ("n_false", "realistic_false_n"),
        ("false_typed_noconflict", "realistic_false_supported_without_two_reference_records"),
        ("false_ref_noconflict", "realistic_false_reference_test_without_two_reference_records"),
        ("n_false_noconflict", "realistic_false_n_without_two_reference_records"), ("strong_typed", "planted_signals_supported"),
        ("strong_ref", "planted_signals_reference_test"), ("n_strong", "planted_signals_n"),
        ("loc_typed", "false_localizations_supported"), ("n_loc", "false_localizations_n"),
        ("true_typed", "true_simulated_supported"), ("true_ref", "true_simulated_reference_test"),
        ("n_true", "true_simulated_n")]

G["field_order"] = G.field.map(list(FIELD).index)
G["model_order"] = G.model.map(list(MODEL).index)
G = G.sort_values(["field_order", "model_order"])
T = pd.DataFrame({"model": G.model.map(MODEL).values, "field": G.field.map(FIELD).values})
for src, dst in COLS:
    T[dst] = G[src].values
T["within_limits"] = G.met_prespecified.map({True: "yes", False: "no"}).values
assert len(T) == 56 and T.model.notna().all() and T.field.notna().all()
T.to_csv(P3 / "paper/supplementary/ST2_typed_cells.csv", index=False)
print(f"ST2 {len(T)} rows; within the limits in {int((T.within_limits == 'yes').sum())} of {len(T)} cells")
