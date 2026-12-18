#!/usr/bin/env python3
"""S9 on the corrected audit (2026-12-13, number audit): runs the frozen analyze_round2_A1.s9 unchanged against the current
public ST1 (corrected audit, NOTE S-V2d of prespecified_Fig3: the ten confirmed paper-cohort pairs are source cohorts) and
writes results/H2_S9_sv.txt / .csv; the frozen H2_S9.txt / .csv (run on the 8 Dec ST1, audit before the check) stay as they are."""
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyze_round2_A1 as m  # noqa: E402

_wt, _csv = pathlib.Path.write_text, pd.DataFrame.to_csv


def _rename(p):
    p = pathlib.Path(p)
    return p.with_name(p.name.replace("H2_S9", "H2_S9_sv")) if p.name.startswith("H2_S9.") else p


pathlib.Path.write_text = lambda self, *a, **k: _wt(_rename(self), *a, **k)
pd.DataFrame.to_csv = lambda self, path=None, *a, **k: _csv(self, _rename(path) if path is not None else path, *a, **k)
m.s9(m.H2 / "runs", "REAL, corrected audit")
