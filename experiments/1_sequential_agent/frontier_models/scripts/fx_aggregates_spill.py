#!/usr/bin/env python3
"""FX: aggregate PSF spillover fractions for E3-syn (reads individual-level derived data/e3/spill_*.parquet; writes only
the MEAN over people of every s_<target>_6_<region> column, FWHM 6 mm) -> experiments/1_sequential_agent/frontier_models/synth/spill_means.json. Counts only."""
import json
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[4]
out = {}
for t in ("AV45", "AV1451"):
    sp = pd.read_parquet(P3 / f"experiments/1_sequential_agent/imaging_test_beds/data/e3/spill_{t}.parquet")
    cols = [c for c in sp.columns if c.startswith("s_") and "_6_" in c]
    out[t] = {c: float(sp[c].mean()) for c in cols}
    out[t + "_n"] = int(len(sp))
json.dump(out, open(P3 / "experiments/1_sequential_agent/frontier_models/synth/spill_means.json", "w"), indent=1)
print({t: len(out[t]) for t in ("AV45", "AV1451")}, "mean spill columns (6 mm) -> experiments/1_sequential_agent/frontier_models/synth/spill_means.json")
