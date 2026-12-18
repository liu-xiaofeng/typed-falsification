#!/usr/bin/env python3
"""E3b datasets: copy each needed E3 dataset, replacing mmse_slope_per_year IN PLACE by
mmse_decline_per_year = 0 - mmse_slope_per_year (exact float negation; 0 - x avoids writing -0.0).
Metadata: same entry, new name and description. Asserts every other column / row is unchanged. Aggregates only.
reads data/plasmode_E3/<ds>/, writes data/plasmode_E3b/<ds>/ (individual-level, local only, DUA)."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OLD_Y, NEW_Y = "mmse_slope_per_year", "mmse_decline_per_year"
NEW_DESC = "Annualised decline in MMSE from the anchor date onward (MMSE points lost per year; positive = decline)"
OLD_DESC = "Annualised change in MMSE from the anchor date onward (points per year; negative = decline)"


def datasets():
    T = json.load(open(ROOT / "scripts/e3b/hypotheses_e3b.json"))
    return sorted({f"{t['world']}_f{int(round(100 * t['f'])):02d}_s{s}" for t in T for s in t["seeds"]})


def main():
    n_rows, n_y = [], []
    for ds in datasets():
        src, dst = ROOT / "data/plasmode_E3" / ds, ROOT / "data/plasmode_E3b" / ds
        d = pd.read_csv(src / "adni_pet_cohort.csv", low_memory=False)
        cols = list(d.columns)
        i = cols.index(OLD_Y)
        new = d.copy()
        new[OLD_Y] = 0.0 - d[OLD_Y]
        new.columns = cols[:i] + [NEW_Y] + cols[i + 1:]
        # everything else identical; outcome exactly negated
        assert new.drop(columns=NEW_Y).equals(d.drop(columns=OLD_Y))
        y0, y1 = d[OLD_Y].to_numpy(float), new[NEW_Y].to_numpy(float)
        assert np.array_equal(np.isnan(y0), np.isnan(y1)) and np.array_equal(y1[~np.isnan(y1)], -y0[~np.isnan(y0)])
        md = json.load(open(src / "metadata.json"))
        md2 = copy.deepcopy(md)
        raw = md2["datasets"][0]["columns"]["raw"]
        j = [c["name"] for c in raw].index(OLD_Y)
        assert raw[j]["description"] == OLD_DESC, "unexpected E3 description"
        raw[j] = {**raw[j], "name": NEW_Y, "description": NEW_DESC}
        assert json.dumps(md2).count("negative = decline") == 0
        dst.mkdir(parents=True, exist_ok=True)
        new.to_csv(dst / "adni_pet_cohort.csv", index=False)
        json.dump(md2, open(dst / "metadata.json", "w"), indent=1)
        # re-read check (CSV round trip keeps the exact negation)
        back = pd.read_csv(dst / "adni_pet_cohort.csv", low_memory=False)
        b = back[NEW_Y].to_numpy(float)
        assert np.array_equal(np.isnan(b), np.isnan(y0)) and np.array_equal(b[~np.isnan(b)], -y0[~np.isnan(y0)])
        assert list(back.columns) == list(new.columns)
        n_rows.append(len(d))
        n_y.append(int(np.isfinite(y0).sum()))
    print(f"{len(n_rows)} datasets written to data/plasmode_E3b | rows {min(n_rows)}-{max(n_rows)} | "
          f"non-missing outcome {min(n_y)}-{max(n_y)} | all other columns identical, outcome exactly negated")


if __name__ == "__main__":
    main()
