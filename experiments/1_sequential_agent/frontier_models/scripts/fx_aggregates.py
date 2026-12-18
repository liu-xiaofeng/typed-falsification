#!/usr/bin/env python3
"""FX step 1 (the ONLY FX script that reads individual-level data): aggregate statistics of the ADNI D table used by the
E2/E3 plasmodes (experiments/1_sequential_agent/imaging_test_beds/data/adni_D_table.csv). Output experiments/1_sequential_agent/frontier_models/synth/aggregates_D.json contains aggregates only:
  continuous columns  100 quantiles (p 0.005, 0.015, ..., 0.995; linear interpolation)
  discrete columns    value proportions, values with < 5 people merged into the neighbouring value with more people
  categorical columns level proportions (all levels >= 5 people)
  dependence          Pearson correlation of normal scores (pairwise complete), with pairwise n
  missingness         block patterns (11 blocks); patterns with < 5 people suppressed and the rest renormalised
fx_synth.py builds the synthetic table from this file alone. Prints counts only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[4]
SRC = P3 / "experiments/1_sequential_agent/imaging_test_beds/data/adni_D_table.csv"
OUT = P3 / "experiments/1_sequential_agent/frontier_models/synth/aggregates_D.json"
MIN_CELL = 5
CATEGORICAL = {"sex": ["Female", "Male"], "amyloid_tracer": ["AV45", "FBB"], "diagnosis": ["CN", "MCI", "Dementia"]}
DERIVED = {"hippocampus_icv_ratio": "1000 * hippocampus_volume_mm3 / brain_mask_volume_mm3"}
SKIP = {"person_code"}
BLOCKS = {"amy": "amyloid_", "tau": "tau_", "fdg": "fdg_", "mri": ("hippocampus_", "brain_mask_"), "apoe": "apoe4_count",
          "adas": "adas_cog13", "mmse_slope": "mmse_slope_per_year", "cdr_slope": "cdr_sb_slope_per_year",
          "adas_slope": "adas_cog13_slope_per_year", "followup": ("followup_years", "n_followup_visits"),
          "prog": "progressed_to_worse_diagnosis"}


def block_of(c):
    for b, pre in BLOCKS.items():
        pres = pre if isinstance(pre, tuple) else (pre,)
        if any(c == p or (p.endswith("_") and c.startswith(p)) for p in pres):
            if b == "adas" and c != "adas_cog13":
                continue
            return b
    return None


def merge_small(vc):
    """value -> count, values with < MIN_CELL merged into the adjacent value with more people (iteratively)."""
    vals, cnt = list(vc.index), list(vc.values)
    while len(vals) > 1 and min(cnt) < MIN_CELL:
        i = int(np.argmin(cnt))
        j = i - 1 if i == len(vals) - 1 else i + 1 if i == 0 else (i - 1 if cnt[i - 1] >= cnt[i + 1] else i + 1)
        cnt[j] += cnt[i]
        del vals[i], cnt[i]
    return vals, cnt


def nscore(x):
    r = stats.rankdata(x)
    return stats.norm.ppf((r - 0.5) / len(x))


def main():
    d = pd.read_csv(SRC, low_memory=False)
    cols = [c for c in d.columns if c not in SKIP and c not in DERIVED]
    agg = {"source": str(SRC.relative_to(P3)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
           "n": int(len(d)), "columns": list(d.columns), "derived": DERIVED, "min_cell": MIN_CELL, "marginals": {},
           "blocks": {}, "patterns": None, "corr": None}
    codes = pd.DataFrame(index=d.index)
    for c in cols:
        s = d[c]
        if c in CATEGORICAL:
            lv = CATEGORICAL[c]
            vc = s.value_counts()
            assert set(vc.index) <= set(lv) and vc.min() >= MIN_CELL, c
            agg["marginals"][c] = {"kind": "categorical", "levels": lv, "counts": [int(vc.get(x, 0)) for x in lv]}
            codes[c] = s.map({x: i for i, x in enumerate(lv)})
        elif s.nunique() <= 25:
            vals, cnt = merge_small(s.value_counts().sort_index())
            agg["marginals"][c] = {"kind": "discrete", "values": [float(v) for v in vals], "counts": [int(x) for x in cnt]}
            codes[c] = s
        else:
            q = np.quantile(s.dropna(), np.arange(0.005, 1.0, 0.01))
            agg["marginals"][c] = {"kind": "continuous", "p": [round(x, 3) for x in np.arange(0.005, 1.0, 0.01)],
                                   "q": [float(x) for x in q]}
            codes[c] = s
    # dependence: normal scores, pairwise complete
    Zs = pd.DataFrame({c: pd.Series(nscore(codes[c].dropna().to_numpy()), index=codes[c].dropna().index)
                       for c in cols if codes[c].nunique() > 1}, index=d.index)
    agg["corr_columns"] = list(Zs.columns)
    agg["corr"] = Zs.corr(min_periods=30).round(4).fillna(0.0).values.tolist()
    agg["corr_pairwise_n_min"] = int(Zs.notna().astype(int).T.dot(Zs.notna().astype(int)).values.min())
    # missingness block patterns
    blk = {}
    for c in d.columns:
        b = block_of(c)
        if b:
            blk.setdefault(b, []).append(c)
    agg["blocks"] = blk
    obs = pd.DataFrame({b: d[cs].notna().mean(axis=1) >= 0.5 for b, cs in blk.items()})
    pat = obs.astype(int).astype(str).agg("".join, axis=1).value_counts()
    keep = pat[pat >= MIN_CELL]
    agg["patterns"] = {"order": list(blk), "counts": {k: int(v) for k, v in keep.items()},
                       "suppressed_people": int(pat[pat < MIN_CELL].sum())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(agg, open(OUT, "w"), indent=1)
    kinds = pd.Series({c: m["kind"] for c, m in agg["marginals"].items()}).value_counts().to_dict()
    print(f"aggregates: n {len(d)}; marginals {kinds}; correlation {len(Zs.columns)} columns (min pairwise n "
          f"{agg['corr_pairwise_n_min']}); missingness patterns kept {len(keep)} (people suppressed "
          f"{agg['patterns']['suppressed_people']}) -> {OUT.relative_to(P3)}")


if __name__ == "__main__":
    main()
