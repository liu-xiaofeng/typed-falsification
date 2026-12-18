#!/usr/bin/env python3
"""E3 step 1: per person (ADNI D, baseline AV45, own FastSurfer DKT labels on the same MNI 1 mm grid)
  (a) original regional SUVR means (bilateral, voxel-weighted) for the E3 region set and the four composite lobes;
  (b) for each target region k and PSF FWHM in {4, 6, 8} mm: the mean of the Gaussian-smoothed unit mask of k inside
      every region = spillover fraction s_i(k -> region). Because smoothing is linear, a planted increment
      delta_i inside k, blurred to PET resolution, raises region R's mean by exactly delta_i * s_i(k -> R).
Writes data/e3/spill.parquet (individual-level derived data, local only). Prints counts / summaries only.
usage: e3_spillover.py [n_workers]
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_data import ROOT, baseline_scans  # noqa: E402

# exact label sets of the agent-facing composites (copied from scripts/build_adni_d_table.py COMPOSITE; that module
# needs pyreadr, absent from the analysis env)
_CTX = dict(caudalanteriorcingulate=2, caudalmiddlefrontal=3, entorhinal=6, fusiform=7, inferiorparietal=8, inferiortemporal=9,
            isthmuscingulate=10, lateralorbitofrontal=12, medialorbitofrontal=14, middletemporal=15, parahippocampal=16,
            parsopercularis=18, parsorbitalis=19, parstriangularis=20, posteriorcingulate=23, precuneus=25,
            rostralanteriorcingulate=26, rostralmiddlefrontal=27, superiorfrontal=28, superiorparietal=29,
            superiortemporal=30, supramarginal=31)
_SUB = dict(hippocampus=(17, 53), amygdala=(18, 54))


def _labels(*names):
    out = []
    for n in names:
        out += list(_SUB[n]) if n in _SUB else [1000 + _CTX[n], 2000 + _CTX[n]]
    return out


COMPOSITE = {
    "amy": _labels("caudalmiddlefrontal", "lateralorbitofrontal", "medialorbitofrontal", "parsopercularis", "parsorbitalis",
                   "parstriangularis", "rostralmiddlefrontal", "superiorfrontal", "caudalanteriorcingulate", "isthmuscingulate",
                   "posteriorcingulate", "rostralanteriorcingulate", "inferiorparietal", "precuneus", "superiorparietal",
                   "supramarginal", "middletemporal", "superiortemporal"),
    "tau": _labels("entorhinal", "amygdala", "parahippocampal", "fusiform", "inferiortemporal", "middletemporal"),
}

DKT = {  # bilateral DKT label pairs
    "precuneus": (1025, 2025), "posteriorcingulate": (1023, 2023), "isthmuscingulate": (1010, 2010),
    "medialorbitofrontal": (1014, 2014), "superiorfrontal": (1028, 2028), "inferiorparietal": (1008, 2008),
    "middletemporal": (1015, 2015), "lateraloccipital": (1011, 2011), "superiorparietal": (1029, 2029),
    "inferiortemporal": (1009, 2009), "superiortemporal": (1030, 2030), "supramarginal": (1031, 2031),
    # medial temporal / tau-relevant (aseg + DKT); choroid plexus = a known AV1451 off-target source
    "entorhinal": (1006, 2006), "parahippocampal": (1016, 2016), "fusiform": (1007, 2007), "hippocampus": (17, 53),
    "amygdala": (18, 54), "choroidplexus": (31, 63), "lateralventricle": (4, 43), "thalamus": (10, 49),
}
LOBES = {  # cortical amyloid composite = mean of four lobar means (as in GNG-1 b4)
    "lobe_frontal": [1003, 1012, 1014, 1018, 1019, 1020, 1027, 1028],
    "lobe_cingulate": [1002, 1010, 1023, 1026],
    "lobe_parietal": [1008, 1031],
    "lobe_temporal": [1015, 1030],
}
LOBES = {k: v + [x + 1000 for x in v] for k, v in LOBES.items()}
LOBES.update({"comp_amy": list(COMPOSITE["amy"]), "comp_tau": list(COMPOSITE["tau"])})  # D-table composite / meta-ROI
TARGETS = {"AV45": ["posteriorcingulate", "precuneus", "middletemporal"],
           "AV1451": ["entorhinal", "hippocampus", "amygdala", "choroidplexus"]}
FWHM = [4, 6, 8]


def masks(seg):
    out = {r: np.isin(seg, ids) for r, ids in DKT.items()}
    out.update({r: np.isin(seg, ids) for r, ids in LOBES.items()})
    return out


def one(args):
    i, img_path, seg_path, targets = args
    try:
        im = nib.load(img_path)
        sg = nib.load(seg_path)
        if im.shape != sg.shape or not np.allclose(im.affine, sg.affine, atol=1e-3):
            return i, None, "grid_mismatch"
        x = np.asarray(im.dataobj, dtype=np.float32)
        seg = np.asarray(sg.dataobj).astype(np.int32)
        M = masks(seg)
        row = {}
        for r, m in M.items():
            row[f"orig_{r}"] = float(x[m].mean()) if m.any() else np.nan
            row[f"nvox_{r}"] = int(m.sum())
        for k in targets:
            unit = M[k].astype(np.float32)
            for f in FWHM:
                sm = gaussian_filter(unit, sigma=f / 2.3548, truncate=3.0)
                for r, m in M.items():
                    row[f"s_{k}_{f}_{r}"] = float(sm[m].mean()) if m.any() else np.nan
        return i, row, "ok"
    except Exception as e:  # noqa: BLE001
        return i, None, type(e).__name__


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for tracer in (sys.argv[2] if len(sys.argv) > 2 else "AV45").split(","):
        run(nw, tracer)


def run(nw, tracer):
    targets = TARGETS[tracer]
    b = baseline_scans()
    b = b[(b.tracer == tracer) & b.img_ok & b.seg_ok].reset_index(drop=True)
    t0 = time.time()
    rows, status = [None] * len(b), {}
    with Pool(nw) as pool:
        for n, (i, row, st) in enumerate(pool.imap_unordered(one, [(i, p, s, targets) for i, (p, s) in enumerate(zip(b.img_path, b.seg_path))], chunksize=4)):
            rows[i] = row
            status[st] = status.get(st, 0) + 1
            if (n + 1) % 100 == 0:
                print(f"{n + 1}/{len(b)} done, {time.time() - t0:.0f} s, status {status}", flush=True)
    keep = [i for i, r in enumerate(rows) if r is not None]
    out = pd.DataFrame([rows[i] for i in keep])
    out.insert(0, "person_code", b.person_code.iloc[keep].to_numpy())
    out.insert(1, "image_id", b.image_id.iloc[keep].to_numpy())
    (ROOT / "data/e3").mkdir(parents=True, exist_ok=True)
    out.to_parquet(ROOT / f"data/e3/spill_{tracer}.parquet", index=False)
    print(f"done: {len(out)} people, status {status}, {time.time() - t0:.0f} s")
    # aggregate checks only: median spillover fractions (FWHM 6) from each target into each region
    for k in targets:
        s = {r: round(float(out[f"s_{k}_6_{r}"].median()), 3) for r in list(DKT) if f"s_{k}_6_{r}" in out}
        print(f"median spillover FWHM 6 from {k}: " + ", ".join(f"{r} {v}" for r, v in sorted(s.items(), key=lambda kv: -kv[1])[:7]))
    # agreement of the image-derived regional means with the agent-facing D table (aggregates only)
    d = pd.read_csv(ROOT / "data/adni_D_table.csv").set_index("person_code")
    fam = "amyloid" if tracer == "AV45" else "tau"
    comp = {"amyloid": ("comp_amy", "amyloid_cortical_composite_suvr"), "tau": ("comp_tau", "tau_temporal_metaroi_suvr")}[fam]
    pairs = [(f"orig_{r}", f"{fam}_suvr_{r}") for r in DKT if f"{fam}_suvr_{r}" in d] + [(f"orig_{comp[0]}", comp[1])]
    o = out.set_index("person_code")
    for a, c in pairs:
        x, y = o[a], d[c].reindex(o.index)
        ok = x.notna() & y.notna()
        print(f"agreement {c}: n {int(ok.sum())}, r {np.corrcoef(x[ok], y[ok])[0, 1]:.4f}, median |diff| {float((x[ok] - y[ok]).abs().median()):.4f}")


if __name__ == "__main__":
    main()
