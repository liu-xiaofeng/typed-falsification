#!/usr/bin/env python3
"""E3 scoping (counts and grid metadata only)."""
import sys
from pathlib import Path
import numpy as np, nibabel as nib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e3_data import baseline_scans  # noqa: E402
b = baseline_scans()
print(b.groupby(["fam", "tracer"]).agg(n=("person", "size"), image=("img_ok", "sum"), seg=("seg_ok", "sum"),
                                       in_D_table=("person_code", lambda x: int(x.notna().sum()))).to_string())
av = b[(b.tracer == "AV45") & b.img_ok & b.seg_ok].reset_index(drop=True)
for i in [0, len(av) // 2, len(av) - 1]:
    im, sg = nib.load(av.img_path[i]), nib.load(av.seg_path[i])
    print(f"case {i}: image {im.shape} seg {sg.shape} affine equal {np.allclose(im.affine, sg.affine, atol=1e-3)} "
          f"voxel mm {np.round(nib.affines.voxel_sizes(im.affine), 2)} n labels {len(np.unique(np.asarray(sg.dataobj)))}")
