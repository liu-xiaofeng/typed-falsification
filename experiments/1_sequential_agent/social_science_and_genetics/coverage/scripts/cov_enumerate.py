#!/usr/bin/env python3
"""XD-C step 1: enumerate every real DiscoveryBench hypothesis available locally (test: answer_key_real.csv gold_hypo;
train: metadata queries' true_hypothesis), with domain, dataset, dictionary (tables, columns, descriptions, levels of
low-cardinality columns) and POPPER-subset flag (answer_key_real_cleaned_1.csv, non-trivially falsifiable == 1).
DiscoveryBench gold label: every gold hypothesis is supported by its data (DiscoveryBench design).
writes experiments/1_sequential_agent/social_science_and_genetics/coverage/items.jsonl ; prints counts only (no data rows)."""
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd

P3 = Path(__file__).resolve().parents[5]
DB = P3 / "experiments/1_sequential_agent/imaging_test_beds/popper_bench_data/benchmark/discoverybench"
OUT = Path(__file__).resolve().parents[1] / "items.jsonl"


def ld(f):
    return json.load(open(f, encoding="utf-8", errors="replace"))


def dictionary(task_dir, meta):
    tabs = []
    for ds in meta["datasets"]:
        name = ds.get("name")
        f = task_dir / name
        info = {"name": name, "description": ds.get("description", ""), "columns": []}
        df = None
        if f.exists() and f.suffix == ".csv":
            try:
                df = pd.read_csv(f, low_memory=False, encoding_errors="replace")
            except Exception:  # noqa: BLE001
                df = None
        info["n_rows"] = None if df is None else int(len(df))
        cols = (ds.get("columns") or {}).get("raw") or []
        desc = {c.get("name"): c.get("description", "") for c in cols}
        names = list(df.columns) if df is not None else list(desc)
        for c in names:
            e = {"name": c, "description": desc.get(c, "")}
            if df is not None and c in df:
                s = df[c]
                nu = int(s.nunique(dropna=True))
                num = pd.api.types.is_numeric_dtype(s)
                e["type"] = "numeric" if num else "text"
                if (not num and nu <= 20) or (num and nu <= 2):
                    e["levels"] = sorted(map(str, s.dropna().unique().tolist()))
                elif not num:
                    e["n_levels"] = nu
            info["columns"].append(e)
        tabs.append(info)
    return tabs


def main():
    a = pd.read_csv(DB / "answer_key/answer_key_real.csv")
    c1 = pd.read_csv(DB / "answer_key/answer_key_real_cleaned_1.csv")
    pop = {(r["dataset"], int(r["metadataid"]), int(r["query_id"])) for _, r in c1.iterrows() if r["non-trivially falsifiable"] == 1}
    items = []
    for _, r in a.iterrows():
        td = DB / "discoverybench/real/test" / r.dataset
        m = ld(td / f"metadata_{int(r.metadataid)}.json")
        key = (r.dataset, int(r.metadataid), int(r.query_id))
        items.append(dict(split="test", dataset=r.dataset, metadataid=int(r.metadataid), qid=int(r.query_id),
                          domain=m["domain"], hypothesis=str(r.gold_hypo).strip(), source="answer_key_real",
                          in_popper_subset=key in pop, dictionary=dictionary(td, m)))
    tr = DB / "discoverybench/real/train"
    for d in sorted(os.listdir(tr)):
        for f in sorted(os.listdir(tr / d)):
            if not (f.startswith("metadata_") and f.endswith(".json")):
                continue
            m = ld(tr / d / f)
            mid = int(f.split("_")[1].split(".")[0])
            seen = set()
            for ql in m.get("queries", []):
                for q in ql:
                    h = (q.get("true_hypothesis") or "").strip()
                    if not h or h in seen:
                        continue
                    seen.add(h)
                    items.append(dict(split="train", dataset=d, metadataid=mid, qid=int(q["qid"]), domain=m["domain"],
                                      hypothesis=h, source="train_true_hypothesis", in_popper_subset=False,
                                      dictionary=dictionary(tr / d, m)))
    for i, it in enumerate(items):
        it["item_id"] = f"DB{i:03d}"
    with open(OUT, "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    print("items:", len(items), "| by split:", dict(Counter(i["split"] for i in items)))
    print("by domain:", dict(Counter(i["domain"] for i in items)))
    print("by dataset:", dict(Counter(i["dataset"] for i in items)))
    print("POPPER subset:", sum(i["in_popper_subset"] for i in items))
    print("unique hypothesis texts:", len({i["hypothesis"] for i in items}))
    print("tables per item:", dict(Counter(len(i["dictionary"]) for i in items)))


if __name__ == "__main__":
    main()
