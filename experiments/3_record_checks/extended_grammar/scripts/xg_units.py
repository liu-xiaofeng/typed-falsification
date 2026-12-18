"""XG unit list = XD-C units, identical logic to experiments/1_sequential_agent/social_science_and_genetics/coverage/scripts/cov_annotate.units() (copied so that analysis
environments without the openai package can import it)."""
import json
from pathlib import Path

XG = Path(__file__).resolve().parents[1]
COV = XG.parents[2] / "experiments/1_sequential_agent/social_science_and_genetics/coverage"


def units():
    I = [json.loads(line) for line in open(COV / "items.jsonl")]
    U = {}
    for it in I:
        k = (it["hypothesis"], it["dataset"])
        if k not in U:
            U[k] = {**it, "unit_id": it["item_id"], "item_ids": [], "in_popper_subset": False}
        U[k]["item_ids"].append(it["item_id"])
        U[k]["in_popper_subset"] |= it["in_popper_subset"]
    return list(U.values())
