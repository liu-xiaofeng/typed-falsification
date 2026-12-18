#!/usr/bin/env python3
"""VAL-D, reading not met -> Extended Data Fig. 2d is reported with re-estimated shares (amendment D-V1 of
prespecified_E3b.txt). Per model and outcome coding, the keyword counts of the ED2d set
(experiments/1_sequential_agent/imaging_test_beds/results/e3b_h1_direction.csv, family S, by sign_vs_coding) are re-weighted with the distribution of the
human consensus answers in the matching stratum (coding x keyword sign, 10 items each):
  share_h(model, coding) = sum_k n(model, coding, k) * P(consensus = h | coding, k) / N(model, coding),
with h mapped to correct / wrong / none by the coding (E3 slope: negative is correct; E3b decline: positive is correct).
95% intervals: 2,000 bootstrap resamples of the 10 items within each stratum (seed 20261211). Written 2026-12-11 after the
VAL-D analysis; aggregates only.
Output: results/VAL_D_ED2d_reestimated.csv
"""
import json
import random
import sys
from pathlib import Path

DC = Path(__file__).resolve().parents[1]
P3 = DC.parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_dircheck as A  # noqa: E402
import pandas as pd  # noqa: E402

SEED, B = 20261211, 2000
CORRECT = {"e3": "negative", "e3b": "positive"}
EXPS = ["e3_q38", "e3b_q38", "e3_w30", "e3b_w30"]


def level(coding, h):
    if h == "unclear":
        return "none"
    return "correct" if h == CORRECT[coding] else "wrong"


def kw_sign(coding, lv):
    """ED2d level (keyword rule) -> keyword sign"""
    if lv == "none":
        return "both/none"
    return CORRECT[coding] if lv == "correct" else ("positive" if CORRECT[coding] == "negative" else "negative")


def main():
    key = json.load(open(DC / "private/KEY_dircheck.json"))["items"]
    d1, d2 = A.read("D1"), A.read("D2")
    assert all(d1[i] == d2[i] for i in key), "disagreements present: use the adjudicated consensus"
    cons = {i: d1[i] for i in key}
    strata = {}
    for i, it in key.items():
        strata.setdefault((it["coding"], it["keyword_sign"]), []).append(cons[i])
    H = pd.read_csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e3b_h1_direction.csv")
    H = H[(H.by == "sign_vs_coding") & (H.family == "S")]

    def shares(st):
        out = {}
        for exp in EXPS:
            coding = "e3b" if exp.startswith("e3b") else "e3"
            h = H[H.exp == exp]
            N = int(h.n.sum())
            acc = {"correct": 0.0, "wrong": 0.0, "none": 0.0}
            for _, r in h.iterrows():
                ans = st[(coding, kw_sign(coding, r.level))]
                for a in ans:
                    acc[level(coding, a)] += r.n / len(ans)
            out[exp] = {k: v / N for k, v in acc.items()}
        return out

    est = shares(strata)
    rng = random.Random(SEED)
    boots = [shares({k: [rng.choice(v) for _ in v] for k, v in strata.items()}) for _ in range(B)]
    rows = []
    for exp in EXPS:
        h = H[H.exp == exp]
        for lv in ("wrong", "none", "correct"):
            v = sorted(b[exp][lv] for b in boots)
            rows.append(dict(exp=exp, level=lv, n_subtests=int(h.n.sum()),
                             share_keyword=float(h[h.level == lv].n_share.iloc[0]), share_human=est[exp][lv],
                             lo=v[int(0.025 * B)], hi=v[int(0.975 * B) - 1]))
    D = pd.DataFrame(rows)
    D.to_csv(DC / "results/VAL_D_ED2d_reestimated.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
