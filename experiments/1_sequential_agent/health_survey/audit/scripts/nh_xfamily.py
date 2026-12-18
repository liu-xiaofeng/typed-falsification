"""NH-G2 secondary analysis (amendment of prespecified_NH_audit.txt), written 2026-12-11 after the cross-family outputs
were in, implementing NH-G2 as written: kappa of each family with the NH-G1 gold call and with the prespecified typer on
"testable as written" over the 335 papers of the frame; the share testable under the majority of the three families
(Claude gold call, Gemini, GPT); each family against the NH-H1 human consensus on the 60 sampled papers (kappa with a
bootstrap CI, PPV, MISS). Paper status as in human_check/scripts/analyze_nhcheck.py (a paper without a valid typing is
not testable). Aggregates only.
usage (from experiments/1_sequential_agent/health_survey/audit): python -B scripts/nh_xfamily.py
"""
import json
import sys
from pathlib import Path

AUD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUD / "human_check/scripts"))
import analyze_nhcheck as H  # noqa: E402

RUNS = {"typer (Qwen3.8-27B)": "q38", "Gemini 4": "xgemini", "GPT 6": "xgpt"}


def status(inst, pid):
    return bool(H.paper_status(AUD / f"runs/typing_extended_{inst}", pid))


def gold(pid):
    a, b = (H.paper_status(AUD / f"runs/typing_extended_claude{s}", pid) for s in "AB")
    if a is None or b is None:
        return False
    if a == b:
        return a
    return bool(H.paper_status(AUD / "runs/typing_extended_claudeC", pid))


def consensus():
    key = json.load(open(H.HC / "private/KEY_nhcheck.json"))["items"]
    ret = H.HC / "returned"
    _, B1 = H.read_form(ret / "FORM_R1.xlsx")
    _, B2 = H.read_form(ret / "FORM_R2.xlsx")
    adj = {ln.split(",")[0]: ln.split(",")[-1].strip().lower() == "yes"
           for ln in open(ret / "ADJ_decisions.csv").read().splitlines()[1:] if ln.strip()}
    cons = {}
    for i in key:
        t1, t2 = H.paper_class(B1.get(i)) == "T", H.paper_class(B2.get(i)) == "T"
        cons[key[i]["paper_id"]] = t1 if t1 == t2 else adj[i]
    return cons


def main():
    pre = {json.loads(x)["paper_id"]: json.loads(x) for x in open(AUD / "corpus/nh_prescreen.jsonl")}
    frame = sorted(p for p, v in pre.items() if v["prescreen_class"] not in ("not_continuous_nhanes", "retracted"))
    fam = {"Claude 5.5 gold": {p: gold(p) for p in frame}}
    for nm, inst in RUNS.items():
        fam[nm] = {p: status(inst, p) for p in frame}
    typer = fam["typer (Qwen3.8-27B)"]
    L = [f"NH-G2 (secondary): {len(frame)} papers; testable as written per family"]
    for nm, s in fam.items():
        L.append(f"  {nm:22s} {sum(s.values()):3d}/{len(frame)} = {sum(s.values()) / len(frame):.3f}")
    gl = fam["Claude 5.5 gold"]
    for nm in ("Gemini 4", "GPT 6"):
        s = fam[nm]
        L.append(f"  {nm}: kappa vs Claude gold {H.kappa([s[p] for p in frame], [gl[p] for p in frame]):.3f}; "
                 f"vs typer {H.kappa([s[p] for p in frame], [typer[p] for p in frame]):.3f}")
    L.append(f"  Claude gold vs typer {H.kappa([gl[p] for p in frame], [typer[p] for p in frame]):.3f}")
    maj = {p: (gl[p] + fam['Gemini 4'][p] + fam['GPT 6'][p]) >= 2 for p in frame}
    L.append(f"  three-family majority (Claude gold, Gemini, GPT): {sum(maj.values())}/{len(frame)} = "
             f"{sum(maj.values()) / len(frame):.3f}; prespecified typer {sum(typer.values())}/{len(frame)}")
    fam["three-family majority"] = maj
    cons = consensus()
    ids = sorted(cons)
    L.append(f"against the NH-H1 human consensus ({len(ids)} papers; consensus T {sum(cons.values())})")
    for nm, s in fam.items():
        k = H.kappa([s[p] for p in ids], [cons[p] for p in ids])
        lo, hi = H.boot(lambda x: H.kappa([s[p] for p in x], [cons[p] for p in x]), ids)
        tT = [p for p in ids if s[p]]
        tN = [p for p in ids if not s[p]]
        L.append(f"  {nm:22s} kappa {k:.3f} [{lo:.3f}, {hi:.3f}]; PPV {sum(cons[p] for p in tT)}/{len(tT)}; "
                 f"MISS {sum(cons[p] for p in tN)}/{len(tN)}")
    out = AUD / "human_check/results/NH_G2_xfamily_summary.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
