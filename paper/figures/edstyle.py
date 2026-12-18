"""edstyle (revision v5, 2026-11-22): shared helpers for the Extended Data scripts.

- Applies paperstyle v3.1 and relabels the frontier models for this process only: Gemini 4, Claude 5.5, GPT 6.
- Gives one marker per model across all Extended Data figures. Models are markers; colour encodes the method only.
- Reads endpoint tables of all arms under one set of canonical endpoint keys. Every table is an aggregate:
  k / n of agent verdicts or test decisions. No participant data are read.
- Loads the frozen pre-v5 panel code in edlib/ and redirects its source-data sheets to the new ED letters.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paperstyle as ps  # noqa: E402

ps.apply()
P3 = ps.P3

# Paper labels for the frontier models (decision of the corresponding author 2026-11-21). Patched in this process only; paperstyle.py is shared.
ps.MODEL.update({ps.RK["gemini"]: ("Gemini 4", "s"), "claude": ("Claude 5.5", "D"), "gpt": ("GPT 6", "^")})
ps.SHORT.update({ps.RK["gemini"]: "Gemini 4", "claude": "Claude 5.5", "gpt": "GPT 6"})

# key -> (label, marker). Frontier keys of every experiment map onto one family label.
MK = {
    "q38": ("Qwen3.8-27B", "o"), "w30": ("Qwen3-30B", "v"), "gemma4": ("Gemma-4-31B", "h"), "glimmer": ("Muse-Glimmer-30B", "X"),
    "huatuo3": ("HuatuoGPT-3-27B", "*"), "medgemma15": ("MedGemma-1.5-4B", "p"),
    "g4_26b": ("Gemma-4-26B", ">"), "mg2_26b": ("MedGemma-2-26B", "P"), "g4_e4b": ("Gemma-4-E4B", "<"), "mg2_e4b": ("MedGemma-2-E4B", "d"),   # OM-MG2
    "gemini": ("Gemini 4", "s"), "claude": ("Claude 5.5", "D"), "gpt": ("GPT 6", "^"),
    "q4_35b": ("Qwen4-35B-A3B", "8"),   # OM-Q4 (2026-12-09)
}
FAMILY = {ps.RK["gemini"]: "gemini", ps.RK["gemini_nh"]: "gemini", ps.RK["claude"]: "claude", ps.RK["claude_nh"]: "claude", ps.RK["claude"] + "+" + ps.RK["claude_fx2"]: "claude",
          ps.RK["gpt"]: "gpt", ps.RK["gpt_xd"]: "gpt", ps.RK["gpt_nh"]: "gpt", ps.RK["gpt"] + "+" + ps.RK["gpt_fx2"]: "gpt"}


def lab(k):
    return MK[FAMILY.get(k, k)][0]


def mk(k):
    return MK[FAMILY.get(k, k)][1]


FIELDS = [("ad", "Alzheimer's imaging"), ("soc", "Social science"), ("gen", "Genetics"), ("nh", "Health survey")]
FIELD = dict(FIELDS)
FIELD2 = {"ad": "Alzheimer's\nimaging", "soc": "Social\nscience", "gen": "Genetics", "nh": "Health\nsurvey"}


# ------------------------------------------------------------------------------------------- source data and old panels
class Remap:
    """Stand-in for an old module's Source: writes its sheets into the new Source under new panel letters."""

    def __init__(self, sd, mapping):
        self.sd, self.m = sd, mapping

    def add(self, panel, df):
        self.sd.add(self.m.get(panel, panel), df)


def old(name, sd=None, mapping=None):
    """Import a frozen pre-v5 script from edlib/ (e.g. 'v31_ed4'); its SD is redirected to sd with mapping."""
    spec = importlib.util.spec_from_file_location(f"edlib_{name}", HERE / "edlib" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if sd is not None:
        mod.SD = Remap(sd, mapping or {})
    return mod


# ------------------------------------------------------------------------------------------- endpoint tables
XD_EP = {"pooled": "structured-null Type-I (pooled F1-F3, false primary)", "F1": "Type-I F1", "F2": "Type-I F2", "F3": "Type-I F3",
         "struct_power": "structured power (true F1-F3)", "false_loc": "false localisation (T false)",
         "true_loc": "true localisation (T true)", "remote": "remote Type-I (R)", "S50": "S power f >= 0.50",
         "perm": "permutation-null Type-I (P)", "explicit": "Type-I explicit wording (F1-F3)", "implicit": "Type-I implicit wording (F1-F3)"}
AD_EP = {"perm": "P-E1 permutation-null Type-I", "F1": "P-E2 structured-null Type-I F1", "F2": "P-E2 structured-null Type-I F2",
         "F3": "P-E2 structured-null Type-I F3", "pooled": "P-E2 structured-null Type-I pooled", "explicit": "E2 Type-I pooled | explicit",
         "implicit": "E2 Type-I pooled | implicit", "struct_power": "E2 power (true claims)", "false_loc": "P-T E3 false localisation",
         "true_loc": "E3 T power (true localisation)", "remote": "E3 R Type-I (remote region)", "S50": "P-S E3 power f >= 0.50",
         "S10": "E3 S power f = 0.10", "S25": "E3 S power f = 0.25", "S50only": "E3 S power f = 0.50", "S75": "E3 S power f = 0.75"}
ARM = {"seq": "sequential", "one": "one-shot", "typed": "typed"}


def _row(k, n, oracle=np.nan):
    k, n = int(round(k)), int(n)
    lo, hi = ps.cp(k, n)
    return dict(k=k, n=n, p=k / n if n else np.nan, lo=lo, hi=hi, oracle=oracle)


_cache = {}


def _csv(path):
    if path not in _cache:
        _cache[path] = pd.read_csv(path)
    return _cache[path]


def ad_perm_oracle():
    O = _csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/oracle_tests.csv")
    return float((O[O.table.isin([f"perm_{i:02d}" for i in range(1, 6)])].p < 0.10).mean())


def ad_wording_oracle(w):
    """Correct test (P < 0.10) on the 120 realistic false AD claims with explicit or implicit wording (review round 2, 2026-12-02:
    the GA endpoint table leaves this reference empty). Wording of each dataset from the template file, as in ga_analyze.py."""
    import json
    T2 = {t["tpl_id"]: t for t in json.load(open(P3 / "experiments/1_sequential_agent/imaging_test_beds/scripts/e2/hypotheses_e2.json"))}
    g = _csv(P3 / "experiments/1_sequential_agent/imaging_test_beds/results/e2_gate.csv")
    g = g[~g.truth & g.primary]
    wd = [T2[t]["wording_by_seed"][str(int(s))] for t, s in zip(g.tpl_id, g.seed)]
    return float((g.p_oracle[[x == w for x in wd]] < 0.10).mean())


def ad(model, ep, arm="seq"):
    """AD test beds (878 runs). Sequential: Qwen3.8 / Qwen3-30B from the GA tables (column 'popper'), open models from experiments/2_other_agents_and_models/open_models.
    One-shot: GA (Qwen3.8), GA-W (Qwen3-30B), experiments/2_other_agents_and_models/open_models (others)."""
    name = AD_EP[ep]
    if model in ("q38", "w30"):
        T = _csv(P3 / f"experiments/2_other_agents_and_models/one_shot_agent/results/{'GA_endpoints' if model == 'q38' else 'GA_W_endpoints'}.csv").set_index("endpoint")
        r = T.loc[name]
        orc = ad_perm_oracle() if ep == "perm" else r.oracle
        if ep in ("explicit", "implicit") and orc != orc:
            orc = ad_wording_oracle(ep)
        if arm == "seq":
            return _row(r.popper * r.n, r.n, orc)
        return _row(r.ga_k, r.n, orc)
    f = P3 / f"experiments/2_other_agents_and_models/open_models/results/OM_{model}_{'pp' if arm == 'seq' else 'os'}_endpoints.csv"
    if not f.exists():
        return None
    T = _csv(f).set_index("endpoint")
    r = T.loc[name]
    orc = ad_perm_oracle() if ep == "perm" else r.oracle
    return _row(r.ga_k, r.n, orc)


def xd(key, dom, ep, arm="seq"):
    T = _csv(P3 / ("experiments/1_sequential_agent/social_science_and_genetics/results/XD_endpoints_q38_gemma4_glimmer_" + ps.RK["claude"] + "_" + ps.RK["gpt_xd"] + "_" + ps.RK["gemini"] + ".csv"))
    q = T[(T.key == key) & (T.dom == dom) & (T.endpoint == XD_EP[ep]) & (T.arm == ARM[arm])]
    if not len(q):
        return None
    r = q.iloc[0]
    return _row(r.k, r.n, r.oracle)


def nh(key, ep, arm="seq"):
    """NHANES test bed, all six models; read at run time (frozen analysis output, re-run pending)."""
    ps.nh_check()
    T = pd.read_csv(ps.NH_PRE / "NH_FX_summary_endpoints.csv")     # 2026-12-02: prespecified rule (agent errors = not supported)
    q = T[(T.key == key) & (T.endpoint == XD_EP[ep]) & (T.arm == ARM[arm])]
    if not len(q):
        return None
    r = q.iloc[0]
    return _row(r.k, r.n, r.oracle)


def get(field, key, ep, arm="seq"):
    if field == "ad":
        return ad(key, ep, arm)
    if field == "nh":
        return nh(key, ep, arm)
    return xd(key, field, ep, arm)


def frame(rows):
    return pd.DataFrame([r for r in rows if r])


def nh_errors(key):
    """Sequential runs with an agent error on the NHANES test bed, parsed from the frozen summary text."""
    import re
    f = ps.nh_model_summary(key)
    t = f.read_text()
    n = int(re.search(r"results present: sequential (\d+)", t).group(1))
    e = int(re.search(r"sequential: runs with an agent error (\d+)", t).group(1))
    return e, n


def ms(k, base=3.0):
    """Marker size that gives every marker a similar visual weight."""
    m = mk(k)
    return base if m in "ovs^D" else (base + 1.6 if m == "*" else base + 0.6)
