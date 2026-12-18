"""Schema validator for claim-extraction records (prompts/extract_claim.txt). No model calls. Checks keys, enums, types,
and that claim_text_verbatim / secondary claim texts occur verbatim in the paper's abstract (whitespace-normalised).
usage: python -I -B scripts/validate_extraction.py <records.jsonl>   (from experiments/1_sequential_agent/health_survey/audit)
"""
import json
import re
import sys

E = {"claim_source": {"conclusions", "results", "final_sentences", "title"},
     "exp_coding": {"continuous", "log_continuous", "per_sd", "quantile_contrast", "threshold", "binary", "categorical",
                    "unspecified"},
     "out_coding": {"binary", "continuous", "count", "ordinal", "time_to_event", "unspecified"},
     "direction": {"positive", "negative", "nonlinear", "null", "unclear"},
     "shape": {"linear", "threshold", "saturation", "U", "inverted_U", "J", "L", "none_stated"},
     "sex": {"both", "female", "male", "unspecified"},
     "cov_status": {"listed", "partially_listed", "unspecified", "none"},
     "measure": {"OR", "beta", "HR", "PR", "RR", "r", "other", None},
     "weights": {"weighted", "unweighted", "not_stated"},
     "kind": {"subgroup", "interaction", "dose_response", "nonlinear", "other_outcome", "other_exposure", "mediation",
              "null_claim", "other"}}
FLAGS = {"mixture", "mortality", "mediation", "machine_learning", "multiple_outcomes", "multiple_exposures"}


def norm(s):
    return re.sub(r"\s+", " ", (s or "").replace(" ", " ")).strip().lower()


def check(r, abstract):
    err = []
    pc = r.get("primary_claim") or {}
    try:
        if pc["claim_source"] not in E["claim_source"]: err.append("claim_source")
        if pc["exposure"]["coding"] not in E["exp_coding"]: err.append("exposure.coding")
        if pc["outcome"]["coding"] not in E["out_coding"]: err.append("outcome.coding")
        if pc["direction"] not in E["direction"]: err.append("direction")
        if pc["shape"] not in E["shape"]: err.append("shape")
        if pc["population"]["sex"] not in E["sex"]: err.append("population.sex")
        if pc["covariates"]["status"] not in E["cov_status"]: err.append("covariates.status")
        if not isinstance(pc["covariates"]["list"], list): err.append("covariates.list")
        if pc["effect"]["measure"] not in E["measure"]: err.append("effect.measure")
        for k in ("estimate", "ci_low", "ci_high"):
            if pc["effect"][k] is not None and not isinstance(pc["effect"][k], (int, float)): err.append("effect." + k)
        if pc["weights"] not in E["weights"]: err.append("weights")
        if norm(pc["claim_text_verbatim"]) not in norm(abstract) + " " + norm(r.get("_title", "")):
            err.append("claim_not_verbatim")
        for s in r["secondary_claims"]:
            if s["kind"] not in E["kind"]: err.append("secondary.kind")
            if norm(s["claim_text_verbatim"]) not in norm(abstract): err.append("secondary_not_verbatim")
        if set(r["flags"]) != FLAGS: err.append("flags.keys")
        if r["n_analysed"] is not None and not isinstance(r["n_analysed"], int): err.append("n_analysed")
    except (KeyError, TypeError) as e:
        err.append(f"missing:{e}")
    return err


if __name__ == "__main__":
    corpus = {json.loads(x)["paper_id"]: json.loads(x) for x in open("corpus/nh_corpus.jsonl")}
    recs = [json.loads(x) for x in open(sys.argv[1])]
    bad = 0
    for r in recs:
        o = corpus[r["paper_id"]]
        r["_title"] = o["title"]
        e = check(r, o["abstract"])
        bad += bool(e)
        print(r["paper_id"], "OK" if not e else e)
    print(f"valid {len(recs) - bad}/{len(recs)}")
