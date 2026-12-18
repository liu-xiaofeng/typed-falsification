#!/usr/bin/env python3
"""experiments/4_published_claims/records_for_analysts (A+): one-shot AI analyst re-testing one published claim in independent cohorts under one information
condition (experiments/4_published_claims/records_for_analysts/PLAN.md). Loop, tool, limits and reminder rule copied from experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py (one-shot arm);
differences: the task (claim + paper information + harmonised audit table of the claim's eligible cohorts) and the
final JSON, which adds the analyst's account of what it tested. Local model only; individual-level data are loaded in
this process and never leave the node; network guard = loopback.
usage: ap_runner.py --job '<json>'   (called by ap_run_batch.py)"""
from __future__ import annotations

import argparse
import contextlib
import io
import ipaddress
import json
import os
import re
import signal
import socket
import sys
import time
import traceback

AP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # experiments/4_published_claims/records_for_analysts
P3 = os.path.dirname(os.path.dirname(os.path.dirname(AP)))
DATA = [os.path.join(P3, "experiments/4_published_claims/imaging_audit/data/C2"), os.path.join(P3, "experiments/4_published_claims/imaging_audit/data/E")]
GRAMMAR = os.path.join(P3, "experiments/4_published_claims/imaging_audit/grammar")

# ----------------------------------------------------------------------------- network guard (before any client import)
_orig_connect, _orig_connect_ex = socket.socket.connect, socket.socket.connect_ex


def _check(sock, address):
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        host = address[0]
        try:
            ok = ipaddress.ip_address(host).is_loopback
        except ValueError:
            ok = host in ("localhost",)
        if not ok:
            raise PermissionError(f"[network guard] blocked non-local connection to {address!r}")


def _connect(self, address):
    _check(self, address)
    return _orig_connect(self, address)


def _connect_ex(self, address):
    _check(self, address)
    return _orig_connect_ex(self, address)


socket.socket.connect, socket.socket.connect_ex = _connect, _connect_ex
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY"):
    os.environ.pop(k, None)
os.environ.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(k, None)

ALPHA = 0.10
MAX_TOOL_CALLS = 30
MAX_LLM_CALLS = 45
CODE_TIMEOUT_S = 180
MAX_TOOL_OUT = 6000
MAX_TOKENS = 32768
FORM = ('{"test": "<one sentence describing the decisive test>", "p_value": <number>, "supported": <true or false>, '
        '"tested_as_original": "<yes, partly or no>", "outcome": "<column(s) used as the outcome>", '
        '"exposure_or_groups": "<column(s) or group definition used>", "population": "<which rows were included>", '
        '"covariates": ["<column>", ...], "direction": "<direction tested>", '
        '"changes": "<what differs from the original analysis and why, or none>"}')
SYSTEM = (
    "You are an expert data scientist re-testing a published claim from Alzheimer's disease imaging research in "
    "independent cohorts. You will receive the claim, information from the paper, and one data table already loaded as "
    "a pandas DataFrame named cohorts, together with a data dictionary. Use the python tool to test whether these data "
    "support the claim. Test the claim as the original study tested it, as closely as these data allow: the same outcome "
    "measure, exposure or group comparison, study population, adjustment and direction. If these data do not allow the "
    "original analysis, say so and report the closest defensible test. Use a significance level of 0.10.\n"
    "When you have finished, reply with ONLY a JSON object of the form\n" + FORM + "\n"
    "where \"supported\" is true only if your decisive test supports the claim at the 0.10 level, and "
    "\"tested_as_original\" says whether your decisive test is the original analysis (yes), a modified version of it "
    "(partly) or a different test (no).")
REMIND = "Reply with ONLY the JSON object " + FORM + "."
TOOL = {"type": "function", "function": {
    "name": "python",
    "description": ("Execute Python code in a persistent session and return everything printed to stdout/stderr. "
                    "Preloaded: numpy as np, pandas as pd, scipy.stats as stats, statsmodels.api as sm, "
                    "statsmodels.formula.api as smf, and the data table as a pandas DataFrame named cohorts. "
                    "Print the results you need to see."),
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to run"}},
                   "required": ["code"]}}}


def jdump(obj, path, mode="w"):
    with open(path, mode) as f:
        f.write(json.dumps(obj, default=str) + ("\n" if mode == "a" else ""))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_code(code, ns):
    buf = io.StringIO()
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CODE_TIMEOUT_S)
    ok = True
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(code, "<agent>", "exec"), ns)   # noqa: S102  (agent code, sandboxed process, loopback only)
    except _Timeout:
        ok = False
        buf.write(f"\n[execution stopped: time limit {CODE_TIMEOUT_S} s]")
    except BaseException as e:  # noqa: BLE001
        ok = False
        try:
            tb = "".join(traceback.format_exc().splitlines(keepends=True)[-8:])
        except BaseException:  # noqa: BLE001
            tb = f"{type(e).__name__}: {e}"
        buf.write("\n" + tb)
    finally:
        signal.alarm(0)
    out = buf.getvalue()
    if len(out) > MAX_TOOL_OUT:
        out = out[:MAX_TOOL_OUT // 2] + f"\n... [{len(out) - MAX_TOOL_OUT} characters omitted] ...\n" + out[-MAX_TOOL_OUT // 2:]
    return (out if out.strip() else "[no output]"), ok, time.time() - t0


def parse_final(text):
    """Last JSON object in the reply that has a 'supported' key."""
    if not text:
        return None
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(d, dict) and "supported" in d:
            return d
    return None


def load_unit(claim_id):
    for l in open(os.path.join(AP, "units/ap_units.jsonl")):
        u = json.loads(l)
        if u["claim_id"] == claim_id:
            return u
    raise KeyError(claim_id)


def load_table(cohorts):
    import pandas as pd
    frames = []
    for c in cohorts:
        f = next((os.path.join(d, f"{c}.csv") for d in DATA if os.path.exists(os.path.join(d, f"{c}.csv"))), None)
        if f is not None:
            frames.append(pd.read_csv(f, low_memory=False))
    D = pd.concat(frames, ignore_index=True).drop(columns=["person_code"])
    return D, sorted(D["cohort"].unique().tolist())


def dictionary():
    d = json.load(open(os.path.join(GRAMMAR, "fig3_columns.json")))
    cut = json.load(open(os.path.join(GRAMMAR, "amyloid_cutoffs.json")))
    return {"columns": [c for c in d["columns"] if c["name"] != "person_code"], "categorical": d["categorical"],
            "volume_note": d["volume_note"], "amyloid_positivity_cutoffs": cut.get("cutoffs", cut)}


def info_block(u, condition):
    s = f"Claim: {u['claim']}\n\nAbstract of the paper:\n{u['abstract']}"
    if condition == "B":
        s += f"\n\nMethods of the paper:\n{u['methods']}"
    elif condition == "C":
        s += f"\n\nRecord of the original analysis:\n{u['record_text']}"
    elif condition != "A":
        raise ValueError(condition)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = json.loads(ap.parse_args().job)
    logdir = job["logdir"]
    os.makedirs(logdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d%H%M%S")
    for f in ("llm_calls.jsonl", "code_exec.jsonl"):
        if os.path.exists(os.path.join(logdir, f)):
            os.replace(os.path.join(logdir, f), os.path.join(logdir, f"{f}.stale_{stamp}"))
    llm_log, code_log = (os.path.join(logdir, x) for x in ("llm_calls.jsonl", "code_exec.jsonl"))

    import numpy as np
    import pandas as pd
    import scipy.stats as stats
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from openai import OpenAI

    u = load_unit(job["claim_id"])
    D, cohorts = load_table(u["eligible_cohorts"])
    ns = {"np": np, "pd": pd, "stats": stats, "sm": sm, "smf": smf, "cohorts": D}
    user = (info_block(u, job["condition"]) + "\n\n"
            f"Data: one table, cohorts, with {len(D)} participants from the cohorts {', '.join(cohorts)} "
            "(the paper's own cohorts are excluded).\n"
            f"Data dictionary:\n{json.dumps(dictionary(), default=str)}")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    client = OpenAI(base_url=f"http://127.0.0.1:{job['port']}/v1", api_key="EMPTY", timeout=1800, max_retries=2)
    n_llm = n_tool = n_remind = 0
    parsed, final_text, err, finish = None, None, None, None
    t0 = time.time()
    try:
        while n_llm < MAX_LLM_CALLS:
            force_final = n_tool >= MAX_TOOL_CALLS or n_remind > 0
            n_llm += 1
            tc0 = time.time()
            resp = client.chat.completions.create(model=job["model"], messages=messages, tools=[TOOL],
                                                  tool_choice="none" if force_final else "auto", max_tokens=MAX_TOKENS)
            ch = resp.choices[0]
            msg = ch.message
            reasoning = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning")
            finish = ch.finish_reason
            jdump({"call": n_llm, "t_start": tc0, "t_end": time.time(), "n_messages": len(messages), "content": msg.content,
                   "reasoning": reasoning,
                   "tool_calls": [{"id": t.id, "name": t.function.name, "arguments": t.function.arguments} for t in (msg.tool_calls or [])],
                   "finish_reason": finish, "usage": resp.usage.model_dump() if resp.usage else None}, llm_log, "a")
            if msg.tool_calls and not force_final:
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [{"id": t.id, "type": "function", "function": {"name": t.function.name,
                                                                                               "arguments": t.function.arguments}}
                                                for t in msg.tool_calls]})
                for t in msg.tool_calls:
                    n_tool += 1
                    try:
                        code = json.loads(t.function.arguments).get("code") if t.function.name == "python" else None
                    except ValueError:
                        code = None
                    if not code:
                        out, ok, sec = "Error: call the python tool with a JSON argument {\"code\": \"...\"}.", False, 0.0
                    else:
                        out, ok, sec = run_code(code, ns)
                    jdump({"n": n_tool, "code": code, "ok": ok, "seconds": round(sec, 2), "output": out}, code_log, "a")
                    messages.append({"role": "tool", "tool_call_id": t.id, "content": out})
                if n_tool >= MAX_TOOL_CALLS:
                    messages.append({"role": "user", "content": "The tool budget is used up. " + REMIND})
                continue
            final_text = msg.content or ""
            parsed = parse_final(final_text)
            if parsed is not None:
                break
            if n_remind >= 2:
                err = "no parsable final JSON answer"
                break
            n_remind += 1
            messages.append({"role": "assistant", "content": final_text})
            messages.append({"role": "user", "content": REMIND})
        else:
            err = f"LLM call budget ({MAX_LLM_CALLS}) exhausted"
    except Exception as e:  # noqa: BLE001
        try:
            err = traceback.format_exc()[-3000:]
        except BaseException:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    supported = bool(parsed.get("supported") is True or str(parsed.get("supported")).lower() == "true") if parsed else False
    try:
        pv = float(parsed.get("p_value")) if parsed and parsed.get("p_value") is not None else None
    except (TypeError, ValueError):
        pv = None
    out = {**job, "arm": "AP", "cohorts": cohorts, "n_rows": int(len(D)),
           "settings": {"alpha": ALPHA, "max_tool_calls": MAX_TOOL_CALLS, "max_llm_calls": MAX_LLM_CALLS,
                        "code_timeout_s": CODE_TIMEOUT_S, "max_tokens": MAX_TOKENS},
           "res": supported, "p_value": pv, "res_p": bool(pv is not None and pv < ALPHA),
           "parsed": parsed, "final_text": final_text, "finish_reason": finish, "n_tool_calls": n_tool, "n_llm_calls": n_llm,
           "n_reminders": n_remind, "error": err, "elapsed_s": time.time() - t0}
    jdump(out, job["out_json"] + ".tmp")
    os.replace(job["out_json"] + ".tmp", job["out_json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
