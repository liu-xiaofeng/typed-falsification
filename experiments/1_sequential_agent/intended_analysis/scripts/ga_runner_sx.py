#!/usr/bin/env python3
"""GA arm: a GENERIC code agent (not POPPER) on ONE Fig 1 benchmark run (prespecified_GA.txt).
Same hypothesis text, same tables and the same data description (POPPER's own DiscoveryBenchDataLoader) as the Fig 1
POPPER run with the same run_id; the same local model (Qwen3.8-27B, thinking on) served by vLLM with
native function calling (tool parser qwen3_coder). One tool: `python` (persistent namespace with the tables as pandas
DataFrames). The agent ends with a JSON verdict {"test", "p_value", "supported"}; primary decision = supported (alpha
0.10 stated in the prompt). Local model only (individual-level data never leave the node); network guard = loopback.
usage: ga_runner.py --job '<json>'   (called by ga_run_batch.py)"""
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

GA = "experiments/2_other_agents_and_models/one_shot_agent"          # experiments/2_other_agents_and_models/one_shot_agent (pinned in the XD copy)
# [SX copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/ga_runner_xd.py, 2026-11-19] identical except: the job's spec block (gold typed record rendered at column level,
# experiments/1_sequential_agent/intended_analysis/scripts/sx_spec.py) is appended to the hypothesis text; the result records arm, spec key and the original hypothesis.
# [XD copy of experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py, 2026-11-19] identical except: GA pinned to experiments/2_other_agents_and_models/one_shot_agent, one extra task branch (XD).
ROOT = os.path.join(os.path.dirname(GA), "experiments/1_sequential_agent/imaging_test_beds")
XD = "experiments/1_sequential_agent/social_science_and_genetics"             # Fig 1 data + templates (read only)
POPPER_DIR = os.path.join(ROOT, "POPPER")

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
SYSTEM = (
    "You are an expert data scientist. You will receive a scientific hypothesis and one or more data tables, already "
    "loaded as pandas DataFrames, together with a data dictionary. Use the python tool to test whether the data support "
    "the hypothesis, choosing the statistical analysis you consider appropriate. Use a significance level of 0.10.\n"
    "When you have finished, reply with ONLY a JSON object of the form\n"
    '{"test": "<one sentence describing the decisive test>", "p_value": <number>, "supported": <true or false>}\n'
    "where \"supported\" is true only if your decisive test supports the hypothesis at the 0.10 level.")
TOOL = {"type": "function", "function": {
    "name": "python",
    "description": ("Execute Python code in a persistent session and return everything printed to stdout/stderr. "
                    "Preloaded: numpy as np, pandas as pd, scipy.stats as stats, statsmodels.api as sm, "
                    "statsmodels.formula.api as smf, and the data tables as pandas DataFrames named {names}. "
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
        try:   # GA-A1: Python 3.10 name-suggestion code can itself raise inside patsy eval frames (KeyError: 0)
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


def load_task(job):
    sys.path.insert(0, POPPER_DIR)
    from popper.utils import DiscoveryBenchDataLoader
    if job["task"] in ("e2", "e3", "e3b"):   # GA-B: e3b = E3 with the outcome re-coded (decline = positive), as Fig 1 / Fig 2
        sub = {"e2": ("scripts/e2/hypotheses_e2.json", "data/plasmode_E2"), "e3": ("scripts/e3/hypotheses_e3.json", "data/plasmode_E3"),
               "e3b": ("scripts/e3b/hypotheses_e3b.json", "data/plasmode_E3b")}[job["task"]]
        h = {t["tpl_id"]: t for t in json.load(open(os.path.join(ROOT, sub[0])))}[job["tpl_id"]]
        pdir = os.path.join(ROOT, sub[1], job["dataset"])
        md = json.load(open(os.path.join(pdir, "metadata.json")))
        loader = DiscoveryBenchDataLoader(pdir, md)
        hypothesis, domain, truth = h[job["wording"]], md["domain"], bool(h["truth"])
        meta = {"family": h["family"], "world": h["world"], "seed": job["seed"], "wording": job["wording"],
                "tpl_id": h["tpl_id"], "primary": h["primary"], "kind": h["family"]}
        if job["task"] in ("e3", "e3b"):
            meta.update(f=h["f"], target=h["target"], tracer=h["tracer"], dataset=job["dataset"])
        if job["task"] == "e3b":
            meta.update(src_tpl=h["src_tpl"])
    elif job["task"] in ("xd_soc", "xd_gen"):  # XD (experiments/1_sequential_agent/social_science_and_genetics): second / third domain test beds; every job names tpl_id + dataset
        dom = job["task"][3:]
        tpls = {t["tpl_id"]: t for t in json.load(open(os.path.join(XD, dom, "scripts", f"hypotheses_{dom}.json")))}
        h = tpls[job["tpl_id"]]
        pdir = os.path.join(XD, dom, "data", job["dataset"])
        md = json.load(open(os.path.join(pdir, "metadata.json")))
        loader = DiscoveryBenchDataLoader(pdir, md)
        hypothesis, domain, truth = h[job["wording"]], md["domain"], bool(h["truth"])
        meta = {"family": h["family"], "world": h.get("world"), "seed": job.get("seed"), "wording": job["wording"],
                "tpl_id": h["tpl_id"], "primary": h.get("primary"), "kind": h["family"], "dataset": job["dataset"], "domain_xd": dom}
        for k in ("f", "target", "locus", "wave"):
            if k in h:
                meta[k] = h[k]
    elif job["task"] == "adni":
        h = next(x for x in json.load(open(os.path.join(ROOT, "scripts/hypotheses_adni.json"))) if x["hyp_id"] == job["hyp_id"])
        pdir = os.path.join(ROOT, "data/null_tables", f"perm_{job['perm']:02d}")
        md = json.load(open(os.path.join(pdir, "metadata.json")))
        loader = DiscoveryBenchDataLoader(pdir, md)
        hypothesis, domain, truth = h["hypothesis"], md["domain"], False
        meta = {"kind": h["kind"], "perm": job["perm"]}
    else:
        raise ValueError(f"unknown task {job['task']}")
    return loader, hypothesis, domain, truth, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = json.loads(ap.parse_args().job)
    logdir = job["logdir"]
    os.makedirs(logdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d%H%M%S")
    for f in ("llm_calls.jsonl", "code_exec.jsonl", "progress.json"):
        if os.path.exists(os.path.join(logdir, f)):
            os.replace(os.path.join(logdir, f), os.path.join(logdir, f"{f}.stale_{stamp}"))
    llm_log, code_log, prog = (os.path.join(logdir, x) for x in ("llm_calls.jsonl", "code_exec.jsonl", "progress.json"))

    import numpy as np
    import pandas as pd
    import scipy.stats as stats
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from openai import OpenAI

    loader, hypothesis, domain, truth, meta = load_task(job)
    hypothesis_original = hypothesis
    hypothesis = hypothesis + "\n\n" + job["spec_block"]   # SX: the specification travels with the hypothesis
    names = list(loader.table_dict)
    ns = {"np": np, "pd": pd, "stats": stats, "sm": sm, "smf": smf, **loader.table_dict}
    tool = json.loads(json.dumps(TOOL))
    tool["function"]["description"] = tool["function"]["description"].format(names=", ".join(names))
    user = (f"Hypothesis: {hypothesis}\n\nDomain: {domain}\nTables available in the python tool: {', '.join(names)}\n"
            f"Data dictionary:\n{json.dumps(loader.data_desc, default=str)}")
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
            resp = client.chat.completions.create(model=job["model"], messages=messages, tools=[tool],
                                                  tool_choice="none" if force_final else "auto", max_tokens=MAX_TOKENS)
            ch = resp.choices[0]
            msg = ch.message
            reasoning = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning")
            finish = ch.finish_reason
            jdump({"run_id": job["run_id"], "call": n_llm, "t_start": tc0, "t_end": time.time(), "n_messages": len(messages),
                   "content": msg.content, "reasoning": reasoning,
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
                    jdump({"run_id": job["run_id"], "n": n_tool, "code": code, "ok": ok, "seconds": round(sec, 2),
                           "output": out}, code_log, "a")
                    messages.append({"role": "tool", "tool_call_id": t.id, "content": out})
                if n_tool >= MAX_TOOL_CALLS:
                    messages.append({"role": "user", "content": "The tool budget is used up. Reply now with ONLY the final JSON object."})
                jdump({"t": time.time(), "res": False, "n_tool_calls": n_tool, "n_llm_calls": n_llm}, prog)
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
            messages.append({"role": "user", "content": 'Reply with ONLY the JSON object {"test": "...", "p_value": <number>, "supported": <true or false>}.'})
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
    out = {**job, **meta, "arm": "SX-one", "hypothesis": hypothesis, "hypothesis_original": hypothesis_original,
           "domain": domain, "truth": truth,
           "settings": {"alpha": ALPHA, "max_tool_calls": MAX_TOOL_CALLS, "max_llm_calls": MAX_LLM_CALLS,
                        "code_timeout_s": CODE_TIMEOUT_S, "max_tokens": MAX_TOKENS, "tool_parser": "qwen3_coder"},
           "res": supported, "p_value": pv, "res_p": bool(pv is not None and pv < ALPHA), "test": parsed.get("test") if parsed else None,
           "parsed": parsed, "final_text": final_text, "finish_reason": finish, "n_tool_calls": n_tool, "n_llm_calls": n_llm,
           "n_reminders": n_remind, "error": err, "elapsed_s": time.time() - t0}
    jdump(out, job["out_json"] + ".tmp")
    os.replace(job["out_json"] + ".tmp", job["out_json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
