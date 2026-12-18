#!/usr/bin/env python3
"""experiments/2_other_agents_and_models/agent_frameworks (S2): BioDSA ReAct agent (RyanWangZf/BioDSA legacy/biodsa/agents/react_agent.py, commit pinned in
experiments/2_other_agents_and_models/agent_frameworks/provenance.txt) on one Fig 1 task exported by export_task.py.

What is BioDSA's: the agent class, its system prompt, its LangGraph loop (agent -> code_execution tool -> agent) and its
step limit (recursion_limit 20). What is ours, identical to the one-shot arm (experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py): the user turn
(hypothesis, domain, table names, data dictionary), the final JSON contract {"test", "p_value", "supported"} at
alpha 0.10, the local model (Qwen3.8-27B served by vLLM, thinking on) and max tokens 32768 (BioDSA's default of 5,000
truncates thinking models). No Docker: BioDSA's documented fallback executes code in-process; we add a 180 s time limit
per execution and a loopback-only network guard. Individual-level data never leave the node.
usage: af_biodsa_runner.py --task DIR --port P --model NAME --out OUT_JSON --logdir DIR"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import signal
import socket
import sys
import time

# ----------------------------------------------------------------------------- network guard (as in ga_runner)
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


socket.socket.connect = lambda self, a: (_check(self, a), _orig_connect(self, a))[1]
socket.socket.connect_ex = lambda self, a: (_check(self, a), _orig_connect_ex(self, a))[1]
for k in ("ANTHROPIC_API_KEY", "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY", "GOOGLE_API_KEY", "HTTP_PROXY", "HTTPS_PROXY",
          "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(k, None)
os.environ.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "LANGCHAIN_TRACING_V2": "false",
                   "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "MPLBACKEND": "Agg"})

FIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(FIG, "cache", "tiktoken")   # 12-16 smoke: tiktoken must not download
sys.path.insert(0, os.path.join(FIG, "vendor", "BioDSA", "legacy"))
ALPHA, CODE_TIMEOUT_S, MAX_TOKENS, RECURSION = 0.10, 180, 32768, 20
FINAL = ("When you have finished, reply with ONLY a JSON object of the form\n"
         '{"test": "<one sentence describing the decisive test>", "p_value": <number>, "supported": <true or false>}\n'
         "where \"supported\" is true only if your decisive test supports the hypothesis at the 0.10 level.")
REMIND = 'Reply with ONLY the JSON object {"test": "...", "p_value": <number>, "supported": <true or false>}.'


class _Timeout(Exception):
    pass


def parse_final(text):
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


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--task", "--port", "--model", "--out", "--logdir"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    os.environ["OPENAI_BASE_URL"] = os.environ["OPENAI_API_BASE"] = f"http://127.0.0.1:{a.port}/v1"
    os.environ["OPENAI_API_KEY"] = "EMPTY"
    task = json.load(open(os.path.join(a.task, "task.json")))
    tables = [os.path.join(a.task, "tables", f) for f in sorted(os.listdir(os.path.join(a.task, "tables")))]

    import biodsa.tool_wrappers.utils as U   # time limit for BioDSA's in-process REPL (its Docker path has one)
    _repl = U.run_python_repl

    def _alarm(signum, frame):
        raise _Timeout()

    def run_python_repl_limited(command):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(CODE_TIMEOUT_S)
        try:
            return _repl(command)
        except _Timeout:
            return f"Error: execution stopped at the time limit of {CODE_TIMEOUT_S} s"
        finally:
            signal.alarm(0)

    U.run_python_repl = run_python_repl_limited
    import biodsa.tool_wrappers.code_exec_tool as CT
    CT.run_python_repl = run_python_repl_limited
    from biodsa.agents.react_agent import ReactAgent

    agent = ReactAgent(model_name=a.model, api_type="openai", api_key="EMPTY", endpoint=None)
    agent.registered_datasets = list(tables)
    user = (f"Hypothesis: {task['hypothesis']}\n\nDomain: {task['domain']}\nData files: {', '.join(tables)}\n"
            f"Data dictionary:\n{json.dumps(task['data_desc'], default=str)}\n\n"
            "Test whether the data support the hypothesis, choosing the statistical analysis you consider appropriate. "
            f"Use a significance level of {ALPHA}.\n{FINAL}")
    t0, err, final, n_tool, n_ai, n_remind = time.time(), None, None, 0, 0, 0
    try:
        chunks = []
        for _mode, chunk in agent.agent_graph.stream({"messages": [("user", user)]}, stream_mode=["values"],
                                                     config={"configurable": {"model_kwargs": {"max_completion_tokens": MAX_TOKENS}},
                                                             "recursion_limit": RECURSION}):
            chunks.append(chunk)
        msgs = chunks[-1]["messages"]
        final = msgs[-1].content if msgs else None
        # as the one-shot arm (experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py): up to 2 reminders when the final answer holds no parsable JSON
        while msgs and n_remind < 2 and parse_final(final if isinstance(final, str) else json.dumps(final, default=str)) is None:
            n_remind += 1
            chunks = []
            for _mode, chunk in agent.agent_graph.stream({"messages": list(msgs) + [("user", REMIND)]}, stream_mode=["values"],
                                                         config={"configurable": {"model_kwargs": {"max_completion_tokens": MAX_TOKENS}},
                                                                 "recursion_limit": RECURSION}):
                chunks.append(chunk)
            msgs = chunks[-1]["messages"]
            final = msgs[-1].content if msgs else None
        n_tool = sum(1 for m in msgs if getattr(m, "type", "") == "tool")
        n_ai = sum(1 for m in msgs if getattr(m, "type", "") == "ai")
        with open(os.path.join(a.logdir, "messages.jsonl"), "w") as f:
            for m in msgs:
                f.write(json.dumps({"type": getattr(m, "type", ""), "content": getattr(m, "content", ""),
                                    "tool_calls": getattr(m, "tool_calls", None)}, default=str) + "\n")
    except Exception as e:  # noqa: BLE001  (e.g. recursion limit reached: counted as no verdict)
        err = f"{type(e).__name__}: {str(e)[:300]}"
    parsed = parse_final(final if isinstance(final, str) else json.dumps(final, default=str) if final else None)
    sup = parsed.get("supported") if parsed else None
    out = {"run_id": task["run_id"], "framework": "biodsa_react", "model": a.model, "meta": task["meta"], "truth": task["truth"],
           "supported": bool(sup) if isinstance(sup, bool) else (str(sup).lower() == "true" if sup is not None else None),
           "p_value": parsed.get("p_value") if parsed else None, "test": parsed.get("test") if parsed else None,
           "parsed": parsed is not None, "n_tool_calls": n_tool, "n_llm_turns": n_ai, "n_reminders": n_remind, "error": err,
           "seconds": round(time.time() - t0, 1), "final_text_chars": len(final) if isinstance(final, str) else None}
    json.dump(out, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
