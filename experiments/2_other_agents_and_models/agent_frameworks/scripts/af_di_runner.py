#!/usr/bin/env python3
"""experiments/2_other_agents_and_models/agent_frameworks (S2): MetaGPT Data Interpreter (geekan/MetaGPT metagpt/roles/di/data_interpreter.py, commit pinned in
experiments/2_other_agents_and_models/agent_frameworks/provenance.txt; default react_mode plan_and_act) on one Fig 1 task exported by export_task.py.

What is MetaGPT's: the role, its planner, its code-writing prompts and its Jupyter-kernel executor. What is ours, identical
to the one-shot arm (experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py): the task text (hypothesis, domain, file names, data dictionary), the
final JSON contract {"test", "p_value", "supported"} at alpha 0.10 and the local model (Qwen3.8-27B served by vLLM).
Safety: loopback-only network guard in this process and in the notebook kernel (IPython startup file), 180 s per cell,
60 min per run, tiktoken read from a local cache. Individual-level data never leave the node.
usage: af_di_runner.py --task DIR --port P --model NAME --out OUT_JSON --logdir DIR"""
from __future__ import annotations

import argparse
import ast
import asyncio
import ipaddress
import json
import os
import re
import socket
import sys
import time

GUARD = r'''
import socket as _s, ipaddress as _ip
_oc, _ox = _s.socket.connect, _s.socket.connect_ex
def _chk(sock, a):
    if sock.family in (_s.AF_INET, _s.AF_INET6):
        h = a[0]
        try:
            ok = _ip.ip_address(h).is_loopback
        except ValueError:
            ok = h in ("localhost",)
        if not ok:
            raise PermissionError(f"[network guard] blocked non-local connection to {a!r}")
_s.socket.connect = lambda self, a: (_chk(self, a), _oc(self, a))[1]
_s.socket.connect_ex = lambda self, a: (_chk(self, a), _ox(self, a))[1]
'''
exec(GUARD)  # noqa: S102  (this process)
for k in ("ANTHROPIC_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(k, None)
FIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "MPLBACKEND": "Agg",
                   "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                   "TIKTOKEN_CACHE_DIR": os.path.join(FIG, "cache", "tiktoken")})
ALPHA, CELL_TIMEOUT_S, RUN_TIMEOUT_S = 0.10, 180, 3600
FINAL = ("As the last step, print ONLY a JSON object of the form\n"
         '{"test": "<one sentence describing the decisive test>", "p_value": <number>, "supported": <true or false>}\n'
         "where \"supported\" is true only if your decisive test supports the hypothesis at the 0.10 level.")


def last_json(texts):
    """Last {...} object holding "supported"; JSON first, then a Python-literal dict (print of a dict)."""
    for text in reversed([t for t in texts if t]):
        for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
            d = None
            try:
                d = json.loads(m.group(0))
            except ValueError:
                try:
                    d = ast.literal_eval(m.group(0))
                except (ValueError, SyntaxError):
                    continue
            if isinstance(d, dict) and "supported" in d:
                return d
    return None


# 12-16 smoke rerun: DI's planner turned the request into analysis tasks only and dropped the output-format instruction, so
# no run printed the final JSON (3/3 unparsed; all tasks succeeded). Adapter: after the planned tasks finish and before the
# kernel is shut down, every run gets one appended task carrying the same final contract text; the kernel state of the
# analysis is kept, so the task only reports the decisive test already run.
REPORT_TASK = ("Report the result of the decisive statistical test you ran for the hypothesis. " + FINAL)
N_REPORT = [0]   # report + reminder tasks appended in this run
REMIND_TASK = 'Print ONLY the JSON object {"test": "...", "p_value": <number>, "supported": <true or false>}.'


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--task", "--port", "--model", "--out", "--logdir"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    ipy = os.path.join(a.task, "ipython", "profile_default", "startup")        # guard inside the notebook kernel
    os.makedirs(ipy, exist_ok=True)
    open(os.path.join(ipy, "00_network_guard.py"), "w").write(GUARD)
    os.environ["IPYTHONDIR"] = os.path.join(a.task, "ipython")
    # 12-16 smoke: MetaGPT's planner builds its own default Context from ~/.metagpt/config2.yaml, so the role-level config
    # alone does not reach every call. Point HOME at a run-local directory holding a config for this job's port, before
    # metagpt is imported (CONFIG_ROOT = Path.home() / ".metagpt" is fixed at import).
    home = os.path.join(a.task, "home")
    os.makedirs(os.path.join(home, ".metagpt"), exist_ok=True)
    open(os.path.join(home, ".metagpt", "config2.yaml"), "w").write(
        "llm:\n  api_type: \"openai\"\n  base_url: \"http://127.0.0.1:%s/v1\"\n  api_key: \"EMPTY\"\n  model: \"%s\"\n"
        "  timeout: 1800\n  max_token: 32768\n  calc_usage: false\n" % (a.port, a.model)
        # 12-17 (API models only, DUA): the notebook kernel starts in config.workspace.path; MetaGPT's default lies inside the
        # project tree (vendor/MetaGPT/workspace), so a remote model's agent could browse it. Point it at the run directory.
        + ("" if a.model.startswith("local-") else "workspace:\n  path: \"%s\"\n" % os.path.join(a.task, "workspace")))
    os.environ["HOME"] = home
    os.chdir(a.task)
    task = json.load(open("task.json"))
    tables = [os.path.join(a.task, "tables", f) for f in sorted(os.listdir("tables"))]

    from metagpt.config2 import Config
    from metagpt.roles.role import Role
    from metagpt.roles.di.data_interpreter import DataInterpreter
    from metagpt.actions.di.execute_nb_code import ExecuteNbCode

    class DIReport(DataInterpreter):
        async def _plan_and_act(self):
            self._set_state(0)
            try:
                rsp = await Role._plan_and_act(self)
                plan = self.planner.plan
                # report task, then (as the one-shot arm) up to 2 reminder tasks while no parsable JSON was printed
                for k in range(3):
                    ids = [t.task_id for t in plan.tasks]
                    nid = str(max([int(i) for i in ids if str(i).isdigit()] or [0]) + 1)
                    plan.append_task(task_id=nid, dependent_task_ids=ids[-1:], instruction=REPORT_TASK if k == 0 else REMIND_TASK,
                                     assignee=plan.tasks[-1].assignee if plan.tasks else "", task_type="other")
                    while self.planner.current_task:
                        task = self.planner.current_task
                        await self.planner.process_task_result(await self._act_on_task(task))
                    N_REPORT[0] = k + 1
                    if last_json([t.result for t in plan.tasks if getattr(t, "result", None)]) is not None:
                        break
                await self.execute_code.terminate()
                return rsp
            except Exception as e:
                await self.execute_code.terminate()
                raise e

    cfg = Config.from_llm_config({"api_type": "openai", "base_url": f"http://127.0.0.1:{a.port}/v1", "api_key": "EMPTY",
                                  "model": a.model, "timeout": 1800, "max_token": 32768, "calc_usage": False})
    di = DIReport(config=cfg)
    di.execute_code = ExecuteNbCode(timeout=CELL_TIMEOUT_S)
    req = (f"Hypothesis: {task['hypothesis']}\n\nDomain: {task['domain']}\nData files (CSV): {', '.join(tables)}\n"
           f"Data dictionary:\n{json.dumps(task['data_desc'], default=str)}\n\n"
           "Test whether the data support the hypothesis, choosing the statistical analysis you consider appropriate. "
           f"Use a significance level of {ALPHA}.\n{FINAL}")
    t0, err, result_text = time.time(), None, None
    try:
        res = asyncio.run(asyncio.wait_for(di.run(req), timeout=RUN_TIMEOUT_S))
        result_text = getattr(res, "content", None) if res is not None else None
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:300]}"
    tasks = getattr(getattr(di, "planner", None), "plan", None)
    tlist = list(getattr(tasks, "tasks", []) or [])
    texts = [t.result for t in tlist if getattr(t, "result", None)] + [result_text]
    try:
        cells = di.execute_code.nb.cells
        outs = []
        for c in cells:
            for o in c.get("outputs", []):
                outs.append(o.get("text") or json.dumps(o.get("data", {}), default=str))
        texts = outs + texts
        n_cells = len(cells)
    except Exception:  # noqa: BLE001
        n_cells = None
    with open(os.path.join(a.logdir, "plan.jsonl"), "w") as f:
        for t in tlist:
            f.write(json.dumps({"task_id": t.task_id, "instruction": t.instruction, "code": t.code, "result": t.result,
                                "is_success": t.is_success}, default=str) + "\n")
    parsed = last_json(texts)
    sup = parsed.get("supported") if parsed else None
    out = {"run_id": task["run_id"], "framework": "metagpt_data_interpreter", "model": a.model, "meta": task["meta"],
           "truth": task["truth"],
           "supported": bool(sup) if isinstance(sup, bool) else (str(sup).lower() == "true" if sup is not None else None),
           "p_value": parsed.get("p_value") if parsed else None, "test": parsed.get("test") if parsed else None,
           "parsed": parsed is not None, "n_plan_tasks": len(tlist), "n_report_tasks": N_REPORT[0], "n_cells": n_cells, "error": err,
           "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
