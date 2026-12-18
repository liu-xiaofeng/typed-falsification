#!/usr/bin/env python3
"""Run ORIGINAL POPPER (snap-stanford/POPPER @ 5961186, minimal local-LLM patch) on ONE hypothesis.

Instrumentation added here (not in POPPER itself):
  * network guard: every non-loopback socket connection is refused in this process and its children
    (DUA: data and prompts never leave the server; there is no commercial API key in the environment);
  * every LLM call (request + response, incl. reasoning text) -> <logdir>/llm_calls.jsonl;
  * every code snippet executed by the ReAct executor (input + output) -> <logdir>/code_exec.jsonl;
  * progress snapshots of the sequential test -> <logdir>/progress.json (so a timed-out run still has its state).

usage: popper_runner.py --job '<json>'   job keys: run_id, task (discoverybench|adni), hyp_id, perm, relevance,
                                          out_json, logdir, [port, model, num_tests, db_index]
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import sys
import threading
import time
import traceback

# [XD copy of experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py, 2026-11-19] identical except: ROOT pinned to experiments/1_sequential_agent/imaging_test_beds
# (POPPER code, Fig 1 data) and one extra task branch for the XD test beds (experiments/1_sequential_agent/social_science_and_genetics/<dom>/...).
# [NH-AUDIT copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py, 2026-11-19] identical except: one extra task branch 'nh_audit'
# (job keys pdir = per-paper data directory written by nh_popper_prep.py, hypothesis = claim text + context line,
# paper_id) and a --dry flag (loads the data and hypothesis, prints the table shape, exits before any LLM call).
ROOT = "experiments/1_sequential_agent/imaging_test_beds"
XD = "experiments/1_sequential_agent/social_science_and_genetics"
POPPER_DIR = os.path.join(ROOT, "POPPER")
DB_PATH = os.path.join(ROOT, "popper_bench_data/benchmark/discoverybench")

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
os.environ.update({"LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false", "ANONYMIZED_TELEMETRY": "False",
                   "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(k, None)


def jdump(obj, path, mode="w"):
    with open(path, mode) as f:
        f.write(json.dumps(obj, default=str) + ("\n" if mode == "a" else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    job = json.loads(args.job)
    port = int(job.get("port", 8000))
    model = job.get("model", "local-qwen3.8-27b")
    os.environ["OPENAI_API_KEY"] = "EMPTY"  # dummy; ChatOpenAI insists on a key; the client is local
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    logdir = job["logdir"]
    os.makedirs(logdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for f in ("llm_calls.jsonl", "code_exec.jsonl", "subtests.jsonl", "progress.json"):  # restarted run: keep old logs aside
        if os.path.exists(os.path.join(logdir, f)):
            os.replace(os.path.join(logdir, f), os.path.join(logdir, f"{f}.stale_{stamp}"))
    llm_log, code_log = os.path.join(logdir, "llm_calls.jsonl"), os.path.join(logdir, "code_exec.jsonl")
    sys.path.insert(0, POPPER_DIR)

    # ---- LLM call logging (wraps the OpenAI client used by POPPER's CustomChatModel)
    from openai.resources.chat import completions as _cc
    _orig_create = _cc.Completions.create
    counter = {"n": 0}

    def _logged_create(self, *a, **kw):
        base = str(getattr(self._client, "base_url", ""))
        assert base.startswith(("http://127.0.0.1", "http://localhost")), f"non-local LLM endpoint {base}"
        counter["n"] += 1
        rec = {"run_id": job["run_id"], "call": counter["n"], "t_start": time.time(), "base_url": base,
               "request": kw}
        try:
            resp = _orig_create(self, *a, **kw)
        except Exception as e:  # noqa: BLE001
            rec.update(error=repr(e), t_end=time.time())
            jdump(rec, llm_log, "a")
            raise
        if kw.get("stream"):
            return _LoggedStream(resp, rec)
        rec.update(t_end=time.time(), response=resp.model_dump() if hasattr(resp, "model_dump") else str(resp))
        jdump(rec, llm_log, "a")
        return resp

    class _LoggedStream:
        """Pass-through wrapper of an openai Stream that records the assembled content / reasoning when exhausted."""

        def __init__(self, stream, rec):
            self._s, self._rec = stream, rec
            self._content, self._reasoning, self._finish, self._stop_reason, self._done = [], [], None, None, False

        def __iter__(self):
            for ch in self._s:
                if ch.choices:
                    c = ch.choices[0]
                    d = c.delta
                    self._content.append(d.content or "")
                    r = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)
                    if r is None and getattr(d, "model_extra", None):
                        r = d.model_extra.get("reasoning_content") or d.model_extra.get("reasoning")
                    self._reasoning.append(r or "")
                    self._finish = c.finish_reason or self._finish
                    sr = getattr(c, "stop_reason", None) or (getattr(c, "model_extra", None) or {}).get("stop_reason")
                    self._stop_reason = sr if sr is not None else self._stop_reason
                yield ch
            self._flush()

        def _flush(self):
            if not self._done:
                self._done = True
                self._rec.update(t_end=time.time(), streamed=True, response={"choices": [{"message": {
                    "content": "".join(self._content), "reasoning_content": "".join(self._reasoning)},
                    "finish_reason": self._finish, "stop_reason": self._stop_reason}]})
                jdump(self._rec, llm_log, "a")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._flush()
            return self._s.__exit__(*exc) if hasattr(self._s, "__exit__") else False

        def close(self):
            self._flush()
            if hasattr(self._s, "close"):
                self._s.close()

        def __getattr__(self, name):
            return getattr(self._s, name)

    _cc.Completions.create = _logged_create

    # ---- executed-code logging (POPPER ReAct executor tool)
    from popper import react_utils
    _orig_run = react_utils.CustomPythonAstREPLTool._run

    def _logged_run(self, query, run_manager=None):
        t0 = time.time()
        out = _orig_run(self, query, run_manager)
        jdump({"run_id": job["run_id"], "t_start": t0, "t_end": time.time(), "code": query, "output": str(out)[:50000]},
              code_log, "a")
        return out

    react_utils.CustomPythonAstREPLTool._run = _logged_run

    from popper import agent as popper_agent
    from popper.agent import SequentialFalsificationTest
    from popper.utils import DiscoveryBenchDataLoader

    # ---- one record per falsification-test implementation attempt (lets code snippets be attributed to sub-tests)
    seg_log = os.path.join(logdir, "subtests.jsonl")
    _orig_go = popper_agent.falsification_test_react_agent.go
    seg_counter = {"n": 0}

    def _logged_go(self, question, log=None):
        seg_counter["n"] += 1
        t0 = time.time()
        out = _orig_go(self, question, log)
        jdump({"run_id": job["run_id"], "attempt": seg_counter["n"], "t_start": t0, "t_end": time.time(),
               "proposal": question, "status": out.get("status"), "p_val": out.get("p_val"),
               "captured_output": out.get("captured_output")}, seg_log, "a")
        return out

    popper_agent.falsification_test_react_agent.go = _logged_go

    # ---- data + hypothesis
    if job["task"] == "discoverybench":
        import random
        from popper.benchmark import discovery_bench_hypothesis
        bm = discovery_bench_hypothesis(num_samples=10 ** 9, path=DB_PATH)  # no truncation, POPPER's own loaders
        ex = bm.examples[job["db_index"]]
        loader, hypothesis, domain, truth = ex["data_loader"], ex["prompt"], ex["domain"], ex["answer"]
        meta = {k: ex[k] for k in ("task", "metadataid", "query_id")}
    elif job["task"] in ("e2", "e3", "e3b"):  # E2 plasmode structured nulls / E3 image spike-ins (E3b: outcome polarity flipped)
        sub = {"e2": ("scripts/e2/hypotheses_e2.json", "data/plasmode_E2"), "e3": ("scripts/e3/hypotheses_e3.json", "data/plasmode_E3"),
               "e3b": ("scripts/e3b/hypotheses_e3b.json", "data/plasmode_E3b")}[job["task"]]
        tpls = {t["tpl_id"]: t for t in json.load(open(os.path.join(ROOT, sub[0])))}
        h = tpls[job["tpl_id"]]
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
    elif job["task"] == "nh_audit":  # NH-AUDIT: one published NHANES claim on its own analysis table (experiments/1_sequential_agent/health_survey/audit)
        pdir = job["pdir"]
        md = json.load(open(os.path.join(pdir, "metadata.json")))
        loader = DiscoveryBenchDataLoader(pdir, md)
        hypothesis, domain, truth = job["hypothesis"], md["domain"], None
        meta = {"paper_id": job["paper_id"], "kind": "nh_audit"}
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
    else:
        hyps = json.load(open(os.path.join(ROOT, "scripts/hypotheses_adni.json")))
        h = next(x for x in hyps if x["hyp_id"] == job["hyp_id"])
        pdir = os.path.join(ROOT, "data/null_tables", f"perm_{job['perm']:02d}")
        md = json.load(open(os.path.join(pdir, "metadata.json")))
        loader = DiscoveryBenchDataLoader(pdir, md)
        hypothesis, domain, truth = h["hypothesis"], md["domain"], False
        meta = {"kind": h["kind"], "perm": job["perm"]}

    if args.dry:
        tabs = {k: v.shape for k, v in loader.table_dict.items()} if hasattr(loader, "table_dict") else "n/a"
        print("DRY", job["run_id"], "tables", tabs, "| hypothesis chars", len(hypothesis), "| domain", domain)
        return 0
    agent = SequentialFalsificationTest(llm=model, is_local=True, port=port, api_key="EMPTY")
    nt = int(job.get("num_tests", 5))
    # settings of POPPER's benchmark_scripts/run_discovery_bench.py (--e_value --react [--relevance_checker])
    agent.configure(data=loader, alpha=0.1, beta=0.1, aggregate_test="E-value", max_num_of_tests=nt, max_retry=5,
                    time_limit=2, domain=domain, relevance_checker=bool(job["relevance"]), use_react_agent=True,
                    max_failed_tests=nt)

    prog_path = os.path.join(logdir, "progress.json")
    stop = threading.Event()

    def snapshot():
        try:
            jdump({"t": time.time(), "res": bool(agent.res), "res_stat": agent.res_stat,
                   "p_values": list(agent.tracked_stat), "num_of_tests": agent.num_of_tests,
                   "n_failed": len(agent.test_proposal_agent.failed_tests), "n_llm_calls": counter["n"]}, prog_path)
        except Exception:  # noqa: BLE001
            pass

    def poll():
        while not stop.wait(20):
            snapshot()

    threading.Thread(target=poll, daemon=True).start()
    t0 = time.time()
    err, last, parsed = None, None, None
    try:
        log, last, parsed = agent.go(hypothesis)
    except Exception:  # noqa: BLE001
        err = traceback.format_exc()
    stop.set()
    snapshot()
    out = {**job, **meta, "hypothesis": hypothesis, "domain": domain, "truth": truth, "model": model,
           "settings": {"alpha": 0.1, "aggregate_test": "E-value", "kappa": 0.5, "max_num_of_tests": nt,
                        "max_retry": 5, "max_failed_tests": nt, "use_react_agent": True,
                        "relevance_checker": bool(job["relevance"])},
           "res": bool(agent.res), "res_stat": agent.res_stat, "p_values": list(agent.tracked_stat),
           "tests": list(agent.tracked_tests), "failed_tests": list(agent.test_proposal_agent.failed_tests),
           "num_of_tests": agent.num_of_tests, "parsed_result": parsed, "last_message": last,
           "popper_log": agent.log, "error": err, "elapsed_s": time.time() - t0, "n_llm_calls": counter["n"]}
    jdump(out, job["out_json"] + ".tmp")
    os.replace(job["out_json"] + ".tmp", job["out_json"])
    print("RESULT", job["run_id"], "res", out["res"], "E", out["res_stat"], "p", out["p_values"], "err", bool(err))
    return 0


if __name__ == "__main__":
    sys.exit(main())
