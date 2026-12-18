#!/usr/bin/env python3
"""FR arm: Fisher-R1 (an open-weight agent trained for hypothesis testing) on ONE test-bed run (prespecified_FR.txt).

The agent loop is Fisher-R1's released P-Bench harness (github.com/jmu27/FisherR1 @ 968dd38, evaluation/run_benchmark.py,
vendored unmodified in scripts/vendor/): its system prompt, its persistent R session, its prompt rendering (the model's
chat template with the run_r_code tool schema, completions API, stop strings </code> and </answer>), its sampling settings
(temperature 0.3, top-p 0.9, <= 20 turns, <= 4,096 new tokens per turn) and its final-answer parser are imported from that
file and used as they are. What this file adds: the task (a claim from our test beds instead of a P-Bench task), a seed,
a context-length guard, the logging, retries for infrastructure failures, and ONE extra question asked after the agent's
final answer (decision rule D-judge).

Task text (P-Bench question format: Research Question / Hypothesis / STUDY DESIGN / VARIABLE GLOSSARY):
  arm C  the claim sentence exactly as in the Fig 1 / XD run with the same run_id; H0 "The claim does not hold." /
         H1 "The claim holds."; the data dictionary (column name: description) WITHOUT role tags.
  arm S  the same, with the run's analysis specification (experiments/1_sequential_agent/intended_analysis spec block, the correct typed record rendered as seven
         lines; identical to the block of the SX arms) appended to the claim.
Local model only; python talks to loopback only; R runs without any network (scripts/bin/R). The run's table is copied to
node-local scratch and that copy is given to R, so agent-written code cannot touch the source table.
usage: fr_runner.py --job '<json>'   (called by fr_run_batch.py)"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
FR = os.path.dirname(HERE)
P3 = os.path.dirname(os.path.dirname(os.path.dirname(FR)))
G2 = os.path.join(P3, "experiments/1_sequential_agent/imaging_test_beds")       # AD test beds (read only)
XD = os.path.join(P3, "experiments/1_sequential_agent/social_science_and_genetics")                  # second / third field test beds (read only)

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
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(k, None)
for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(k, None)
os.environ.update({"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                   "PATH": os.path.join(HERE, "bin") + os.pathsep + os.environ.get("PATH", "")})   # `R` = scripts/bin/R

sys.path.insert(0, os.path.join(HERE, "vendor"))
import fisher_run_benchmark as fisher  # noqa: E402  (unmodified harness; stdlib imports only at module level)

# ----------------------------------------------------------------------------- settings (Fisher-R1 run_pbench.sh defaults)
MAX_TURNS, MAX_NEW_TOKENS, TEMPERATURE, TOP_P = 20, 4096, 0.3, 0.9
STOP = ["</code>", "</answer>"]
CONTEXT, CONTEXT_MARGIN, MIN_NEW = 32768, 16, 256      # model limit (config max_position_embeddings)
MAX_ATTEMPTS = 3                                       # a void attempt (infrastructure) is re-run, as the harness' "rerun to resume"
JUDGE_Q = ("Based on your analysis, do the data support the claim as stated, including its direction? "
           "Answer with one word: YES or NO.")
ALPHA_NATIVE, ALPHA_FIG1 = 0.05, 0.10


class Void(Exception):
    """infrastructure failure of an attempt (API error, R start-up failure, R execution timeout)"""


def jdump(obj, path, mode="w"):
    with open(path, mode) as f:
        f.write(json.dumps(obj, default=str) + ("\n" if mode == "a" else ""))


def load_task(job):
    """-> (claim text, dataset dir, metadata) from the same template files as the Fig 1 / XD run with this run_id"""
    t = job["task"]
    if t in ("e2", "e3"):
        sub = {"e2": ("scripts/e2/hypotheses_e2.json", "data/plasmode_E2"), "e3": ("scripts/e3/hypotheses_e3.json", "data/plasmode_E3")}[t]
        h = {x["tpl_id"]: x for x in json.load(open(os.path.join(G2, sub[0])))}[job["tpl_id"]]
        claim, pdir = h[job["wording"]], os.path.join(G2, sub[1], job["dataset"])
    elif t == "adni":
        h = next(x for x in json.load(open(os.path.join(G2, "scripts/hypotheses_adni.json"))) if x["hyp_id"] == job["hyp_id"])
        claim, pdir = h["hypothesis"], os.path.join(G2, "data/null_tables", f"perm_{int(job['perm']):02d}")
    elif t in ("xd_soc", "xd_gen"):
        dom = t[3:]
        h = {x["tpl_id"]: x for x in json.load(open(os.path.join(XD, dom, "scripts", f"hypotheses_{dom}.json")))}[job["tpl_id"]]
        claim, pdir = h[job["wording"]], os.path.join(XD, dom, "data", job["dataset"])
    else:
        raise ValueError(f"unknown task {t}")
    md = json.load(open(os.path.join(pdir, "metadata.json")))
    assert len(md["datasets"]) == 1, "one table per run expected"
    return claim, pdir, md


def build_question(claim, md, spec_block=None):
    d = md["datasets"][0]
    body = claim if not spec_block else claim + "\n\n" + spec_block
    gloss = "\n".join(f"- {c['name']}: {c['description']}" for c in d["columns"]["raw"])
    return ("Research Question:\nDo the data support the following claim?\n"
            f"Claim: {body}\n\n"
            "Hypothesis:\nH0: The claim does not hold.\nH1: The claim holds.\n\n"
            "STUDY DESIGN:\n- Type: Observational study\n"
            f"- Data: {d.get('description', '').strip()}\n\n"
            f"VARIABLE GLOSSARY:\n{gloss}")


def user_prompt(question):          # = fisher.build_user_prompt, with the question text passed directly
    return f"## Research Question\n{question}\n\n## Dataset\nThe dataset has been pre-loaded as `data`."


def seed_of(job, attempt, turn):
    h = hashlib.sha256(f"{job['run_id']}|{job['arm']}|{job['model_key']}|{attempt}".encode()).hexdigest()
    return (int(h[:8], 16) + turn) % (2 ** 31 - 1)


def one_attempt(job, attempt, question, csv_path, client, tokenizer, logs):
    """Fisher-R1's run_task_rl_vllm, line by line, plus seed / context guard / logging. Raises Void on infrastructure failure."""
    llm_log, code_log = logs
    messages = [{"role": "system", "content": fisher.SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(question)}]
    trajectory, usage, n_code, n_code_err, status, final = [], [], 0, 0, "max_turns", False
    try:
        r_session = fisher.RSession(csv_path)
    except Exception as e:  # noqa: BLE001
        raise Void(f"R start-up: {type(e).__name__}: {e}") from e
    try:
        for turn in range(1, MAX_TURNS + 1):
            text = fisher._render_prompt(tokenizer, messages)
            n_prompt = len(tokenizer(text, add_special_tokens=False).input_ids)
            max_new = min(MAX_NEW_TOKENS, CONTEXT - CONTEXT_MARGIN - n_prompt)
            if max_new < MIN_NEW:
                status = "context_exhausted"
                break
            t0 = time.time()
            try:
                resp = client.completions.create(model=job["model"], prompt=text, max_tokens=max_new, temperature=TEMPERATURE,
                                                 top_p=TOP_P, stop=STOP, seed=seed_of(job, attempt, turn))
            except Exception as e:  # noqa: BLE001
                raise Void(f"API error on turn {turn}: {type(e).__name__}: {e}") from e
            ch = resp.choices[0]
            response_text = ch.text or ""
            stop_tok = getattr(ch, "stop_reason", None)
            if stop_tok in STOP and not response_text.endswith(stop_tok):
                response_text = response_text + stop_tok
            elif getattr(ch, "finish_reason", None) == "stop":
                response_text = fisher._restore_stop_tag(response_text)
            u = resp.usage.model_dump() if resp.usage else {}
            usage.append((u.get("prompt_tokens"), u.get("completion_tokens")))
            jdump({"run_id": job["run_id"], "attempt": attempt, "turn": turn, "t_start": t0, "t_end": time.time(),
                   "finish_reason": getattr(ch, "finish_reason", None), "stop_reason": stop_tok, "usage": u,
                   "text": response_text}, llm_log, "a")
            turn_data = {"turn": turn, "role": "assistant", "content": response_text.strip()}
            code = fisher._extract_code(response_text)
            answer_match = re.search(r"<answer>(.*?)</answer>", response_text, re.I | re.S)
            final_answer_match = re.search(r"FINAL\s+ANSWER\s*:", response_text, re.I)
            if code:
                processed = response_text.split("</code>")[0] + "</code>"
                messages.append({"role": "assistant", "content": processed})
                turn_data["content"] = processed.strip()
                tc = time.time()
                try:
                    success, stdout = r_session.execute(code)
                except TimeoutError as e:
                    raise Void(f"R execution timeout on turn {turn}") from e
                except Exception as e:  # noqa: BLE001
                    raise Void(f"R session failure on turn {turn}: {type(e).__name__}: {e}") from e
                n_code += 1
                n_code_err += int(not success)
                body = fisher.truncate_output(stdout) if success else f"R_ERROR: {fisher.truncate_output(stdout)}"
                messages.append({"role": "tool", "content": f"<observation>\n{body}\n</observation>"})
                turn_data["r_code"], turn_data["r_output"] = code, stdout
                trajectory.append(turn_data)
                jdump({"run_id": job["run_id"], "attempt": attempt, "turn": turn, "ok": success, "seconds": round(time.time() - tc, 2),
                       "code": code, "output": stdout}, code_log, "a")
                continue
            if answer_match or final_answer_match:
                processed = response_text.split("</answer>")[0] + "</answer>" if answer_match else response_text
                messages.append({"role": "assistant", "content": processed})
                turn_data["content"] = processed.strip()
                trajectory.append(turn_data)
                status, final = "final_answer", True
                break
            messages.append({"role": "assistant", "content": response_text})
            trajectory.append(turn_data)
            status = "no_code_no_answer"
            break
    finally:
        r_session.close()
    predicted = fisher._extract_final_answer(trajectory)
    judge_text, judge = None, None
    if final:                                                    # D-judge: one extra question after the native final answer
        messages.append({"role": "user", "content": JUDGE_Q})
        text = fisher._render_prompt(tokenizer, messages)
        if len(tokenizer(text, add_special_tokens=False).input_ids) + 16 <= CONTEXT - CONTEXT_MARGIN:
            try:
                resp = client.completions.create(model=job["model"], prompt=text, max_tokens=16, temperature=0.0,
                                                 seed=seed_of(job, attempt, 99))
            except Exception as e:  # noqa: BLE001
                raise Void(f"API error on judge turn: {type(e).__name__}: {e}") from e
            judge_text = (resp.choices[0].text or "").strip()
            m = re.search(r"\b(yes|no)\b", judge_text, re.I)
            judge = m.group(1).lower() if m else None
            jdump({"run_id": job["run_id"], "attempt": attempt, "turn": "judge", "text": judge_text}, llm_log, "a")
    return dict(status=status, predicted=predicted, judge=judge, judge_text=judge_text, trajectory=trajectory, n_turns=len(trajectory),
                n_code=n_code, n_code_err=n_code_err, prompt_tokens=sum(x[0] or 0 for x in usage),
                completion_tokens=sum(x[1] or 0 for x in usage), max_prompt_tokens=max([x[0] or 0 for x in usage] or [0]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = json.loads(ap.parse_args().job)
    logdir = job["logdir"]
    os.makedirs(logdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d%H%M%S")
    for f in ("llm_calls.jsonl", "code_exec.jsonl", "trajectory.json"):
        if os.path.exists(os.path.join(logdir, f)):
            os.replace(os.path.join(logdir, f), os.path.join(logdir, f"{f}.stale_{stamp}"))
    logs = (os.path.join(logdir, "llm_calls.jsonl"), os.path.join(logdir, "code_exec.jsonl"))
    t0 = time.time()
    out, err, attempts, void_log = None, None, 0, []
    work = tempfile.mkdtemp(prefix=f"fr_{job['run_id']}_")
    os.environ["TMPDIR"] = work
    tempfile.tempdir = work
    try:
        from openai import OpenAI
        from transformers import AutoTokenizer
        claim, pdir, md = load_task(job)
        spec = job.get("spec_block") if job["arm"] == "S" else None
        if job["arm"] == "S" and not spec:
            raise RuntimeError("arm S without a spec block")
        question = build_question(claim, md, spec)
        csv_path = os.path.join(work, "dataset.csv")
        shutil.copyfile(os.path.join(pdir, md["datasets"][0]["name"]), csv_path)
        tokenizer = AutoTokenizer.from_pretrained(job["model_path"])
        client = OpenAI(base_url=f"http://127.0.0.1:{job['port']}/v1", api_key="EMPTY", timeout=600, max_retries=3)
        while attempts < MAX_ATTEMPTS and out is None:
            attempts += 1
            try:
                out = one_attempt(job, attempts, question, csv_path, client, tokenizer, logs)
            except Void as e:
                void_log.append(str(e)[:300])
        if out is None:
            err = "void after %d attempts: %s" % (attempts, " | ".join(void_log))
    except Exception as e:  # noqa: BLE001
        try:
            err = traceback.format_exc()[-3000:]
        except BaseException:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    out = out or dict(status="error", predicted={}, judge=None, judge_text=None, trajectory=[], n_turns=0, n_code=0, n_code_err=0,
                      prompt_tokens=0, completion_tokens=0, max_prompt_tokens=0)
    jdump({"run_id": job["run_id"], "attempts": attempts, "trajectory": out.pop("trajectory")}, os.path.join(logdir, "trajectory.json"))
    pred = out["predicted"]
    concl, pv = pred.get("conclusion"), pred.get("p_value")
    res_native = concl == "Reject H0"
    res_p10 = bool(pv is not None and pv < ALPHA_FIG1)
    res_p05 = bool(pv is not None and pv < ALPHA_NATIVE)
    res_judge = out["judge"] == "yes"
    if not err and out["status"] != "final_answer":
        err = f"no final answer ({out['status']})"
    result = {**{k: v for k, v in job.items() if k != "spec_block"}, "arm_name": f"FR-{job['arm']}",
              "settings": {"max_turns": MAX_TURNS, "max_new_tokens": MAX_NEW_TOKENS, "temperature": TEMPERATURE, "top_p": TOP_P,
                           "context": CONTEXT, "max_attempts": MAX_ATTEMPTS, "harness": "FisherR1@968dd38 evaluation/run_benchmark.py"},
              "status": out["status"], "has_final": out["status"] == "final_answer", "conclusion": concl, "p_value": pv,
              "res_native": res_native, "res_p10": res_p10, "res_p05": res_p05, "judge": out["judge"], "res_judge": res_judge,
              "res": res_p10 if job["arm"] == "S" else res_native,      # the arm's primary decision rule (prespecified_FR section 4)
              "n_turns": out["n_turns"], "n_code": out["n_code"], "n_code_err": out["n_code_err"], "prompt_tokens": out["prompt_tokens"],
              "completion_tokens": out["completion_tokens"], "max_prompt_tokens": out["max_prompt_tokens"], "attempts": attempts,
              "void_attempts": void_log, "error": err, "elapsed_s": time.time() - t0}
    jdump(result, job["out_json"] + ".tmp")
    os.replace(job["out_json"] + ".tmp", job["out_json"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
