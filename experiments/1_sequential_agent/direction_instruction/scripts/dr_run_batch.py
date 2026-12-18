#!/usr/bin/env python3
# [DR copy of experiments/3_record_checks/exclusive_claims/scripts/xo_run_batch.py, 2026-12-14: ROOT = experiments/1_sequential_agent/direction_instruction; one runner added: popper_dr = experiments/1_sequential_agent/direction_instruction/scripts/popper_runner_dr.py (wrapper that inserts the direction block into the framework's test-design prompt and then calls the frozen runner named in job["base_runner"]); otherwise identical]
# [XO copy of experiments/1_sequential_agent/same_claims_shuffled/scripts/ms_run_batch.py, 2026-12-13: ROOT = experiments/3_record_checks/exclusive_claims; runners added for the one-shot agent: oneshot_ad = experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py, oneshot_xd = experiments/1_sequential_agent/social_science_and_genetics/scripts/ga_runner_xd.py, oneshot_nh = experiments/1_sequential_agent/health_survey/scripts/ga_runner_nh.py (all frozen, unchanged, as in the original one-shot runs of each field); otherwise identical]
# [MS copy of experiments/1_sequential_agent/social_science_and_genetics/scripts/xd_run_batch.py, 2026-12-12: ROOT = experiments/1_sequential_agent/same_claims_shuffled; runners: popper_ad = experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py, popper_xd = experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py, popper_nh = experiments/1_sequential_agent/health_survey/scripts/popper_runner_nh.py (all frozen, unchanged, as in the original sequential runs of each field); otherwise identical]
# [XD copy of experiments/2_other_agents_and_models/open_models/scripts/om_run_batch.py, 2026-11-19: runners -> experiments/1_sequential_agent/social_science_and_genetics copies; ROOT = experiments/1_sequential_agent/social_science_and_genetics] [OM copy of experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_run_batch.py, 2026-11-18] identical except: the runner is chosen per job (job["runner"]): "oneshot" = experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py (frozen), "popper" = experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py (frozen, as Fig 1). ROOT = experiments/2_other_agents_and_models/open_models.
# ROOT = experiments/1_sequential_agent/frontier_models (jobs in experiments/1_sequential_agent/frontier_models/results/<exp>/jobs.jsonl); the "server" is a local OpenAI-compatible endpoint.
"""Restartable batch driver: run POPPER jobs as separate processes against a local vLLM server.

Cluster version (2026-11-09). Several Slurm jobs (one GPU = one vLLM replica + one driver each) can work on the SAME
job lists concurrently:
  * a job is claimed atomically (O_CREAT|O_EXCL) through <out_json>.claim before it starts; the claim records the
    Slurm job id, host and pid. A claim whose Slurm job is no longer in the queue (or, outside Slurm, whose file is
    older than timeout + 15 min) is stale and may be taken over. A job whose result JSON exists is never re-run.
  * --exp takes groups in execution order; inside a group, experiments joined by '+' are interleaved job by job
    (e.g. 'calib_db_rc1_q38 adni_rc1_q38+adni_rc0_q38' = calibration first, then both ADNI arms pass by pass, as
    pre-specified in provenance/prespecified_N_qwen38.txt).
  * no new run is started unless it can finish (timeout) before the Slurm job's end time (minus a margin), so runs
    are not killed by the scheduler half-way; an unfinished claim from a killed job is simply re-run from scratch.
Timed-out runs get a stub result with the last progress snapshot (decision = whether the e-value had already
crossed 1/alpha) -- unchanged from the original driver.

usage: run_batch.py --exp <group> [<group> ...] --workers 32 --port 8000 [--timeout-min 60] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path  # noqa: E402
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "shared/paths.py").exists()) / "shared"))  # path map
from paths import resolve, resolve_str  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P3 = os.path.dirname(os.path.dirname(os.path.dirname(ROOT)))
RUNNERS = {"popper_ad": os.path.join(P3, "experiments/1_sequential_agent/imaging_test_beds/scripts/popper_runner.py"),
           "popper_xd": os.path.join(P3, "experiments/1_sequential_agent/social_science_and_genetics/scripts/popper_runner_xd.py"),
           "popper_nh": os.path.join(P3, "experiments/1_sequential_agent/health_survey/scripts/popper_runner_nh.py"),
           "oneshot_ad": os.path.join(P3, "experiments/2_other_agents_and_models/one_shot_agent/scripts/ga_runner.py"),
           "oneshot_xd": os.path.join(P3, "experiments/1_sequential_agent/social_science_and_genetics/scripts/ga_runner_xd.py"),
           "oneshot_nh": os.path.join(P3, "experiments/1_sequential_agent/health_survey/scripts/ga_runner_nh.py"),
           "popper_dr": os.path.join(P3, "experiments/1_sequential_agent/direction_instruction/scripts/popper_runner_dr.py")}
PY = str(resolve("python3"))
MY_JOB = os.environ.get("SLURM_JOB_ID", "")
HOST = socket.gethostname()
_alive_cache: dict[str, tuple[float, bool]] = {}


def log(msg):
    print(f"[{time.ctime()}] {msg}", flush=True)


def server_ok(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
        return True
    except Exception:  # noqa: BLE001
        return False


def slurm_job_alive(jid: str) -> bool:
    """True if Slurm job `jid` is still pending/running (cached 60 s)."""
    if not jid:
        return False
    if jid == MY_JOB:
        return True
    t, ok = _alive_cache.get(jid, (0.0, True))
    if time.time() - t < 60:
        return ok
    try:
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], capture_output=True, text=True, timeout=30)
        ok = out.returncode == 0 and out.stdout.strip() not in ("", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT")
    except Exception:  # noqa: BLE001  (squeue hiccup: assume alive, retry later)
        ok = True
    _alive_cache[jid] = (time.time(), ok)
    return ok


def try_claim(j, timeout_min) -> bool:
    """Atomically claim job j. Returns False if it is done or validly claimed by someone else."""
    if os.path.exists(j["out_json"]):
        return False
    cp = j["out_json"] + ".claim"
    rec = json.dumps({"slurm_job": MY_JOB, "host": HOST, "pid": os.getpid(), "t": time.time()})
    for _ in range(2):
        try:
            fd = os.open(cp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o640)
            os.write(fd, rec.encode())
            os.close(fd)
            if os.path.exists(j["out_json"]):  # finished by someone else in the meantime
                os.remove(cp)
                return False
            return True
        except FileExistsError:
            try:
                old = json.load(open(cp))
                age = time.time() - os.path.getmtime(cp)
            except Exception:  # noqa: BLE001  (being written right now)
                return False
            stale = (not slurm_job_alive(old.get("slurm_job", ""))) if old.get("slurm_job") else \
                age > (timeout_min + 15) * 60
            if not stale:
                return False
            log(f"stale claim on {j['run_id']} (job {old.get('slurm_job')} on {old.get('host')}); taking over")
            try:
                os.remove(cp)
            except FileNotFoundError:
                pass
    return False


def slurm_end_epoch() -> float | None:
    if not MY_JOB:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", MY_JOB, "-o", "%e"], capture_output=True, text=True, timeout=30)
        return time.mktime(time.strptime(out.stdout.strip(), "%Y-%m-%dT%H:%M:%S"))
    except Exception:  # noqa: BLE001
        return None


def load_jobs(groups):
    jobs = []
    for g in groups:
        lists = [[json.loads(x) for x in open(os.path.join(ROOT, "results", e, "jobs.jsonl"))] for e in g.split("+")]
        for k in range(max(len(x) for x in lists)):  # interleave job by job
            jobs += [x[k] for x in lists if k < len(x)]
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, nargs="+", help="groups in order; 'a+b' interleaves a and b")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout-min", type=float, default=60)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--margin-min", type=float, default=10, help="stop launching this long before the Slurm end")
    ap.add_argument("--limit", type=int, default=0, help="start at most this many runs (0 = all)")
    ap.add_argument("--check", action="store_true",
                    help="only report whether any job is runnable (no result, no live claim): exit 0 yes / 3 no")
    a = ap.parse_args()
    jobs = load_jobs(a.exp)
    if a.check:
        def claimable(j):
            if os.path.exists(j["out_json"]):
                return False
            cp = j["out_json"] + ".claim"
            if not os.path.exists(cp):
                return True
            try:
                old = json.load(open(cp))
            except Exception:  # noqa: BLE001
                return False
            return not slurm_job_alive(old.get("slurm_job", "")) if old.get("slurm_job") else \
                time.time() - os.path.getmtime(cp) > (a.timeout_min + 15) * 60
        k = sum(claimable(j) for j in jobs)
        print(f"{k} runnable of {len(jobs)} in {a.exp}")
        return 0 if k else 3
    end = slurm_end_epoch()
    log(f"driver on {HOST} slurm job {MY_JOB or '-'} port {a.port}: {len(jobs)} jobs in {a.exp}, "
        f"{sum(not os.path.exists(j['out_json']) for j in jobs)} without result, workers {a.workers}, "
        f"timeout {a.timeout_min} min, slurm end {time.ctime(end) if end else 'n/a'}")
    running, started, idx, down_since = {}, 0, 0, None
    while True:
        can_launch = (not a.limit or started < a.limit) and \
                     (end is None or time.time() + (a.timeout_min + a.margin_min) * 60 < end)
        while can_launch and idx < len(jobs) and len(running) < a.workers:
            if not server_ok(a.port):
                down_since = down_since or time.time()
                log("server not reachable; polling running runs, retry in 60 s")
                time.sleep(55)
                break
            down_since = None
            j = jobs[idx]
            idx += 1
            if not try_claim(j, a.timeout_min):
                continue
            j = {**j, "port": a.port}
            os.makedirs(j["logdir"], exist_ok=True)
            fo = open(os.path.join(j["logdir"], "stdout.txt"), "w")
            p = subprocess.Popen([PY, "-B", RUNNERS[j["runner"]], "--job", json.dumps(j)],
                                 stdout=fo, stderr=subprocess.STDOUT, cwd=j["logdir"], start_new_session=True)
            running[p.pid] = (p, j, time.time(), fo)
            started += 1
            log(f"start {j['run_id']} ({os.path.basename(os.path.dirname(j['out_json']))}) pid {p.pid}")
        if not running and (idx >= len(jobs) or not can_launch):
            break
        if not running and down_since and time.time() - down_since > 15 * 60:
            log("server down for 15 min and nothing running; exiting")
            break
        time.sleep(5)
        for pid, (p, j, t0, fo) in list(running.items()):
            rc = p.poll()
            if rc is None and time.time() - t0 > a.timeout_min * 60:
                os.killpg(p.pid, 9)  # its own process group (start_new_session) -> only this run
                p.wait()
                prog = {}
                pp = os.path.join(j["logdir"], "progress.json")
                if os.path.exists(pp):
                    prog = json.load(open(pp))
                stub = {**j, "res": bool(prog.get("res", False)), "res_stat": prog.get("res_stat"),
                        "p_values": prog.get("p_values", []), "num_of_tests": prog.get("num_of_tests", 0),
                        "error": f"timeout after {a.timeout_min} min", "timeout": True,
                        "elapsed_s": time.time() - t0}
                json.dump(stub, open(j["out_json"], "w"), default=str)
                rc = "timeout"
            if rc is not None:
                fo.close()
                del running[pid]
                ok = os.path.exists(j["out_json"])
                if ok:
                    try:
                        os.remove(j["out_json"] + ".claim")
                    except FileNotFoundError:
                        pass
                log(f"done {j['run_id']} rc={rc} result={'yes' if ok else 'MISSING'} "
                    f"({(time.time() - t0) / 60:.1f} min); queue position {idx}/{len(jobs)}, running {len(running)}")
    left = sum(not os.path.exists(j["out_json"]) for j in jobs)
    log(f"driver exits: started {started}, jobs without result {left}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
