#!/usr/bin/env python3
"""experiments/4_published_claims/records_for_analysts restartable batch driver (copy of experiments/2_other_agents_and_models/agent_frameworks/scripts/af_run_batch.py without the export step): skip finished runs;
atomic claims (<out_json>.claim; stale when its Slurm job has left the queue); runner ap_runner.py with a wall-clock limit;
no new run starts unless it can finish before the Slurm job ends.
usage: ap_run_batch.py --exp EXP [EXP ...] --port P --workers N [--timeout-min 60]"""
import argparse, concurrent.futures as cf, json, os, socket, subprocess, time
from collections import Counter
from pathlib import Path
AP = Path(__file__).resolve().parents[1]
PY = "python3"
JOB = os.environ.get("SLURM_JOB_ID", "")


def job_end():
    if not JOB:
        return float("inf")
    out = subprocess.run(["squeue", "-h", "-j", JOB, "-o", "%e"], capture_output=True, text=True).stdout.strip()
    try:
        return time.mktime(time.strptime(out, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return float("inf")


def alive(jid):
    return bool(jid) and bool(subprocess.run(["squeue", "-h", "-j", jid], capture_output=True, text=True).stdout.strip())


def claim(out):
    c = Path(str(out) + ".claim")
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps({"job": JOB, "host": socket.gethostname(), "pid": os.getpid(), "t": time.time()}).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                info = json.loads(c.read_text())
            except Exception:  # noqa: BLE001
                info = {}
            if info.get("job") and not alive(info["job"]):
                c.unlink(missing_ok=True)
                continue
            return False
    return False


def run(job, port, timeout_s, end):
    out = Path(job["out_json"])
    if out.exists() or time.time() + timeout_s + 120 > end or not claim(out):
        return "skipped"
    try:
        os.makedirs(job["logdir"], exist_ok=True)
        with open(Path(job["logdir"]) / "runner.log", "w") as lg:
            try:
                subprocess.run([PY, "-B", str(AP / "scripts/ap_runner.py"), "--job", json.dumps({**job, "port": port})],
                               stdout=lg, stderr=subprocess.STDOUT, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                json.dump({**job, "arm": "AP", "res": False, "parsed": None, "error": f"wall-clock limit {timeout_s} s"}, open(out, "w"))
        return "done" if out.exists() else "no_result"
    finally:
        Path(str(out) + ".claim").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout-min", type=float, default=60)
    a = ap.parse_args()
    jobs = [json.loads(l) for e in a.exp for l in open(AP / "results" / e / "jobs.jsonl")]
    end, st, t0 = job_end(), Counter(), time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {len(jobs)} jobs in {a.exp}", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, f in enumerate(cf.as_completed([ex.submit(run, j, a.port, a.timeout_min * 60, end) for j in jobs]), 1):
            st[f.result()] += 1
            if k % 20 == 0 or k == len(jobs):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(jobs)} {dict(st)} ({(time.time() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
