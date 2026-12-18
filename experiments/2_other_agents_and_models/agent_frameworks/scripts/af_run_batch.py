#!/usr/bin/env python3
"""experiments/2_other_agents_and_models/agent_frameworks restartable batch driver. For each job of the given experiments: skip if the result exists; claim atomically
(<out_json>.claim, O_CREAT|O_EXCL; a claim whose Slurm job has left the queue is stale); export the task into node-local
scratch with the POPPER environment (export_task.py); run the framework runner in its own environment with a wall-clock
limit; delete the scratch directory. No new run starts unless it can finish before the Slurm job ends.
usage: af_run_batch.py --exp EXP [EXP ...] --port P --workers N [--timeout-min 60]"""
import argparse, concurrent.futures as cf, json, os, shutil, socket, subprocess, tempfile, time
from collections import Counter
from pathlib import Path
AF = Path(__file__).resolve().parents[1]
ENVS = Path("<ENVS>")
RUNNER = {"biodsa_react": (ENVS / "af_biodsa/bin/python", AF / "scripts/af_biodsa_runner.py"),
          "metagpt_di": (ENVS / "af_metagpt/bin/python", AF / "scripts/af_di_runner.py")}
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
    if not jid:
        return False
    return bool(subprocess.run(["squeue", "-h", "-j", jid], capture_output=True, text=True).stdout.strip())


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


def sandbox(tmp, out, logdir):
    """12-17 (DUA): runs of API models execute inside bubblewrap. Hidden (empty tmpfs): the shared file
    systems named in the environment variable AF_HIDE_DIRS, all home directories, /tmp and /var/tmp. Bound back: the Python
    environments, this folder's vendor code, scripts and tiktoken cache (read-only), the run directory, and the result and
    log directories of this run (read-write). Network is shared (the model is reached through a local endpoint)."""
    os.makedirs(logdir, exist_ok=True)
    b = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for d in [x for x in os.environ.get("AF_HIDE_DIRS", "").split(":") if x] + ["/home", "/tmp", "/var/tmp"]:
        b += ["--tmpfs", d]
    for d in (str(ENVS), str(AF / "vendor"), str(AF / "scripts"), str(AF / "cache")):
        b += ["--ro-bind", d, d]
    for d in (tmp, str(Path(out).parent), logdir, str(AF / "vendor/MetaGPT/logs")):   # MetaGPT writes its own log there
        b += ["--bind", d, d]
    return b + ["--setenv", "HOME", tmp, "--setenv", "TMPDIR", tmp, "--chdir", tmp, "--die-with-parent", "--"]


def run(job, port, timeout_s, end):
    out = Path(job["out_json"])
    if out.exists() or time.time() + timeout_s + 120 > end or not claim(out):
        return "skipped"
    tmp = tempfile.mkdtemp(prefix="af_", dir=os.environ.get("TMPDIR", "/tmp"))
    try:
        r = subprocess.run([str(ENVS / "popper/bin/python"), "-B", str(AF / "scripts/export_task.py"), "--job", json.dumps(job),
                            "--out", tmp], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            return "export_error"
        py, script = RUNNER[job["framework"]]
        cmd = [str(py), "-B", str(script), "--task", tmp, "--port", str(port), "--model", job["model"],
               "--out", str(out), "--logdir", job["logdir"]]
        if not job["model"].startswith("local-"):
            cmd = sandbox(tmp, out, job["logdir"]) + cmd
        os.makedirs(job["logdir"], exist_ok=True)
        with open(Path(job["logdir"]) / "runner.log", "w") as lg:
            try:
                subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                json.dump({"run_id": job["run_id"], "framework": job["framework"], "supported": None, "parsed": False,
                           "error": f"wall-clock limit {timeout_s} s"}, open(out, "w"))
        return "done" if out.exists() else "no_result"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        Path(str(out) + ".claim").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout-min", type=float, default=60)
    a = ap.parse_args()
    jobs = [json.loads(l) for e in a.exp for l in open(AF / "results" / e / "jobs.jsonl")]
    end, st, t0 = job_end(), Counter(), time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {len(jobs)} jobs in {a.exp}", flush=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for k, f in enumerate(cf.as_completed([ex.submit(run, j, a.port, a.timeout_min * 60, end) for j in jobs]), 1):
            st[f.result()] += 1
            if k % 25 == 0 or k == len(jobs):
                print(f"[{time.strftime('%H:%M:%S')}] {k}/{len(jobs)} {dict(st)} ({(time.time() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
