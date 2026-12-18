"""Run the benchmark: every (sample x policy x seed) to a fixed instrument-time budget. Resumable, memory-safe.

python experiments/benchmark.py --split train --budget 60 --workers 4
python experiments/benchmark.py --split eval  --budget 60 --workers 4

Scheduler: each job runs in its own subprocess (a native out-of-memory abort in the simulator then kills only that
job, which is retried; frames already acquired are cached, so a retry is cheap). Before launching a job the free
physical memory is read; below --min-free-mb no new job starts. At most --workers (<= 4) jobs run at once.
Finished runs (JSON present) are skipped. Every run checkpoints every 10 steps; `outputs/STOP` stops gracefully.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOP = ROOT / "outputs" / "STOP"


def free_mb() -> float:
    """Free physical memory (MB): GlobalMemoryStatusEx on Windows, /proc/meminfo elsewhere."""
    if os.name == "nt":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2**20
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1024
    return 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eval"); ap.add_argument("--samples", nargs="*"); ap.add_argument("--budget", type=float, default=60)
    ap.add_argument("--policies", nargs="*", default=["autopilot", "fixed", "greedy", "random"]); ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--min-free-mb", type=float, default=900.0, help="do not launch a job below this much free RAM")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--autopilot-seeds", nargs="*", type=int, help="override --seeds for the autopilot")
    ap.add_argument("--random-seeds", nargs="*", type=int, help="override --seeds for random acquisition")
    a = ap.parse_args()
    a.workers = max(1, min(a.workers, 4))
    sys.path.insert(0, str(ROOT / "src"))
    from cnt_autopilot.data.samples import list_samples

    STOP.unlink(missing_ok=True)  # a fresh launch clears an old stop request
    sids = a.samples or [s.sid for s in list_samples(a.split)]
    jobs = []
    for sid in sids:  # sample-major order: one sample's runs run close in time and share cached frames
        for p in a.policies:
            seeds = {"autopilot": a.autopilot_seeds or a.seeds, "random": a.random_seeds or a.seeds}.get(p, [0])
            for seed in seeds:
                if not (Path(a.out) / a.split / sid / f"{p}_s{seed}.json").exists():
                    jobs.append([a.split, sid, p, seed, a.budget, a.out, 0])
    print(f"{len(jobs)} jobs to run (finished runs skipped); workers <= {a.workers}; min free RAM {a.min_free_mb:.0f} MB", flush=True)
    logdir = ROOT / "outputs" / "bench_logs"; logdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TEM_GPU": "0", "PYTHONWARNINGS": "ignore"}
    running: list[tuple[subprocess.Popen, list, float]] = []
    done = failed = 0
    t0 = time.time()
    while jobs or running:
        for pr, job, ts in list(running):
            if pr.poll() is None:
                continue
            running.remove((pr, job, ts))
            ok = (Path(job[5]) / job[0] / job[1] / f"{job[2]}_s{job[3]}.json").exists()
            tag = f"{job[0]}/{job[1]} {job[2]} s{job[3]}"
            if ok:
                done += 1
                print(f"[{time.time() - t0:7.0f}s] ok   {tag} ({time.time() - ts:.0f}s)  done={done} left={len(jobs)} running={len(running)} free={free_mb():.0f}MB", flush=True)
            elif STOP.exists():
                print(f"[{time.time() - t0:7.0f}s] stopped {tag} (checkpoint kept)", flush=True)
            elif job[6] < a.retries:
                job[6] += 1
                jobs.insert(0, job)
                print(f"[{time.time() - t0:7.0f}s] RETRY {tag} (exit {pr.returncode}; attempt {job[6] + 1})", flush=True)
                time.sleep(20)
            else:
                failed += 1
                print(f"[{time.time() - t0:7.0f}s] FAIL {tag} (exit {pr.returncode}); see outputs/bench_logs", flush=True)
        if STOP.exists():
            if not running:
                print("stop requested: no new jobs launched; finished runs and checkpoints are on disk", flush=True)
                break
            time.sleep(2)
            continue
        if jobs and len(running) < a.workers and free_mb() >= a.min_free_mb:
            job = jobs.pop(0)
            log = open(logdir / f"{job[0]}_{job[1]}_{job[2]}_s{job[3]}.log", "a")
            code = ("import sys, warnings; warnings.filterwarnings('ignore'); from cnt_autopilot.evaluation.benchmark import worker; "
                    f"m = worker(({job[0]!r}, {job[1]!r}, {job[2]!r}, {job[3]}, {job[4]}, {job[5]!r})); print(m); "
                    "sys.exit(0 if m.startswith(('ok', 'STOPPED')) else 1)")
            running.append((subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), job, time.time()))
            time.sleep(3)  # let the new process allocate before reading memory again
            continue
        time.sleep(2)
    print(f"finished: {done} ok, {failed} failed, {len(jobs)} not started, wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
