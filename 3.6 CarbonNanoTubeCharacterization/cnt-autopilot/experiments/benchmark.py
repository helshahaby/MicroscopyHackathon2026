"""Run the benchmark: every (sample x policy x seed) to a fixed instrument-time budget; resumable.

python experiments/benchmark.py --split eval --budget 90 --workers 3
python experiments/benchmark.py --split train --samples S3 S11 --policies autopilot --budget 90
"""
import argparse, sys, time, warnings
from multiprocessing import Pool
from cnt_autopilot.data.samples import list_samples
from cnt_autopilot.evaluation.benchmark import worker

def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="eval"); ap.add_argument("--samples", nargs="*"); ap.add_argument("--budget", type=float, default=90)
    ap.add_argument("--policies", nargs="*", default=["autopilot", "fixed", "greedy", "random"]); ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--out", default="outputs/benchmark")
    a = ap.parse_args()
    from cnt_autopilot.evaluation.benchmark import STOP_FILE
    STOP_FILE.unlink(missing_ok=True)  # a fresh launch clears an old stop request
    sids = a.samples or [s.sid for s in list_samples(a.split)]
    jobs = []
    for sid in sids:
        for p in a.policies:
            for seed in (a.seeds if p in ("random", "autopilot") else [0]):
                jobs.append((a.split, sid, p, seed, a.budget, a.out))
    # interleave so that one sample's policies run on different workers but close in time (cache sharing)
    print(len(jobs), "jobs", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=4) as pool:
        for k, msg in enumerate(pool.imap_unordered(worker, jobs)):
            print(f"[{k+1}/{len(jobs)} {time.time()-t0:6.0f}s] {msg}", flush=True)
            if STOP_FILE.exists():
                print("stop requested: remaining jobs skipped (finished runs and checkpoints are on disk)", flush=True)
                pool.terminate()
                break


if __name__ == "__main__":
    main()
