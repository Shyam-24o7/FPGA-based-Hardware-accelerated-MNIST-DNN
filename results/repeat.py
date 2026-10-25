"""Run a benchmark several times and keep the per-row median.

Laptop timings vary from run to run (boost clocks, thermals, Windows thread
wake-up), so every table in the study is built from the median of N runs.

    python results/repeat.py --runs 3 --out results/gpu -- gpu/build/bench.exe --data gpu/data

The command gets "--out <out>/runs/<i>" appended for run i. Every CSV the
runs write is merged into <out>/ with the same name:
  * timing columns   -> median over the runs (N odd, so it is one real run's value)
  * mismatch columns -> maximum (worst case; any non-zero means not bit-exact)
  * all other columns identify the row and must agree across runs
Rows whose timing varied by more than --warn percent (max/min) are listed.
"""

import argparse
import csv
import os
import statistics
import subprocess
import sys

TIMING = {"ms", "gops", "speedup_vs_first", "ms_per_batch", "us_per_image", "images_per_s",
          "avg_watts", "joules_per_image"}
WORST = {"logit_mismatch_images", "mismatch_images"}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def merge(paths):
    runs = [read(p) for p in paths]
    header = list(runs[0][0].keys()) if runs[0] else []
    keys = [c for c in header if c not in TIMING | WORST]
    groups = {}
    for rows in runs:
        for r in rows:
            groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    merged, noisy = [], []
    for key, rows in groups.items():
        out = dict(zip(keys, key))
        for c in header:
            if c in WORST:
                out[c] = str(max(int(r[c]) for r in rows))
            elif c in TIMING:
                vals = [float(r[c]) for r in rows]
                out[c] = rows[sorted(range(len(vals)), key=vals.__getitem__)[len(vals) // 2]][c]
        t = [float(r["us_per_image"] if "us_per_image" in r else r["ms"]) for r in rows if
             ("us_per_image" in r or "ms" in r)]
        if t and min(t) > 0:
            noisy.append((max(t) / min(t), key))
        merged.append({c: out[c] for c in header})
    return header, merged, noisy, len(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warn", type=float, default=20.0, help="report rows varying more than this %%")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        sys.exit("give the benchmark command after --")
    if args.runs % 2 == 0:
        sys.exit("use an odd number of runs so the median is a measured value")

    run_dirs = []
    for i in range(1, args.runs + 1):
        d = os.path.join(args.out, "runs", str(i))
        os.makedirs(d, exist_ok=True)
        print(f"=== run {i}/{args.runs}: {' '.join(cmd)} --out {d}", flush=True)
        rc = subprocess.run(cmd + ["--out", d]).returncode
        if rc != 0:
            sys.exit(f"run {i} failed with exit code {rc}")
        run_dirs.append(d)

    for name in sorted(f for f in os.listdir(run_dirs[0]) if f.endswith(".csv")):
        header, rows, noisy, n = merge([os.path.join(d, name) for d in run_dirs])
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            w.writerows(rows)
        bad = [(s, k) for s, k in noisy if s > 1 + args.warn / 100]
        print(f"{name}: median of {n} runs, {len(rows)} rows, {len(bad)} rows vary > {args.warn:.0f}%")
        for s, k in sorted(bad, reverse=True)[:10]:
            print(f"    x{s:.2f}  {', '.join(k)}")


if __name__ == "__main__":
    main()
