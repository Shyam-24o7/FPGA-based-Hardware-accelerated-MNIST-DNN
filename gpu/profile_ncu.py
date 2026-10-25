"""Profile every kernel variant with Nsight Compute.

Run from gpu/ after building (needs ncu on PATH; on Windows run the terminal
as Administrator so ncu can read GPU performance counters):

    python profile_ncu.py [--bench build/Release/bench.exe]

Writes ../results/gpu/ncu_report.ncu-rep (open it in the Nsight Compute GUI)
and ../results/gpu/ncu_metrics.csv with the metrics the README discusses:
  dram__throughput.avg.pct_of_peak_sustained_elapsed   DRAM bandwidth used
  sm__throughput.avg.pct_of_peak_sustained_elapsed     compute pipes used
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum /
  l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum      sectors per load request
                                                       (4 = perfectly coalesced
                                                       32-bit loads, 32 = worst)
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum   shared-memory bank conflicts
  sm__warps_active.avg.pct_of_peak_sustained_active    achieved occupancy
  dram__bytes_read.sum / dram__bytes_write.sum         DRAM traffic
  gpu__time_duration.sum                               kernel time
"""

import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "gpu")
METRICS = [
    "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
]


def find_bench():
    for cand in ("build/Release/bench.exe", "build/bench.exe", "build/bench"):
        path = os.path.join(HERE, cand)
        if os.path.exists(path):
            return path
    sys.exit("bench executable not found; build first or pass --bench")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=None)
    args = ap.parse_args()
    bench = args.bench or find_bench()
    ncu = shutil.which("ncu") or sys.exit("ncu not found on PATH (install Nsight Compute)")
    os.makedirs(OUT, exist_ok=True)
    common = [ncu, "--target-processes", "all"]
    run = [bench, "--profile", "--data", os.path.join(HERE, "data")]

    # Full report with the roofline and memory-workload sections, for the GUI
    subprocess.run(common + ["--set", "full", "-f", "-o", os.path.join(OUT, "ncu_report")] + run, check=True)
    # Compact CSV of the headline metrics
    with open(os.path.join(OUT, "ncu_metrics.csv"), "w") as f:
        subprocess.run(common + ["--csv", "--metrics", ",".join(METRICS)] + run, stdout=f, check=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
