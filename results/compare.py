"""Build the speed-up tables of the study from whatever results exist.

Inputs (any may be missing; missing entries print as "-"):
  results/fpga/sim_{dnn,cnn}_32img.txt   FPGA RTL simulation (cycle counts)
  results/cpu/cpu_bench.csv              INT8 C++ baseline on the laptop CPU
  results/cpu_arm/cpu_bench.csv          same program on the KV260 Cortex-A53
  results/pytorch/pytorch_bench.csv      FP32 PyTorch on CPU / CUDA
  results/gpu/sweep.csv, ladder.csv      hand-written CUDA (gpu/bench)

Usage: python results/compare.py [--fpga-mhz 200]
Prints markdown and writes results/summary.md.
"""

import argparse
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def read_csv(*parts):
    path = os.path.join(HERE, *parts)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fpga(design, mhz):
    """Cycle counts of an FPGA design point from its stall-free simulation log."""
    logs = sorted(p for p in glob.glob(os.path.join(HERE, "fpga", f"sim_{design}_*img.txt"))
                  if re.fullmatch(rf"sim_{design}_\d+img\.txt", os.path.basename(p)))
    if not logs:
        return None
    path = logs[0]
    txt = open(path).read()
    lat = int(re.search(r"latency \(1st image\) : (\d+) cycles", txt).group(1))
    cpi = float(re.search(r"throughput\s+: ([\d.]+) cycles/image", txt).group(1))
    return {"lat_us": lat / mhz, "ips": mhz * 1e6 / cpi}


def best(rows, key, pick=min, **match):
    sel = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in match.items())]
    if not sel:
        return None
    return pick(sel, key=lambda r: float(r[key]))


def fmt(v, unit=""):
    if v is None:
        return "-"
    if v >= 1e5:
        return f"{v / 1e3:,.0f} k{unit}"
    return f"{v:,.1f}{unit}" if v < 100 else f"{v:,.0f}{unit}"


def speedup(base, val, higher_better=False):
    if base is None or val is None:
        return "-"
    s = val / base if higher_better else base / val
    return f"{s:.1f}x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fpga-mhz", type=float, default=200.0)
    args = ap.parse_args()

    cpu = read_csv("cpu", "cpu_bench.csv")
    arm = read_csv("cpu_arm", "cpu_bench.csv")
    pt = read_csv("pytorch", "pytorch_bench.csv")
    sweep = read_csv("gpu", "sweep.csv")
    ladder = read_csv("gpu", "ladder.csv")
    out = []

    def lat(rows, **m):
        r = best(rows, "us_per_image", min, batch=1, **m)
        return float(r["us_per_image"]) if r else None

    def thr(rows, **m):
        sel = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in m.items())]
        return max((float(r["images_per_s"]) for r in sel), default=None)

    cpu_name = cpu[0]["cpu"] if cpu else "laptop CPU"
    gpu_name = next((r["device_name"] for r in pt if r["device"] == "cuda"), "GPU")
    out.append(f"# Results summary\n\nCPU: {cpu_name}  |  GPU: {gpu_name}  |  "
               f"FPGA: KV260 RTL simulation @ {args.fpga_mhz:.0f} MHz\n")

    for model in ("dnn", "cnn"):
        f = fpga(model, args.fpga_mhz)
        ft = fpga(f"{model}_tp", args.fpga_mhz)
        entries = [
            ("CPU INT8 naive, 1 thread", lat(cpu, model=model, impl="naive"), thr(cpu, model=model, impl="naive")),
            ("CPU INT8 optimized (SIMD, best thread count)", lat(cpu, model=model, impl="optimized"),
             thr(cpu, model=model, impl="optimized")),
            ("KV260 ARM A53 INT8 optimized", lat(arm, model=model, impl="optimized"),
             thr(arm, model=model, impl="optimized")),
            ("PyTorch FP32 CPU", lat(pt, model=model, device="cpu"), thr(pt, model=model, device="cpu")),
            ("PyTorch FP32 GPU", lat(pt, model=model, device="cuda"), thr(pt, model=model, device="cuda")),
            ("CUDA INT8 naive kernels", lat(sweep, model=model, config="naive", mode="stream"),
             thr(sweep, model=model, config="naive")),
            ("CUDA INT8 optimized (best kernel + CUDA Graph)", lat(sweep, model=model),
             thr(sweep, model=model)),
            ("FPGA KV260, latency point (B=1)", f["lat_us"] if f else None, f["ips"] if f else None),
            ("FPGA KV260, throughput point (image lanes)", ft["lat_us"] if ft else None,
             ft["ips"] if ft else None),
        ]
        base_naive = entries[0][1]
        base_opt = entries[1][1]
        base_pt = entries[3][1]
        base_thr = entries[1][2]
        out.append(f"\n## {model.upper()}\n")
        out.append("| Implementation | Batch-1 latency (µs) | vs CPU naive | vs CPU optimized | vs PyTorch CPU "
                   "| Best throughput (img/s) | vs CPU optimized |")
        out.append("|---|---|---|---|---|---|---|")
        for name, l, t in entries:
            out.append(f"| {name} | {fmt(l)} | {speedup(base_naive, l)} | {speedup(base_opt, l)} | "
                       f"{speedup(base_pt, l)} | {fmt(t)} | {speedup(base_thr, t, True)} |")

    if ladder:
        out.append("\n## CUDA optimization ladder (batch from gpu/bench)\n")
        out.append("| Layer | Variant | ms | GOP/s | Speedup vs naive |")
        out.append("|---|---|---|---|---|")
        for r in ladder:
            out.append(f"| {r['model']} {r['layer']} | {r['variant']} | {float(r['ms']):.3f} | "
                       f"{float(r['gops']):.0f} | {float(r['speedup_vs_first']):.1f}x |")

    text = "\n".join(out) + "\n"
    print(text)
    with open(os.path.join(HERE, "summary.md"), "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
