"""Framework baseline: the FP32 PyTorch models on CPU and (if present) CUDA.

This is the "what you get without writing any kernels" reference that the
hand-written CUDA, the INT8 CPU code and the FPGA are compared against.

Usage: python baselines/pytorch_bench.py [--out results/pytorch] [--quick]
Writes pytorch_bench.csv: device, threads, model, batch, latency/throughput.
"""

import argparse
import csv
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
import mnist  # noqa: E402
from train import CNN, DNN, OUT_DIR, to_input  # noqa: E402


def device_name(dev):
    if dev == "cuda":
        return torch.cuda.get_device_name(0)
    name = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return name


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def latency_us(model, x, dev, reps):
    """Median batch-1 latency, input already on the device."""
    times = []
    with torch.inference_mode():
        for i in range(reps + 20):
            sync(dev)
            t0 = time.perf_counter()
            model(x)
            sync(dev)
            if i >= 20:
                times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def throughput(model, x, dev, seconds):
    with torch.inference_mode():
        model(x)
        sync(dev)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            model(x)
            n += 1
        sync(dev)
        el = time.perf_counter() - t0
    return len(x) * n / el, el / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pytorch"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    images, labels = mnist.load("test")
    x_all = to_input(images)
    rows = []
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        thread_opts = [1, os.cpu_count()] if dev == "cpu" else [0]
        for threads in thread_opts:
            if dev == "cpu":
                torch.set_num_threads(threads)
            for name, cls in (("dnn", DNN), ("cnn", CNN)):
                model = cls()
                model.load_state_dict(torch.load(os.path.join(OUT_DIR, f"{name}_fp32.pt"), map_location="cpu"))
                model = model.to(dev).eval()
                with torch.inference_mode():
                    acc = (model(x_all.to(dev)).argmax(1).cpu().numpy() == labels).mean()
                lat = latency_us(model, x_all[:1].to(dev), dev, 100 if args.quick else 1000)
                big = 1024 if dev == "cpu" else 4096
                ips, ms = throughput(model, x_all[:big].to(dev), dev, 0.5 if args.quick else 2.0)
                dname = device_name(dev)
                print(f"{dev:4s} {dname[:40]:40s} thr={threads:<3d} {name}  acc {acc * 100:.2f}%  "
                      f"batch-1 {lat:9.1f} us   batch-{big} {ips:12.0f} img/s")
                rows.append([dev, dname, threads, name, 1, lat / 1e3, lat, 1e6 / lat, acc])
                rows.append([dev, dname, threads, name, big, ms, ms * 1e3 / big, ips, acc])
    with open(os.path.join(args.out, "pytorch_bench.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "device_name", "threads", "model", "batch", "ms_per_batch",
                    "us_per_image", "images_per_s", "fp32_accuracy"])
        w.writerows(rows)
    print("wrote", os.path.join(args.out, "pytorch_bench.csv"))


if __name__ == "__main__":
    main()
