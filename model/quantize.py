"""Post-training INT8 quantization of the trained models.

Weights: symmetric per-output-channel int8 in [-127, 127].
Activations: unsigned 7-bit [0, 127] (post-ReLU), per-tensor scale from a
percentile calibration over training images.
Requantization: real multiplier s_x * s_w[c] / s_y = M[c] * 2^-sh[c] with M a
15-bit integer in [2^14, 2^15), so acc * M fits a 32x16 multiply.

Usage: python model/quantize.py [--model dnn|cnn|both]
Reads model/out/{name}_fp32.pt, writes model/out/{name}_int8.npz and
model/out/quant_report.json.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import golden
import mnist
from train import CNN, DNN, INPUT_SCALE, OUT_DIR, evaluate, to_input

CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hw_config.json")))
QCFG = CFG["quant"]


def split_multiplier(real, m_bits):
    """real > 0 -> (M, sh) with M in [2^(m_bits-1), 2^m_bits) and real ~= M * 2^-sh."""
    real = np.asarray(real, dtype=np.float64)
    sh = (m_bits - 1) - np.floor(np.log2(real)).astype(np.int64)
    m = np.round(real * np.power(2.0, sh)).astype(np.int64)
    over = m >= (1 << m_bits)
    m[over] >>= 1
    sh[over] -= 1
    assert np.all(sh >= 1) and np.all(sh <= 62), f"shift out of range: {sh}"
    return m, sh


def quant_weights(w):
    """w: float [Cout, ...] -> (int8 weights, per-channel float scale)."""
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(axis=1), 1e-8) / 127.0
    wq = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    return wq.reshape(w.shape), scale


def calibrate(model, name, images):
    """Return the activation scale for every hidden layer output."""
    x = to_input(images)
    acts = {}
    model.eval()
    with torch.no_grad():
        if name == "dnn":
            h = F.relu(model.fc1(x.flatten(1)))
            acts["fc1"] = h
            acts["fc2"] = F.relu(model.fc2(h))
        else:
            h = F.relu(model.conv1(x.view(-1, 1, 28, 28)))
            acts["conv1"] = h
            h = F.relu(model.conv2(F.max_pool2d(h, 2)))
            acts["conv2"] = h
            h = F.max_pool2d(h, 2).permute(0, 2, 3, 1).flatten(1)
            acts["fc1"] = F.relu(model.fc1(h))
    pct = QCFG["calib_percentile"]
    return {k: float(np.percentile(v.numpy(), pct)) / 127.0 for k, v in acts.items()}


def quantize(name):
    model = {"dnn": DNN, "cnn": CNN}[name]()
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, f"{name}_fp32.pt")))
    tr_img, _ = mnist.load("train")
    rng = np.random.default_rng(0)
    calib = tr_img[rng.choice(len(tr_img), QCFG["calib_images"], replace=False)]
    act_scale = calibrate(model, name, calib)

    layers = [l["name"] for l in CFG[name]["layers"]]
    sd = {k: v.numpy().astype(np.float64) for k, v in model.state_dict().items()}
    out = {"_layers": np.array(layers)}
    s_x = INPUT_SCALE
    fp32_bytes = int8_bytes = 0
    for i, lname in enumerate(layers):
        w = sd[f"{lname}.weight"]
        b = sd[f"{lname}.bias"]
        if w.ndim == 4:
            w = w.transpose(0, 2, 3, 1)  # [Cout, Cin, ky, kx] -> [Cout, ky, kx, Cin]
        wq, s_w = quant_weights(w)
        bq = np.round(b / (s_x * s_w)).astype(np.int64)
        assert np.all(np.abs(bq) < 2**31)
        last = i == len(layers) - 1
        if last:
            m = np.ones_like(bq)
            sh = np.ones_like(bq)
        else:
            s_y = act_scale[lname]
            m, sh = split_multiplier(s_x * s_w / s_y, QCFG["m_bits"])
            s_x = s_y
        out[f"{lname}.w"] = wq
        out[f"{lname}.b"] = bq.astype(np.int32)
        out[f"{lname}.m"] = m.astype(np.int32)
        out[f"{lname}.sh"] = sh.astype(np.int32)
        fp32_bytes += 4 * (w.size + b.size)
        int8_bytes += wq.size + 4 * bq.size + 3 * bq.size  # weights + int32 bias + M/sh

    path = os.path.join(OUT_DIR, f"{name}_int8.npz")
    np.savez(path, **out)

    te_img, te_lbl = mnist.load("test")
    fp32_acc = evaluate(model, to_input(te_img), torch.from_numpy(te_lbl.astype(np.int64)))
    params = golden.load_params(path)
    fwd = golden.dnn_forward if name == "dnn" else golden.cnn_forward
    preds = np.concatenate([golden.predict(fwd(params, te_img[i:i + 1000])) for i in range(0, len(te_img), 1000)])
    int8_acc = float((preds == te_lbl).mean())
    report = {
        "fp32_test_acc": fp32_acc,
        "int8_test_acc": int8_acc,
        "acc_drop_pct_points": (fp32_acc - int8_acc) * 100,
        "fp32_param_bytes": fp32_bytes,
        "int8_param_bytes": int8_bytes,
        "memory_reduction_pct": (1 - int8_bytes / fp32_bytes) * 100,
        "activation_scales": act_scale,
    }
    print(f"[{name}] fp32 {fp32_acc * 100:.2f}%  int8 {int8_acc * 100:.2f}%  "
          f"params {fp32_bytes / 1024:.1f} KiB -> {int8_bytes / 1024:.1f} KiB "
          f"({report['memory_reduction_pct']:.1f}% smaller)")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["dnn", "cnn", "both"], default="both")
    args = ap.parse_args()
    rpath = os.path.join(OUT_DIR, "quant_report.json")
    reports = json.load(open(rpath)) if os.path.exists(rpath) else {}
    for name in (["dnn", "cnn"] if args.model == "both" else [args.model]):
        reports[name] = quantize(name)
    json.dump(reports, open(rpath, "w"), indent=2)


if __name__ == "__main__":
    main()
