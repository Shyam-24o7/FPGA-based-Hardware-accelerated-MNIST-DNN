"""Bit-exact integer reference model.

This file *is* the arithmetic specification. The RTL (fpga/) and the CUDA
kernels (gpu/) must reproduce these integer results exactly.

Integer pipeline for every layer:

    x_q    : uint7 activations in [0, 127] (input pixels are pixel >> 1)
    w_q    : int8 weights in [-127, 127], symmetric, per output channel
    acc    = b_q[c] + sum_k w_q[c, k] * x_q[k]                    (int32)
    hidden : y = clamp((acc * M[c] + 2^(sh[c]-1)) >> sh[c], 0, 127)
             (ReLU is the lower clamp at 0; >> is an arithmetic shift)
    last   : logits = acc, prediction = first index of the maximum

Convolutions are 3x3, stride 1, zero padding 1, NHWC activations and
weights laid out [cout][ky][kx][cin]. Max pooling is 2x2 stride 2 and is
applied after requantization (max commutes with the monotonic requant).
The CNN flattens in NHWC order: index = (h * W + w) * C + c.
"""

import numpy as np


def quant_input(pixels):
    """uint8 pixels (any shape) -> int64 activations in [0, 127]."""
    return pixels.astype(np.int64) >> 1


def requant(acc, m, sh, relu=True):
    acc = acc.astype(np.int64)
    rnd = np.left_shift(np.int64(1), sh.astype(np.int64) - 1)
    y = (acc * m.astype(np.int64) + rnd) >> sh.astype(np.int64)
    return np.clip(y, 0 if relu else -128, 127)


def fc(x, layer, last=False):
    """x: [B, K] int. Returns int64 [B, N]."""
    acc = x.astype(np.int64) @ layer["w"].astype(np.int64).T + layer["b"].astype(np.int64)
    if last:
        return acc
    return requant(acc, layer["m"], layer["sh"], relu=True)


def conv3x3(x, layer):
    """x: [B, H, W, Cin] int. Returns int64 [B, H, W, Cout] after requant + ReLU."""
    b, h, w, cin = x.shape
    wq = layer["w"].astype(np.int64)  # [Cout, 3, 3, Cin]
    xp = np.zeros((b, h + 2, w + 2, cin), dtype=np.int64)
    xp[:, 1:-1, 1:-1, :] = x
    acc = np.zeros((b, h, w, wq.shape[0]), dtype=np.int64)
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, ky:ky + h, kx:kx + w, :]
            acc += np.tensordot(patch, wq[:, ky, kx, :], axes=([3], [1]))
    acc += layer["b"].astype(np.int64)
    return requant(acc, layer["m"], layer["sh"], relu=True)


def maxpool2(x):
    b, h, w, c = x.shape
    return x.reshape(b, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def dnn_forward(params, pixels, trace=None):
    """pixels: uint8 [B, 784]. Returns int64 logits [B, 10]."""
    x = quant_input(pixels.reshape(len(pixels), -1))
    names = params["_layers"]
    for i, name in enumerate(names):
        x = fc(x, params[name], last=(i == len(names) - 1))
        if trace is not None:
            trace[name] = x
    return x


def cnn_forward(params, pixels, trace=None):
    """pixels: uint8 [B, 28, 28] or [B, 784]. Returns int64 logits [B, 10]."""
    x = quant_input(pixels.reshape(len(pixels), 28, 28, 1))
    for name in ("conv1", "conv2"):
        x = maxpool2(conv3x3(x, params[name]))
        if trace is not None:
            trace[name] = x
    x = x.reshape(len(x), -1)
    x = fc(x, params["fc1"])
    if trace is not None:
        trace["fc1"] = x
    x = fc(x, params["fc2"], last=True)
    if trace is not None:
        trace["fc2"] = x
    return x


def predict(logits):
    return np.argmax(logits, axis=1)


def load_params(path):
    """Load an int8 parameter file written by quantize.py into nested dicts."""
    raw = np.load(path)
    layers = [str(s) for s in raw["_layers"]]
    params = {"_layers": layers}
    for name in layers:
        params[name] = {k: raw[f"{name}.{k}"] for k in ("w", "b", "m", "sh")}
    return params
