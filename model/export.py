"""Export INT8 parameters and test vectors for the FPGA and the GPU.

FPGA (fpga/mem/, $readmemh hex, one memory word per line, byte 0 = LSB),
per design point of model/hw_config.json ({design} = dnn, cnn, dnn_tp, ...):
  {design}_{layer}_w.mem   weight words laid out for the layer's P_IN/P_OUT
  {design}_{layer}_p.mem   per-lane {8'b0, sh[7:0], M[15:0], bias[31:0]}
  {design}_params.svh      `define DUT_PARAMS / `define B: the top-level
                           parameter overrides of that design point
per model:
  {model}_images.mem       test images, 8 pixels per 64-bit beat
  {model}_expected.mem     per image: class, then 10 int32 logits
GPU (gpu/data/, little-endian raw binaries):
  {model}_{layer}_{w,b,m,sh}.bin, mnist_test_{images,labels}.bin,
  {model}_golden_logits.bin (int32 [10000, 10])

Usage: python model/export.py [--sim-images 32]
"""

import argparse
import json
import os

import numpy as np

import golden
import mnist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, "model", "hw_config.json")))
DESIGNS = {k: v for k, v in CFG.items() if not k.startswith("_") and "layers" in v}
FPGA_MEM = os.path.join(ROOT, "fpga", "mem")
GPU_DATA = os.path.join(ROOT, "gpu", "data")

# Top-level parameter names of dnn_top / cnn_top for each layer:
# (P_IN, P_OUT, memory-file prefix, multiplier mode)
TOP_PARAMS = {
    "dnn": {"fc1": ("P1_IN", "P1_OUT", "FC1", "FC1_PACK"), "fc2": ("P2_IN", "P2_OUT", "FC2", "FC2_PACK"),
            "fc3": ("P3_IN", "P3_OUT", "FC3", "FC3_PACK")},
    "cnn": {"conv1": (None, "C1_POUT", "CONV1", "C1_PACK"), "conv2": (None, "C2_POUT", "CONV2", "C2_PACK"),
            "fc1": ("F1_IN", "F1_OUT", "FC1", "F1_PACK"), "fc2": ("F2_IN", "F2_OUT", "FC2", "F2_PACK")},
}
# hw_config "mult": "dsp" (default, two INT8 MACs per DSP48E2) or "lut" (LUT multipliers)
PACK_MODE = {"dsp": None, "lut": 2}


def word_hex(byte_row):
    """uint8 array, byte 0 least significant -> hex string, MSB first."""
    return bytes(byte_row[::-1]).hex()


def write_mem(path, words, comment):
    with open(path, "w") as f:
        f.write(f"// {comment}\n")
        for w in words:
            f.write(w + "\n")


def param_words(layer, p_out):
    b = layer["b"].astype(np.int64) & 0xFFFFFFFF
    m = layer["m"].astype(np.int64) & 0xFFFF
    sh = layer["sh"].astype(np.int64) & 0xFF
    lane = (sh << 48) | (m << 32) | b
    words = []
    for g in range(len(lane) // p_out):
        val = 0
        for j in range(p_out):
            val |= int(lane[g * p_out + j]) << (64 * j)
        words.append(f"{val:0{p_out * 16}x}")
    return words


def fc_weight_words(w, p_in, p_out):
    n, k = w.shape
    wb = w.astype(np.int8).view(np.uint8)
    words = []
    for g in range(n // p_out):
        for kb in range(k // p_in):
            blk = wb[g * p_out:(g + 1) * p_out, kb * p_in:(kb + 1) * p_in]  # [lane, i]
            words.append(word_hex(blk.reshape(-1)))
    return words


def conv_weight_words(w, p_out):
    cout = w.shape[0]
    wb = w.astype(np.int8).view(np.uint8).reshape(cout, -1)  # [cout, (ky,kx,ci)]
    return [word_hex(wb[g * p_out:(g + 1) * p_out].reshape(-1)) for g in range(cout // p_out)]


def export_design(design, dcfg, params):
    """Weight/parameter memories of one FPGA design point + its parameter header."""
    model = dcfg.get("model", design)
    overrides = [f".B({dcfg['b']})"]
    for lcfg in dcfg["layers"]:
        lname = lcfg["name"]
        layer = params[lname]
        if lcfg["type"] == "fc":
            assert layer["w"].shape == (lcfg["out"], lcfg["in"])
            assert lcfg["in"] % lcfg["p_in"] == 0 and lcfg["out"] % lcfg["p_out"] == 0
            words = fc_weight_words(layer["w"], lcfg["p_in"], lcfg["p_out"])
        else:
            assert layer["w"].shape == (lcfg["cout"], 3, 3, lcfg["cin"])
            assert lcfg["cout"] % lcfg["p_out"] == 0
            words = conv_weight_words(layer["w"], lcfg["p_out"])
        assert lcfg["p_out"] % 2 == 0, "dot_packed pairs output lanes"
        # fpga/rtl/requant.sv feeds the accumulator to a 27-bit DSP port
        worst = int((np.abs(layer["w"].reshape(len(layer["b"]), -1).astype(np.int64)).sum(1) * 127
                     + np.abs(layer["b"].astype(np.int64))).max())
        assert worst < 2**26, f"{model}.{lname}: worst-case |acc| {worst} does not fit requant's 27 bits"
        wfile, pfile = f"{design}_{lname}_w.mem", f"{design}_{lname}_p.mem"
        write_mem(os.path.join(FPGA_MEM, wfile), words, f"{design}.{lname} weights, {len(words)} words")
        write_mem(os.path.join(FPGA_MEM, pfile), param_words(layer, lcfg["p_out"]),
                  f"{design}.{lname} lane params {{sh, M, bias}}")
        p_in, p_out, files, pack = TOP_PARAMS[model][lname]
        if p_in:
            overrides.append(f".{p_in}({lcfg['p_in']})")
        overrides.append(f".{p_out}({lcfg['p_out']})")
        mode = PACK_MODE[lcfg.get("mult", "dsp")]
        if mode is not None:
            overrides.append(f".{pack}({mode})")
        overrides += [f'.{files}_W("mem/{wfile}")', f'.{files}_P("mem/{pfile}")']
    with open(os.path.join(FPGA_MEM, f"{design}_params.svh"), "w") as f:
        f.write(f"// {design}: {model} design point from model/hw_config.json (written by export.py)\n")
        f.write(f"`define B {dcfg['b']}\n")
        f.write("`define DUT_PARAMS " + ", ".join(overrides) + "\n")


def export_model(name, params, images, labels, n_sim):
    """GPU binaries, golden logits and simulation test vectors of one model."""
    fwd = golden.dnn_forward if name == "dnn" else golden.cnn_forward
    for lname in params["_layers"]:
        for key in ("w", "b", "m", "sh"):
            dtype = np.int8 if key == "w" else np.int32
            params[lname][key].astype(dtype).tofile(os.path.join(GPU_DATA, f"{name}_{lname}_{key}.bin"))

    logits = np.concatenate([fwd(params, images[i:i + 1000]) for i in range(0, len(images), 1000)])
    assert np.all(np.abs(logits) < 2**31)
    logits.astype(np.int32).tofile(os.path.join(GPU_DATA, f"{name}_golden_logits.bin"))
    acc = float((golden.predict(logits) == labels).mean())

    sim = images[:n_sim].reshape(n_sim, -1)
    write_mem(os.path.join(FPGA_MEM, f"{name}_images.mem"),
              [word_hex(img[i:i + 8]) for img in sim for i in range(0, 784, 8)],
              f"{n_sim} MNIST test images, 8 pixels per beat")
    exp = []
    for i in range(n_sim):
        exp.append(f"{int(golden.predict(logits[i:i + 1])[0]):08x}")
        exp.extend(f"{int(v) & 0xFFFFFFFF:08x}" for v in logits[i])
    write_mem(os.path.join(FPGA_MEM, f"{name}_expected.mem"), exp,
              "per image: class, logits[0..9] (int32)")
    print(f"[{name}] exported; golden int8 test accuracy {acc * 100:.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-images", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(FPGA_MEM, exist_ok=True)
    os.makedirs(GPU_DATA, exist_ok=True)
    images, labels = mnist.load("test")
    images.tofile(os.path.join(GPU_DATA, "mnist_test_images.bin"))
    labels.tofile(os.path.join(GPU_DATA, "mnist_test_labels.bin"))
    for name in ("dnn", "cnn"):
        params = golden.load_params(os.path.join(ROOT, "model", "out", f"{name}_int8.npz"))
        for design, dcfg in DESIGNS.items():
            if dcfg.get("model", design) == name:
                export_design(design, dcfg, params)
                print(f"[{design}] B={dcfg['b']} memories and {design}_params.svh written")
        export_model(name, params, images, labels, args.sim_images)


if __name__ == "__main__":
    main()
