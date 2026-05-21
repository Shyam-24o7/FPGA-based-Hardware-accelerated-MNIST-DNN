# MNIST Neural Network Accelerator on KV260

Fixed-point hardware neural network accelerator written in SystemVerilog that classifies MNIST handwritten digits (0–9). Targets the **AMD Kria KV260** SOM (`xczu5ev-sfvc784-2-i`) and is synthesised with **Vivado 2022.2**.

## Repository structure

```
mnist-nn-kv260/
├── rtl/                    # Synthesisable RTL
│   ├── mnist_nn.sv         # Top-level with 5-state control FSM
│   ├── fully_connected_layer.sv
│   ├── argmax_unit.sv
│   └── relu_layer.sv
├── tb/
│   └── tb_mnist_nn.sv      # System-level testbench (real MNIST images)
├── constraints/
│   └── kv260.xdc           # 100 MHz clock + I/O timing
├── hardware_weights/       # Trained Q15 weights as $readmemh hex files
│   ├── weights_l1.mem      # FC1: 784×128 = 100352 entries
│   ├── biases_l1.mem       # FC1: 128 entries
│   ├── weights_l2.mem      # FC2: 128×10 = 1280 entries
│   └── biases_l2.mem       # FC2: 10 entries
├── sim/                    # Test images (one per digit, pre-generated)
│   └── test_digit_N.hex
└── scripts/
    └── generate_test_image.py
```

## Architecture

```
input_image[784 × uint8]
        │
        ▼  zero-extend to int16 (no scaling)
   FC Layer 1  (784 → 128)   32-bit accumulator   weights_l1 / biases_l1
        │
        ▼  ReLU (combinational, 32-bit)
   FC Layer 2  (128 → 10)    48-bit accumulator   weights_l2 / biases_l2
        │
        ▼
   Argmax (10 × 48-bit scores)
        │
        ▼
  predicted_digit [3:0]
```

**Datapath details:**
- Pixels are `uint8` zero-extended to `int16` — no normalisation or scaling.
- Weights and biases are `int16` in Q15 format loaded from `.mem` files via `$readmemh`.
- FC1 uses a 32-bit accumulator (`int16 × int16`). Theoretically overflows for worst-case inputs (784 × 255 × 32767 ≈ 6.5 × 10⁹ > 2³²) but in practice trained weights are small enough that overflow does not occur.
- FC2 uses a 48-bit accumulator (`int32 × int16`) — no overflow possible.
- Argmax operates on raw 48-bit scores so absolute scale is irrelevant.

**Top-level FSM:** `IDLE → LAYER1_RUN → LAYER2_RUN → ARGMAX_RUN → DONE`

**Fully-connected layer FSM:** `IDLE → BIAS_WAIT → LOAD_BIAS → MAC → SAVE → DONE`

## Running simulation (Vivado XSim)

**Step 1 — Generate test images** (only needed once, or when re-training):

```bash
python scripts/generate_test_image.py
```

Requires `torchvision` (`pip install torchvision`). Falls back to downloading raw MNIST binaries automatically if torchvision is unavailable. Writes `sim/test_digit_0.hex` … `sim/test_digit_9.hex`.

**Step 2 — Set up a Vivado project:**

1. Create a new RTL project targeting `xczu5ev-sfvc784-2-i` (KV260 SOM).
2. Add all files in `rtl/` as design sources.
3. Add `tb/tb_mnist_nn.sv` as the simulation source.
4. Add `constraints/kv260.xdc` as a constraint.
5. Set `tb_mnist_nn` as the simulation top.

**Step 3 — Run simulation:**

In the XSim working directory (typically `<project>.sim/sim_1/behav/xsim/`) copy or symlink:
- `hardware_weights/` directory
- `sim/` directory

Then launch **Run Simulation → Run Behavioral Simulation**. Expected output:

```
PASS Digit 0: predicted=0 (expected=0)
PASS Digit 1: predicted=1 (expected=1)
...
PASS Digit 9: predicted=9 (expected=9)
All tests done.
```

## Synthesis and implementation

Open the Vivado project, run **Run Synthesis** then **Run Implementation**. The `.xdc` constrains the clock to 100 MHz (PS FCLK_CLK0). For standalone PL use, tie `clk` to a Pmod differential clock or a MMCM output. Pmod debug pin assignments are included (commented out) in `constraints/kv260.xdc`.

## Known limitations

- **FC1 accumulator overflow risk:** The 32-bit accumulator is theoretically insufficient for worst-case inputs. Upgrading FC1 to a 48-bit accumulator (matching FC2) would eliminate this risk entirely.
- **`done` is a one-cycle pulse.** The top-level FSM asserts `done` for exactly one clock cycle before returning to `IDLE`. Sample it on the rising edge.
- **No AXI interface.** The design exposes raw ports. Wrapping it in an AXI-Lite slave is required for PS integration via a block design.
- **Weights are for a specific trained model.** Re-generating `.mem` files requires re-training and re-quantising to Q15.
