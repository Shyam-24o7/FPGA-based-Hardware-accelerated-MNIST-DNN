#!/usr/bin/env bash
# Bit-exact RTL simulation with Verilator.
#   fpga/sim/run_sim.sh dnn|cnn [N_IMG] [extra defines, e.g. -DSTALL -DPACK=0 -DB=4 -DTP]
set -euo pipefail
MODEL=${1:-dnn}
N_IMG=${2:-32}
shift $(( $# > 2 ? 2 : $# ))
HERE=$(cd "$(dirname "$0")" && pwd)
FPGA=$(dirname "$HERE")
BUILD=$HERE/build_$MODEL
DEFS="-DN_IMG=$N_IMG"
[ "$MODEL" = cnn ] && DEFS="$DEFS -DCNN"
verilator --binary --timing -j 0 -Wno-fatal -Wno-WIDTH -Wno-UNUSED -Wno-DECLFILENAME \
    --top-module tb_top $DEFS "$@" -Mdir "$BUILD" -o Vtb_top \
    -I"$FPGA/rtl" -I"$FPGA/mem" "$FPGA"/rtl/*.sv "$FPGA/tb/tb_top.sv" > "$BUILD.log" 2>&1 \
    || { tail -40 "$BUILD.log"; exit 1; }
cd "$FPGA" && "$BUILD/Vtb_top"
