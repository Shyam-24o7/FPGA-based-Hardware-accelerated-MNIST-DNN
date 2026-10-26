# Out-of-context synthesis + implementation of one design point for the KV260.
#
#   cd fpga
#   vivado -mode batch -nojournal -source syn/build.tcl -tclargs <top>
#
# <top> is dnn_top or cnn_top (latency points, B = 1), or dnn_tp_top or cnn_tp_top
# (throughput points: wrappers in syn/ that include mem/<design>_params.svh written by
# model/export.py). Run from fpga/ so that the $readmemh paths "mem/..." resolve.
# Reports go to syn/out/<top>/. One run needs up to ~9 GB of RAM (the DNN latency point
# up to ~15 GB with older RTL); run one at a time on a 16 GB machine.

set top  [lindex $argv 0]
set here [file dirname [file normalize [info script]]]
set fpga [file dirname $here]
set out  $here/out/$top
set part xck26-sfvc784-2LV-c
file mkdir $out
set_param general.maxThreads 8

read_verilog -sv [glob $fpga/rtl/*.sv]
if {[string match "*_tp_top" $top]} { read_verilog -sv $here/$top.sv }
read_xdc -mode out_of_context $here/clk.xdc

# -keep_equivalent_registers: the identical operand registers of every dot_packed lane
# would otherwise be merged into one high-fanout register that misses 200 MHz; kept
# separate, each one is absorbed into its DSP48E2's input register.
synth_design -top $top -part $part -mode out_of_context -keep_equivalent_registers \
             -include_dirs [list $fpga/mem]
report_utilization -file $out/synth_util.rpt
report_utilization -hierarchical -hierarchical_depth 2 -file $out/synth_util_hier.rpt
report_timing_summary -file $out/synth_timing.rpt

opt_design
place_design
phys_opt_design
route_design
report_utilization -file $out/impl_util.rpt
report_utilization -hierarchical -hierarchical_depth 2 -file $out/impl_util_hier.rpt
report_timing_summary -max_paths 10 -file $out/impl_timing.rpt
report_power -file $out/impl_power.rpt
puts "done: reports in $out"
