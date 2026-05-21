## =============================================================================
## Constraints: MNIST NN Accelerator on KV260 (xczu5ev-sfvc784-2-i)
## =============================================================================
##
## KV260 uses the PL clock from the PS via the FCLK_CLK0 net.
## Connect clk → FCLK_CLK0 in your block design, or use a MMCM/PLL.
##
## If implementing as a standalone PL design with external clock input:
##   - KV260 SOM oscillator on PL: no direct oscillator by default.
##   - Use PS FCLK or Pmod header differential clock.
##
## For AXI integration (PS → PL), tie clk to PS FCLK_CLK0 (100 MHz default).
## =============================================================================

# ------------------------------------------------------------------------------
# Primary clock constraint (PS FCLK_CLK0 at 100 MHz)
# In block design this comes from Zynq IP; set via create_clock on port
# ------------------------------------------------------------------------------
create_clock -period 10.000 -name sys_clk [get_ports clk]

# ------------------------------------------------------------------------------
# Input/Output timing (adjust for your I/O interface)
# ------------------------------------------------------------------------------
set_input_delay  -clock sys_clk 2.0 [get_ports {rst_n start input_image[*]}]
set_output_delay -clock sys_clk 2.0 [get_ports {done predicted_digit[*]}]

# ------------------------------------------------------------------------------
# False paths on async reset (if reset is from PS GPIO or button debounce)
# ------------------------------------------------------------------------------
set_false_path -from [get_ports rst_n]

# ------------------------------------------------------------------------------
# BRAM inference hints (UltraScale+ Vivado)
# Keep weight arrays in BRAM, not distributed RAM
# ------------------------------------------------------------------------------
set_property RAM_STYLE BLOCK [get_cells -hierarchical -filter {NAME =~ *weight_rom*}]
set_property RAM_STYLE BLOCK [get_cells -hierarchical -filter {NAME =~ *bias_rom*}]

# ------------------------------------------------------------------------------
# Pmod pins (optional: expose start/done/result on Pmod J2 for debug)
# KV260 Pmod J2 pins (from schematic):
#   J2.1  = A12   J2.2 = A13   J2.3 = B13   J2.4  = B14
#   J2.7  = D14   J2.8 = D15   J2.9 = E15   J2.10 = E16
# ------------------------------------------------------------------------------
# Uncomment to use Pmod debug output:
# set_property PACKAGE_PIN A12  [get_ports done]
# set_property IOSTANDARD  LVCMOS33 [get_ports done]
# set_property PACKAGE_PIN A13  [get_ports {predicted_digit[0]}]
# set_property IOSTANDARD  LVCMOS33 [get_ports {predicted_digit[0]}]
# set_property PACKAGE_PIN B13  [get_ports {predicted_digit[1]}]
# set_property IOSTANDARD  LVCMOS33 [get_ports {predicted_digit[1]}]
# set_property PACKAGE_PIN B14  [get_ports {predicted_digit[2]}]
# set_property IOSTANDARD  LVCMOS33 [get_ports {predicted_digit[2]}]
# set_property PACKAGE_PIN D14  [get_ports {predicted_digit[3]}]
# set_property IOSTANDARD  LVCMOS33 [get_ports {predicted_digit[3]}]

# ------------------------------------------------------------------------------
# Bitstream settings for KV260 SOM
# ------------------------------------------------------------------------------
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property CONFIG_VOLTAGE 1.8 [current_design]
