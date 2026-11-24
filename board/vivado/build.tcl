# Build the TPU bitstream and hardware platform (XSA) for the Blackboard.
#
#   vivado -mode batch -source board/vivado/build.tcl          (from the repo root)
#
# Block design (same shape as ~/DMA_Test, which runs dma_display on the board):
#
#   PS7 M_AXI_GP0 -> AXI Interconnect -> M00: AXI DMA S_AXI_LITE  0x4040_0000
#                                     -> M01: tpu_0 s_axi         0x43C0_0000
#   AXI DMA M_AXI_MM2S -> AXI Interconnect -> PS7 S_AXI_HP0 (DDR)
#   AXI DMA M_AXIS_MM2S (64-bit) -> tpu_0 s_axis
#   tpu_0 sw/seg/an -> board pins (tpu_board.xdc)
#   everything on FCLK_CLK0 (FCLK_MHZ, default 90 -> 90.9 MHz; see below)
#
# Outputs in board/build/ (gitignored): tpu_board.bit, tpu_board.xsa,
# utilization.rpt, timing.rpt, and the Vivado project in tpu_board/.
# Environment: JOBS = parallel jobs (default 8); FCLK_MHZ = requested PL clock
# (default 90, which the PS makes as 1000 MHz / 11 = 90.9 MHz). At 100 MHz the
# unmodified RTL misses timing by about 0.4 ns in the ACTIVATE requantize stage
# (relu_child: round, shift and clip in one cycle); 90.9 MHz closes it.

set here [file normalize [file dirname [info script]]]
set repo [file normalize $here/../..]
set out  $repo/board/build
set proj tpu_board
set part xc7z007sclg400-1
set jobs [expr {[info exists ::env(JOBS)] ? $::env(JOBS) : 8}]
set fclk [expr {[info exists ::env(FCLK_MHZ)] ? $::env(FCLK_MHZ) : 90}]

set TPU_BASE 0x43C00000
set DMA_BASE 0x40400000

file mkdir $out
create_project -force $proj $out/$proj -part $part

# ------------------------------------------------------------------ Sources
set rtl [list $repo/RTL/src/tpu_pkg.sv]
foreach f [lsort [glob $repo/RTL/src/*.sv]] {
    if {[file tail $f] ne "tpu_pkg.sv"} { lappend rtl $f }
}
lappend rtl $repo/RTL/src/tpu_top.v \
            $repo/examples/counter/display_num.sv \
            $repo/examples/counter/mx4_decoder.sv \
            $repo/examples/counter/single_decoder.sv
add_files -norecurse $rtl
add_files -fileset constrs_1 -norecurse $here/tpu_board.xdc
update_compile_order -fileset sources_1

# ------------------------------------------------------------ Block design
source $here/ps7_blackboard.tcl
create_bd_design tpu_bd

set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]
apply_ps7_blackboard $ps
set_property CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $fclk $ps
set fclk_actual [get_property CONFIG.PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ $ps]
puts "FCLK_CLK0 requested $fclk MHz, actual $fclk_actual MHz"
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} $ps

# MM2S only, no scatter-gather, 64-bit memory side and stream, 23-bit length
# register (the largest program stream is 57,472 bytes).
set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_s2mm {0} \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_length_width {23} \
    CONFIG.c_m_axi_mm2s_data_width {64} \
    CONFIG.c_m_axis_mm2s_tdata_width {64} \
    CONFIG.c_mm2s_burst_size {16} \
] $dma

set tpu [create_bd_cell -type module -reference tpu_top tpu_0]

set periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps7_0_axi_periph]
set_property CONFIG.NUM_MI {2} $periph
set memic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 axi_mem_intercon]
set_property CONFIG.NUM_MI {1} $memic
set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_0_100M]

connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins ps7_0_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_0_axi_periph/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins ps7_0_axi_periph/M01_AXI] [get_bd_intf_pins tpu_0/s_axi]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_mem_intercon/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_mem_intercon/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins tpu_0/s_axis]

connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] \
    [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
    [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK] \
    [get_bd_pins rst_ps7_0_100M/slowest_sync_clk] \
    [get_bd_pins ps7_0_axi_periph/ACLK] \
    [get_bd_pins ps7_0_axi_periph/S00_ACLK] \
    [get_bd_pins ps7_0_axi_periph/M00_ACLK] \
    [get_bd_pins ps7_0_axi_periph/M01_ACLK] \
    [get_bd_pins axi_mem_intercon/ACLK] \
    [get_bd_pins axi_mem_intercon/S00_ACLK] \
    [get_bd_pins axi_mem_intercon/M00_ACLK] \
    [get_bd_pins axi_dma_0/s_axi_lite_aclk] \
    [get_bd_pins axi_dma_0/m_axi_mm2s_aclk] \
    [get_bd_pins tpu_0/clk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins rst_ps7_0_100M/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps7_0_100M/interconnect_aresetn] \
    [get_bd_pins ps7_0_axi_periph/ARESETN] \
    [get_bd_pins axi_mem_intercon/ARESETN]
connect_bd_net [get_bd_pins rst_ps7_0_100M/peripheral_aresetn] \
    [get_bd_pins ps7_0_axi_periph/S00_ARESETN] \
    [get_bd_pins ps7_0_axi_periph/M00_ARESETN] \
    [get_bd_pins ps7_0_axi_periph/M01_ARESETN] \
    [get_bd_pins axi_mem_intercon/S00_ARESETN] \
    [get_bd_pins axi_mem_intercon/M00_ARESETN] \
    [get_bd_pins axi_dma_0/axi_resetn] \
    [get_bd_pins tpu_0/aresetn]

create_bd_port -dir I -from 1 -to 0 sw
create_bd_port -dir O -from 7 -to 0 seg
create_bd_port -dir O -from 3 -to 0 an
connect_bd_net [get_bd_ports sw]  [get_bd_pins tpu_0/sw]
connect_bd_net [get_bd_ports seg] [get_bd_pins tpu_0/seg]
connect_bd_net [get_bd_ports an]  [get_bd_pins tpu_0/an]
# led_running / led_done / led_error are left unconnected (no LED pins in the
# XDC); STATUS carries the same three bits.

# Addresses: let Vivado map everything, then pin the two peripherals so the
# firmware's defaults match.
assign_bd_address
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces processing_system7_0/Data]] {
    if {[string match *tpu_0* $seg]} {
        set_property offset $TPU_BASE $seg
        set_property range 4K $seg
    } elseif {[string match *axi_dma_0* $seg]} {
        set_property offset $DMA_BASE $seg
        set_property range 64K $seg
    }
}
foreach seg [get_bd_addr_segs] {
    puts "ADDR [format %-60s $seg] offset [get_property OFFSET $seg] range [get_property RANGE $seg]"
}

validate_bd_design
save_bd_design

set bd_file [get_files tpu_bd.bd]
set_property synth_checkpoint_mode None $bd_file
generate_target all $bd_file
set wrapper [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper
set_property top tpu_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ---------------------------------------------------------------- Implement
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    error "synthesis failed; see $out/$proj/$proj.runs/synth_1/runme.log"
}
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "implementation failed; see $out/$proj/$proj.runs/impl_1/runme.log"
}

open_run impl_1
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/utilization_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]

file copy -force $out/$proj/$proj.runs/impl_1/tpu_bd_wrapper.bit $out/tpu_board.bit
write_hw_platform -fixed -include_bit -force $out/tpu_board.xsa

puts "BUILD DONE  FCLK $fclk_actual MHz  WNS $wns ns  WHS $whs ns"
puts "  bitstream $out/tpu_board.bit"
puts "  platform  $out/tpu_board.xsa"
if {$wns < 0 || $whs < 0} {
    puts "WARNING: timing is not met at $fclk_actual MHz; see $out/timing.rpt"
}
