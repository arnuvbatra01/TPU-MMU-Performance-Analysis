# Program the Blackboard over JTAG and start the TPU demo: the same steps as
# Vitis's Run button (see ~/workspace/IDE.log), with this repo's files.
#
#   xsct board/firmware/run.tcl              (from the repo root, board plugged in)
#
# Open the UART first (115200 8N1), e.g. python -m serial.tools.miniterm /dev/ttyUSB1 115200.
# ps7_init comes from this design's XSA: it sets the PL clock, so do not reuse
# the one from DMA_Test.

set here [file normalize [file dirname [info script]]]
set repo [file normalize $here/../..]
set bit  $repo/board/build/tpu_board.bit
set xsa  $repo/board/build/tpu_board.xsa
set ws   $repo/board/build/vitis
set elf  $ws/tpu_demo/Release/tpu_demo.elf
set init [lindex [glob -nocomplain $ws/tpu_plat/hw/ps7_init.tcl $ws/tpu_plat/export/tpu_plat/hw/ps7_init.tcl] 0]

foreach f [list $bit $xsa $elf $init] {
    if {$f eq "" || ![file exists $f]} { error "missing [expr {$f eq {} ? {ps7_init.tcl} : $f}]: run board/firmware/build.tcl first" }
}

connect
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 3000
targets -set -nocase -filter {name =~ "xc7z*"}
fpga -file $bit
targets -set -nocase -filter {name =~ "APU*"}
loadhw -hw $xsa -mem-ranges [list {0x40000000 0xbfffffff}] -regs
configparams force-mem-access 1
source $init
ps7_init
ps7_post_config
targets -set -nocase -filter {name =~ "*A9*#0"}
dow $elf
configparams force-mem-access 0
con
puts "tpu_demo is running; its output is on the UART"
