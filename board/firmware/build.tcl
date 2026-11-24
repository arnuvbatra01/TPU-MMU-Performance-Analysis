# Build the bare-metal TPU demo (board/firmware/src) against the XSA from
# board/vivado/build.tcl, with the classic Vitis flow (xsct): the same steps
# that made ~/workspace/blackboard_platv3, plus the app.
#
#   xsct board/firmware/build.tcl            (from the repo root)
#
# Needs MNIST/artifacts/*.h (python -m MNIST.build_all) and board/build/tpu_board.xsa.
# Output: board/build/vitis/tpu_demo/Release/tpu_demo.elf
# Starts from an empty board/build/vitis every time.

set here [file normalize [file dirname [info script]]]
set repo [file normalize $here/../..]
set xsa  $repo/board/build/tpu_board.xsa
set art  $repo/MNIST/artifacts
set ws   $repo/board/build/vitis

foreach f [list $xsa $art/program.h $art/weights.h $art/inputs.h $art/tpu_regs.h] {
    if {![file exists $f]} { error "missing $f" }
}
file delete -force $ws
file mkdir $ws
setws $ws

platform create -name tpu_plat -hw $xsa -proc ps7_cortexa9_0 -os standalone -out $ws
platform write
platform generate -domains
platform active tpu_plat
bsp reload
bsp config stdout ps7_uart_1
bsp config stdin ps7_uart_1
bsp write
bsp reload
catch {bsp regenerate}
platform generate

app create -name tpu_demo -platform tpu_plat -template {Empty Application(C)}
importsources -name tpu_demo -path $here/src
# Select Release before adding the include path: app config edits the active
# build configuration only.
app config -name tpu_demo build-config release
app config -name tpu_demo -add include-path $art
app build -name tpu_demo

set elf $ws/tpu_demo/Release/tpu_demo.elf
if {![file exists $elf]} { error "build failed: no $elf" }
puts "FIRMWARE DONE  $elf"
