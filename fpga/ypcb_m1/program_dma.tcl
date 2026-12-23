# Program the YPCB M1-DMA board image over DLC10 (volatile JTAG load).
# Run: vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/program_dma.tcl
set here [file normalize [file dirname [info script]]]
set bit [file join $here build dma ypcb_dma.runs impl_1 ypcb_dma.bit]
if {![file exists $bit]} { error "missing $bit; run build.tcl -tclargs dma first" }
puts "BIT_SHA256: [lindex [exec sha256sum $bit] 0]"
open_hw_manager
connect_hw_server -allow_non_jtag
if {[catch {get_hw_targets} targets] || [llength $targets] == 0} {
    error "no JTAG hardware targets visible; check the DLC10 USB attachment"
}
open_hw_target [lindex $targets 0]
set dev [lindex [get_hw_devices xc7k480t_0] 0]
if {$dev eq ""} { error "no xc7k480t_0 on the JTAG chain" }
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
puts "PROGRAMMED: [format %s $dev]"
close_hw_target
disconnect_hw_server
close_hw_manager
