# Program the YPCB bulk-replay bitstream over DLC10 (volatile JTAG load).
# Run: vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/program_bulk.tcl
set here [file normalize [file dirname [info script]]]
set profile bulk
if {[llength $argv] == 1 && [lindex $argv 0] in {bulk bulk4}} { set profile [lindex $argv 0] }
set bit [file join $here build $profile ypcb_$profile.runs impl_1 ypcb_$profile.bit]
if {![file exists $bit]} { error "missing $bit; run build.tcl -tclargs bulk first" }
set bit_sha [lindex [exec sha256sum $bit] 0]
puts "BIT_SHA256: $bit_sha"
open_hw_manager
connect_hw_server -allow_non_jtag
if {[catch {get_hw_targets} targets] || [llength $targets] == 0} {
    error "no JTAG hardware targets visible; check the DLC10 USB attachment"
}
open_hw_target [lindex $targets 0]
set target [current_hw_target]
set dev [lindex [get_hw_devices xc7k480t_0] 0]
if {$dev eq ""} { error "no xc7k480t_0 on the JTAG chain" }
set target_name [format %s $target]
set dev_name [format %s $dev]
current_hw_device $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
puts "TARGET: $target_name"
puts "PROGRAMMED: $dev_name"
close_hw_target
disconnect_hw_server
close_hw_manager
