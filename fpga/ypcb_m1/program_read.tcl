# Program the YPCB M1 smoke-test bitstream over DLC10 and assert the VIO result.
# Run: vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/program_read.tcl
set here [file normalize [file dirname [info script]]]
source [file join $here check_smoke.tcl]
set profile m1
if {[llength $argv] > 1 || ([llength $argv] && [lindex $argv 0] ni {m1 freeane})} {
    error "expected profile m1 or freeane"
}
set bit  [file join $here build ypcb_m1.runs impl_1 ypcb_m1_smoke.bit]
set ltx  [file join $here ypcb_m1_smoke.ltx]
if {[lindex $argv 0] eq "freeane"} {
    set profile freeane
    set bit [file join $here build freeane ypcb_m1.runs impl_1 ypcb_m1_smoke.bit]
    set ltx [file join $here build freeane freeane.ltx]
}
if {![file exists $bit]} { error "missing $bit; run build.tcl first" }
if {![file exists $ltx]} { error "missing $ltx; run build.tcl first" }

set bit_sha [lindex [exec sha256sum $bit] 0]
set ltx_sha [lindex [exec sha256sum $ltx] 0]
puts "PROFILE: $profile"
puts "BIT_SHA256: $bit_sha"
puts "LTX_SHA256: $ltx_sha"
open_hw_manager
connect_hw_server -allow_non_jtag
if {[catch {get_hw_targets} targets] || [llength $targets] == 0} {
    error "no JTAG hardware targets visible; check the DLC10 USB attachment"
}
open_hw_target [lindex $targets 0]
set target [current_hw_target]
set dev [lindex [get_hw_devices xc7k480t_0] 0]
if {$dev eq ""} { error "no xc7k480t_0 on the JTAG chain" }
# Copy the display names as plain Tcl strings before closing the manager;
# hardware-manager handles stringify to "null" after teardown.
set target_name [format %s $target]
set dev_name [format %s $dev]
current_hw_device $dev
set part unknown
catch {set part [get_property PART $dev]}
puts "TARGET: $target_name"
puts "DEVICE: $dev_name"
puts "PART: $part"
set_property PROBES.FILE $ltx $dev
set_property PROGRAM.FILE $bit $dev
refresh_hw_device -update_hw_probes true $dev
program_hw_devices $dev
puts "PROGRAMMED: $dev_name"
refresh_hw_device -update_hw_probes true $dev
after 2000

set vios [get_hw_vios -of_objects $dev]
if {[llength $vios] != 1} { error "expected one VIO on $dev" }
set v [lindex $vios 0]
refresh_hw_vio $v
set snapshot {}
foreach p [get_hw_probes -of_objects $v] {
    if {[catch {get_property INPUT_VALUE $p} val]} { continue }
    set name [get_property NAME $p]
    lappend snapshot $name $val
    puts "PROBE $name = $val"
}
close_hw_target
disconnect_hw_server
close_hw_manager
check_smoke $profile $snapshot
set fields [dict create \
    profile    $profile \
    timestamp  [clock format [clock seconds] -gmt 1 -format {%Y-%m-%dT%H:%M:%SZ}] \
    target     $target_name \
    device     $dev_name \
    part       $part \
    bit_sha256 $bit_sha \
    ltx_sha256 $ltx_sha \
    result     pass]
foreach {name val} $snapshot { dict set fields probe_$name $val }
set receipt [file join [file dirname $bit] qualification.json]
write_receipt $receipt $fields
puts "RECEIPT: $receipt"
puts "HARDWARE PASS: 9/9 [string toupper $profile] vectors matched on $dev_name"
