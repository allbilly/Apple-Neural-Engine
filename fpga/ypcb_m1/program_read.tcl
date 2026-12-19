# Program the YPCB M1 smoke-test bitstream over DLC10 and assert the VIO result.
# Run: vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/program_read.tcl
set here [file normalize [file dirname [info script]]]
set bit  [file join $here build ypcb_m1.runs impl_1 ypcb_m1_smoke.bit]
set ltx  [file join $here ypcb_m1_smoke.ltx]
if {[lindex $argv 0] eq "freeane"} {
    set bit [file join $here build freeane ypcb_m1.runs impl_1 ypcb_m1_smoke.bit]
    set ltx [file join $here build freeane freeane.ltx]
}
if {![file exists $bit]} { error "missing $bit; run build.tcl first" }
if {![file exists $ltx]} { error "missing $ltx; run build.tcl first" }

open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target
set dev [lindex [get_hw_devices xc7k480t_0] 0]
if {$dev eq ""} { error "no xc7k480t_0 on the JTAG chain" }
current_hw_device $dev
set_property PROBES.FILE $ltx $dev
set_property PROGRAM.FILE $bit $dev
refresh_hw_device -update_hw_probes true $dev
program_hw_devices $dev
puts "PROGRAMMED: $dev"
refresh_hw_device -update_hw_probes true $dev
after 2000

set pass_val -1
set done_val -1
set idx_val  -1
set seen {}
foreach v [get_hw_vios -of_objects $dev] {
    refresh_hw_vio $v
    foreach p [get_hw_probes -of_objects $v] {
        if {[catch {get_property INPUT_VALUE $p} val]} { continue }
        set name [get_property NAME $p]
        lappend seen $name
        puts "PROBE $name = $val"
        switch -- $name {
            pass       { set pass_val $val }
            done       { set done_val $val }
            test_idx   { set idx_val  $val }
        }
    }
}
if {[lsearch -exact $seen pass] < 0} {
    error "VIO probes not found; expected pass/last_result/test_idx/done"
}
if {$pass_val != 1 || $done_val != 1 || $idx_val != 9} {
    error "M1 hardware smoke test FAILED: pass=$pass_val done=$done_val test_idx=$idx_val"
}
puts "HARDWARE PASS: 9/9 M1 vectors matched on $dev"
close_hw_target
disconnect_hw_server
close_hw_manager
