# Build the M1/H13 ANE smoke-test bitstream for the YPCB (XC7K480T).
# Core clock: 12.5 MHz (SYS_CLK 50 MHz / 4).
# Run: vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/build.tcl
set here [file normalize [file dirname [info script]]]
set repo [file normalize [file join $here .. ..]]
set out  [file join $here build]
set profile m1
if {[lindex $argv 0] eq "freeane"} {
    set profile core
    set out [file join $here build freeane]
}
set part xc7k480tffg1156-2

create_project -force ypcb_m1 $out -part $part
add_files -norecurse [concat [glob [file join $repo rtl $profile *.sv]] [list [file join $here ypcb_m1_smoke.sv]]]
if {$profile eq "core"} {
    set_property verilog_define FREEANE_SMOKE [current_fileset]
}
add_files -fileset constrs_1 -norecurse [list [file join $here ypcb_m1_smoke.xdc]]
set_property top ypcb_m1_smoke [current_fileset]

create_ip -name vio -vendor xilinx.com -library ip -version 3.0 -module_name vio_0
set_property -dict [list \
    CONFIG.C_NUM_PROBE_IN {4} \
    CONFIG.C_PROBE_IN0_WIDTH {1} \
    CONFIG.C_PROBE_IN1_WIDTH {16} \
    CONFIG.C_PROBE_IN2_WIDTH {4} \
    CONFIG.C_PROBE_IN3_WIDTH {1} \
] [get_ips vio_0]
generate_target all [get_ips vio_0]

launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    error "synthesis failed: [get_property STATUS [get_runs synth_1]]"
}
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "implementation failed: [get_property STATUS [get_runs impl_1]]"
}
open_run impl_1
if {$profile eq "core"} {
    report_timing_summary -file [file join $out timing.rpt]
    report_utilization -file [file join $out utilization.rpt]
    foreach stat {STATS.WNS STATS.WHS} {
        set slack [get_property $stat [get_runs impl_1]]
        if {![string is double -strict $slack] || !($slack >= 0)} {
            error "Missing or failing routed timing: $stat=$slack"
        }
    }
}
set probes [file join $here ypcb_m1_smoke.ltx]
if {$profile eq "core"} { set probes [file join $out freeane.ltx] }
write_debug_probes -force $probes
puts "BITSTREAM: [file join $out ypcb_m1.runs impl_1 ypcb_m1_smoke.bit]"
puts "PROBES:    $probes"
puts "WNS:       [get_property STATS.WNS [get_runs impl_1]] ns"
close_project
