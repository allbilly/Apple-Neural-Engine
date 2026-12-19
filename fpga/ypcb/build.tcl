# Build the ANE mac_engine smoke test for the attached YPCB (XC7K480T).
#
# The DLC10 cable is a Xilinx programmer; it cannot load the Tang Nano Gowin
# `.fs`.  This flow uses the same rtl/core RTL on the Kintex-7 board so the ANE
# engine can still be exercised on the hardware that is actually connected.
#
# Run from anywhere:
#   vivado -mode batch -nolog -nojournal -source fpga/ypcb/build.tcl
set here [file normalize [file dirname [info script]]]
set repo [file normalize [file join $here .. ..]]
set out  [file join $here build]
set part xc7k480tffg1156-2

create_project -force ypcb_ane $out -part $part

add_files -norecurse [concat [glob -nocomplain [file join $repo rtl core *.sv]] [list [file join $here ypcb_ane_smoke.sv]]]
add_files -fileset constrs_1 -norecurse [list [file join $here ypcb_ane_smoke.xdc]]
set_property top ypcb_ane_smoke [current_fileset]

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
write_debug_probes -force [file join $here ypcb_ane_smoke.ltx]
puts "BITSTREAM: [file join $out ypcb_ane.runs impl_1 ypcb_ane_smoke.bit]"
puts "PROBES:    [file join $here ypcb_ane_smoke.ltx]"
puts "WNS:       [get_property STATS.WNS [get_runs impl_1]] ns"
close_project
