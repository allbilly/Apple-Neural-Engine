set here [file normalize [file dirname [info script]]]
set rtl [file join $here .. .. rtl]
set out [file join $here build bulk]
create_project -force bulk $out -part xc7k480tffg1156-2
add_files -norecurse [concat [glob $rtl/core/*.sv] [glob $rtl/freeane/*.sv] [list $here/ypcb_bulk.sv]]
add_files -fileset constrs_1 -norecurse $here/ypcb_m1_smoke.xdc
set_property top ypcb_bulk [current_fileset]
create_ip -name jtag_axi -vendor xilinx.com -library ip -module_name jtag_axi_0
set_property CONFIG.PROTOCOL AXI4LITE [get_ips jtag_axi_0]
generate_target all [get_ips jtag_axi_0]
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "synthesis failed" }
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "implementation failed" }
open_run impl_1
report_utilization -hierarchical -file $out/utilization.rpt
report_timing_summary -file $out/timing.rpt
write_debug_probes -force $out/bulk.ltx
set slack [get_property STATS.WNS [get_runs impl_1]]
if {![string is double -strict $slack] || $slack < 0} { error "WNS: $slack" }
puts "BITSTREAM: $out/bulk.runs/impl_1/ypcb_bulk.bit"
close_project
