# Build the M1/H13 ANE smoke-test bitstream for the YPCB (XC7K480T).
# Core clock: 12.5 MHz (SYS_CLK 50 MHz / 4).
# Run: vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/build.tcl
#      vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/build.tcl -tclargs freeane
#      vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/build.tcl -tclargs bulk
set here [file normalize [file dirname [info script]]]
set repo [file normalize [file join $here .. ..]]
set out  [file join $here build]
set profile m1
set project ypcb_m1
set top ypcb_m1_smoke
if {[lindex $argv 0] eq "freeane"} {
    set profile core
    set out [file join $here build freeane]
}
if {[lindex $argv 0] eq "bulk"} {
    set profile bulk
    set out [file join $here build bulk]
    set project ypcb_bulk
    set top ypcb_bulk
}
if {[lindex $argv 0] eq "ddr"} {
    set profile ddr
    set out [file join $here build ddr]
    set project ypcb_ddr
    set top ypcb_ddr
}
if {[lindex $argv 0] eq "dma"} {
    set profile dma
    set out [file join $here build dma]
    set project ypcb_dma
    set top ypcb_dma
}
if {[lindex $argv 0] eq "bulk4"} {
    set profile bulk4
    set out [file join $here build bulk4]
    set project ypcb_bulk4
    set top ypcb_bulk4
}
set part xc7k480tffg1156-2

create_project -force $project $out -part $part
if {$profile eq "ddr"} {
    # The generated LiteDRAM core and its pin/clock constraints live in the
    # openTPU YPCB reference checkout (OPENTPU, default ~/openTPU).
    set opentpu [expr {[info exists ::env(OPENTPU)] ? $::env(OPENTPU) : [file join $env(HOME) openTPU]}]
    set lddir [file join $opentpu boards ypcb-00338 litedram]
    add_files -norecurse [list [file join $here ypcb_ddr.sv] [file join $lddir otpu_litedram.v]]
    add_files -norecurse [file join $lddir otpu_litedram_mem.init]
    set_property FILE_TYPE {Memory Initialization Files} [get_files otpu_litedram_mem.init]
    set phy_place [file join $opentpu boards ypcb-00338 constraints otpu_ddr_phy_place.tcl]
    add_files -fileset constrs_1 -norecurse [list [file join $here ypcb_ddr.xdc] \
        [file join $lddir otpu_litedram.xdc] $phy_place]
    # The PHY flops must sit beside their OSERDES; run this on the linked
    # netlist, as the openTPU reference flow does.
    set_property PROCESSING_ORDER LATE [get_files $phy_place]
    set_property USED_IN_SYNTHESIS false [get_files $phy_place]
} elseif {$profile in {bulk bulk4}} {
    set topfile [file join $here ypcb_$profile.sv]
    add_files -norecurse [concat [glob [file join $repo rtl freeane *.sv]] \
        [glob [file join $repo rtl core *.sv]] [list $topfile]]
    add_files -fileset constrs_1 -norecurse [list [file join $here ypcb_bulk.xdc]]
} elseif {$profile eq "dma"} {
    add_files -norecurse [concat [glob [file join $repo rtl m1 *.sv]] \
        [glob [file join $repo rtl dma *.sv]] [list [file join $here ypcb_dma.sv]]]
    add_files -fileset constrs_1 -norecurse [list [file join $here ypcb_dma.xdc]]
} else {
    add_files -norecurse [concat [glob [file join $repo rtl $profile *.sv]] [list [file join $here ypcb_m1_smoke.sv]]]
    add_files -fileset constrs_1 -norecurse [list [file join $here ypcb_m1_smoke.xdc]]
}
if {$profile eq "core"} {
    set_property verilog_define FREEANE_SMOKE [current_fileset]
}
set_property top $top [current_fileset]

if {$profile in {bulk bulk4 ddr dma}} {
    # JTAG-to-AXI master at the 50 MHz board clock.  bulk4 uses AXI4 (INCR
    # bursts); the others use AXI4-Lite.
    create_ip -name jtag_axi -vendor xilinx.com -library ip -version 1.2 -module_name jtag_axi_0
    set cfg [list CONFIG.M_AXI_ADDR_WIDTH {32} CONFIG.M_AXI_DATA_WIDTH {32} \
        CONFIG.SIGNAL_CLOCK.FREQ_HZ {50000000}]
    if {$profile eq "bulk4"} {
        lappend cfg CONFIG.PROTOCOL {0} CONFIG.M_HAS_BURST {1} \
            CONFIG.WR_TXN_QUEUE_LENGTH {16} CONFIG.RD_TXN_QUEUE_LENGTH {16}
    } else {
        lappend cfg CONFIG.PROTOCOL {2}
    }
    set_property -dict $cfg [get_ips jtag_axi_0]
    generate_target all [get_ips jtag_axi_0]
} else {
    create_ip -name vio -vendor xilinx.com -library ip -version 3.0 -module_name vio_0
    set_property -dict [list \
        CONFIG.C_NUM_PROBE_IN {4} \
        CONFIG.C_PROBE_IN0_WIDTH {1} \
        CONFIG.C_PROBE_IN1_WIDTH {16} \
        CONFIG.C_PROBE_IN2_WIDTH {4} \
        CONFIG.C_PROBE_IN3_WIDTH {1} \
    ] [get_ips vio_0]
    generate_target all [get_ips vio_0]
}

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
puts "BITSTREAM: [file join $out ${project}.runs impl_1 ${top}.bit]"
puts "WNS:       [get_property STATS.WNS [get_runs impl_1]] ns"
if {$profile ni {bulk bulk4 ddr dma}} {
    open_run impl_1
    set probes [file join $here ypcb_m1_smoke.ltx]
    if {$profile eq "core"} { set probes [file join $out freeane.ltx] }
    write_debug_probes -force $probes
    puts "PROBES:    $probes"
}
close_project
