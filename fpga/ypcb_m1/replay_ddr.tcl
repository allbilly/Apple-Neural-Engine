# Run the LiteDRAM self-calibration check and per-channel BIST over JTAG AXI.
# Run against an already programmed ypcb_ddr image:
#   vivado -mode batch -nolog -nojournal -source fpga/ypcb_m1/replay_ddr.tcl
# The DDR image has no VIO; all state is read from the LiteDRAM CSR block.
set here [file normalize [file dirname [info script]]]
set beats 65536
set recal 0
if {[llength $argv] >= 1} { set beats [lindex $argv 0] }
if {[llength $argv] == 2 && [lindex $argv 1] eq "recal"} { set recal 1 }
if {![string is integer -strict $beats] || $beats < 1} { error "beats must be a positive integer" }

open_hw_manager
connect_hw_server
open_hw_target
set dev [get_hw_devices xc7k480t_0]
if {[llength $dev] != 1} { error "expected one XC7K480T" }
current_hw_device $dev
refresh_hw_device $dev
set target_name [format %s [current_hw_target]]
set dev_name [format %s $dev]
set part unknown
catch {set part [get_property PART $dev]}
set axi [get_hw_axis -of_objects $dev]
if {[llength $axi] != 1} { error "expected one JTAG AXI bridge" }
set fields [dict create target $target_name device $dev_name part $part beats $beats]

proc transfer {address {data ""}} {
    global axi
    if {$data eq ""} {
        set txn [create_hw_axi_txn -force ddr_read $axi -type read -address $address -len 1]
    } else {
        set txn [create_hw_axi_txn -force ddr_write $axi -type write -address $address -len 1 -data $data]
    }
    run_hw_axi -quiet $txn
    if {$data eq ""} {
        set word [get_property DATA $txn]
        if {![regexp {^[0-9a-fA-F]{8}$} $word]} { error "invalid AXI response: $word" }
        return [string tolower $word]
    }
}

proc read32 {addr} { return [expr {[scan [transfer [format %08x $addr]] %x]}] }
proc write32 {addr value} { transfer [format %08x $addr] [format %08x $value] }

# Release the CPU if it is held, then wait for self-calibration: selfcal_state
# bit 7 is done and each channel's 2-bit state is 2 (ok).
set status [read32 0x8008]
puts [format "SELFCAL status=0x%08x" $status]
if {$status & 1} {
    puts "SELFCAL held; releasing"
    write32 0x8000 0
}
if {$recal} {
    puts "SELFCAL recalibrating"
    write32 0x8000 1
    write32 0x800c 0
    write32 0x8000 0
    after 2000
}
set deadline [expr {[clock milliseconds] + 120000}]
while 1 {
    set state [read32 0x800c]
    if {$state & 0x80} break
    if {[clock milliseconds] > $deadline} {
        error [format "self-calibration timeout: selfcal_state=0x%08x" $state]
    }
}
# 2 bits per channel in bits 1:0 (channel 0) and 3:2 (channel 1),
# each channel's error code at bits 15:8 / 23:16, done at bit 7.
set ch0 [expr {$state & 3}]
set ch1 [expr {($state >> 2) & 3}]
set err0 [expr {($state >> 8) & 0xff}]
set err1 [expr {($state >> 16) & 0xff}]
puts [format "SELFCAL state=0x%08x done=1 ch0=%d ch1=%d err0=%d err1=%d" \
    $state $ch0 $ch1 $err0 $err1]
dict set fields selfcal_status [format %08x $status]
dict set fields selfcal_state [format %08x $state]
if {$ch0 != 2 || $ch1 != 2} { error "self-calibration failed (2 = ok)" }
foreach {name base} {ch0 0x1000 ch1 0x1800} {
    set ready [read32 $base]
    puts "CAL $name ready=$ready"
    dict set fields cal_$name $ready
    if {$ready != 1} { puts "WARNING: $name cal_ready is not set; BIST checks the memory itself" }
}

set failures 0
foreach {name base} {ch0 0x0000 ch1 0x0800} {
    foreach dmode {0 2} {
    foreach mode [list $dmode [expr {$dmode | 1}]] {
        set label [expr {$mode & 1 ? ($mode & 2 ? "adr_c" : "rnd_c") : ($mode & 2 ? "adr_w" : "rnd_w")}]
        write32 [expr {$base+0x08}] 0
        write32 [expr {$base+0x0c}] $beats
        write32 [expr {$base+0x04}] $mode
        write32 [expr {$base+0x10}] 0x89abcdef
        write32 [expr {$base+0x14}] 0x01234567
        write32 [expr {$base+0x00}] 1
        set deadline [expr {[clock milliseconds] + 120000}]
        while {![read32 [expr {$base+0x18}]]} {
            if {[clock milliseconds] > $deadline} { error "$name BIST $label timeout" }
        }
        set done  [read32 [expr {$base+0x18}]]
        set ticks [read32 [expr {$base+0x1c}]]
        set got   [read32 [expr {$base+0x20}]]
        set errors [read32 [expr {$base+0x24}]]
        set lanes {}
        for {set lane 0} {$lane < 9} {incr lane} {
            set n [read32 [expr {$base+0x28+4*$lane}]]
            if {$n} { lappend lanes "lane$lane=$n" }
        }
        set bits {}
        for {set i 0} {$i < 3} {incr i} { lappend bits [read32 [expr {$base+0x4c+4*$i}]] }
        set mib [expr {$beats*64.0/(1<<20)}]
        puts [format "BIST %s %-5s beats=%d/%d ticks=%u errors=%d lanes={%s} bits={%s} (%.1f MiB)" \
            $name $label $got $beats $ticks $errors [join $lanes ,] \
            [join [lmap v $bits {format %08x $v}] ,] $mib]
        dict set fields ${name}_${label}_beats $got
        dict set fields ${name}_${label}_ticks $ticks
        dict set fields ${name}_${label}_errors $errors
        dict set fields ${name}_${label}_lanes [join $lanes ,]
        if {$got != $beats} { incr failures }
        if {$mode & 1 && $errors != 0} { incr failures }
    }
    }
}
puts [format "ECC ch0 sec=%d ded=%d ch1 sec=%d ded=%d" \
    [read32 0x3808] [read32 0x380c] [read32 0x4008] [read32 0x400c]]
close_hw_target
disconnect_hw_server
close_hw_manager
if {$failures} { error "DDR qualification failed: $failures BIST result(s) wrong" }
dict set fields result pass
dict set fields timestamp [clock format [clock seconds] -gmt 1 -format {%Y-%m-%dT%H:%M:%SZ}]
set receipt [file join $here build ddr qualification.json]
file mkdir [file dirname $receipt]
set fh [open $receipt w]
puts $fh "\{"
set first 1
dict for {key value} $fields {
    if {!$first} { puts $fh "," }
    set first 0
    puts $fh "  \"$key\": \"$value\""
}
puts $fh "\}"
close $fh
puts "RECEIPT: $receipt"
puts "DDR PASS: both channels wrote and verified $beats beats"
