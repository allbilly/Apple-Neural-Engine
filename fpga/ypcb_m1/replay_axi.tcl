# Run against an already programmed, dedicated board. Never reprogram on replay.
if {[llength $argv] ni {2 5}} { error "expected commands and readback paths or benchmark pair" }
open_hw_manager
connect_hw_server
open_hw_target
set dev [get_hw_devices xc7k480t_0]
if {[llength $dev] != 1} { error "expected one XC7K480T" }
current_hw_device $dev
refresh_hw_device $dev
set axi [get_hw_axis -of_objects $dev]
if {[llength $axi] != 1} { error "expected one JTAG AXI bridge" }
proc transfer {address {data ""}} {
    global axi
    if {$data eq ""} {
        set txn [create_hw_axi_txn -force bulk_read $axi -type read -address $address -len 1]
    } else {
        set txn [create_hw_axi_txn -force bulk_write $axi -type write -address $address -len 1 -data $data]
    }
    run_hw_axi -quiet $txn
    if {$data eq ""} {
        set word [get_property DATA $txn]
        if {![regexp {^[0-9a-fA-F]{8}$} $word]} { error "invalid AXI response: $word" }
        return [string tolower $word]
    }
}
if {[transfer 0000001c] ne "414e4501"} { error "wrong bulk replay interface" }
source [file join [file dirname [info script]] axi_session.tcl]
session {*}$argv
close_hw_manager
