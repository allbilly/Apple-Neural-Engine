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
# Reuse one read and one write hw_axi transaction: recreating them per transfer
# costs more host time than the JTAG shift itself.  REPLAY_SLOW=1 keeps the
# original per-transfer creation for a paired comparison.
set fast [expr {[info exists ::env(REPLAY_FAST)] && $::env(REPLAY_FAST)}]
if {$fast} {
    set write_txn [create_hw_axi_txn -force bulk_write $axi -type write -address 00000000 -len 1 -data 00000000]
    set read_txn  [create_hw_axi_txn -force bulk_read  $axi -type read  -address 00000000 -len 1]
}
proc transfer {address {data ""}} {
    global axi fast write_txn read_txn
    if {$fast} {
        if {$data eq ""} {
            set_property CMD.ADDR $address $read_txn
            run_hw_axi -quiet $read_txn
            set word [get_property DATA $read_txn]
        } else {
            set_property CMD.ADDR $address $write_txn
            set_property DATA $data $write_txn
            run_hw_axi -quiet $write_txn
        }
    } elseif {$data eq ""} {
        set txn [create_hw_axi_txn -force bulk_read $axi -type read -address $address -len 1]
        run_hw_axi -quiet $txn
        set word [get_property DATA $txn]
    } else {
        set txn [create_hw_axi_txn -force bulk_write $axi -type write -address $address -len 1 -data $data]
        run_hw_axi -quiet $txn
    }
    if {$data eq ""} {
        if {![regexp {^[0-9a-fA-F]{8}$} $word]} { error "invalid AXI response: $word" }
        return [string tolower $word]
    }
}
if {[transfer 0000001c] ne "414e4501"} { error "wrong bulk replay interface" }
source [file join [file dirname [info script]] axi_session.tcl]
session {*}$argv
close_hw_manager
