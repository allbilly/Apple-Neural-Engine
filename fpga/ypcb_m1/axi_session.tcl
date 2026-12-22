# Session shared by Vivado and the command-checking Tcl mock.
proc replay {commands readback} {
    set begin [clock microseconds]
    set input [open $commands r]
    set output [open $readback w]
    set transfer_us 0
    set execution_us 0
    set readback_us 0
    set phase transfer_us
    set mark $begin
    # Burst helpers; a board script overrides them with real hw_axi bursts.
    if {![llength [info procs transfer_write_burst]]} {
        proc transfer_write_burst {addr words} {
            set base [scan $addr %x]
            foreach word $words { transfer [format %08x $base] $word; incr base 4 }
        }
        proc transfer_read_burst {addr count} {
            set out {}
            set base [scan $addr %x]
            for {set i 0} {$i < $count} {incr i} {
                lappend out [transfer [format %08x $base]]
                incr base 4
            }
            return $out
        }
    }
    while {[gets $input line] >= 0} {
        set fields [split $line]
        set op [lindex $fields 0]
        set addr [lindex $fields 1]
        set data [lrange $fields 2 end]
        if {$op eq "W" && $addr eq "00000000"} {
            set next execution_us
        } elseif {$op eq "W"} {
            set next transfer_us
        } elseif {$op eq "R"} {
            set next readback_us
        } else {
            set next $phase
        }
        if {$next ne $phase} {
            set t [clock microseconds]
            incr $phase [expr {$t - $mark}]
            set mark $t
            set phase $next
        }
        switch -- $op {
            W {
                if {[llength $data] > 1} {
                    transfer_write_burst $addr $data
                } else {
                    transfer $addr [lindex $data 0]
                }
            }
            R {
                if {[llength $data] == 1} {
                    set count [lindex $data 0]
                    set base [scan $addr %x]
                    foreach word [transfer_read_burst [format %08x $base] $count] {
                        puts $output [format "%08x %s" $base $word]
                        incr base 4
                    }
                } else {
                    puts $output "$addr [transfer $addr]"
                }
            }
            P {
                set poll 00000000
                if {[llength $line] > 1} { set poll [lindex $line 1] }
                set deadline [expr {[clock milliseconds]+30000}]
                while {1} {
                    set status [transfer $poll]
                    if {$status eq "00000002"} break
                    if {$status ne "00000001"} { error "bad replay status $status" }
                    if {[clock milliseconds] > $deadline} { error "replay timeout" }
                }
            }
            default { error "unknown operation: $line" }
        }
    }
    close $input
    close $output
    incr $phase [expr {[clock microseconds] - $mark}]
    return [list $begin $transfer_us $execution_us $readback_us]
}

proc session {commands output {warm ""} {warm_output ""} {timing ""}} {
    set cold [replay $commands $output]
    if {$timing ne ""} {
        set second [replay $warm $warm_output]
        set fd [open $timing w]
        puts $fd $cold
        puts $fd $second
        close $fd
    }
}
