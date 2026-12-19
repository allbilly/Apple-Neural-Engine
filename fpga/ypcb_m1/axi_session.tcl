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
    while {[gets $input line] >= 0} {
        lassign $line op addr data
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
            W { transfer $addr $data }
            R { puts $output "$addr [transfer $addr]" }
            P {
                set deadline [expr {[clock milliseconds]+30000}]
                while {1} {
                    set status [transfer 00000000]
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
