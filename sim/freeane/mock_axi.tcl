# Verify the exact transaction sequence against the AXI simulation fixtures.
lassign $argv commands responses
proc transfer {addr {data ""}} {
    global expected dump
    if {$data ne ""} {
        set line "W $addr $data"
    } elseif {$addr eq "00000000"} {
        set line P
    } else {
        set line "R $addr"
    }
    if {[gets $expected] ne $line} { error "unexpected transaction $line" }
    if {$line eq "P"} { return 00000002 }
    if {$data eq ""} {
        lassign [gets $dump] reg word
        if {$reg ne $addr} { error "missing response at $addr" }
        return $word
    }
}
source [file join [file dirname [info script]] .. .. fpga ypcb_m1 axi_session.tcl]
rename replay run_replay
proc replay {input output} {
    global expected dump commands responses
    set expected [open $commands r]
    set dump [open $responses r]
    set timing [run_replay $input $output]
    if {[gets $expected line] >= 0 || [gets $dump line] >= 0} { error "unused transactions" }
    close $expected
    close $dump
    return $timing
}
session {*}[lrange $argv 2 end]
