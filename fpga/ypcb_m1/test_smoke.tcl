source [file join [file dirname [info script]] check_smoke.tcl]
set good {done 1 last_result C900 pass 1 test_idx 9}
check_smoke m1 $good
check_smoke freeane [dict replace $good last_result 7c00]
foreach bad [list [dict remove $good last_result] [concat $good pass 1] \
        [concat $good extra 0] [dict replace $good done 0] \
        [dict replace $good test_idx 8] [dict replace $good pass 0] \
        [dict replace $good cfg_error 1] \
        [dict replace $good last_result xxxx] [dict replace $good last_result 7c00]] {
    if {![catch {check_smoke m1 $bad}]} { error "accepted $bad" }
}
set tmp [file join [file dirname [info script]] build test_receipt.json]
file mkdir [file dirname $tmp]
write_receipt $tmp [dict create profile m1 bit_sha256 abc probe_pass 1]
set fh [open $tmp]
set text [read $fh]
close $fh
foreach {key value} {profile m1 bit_sha256 abc probe_pass 1} {
    if {[string first "\"$key\": \"$value\"" $text] < 0} { error "receipt lost $key" }
}
file delete $tmp
puts "VIO snapshot and receipt checks passed"
