# One snapshot from one VIO. Input values are raw hexadecimal strings.
proc check_smoke {profile pairs} {
    set final [dict get {m1 c900 freeane 7c00} $profile]
    set values {}
    foreach {name value} $pairs {
        if {[dict exists $values $name]} { error "duplicate probe: $name" }
        dict set values $name [string tolower $value]
    }
    if {[lsort [dict keys $values]] ne {done last_result pass test_idx}} {
        error "unexpected VIO probe set: [dict keys $values]"
    }
    if {[dict get $values done] ne "1" || [dict get $values test_idx] ne "9"} {
        error "$profile incomplete: $values"
    }
    if {[dict get $values pass] ne "1" || [dict get $values last_result] ne $final} {
        error "$profile comparison failed (expected final $final): $values"
    }
}

# Flat string fields only, so the receipt needs no JSON escaping or nesting.
proc write_receipt {path fields} {
    set fh [open $path w]
    puts $fh "\{"
    set first 1
    dict for {key value} $fields {
        if {!$first} { puts $fh "," }
        set first 0
        puts $fh "  \"$key\": \"$value\""
    }
    puts $fh "\}"
    close $fh
}
