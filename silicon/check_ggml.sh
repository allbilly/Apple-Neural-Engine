#!/usr/bin/env bash
set -euo pipefail
binary=${1:?provide test-backend-ops}
backend=${2:?provide HW, ORACLE or RTL}
result=$("$binary" test -b FreeANE -o MUL_MAT -p 'type_a=(f16|q8_0),type_b=f32,m=8192,n=2,k=512,' 2>&1) || {
    echo "$result" >&2
    exit 1
}
echo "$result"
grep -Eq 'type_a=f16,.*OK' <<<"$result"
grep -Eq 'type_a=q8_0,.*OK' <<<"$result"
grep -Eq 'FreeANE: [1-9][0-9]* device submissions' <<<"$result"
grep -Eq 'Backend FreeANE:.*OK' <<<"$result"
case "$backend" in
    HW) if grep -q 'FreeANE simulation:' <<<"$result"; then exit 1; fi ;;
    ORACLE|RTL) grep -Fq "FreeANE simulation: $backend (no hardware)" <<<"$result" ;;
    *) exit 2 ;;
esac
support=$("$binary" support -b FreeANE -o ADD 2>&1)
grep -Eq 'ADD\(.*NOT SUPPORTED' <<<"$support"
if grep 'ADD(' <<<"$support" | grep -v 'NOT SUPPORTED'; then
    exit 1
fi
if [[ ${3:-} == SUM_ROWS ]]; then
    rows=$("$binary" test -b FreeANE -o SUM_ROWS 2>&1)
    grep -E 'SUM_ROWS\(.*OK|device submissions|tests passed' <<<"$rows"
    grep -Eq 'SUM_ROWS\(.*OK' <<<"$rows"
    grep -Eq 'FreeANE: [1-9][0-9]* device submissions' <<<"$rows"
fi
