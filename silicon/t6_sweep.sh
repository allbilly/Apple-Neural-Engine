#!/usr/bin/env bash
# Local Fairydust 7.1.13+ T6 TM capture: fine sweep (E1) or input density (E3).
# Run as the unprivileged device owner in an interactive terminal, on an idle host.
# Loads the reviewed telemetry module, records the experiment, and restores the
# baseline module on exit. Nothing here reads TM while the power domain is off.
#
#   bash silicon/t6_sweep.sh
#   bash silicon/t6_sweep.sh --shapes 10240x3072,10592x3072,... --repeats 2
#   bash silicon/t6_sweep.sh --density
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $EUID != 0 && $(uname -r) == 7.1.13+ ]]
mode=sweep
case ${1:-} in
    --density) mode=density; shift ;;
    --reuse) mode=reuse; shift ;;
    --composition) mode=composition; shift ;;
esac
case $mode in
    sweep)
        cmd=capture-sweep
        analyze=analyze-sweep
        extra=("$@")
        ;;
    density)
        cmd=capture-density
        analyze=analyze-density
        extra=()
        ;;
    reuse)
        cmd=capture-reuse
        analyze=analyze-reuse
        extra=()
        ;;
    composition)
        cmd=capture-composition
        analyze=analyze-composition
        extra=()
        ;;
esac
name=$mode
base="$HOME/ane_driver/ane.ko"
trial="$PWD/build/t6-8626092/ane.ko"
params=/sys/module/ane/parameters
stats=/sys/class/accel/accel0/device/ane_stats
power=/sys/bus/platform/devices/26bc04000.ane/power
py="$PWD/.venv/bin/python"

verify() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check -
}
verify ec7cf00ca263e453c44b91bf8bf0696253c274ed8a5d38a1f31110da43c4f08d "$base"
verify 75438b68898a1a6f1fd344742d2673da28716018c04555f1e77748b0f2b38b18 "$trial"
verify 8dd6ffa2666070217093626a9135b8e4e4342d12334879880f101d9dab54321e \
    build/cliff-matched-uncapped.so

build_id() {
    tail -c 20 /sys/module/ane/notes/.note.gnu.build-id | od -An -tx1 -v | tr -d ' \n'
}
baseline=46e9cc2b70e1c4949554e69d556865e735bd5482
trial_id=c1af35e14698d7f79bef892b0c431e7f93b038d1
[[ $(build_id) == "$baseline" && $(<"$params/profile_submit") == Y ]]
[[ $(<"$params/poll_sleep_us") == 1 && $(</sys/module/ane/refcnt) == 0 ]]
[[ -x $py && -r /dev/accel/accel0 && -w /dev/accel/accel0 ]]
sudo -v
out=$(mktemp -d build/t6-sweep.XXXXXXXX)
echo "Capture files: $out"
exec 9>>"$HOME/ane.lock"
flock -n 9
orig_control=$(cat "$power/control")
orig_delay=$(cat "$power/autosuspend_delay_ms")

refresh_sudo() {
    if ! sudo -n -v 2>/dev/null; then
        echo 'Sudo authorization expired; re-authenticate to restore the device.' >&2
        sudo -v
    fi
}

restore() {
    trap - EXIT
    flock -n 9 || { echo "ANE lock busy; cannot restore baseline" >&2; exit 1; }
    refresh_sudo
    printf '%s\n' "$orig_control" | sudo -n tee "$power/control" >/dev/null ||
        echo 'Failed to restore runtime PM control' >&2
    printf '%s\n' "$orig_delay" | sudo -n tee "$power/autosuspend_delay_ms" >/dev/null ||
        echo 'Failed to restore autosuspend delay' >&2
    if [[ -d /sys/module/ane ]]; then
        if [[ $(build_id) == "$baseline" ]]; then
            return
        fi
        [[ $(build_id) == "$trial_id" ]]
        sudo -n rmmod ane
    fi
    sudo -n insmod "$base" profile_submit=1
    [[ $(build_id) == "$baseline" ]]
    echo 'Baseline module restored'
}
trap restore EXIT

load_trial() {
    if [[ -d /sys/module/ane ]]; then
        [[ $(build_id) == "$trial_id" ]] || sudo -n rmmod ane
    fi
    [[ -d /sys/module/ane ]] || sudo -n insmod "$trial" profile_submit=1 stats=1
    [[ $(build_id) == "$trial_id" ]]
    udevadm settle --timeout=10
    [[ $(<"$params/profile_submit") == Y ]]
    [[ $(sudo -n cat "$params/profile_events") == N && $(<"$params/poll_sleep_us") == 1 ]]
    [[ -r $stats ]]
}

load_trial
sudo -n env PYTHONPATH="$PWD" "$py" -B -m silicon.tm_calibrate \
    "$cmd" "${extra[@]}" > "$out/$name.json"
[[ -s $out/$name.json ]]
restore
flock -u 9
"$py" -B -m silicon.tm_calibrate "$analyze" "$out/$name.json" \
    > "$out/$name.analysis.json"
echo "T6 $name captured and validated in $out"
