#!/usr/bin/env bash
# Local Fairydust 7.1.13+ trial. Run as the unprivileged device owner, on an idle host.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ $EUID != 0 && $(uname -r) == 7.1.13+ ]]
base="$HOME/ane_driver/ane.ko"
trial="$PWD/build/t6-8626092/ane.ko"
params=/sys/module/ane/parameters
stats=/sys/class/accel/accel0/device/ane_stats
ring=/sys/kernel/debug/ane_tm_26bc04000.ane
py="$PWD/.venv/bin/python"
verify() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check -
}
verify ec7cf00ca263e453c44b91bf8bf0696253c274ed8a5d38a1f31110da43c4f08d "$base"
verify 75438b68898a1a6f1fd344742d2673da28716018c04555f1e77748b0f2b38b18 "$trial"
verify 4678b9339deaa5073647cc71bf4fa370336392a19d4df914b68e0a377da64662 build/profile.so
build_id() { tail -c 20 /sys/module/ane/notes/.note.gnu.build-id | od -An -tx1 -v | tr -d ' \n'; }
baseline=46e9cc2b70e1c4949554e69d556865e735bd5482
[[ $(build_id) == "$baseline" && $(<"$params/profile_submit") == Y ]]
[[ $(<"$params/poll_sleep_us") == 1 && $(</sys/module/ane/refcnt) == 0 ]]
[[ -x $py && -r /dev/accel/accel0 && -w /dev/accel/accel0 ]]
sudo -v
out=$(mktemp -d build/t6-trial.XXXXXXXX)
echo "Trial files: $out"
exec 9>>"$HOME/ane.lock"
flock -n 9
restore() {
    trap - EXIT
    flock -n 9 || { echo "ANE lock busy; cannot restore baseline" >&2; exit 1; }
    if [[ -d /sys/module/ane ]]; then
        if [[ $(build_id) == "$baseline" ]]; then return; fi
        [[ $(build_id) == c1af35e14698d7f79bef892b0c431e7f93b038d1 ]]
        sudo -n rmmod ane
    fi
    sudo -n insmod "$base" profile_submit=1
    [[ $(build_id) == "$baseline" ]]
    echo 'Baseline module restored'
}
trap restore EXIT
sudo -n rmmod ane
sudo -n insmod "$trial" profile_submit=1 stats=1
[[ $(build_id) == c1af35e14698d7f79bef892b0c431e7f93b038d1 ]]
udevadm settle --timeout=10
sudo -n cat "$ring" > "$out/before"
grep -qx '# overwritten=0 head=0' "$out/before"
for mode in off on; do
    if [[ $mode == on ]]; then
        echo 1 | sudo -n tee "$params/profile_events" >/dev/null
    fi
    cat "$stats" > "$out/ane_stats.$mode.before"
    # driver_timing takes the same lock internally. Require an exact job delta.
    flock -u 9
    "$py" -m silicon.driver_timing build/profile.so --require-driver --repeats 2 > "$out/$mode.json"
    flock -n 9
    cat "$stats" > "$out/ane_stats.$mode.after"
    awk '$1=="jobs" {a[++n]=$2} $1=="in_flight" && $2 {bad=1}
         END {exit (bad || n!=2 || a[2]-a[1]!=15)}' "$out/ane_stats.$mode."{before,after}
done
sudo -n cat "$ring" > "$out/events"
restore
flock -u 9
"$py" -m silicon.tm_timeline "$out/events" --coreglass "$out/ane_timeline"
[[ $(grep -c '^[0-9]' "$out/ane_timeline") == 15 ]]
PYTHONPATH="$HOME/coreglass" "$py" -B -m coreglass xray "$out/ane_timeline" "$out/ane_stats.on.after"
