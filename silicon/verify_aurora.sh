#!/usr/bin/env bash
# Read-only package audit. Never install, load or authorize a module.
set -euo pipefail
export LC_ALL=C
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
pkg=linux-aurora-7.3.0.aurora6-1-aarch64.pkg.tar.zst
rev=a5673267234848757219a07aa1edaaa0830eb3fc
key=40DFB630FF42BCFFB047046CF0134EE680CAC571
get() { curl --proto '=https' -fsSL --retry 2 "$1" -o "$2"; }
for channel in edge rc; do
    get "https://pkgs.omarchy.org/$channel/aarch64/$pkg" "$channel"
    echo "adebfe0e193a9d7a3001ecf0b690629a7ad5dfd55582eed4f33a2c05d41914b8  $channel" | sha256sum -c -
done
get "https://pkgs.omarchy.org/edge/aarch64/$pkg.sig" edge.sig
get "https://keys.openpgp.org/vks/v1/by-fingerprint/$key" key.asc
gpg --dearmor -o key.gpg key.asc
gpgv --status-fd 1 --keyring "$work/key.gpg" edge.sig edge |
    grep -F "[GNUPG:] VALIDSIG $key "
get "https://raw.githubusercontent.com/omacom/omarchy-pkgs/$rev/pkgbuilds/linux-aurora/PKGBUILD" PKGBUILD
tar --zstd -xOf edge .BUILDINFO > info
grep -Fx 'pkgname = linux-aurora' info
grep -Fx 'pkgver = 7.3.0.aurora6-1' info
grep -Fx 'pkgarch = aarch64' info
grep -Fx "pkgbuild_sha256sum = $(sha256sum PKGBUILD | cut -d' ' -f1)" info
grep -Fx '_commit=a756afc0d5ddb3f1e3be612ebcb037637699f2b3' PKGBUILD
tar --zstd -xOf edge usr/lib/modules/7.3.0-6-1-ARCH/kernel/drivers/accel/ane/ane.ko > ane.ko
echo '806a5336ec7b0791b8455bb557b20f7913ca3b64daebddb64f0a13f4210d9043  ane.ko' | sha256sum -c -
modinfo -F alias ./ane.ko | grep -Fx 'of:N*T*Capple,t8103-ane'
modinfo -F vermagic ./ane.ko | grep -Fx '7.3.0-6-1-ARCH SMP preempt mod_unload aarch64'
readelf -n ane.ko | grep -E 'Build ID: 786af5e1a2a721a0c7f82c02e50f17923b4f6b75$'
