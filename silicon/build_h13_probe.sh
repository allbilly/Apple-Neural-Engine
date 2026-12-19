#!/usr/bin/env bash
# Build the external parity compiler into this checkout, then audit three HWX images.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
src=${H13_SOURCE:-"$HOME/joshuaswarren_mil-hwx-compiler"}
prefix=${GNUSTEP_PREFIX:-"$HOME/mil-hwx-compiler/.deps/gnustep"}
icu=${ICU_DIR:-"$HOME/mlx-ane-sd/.asahi/compiler-deps/root/usr/lib64"}
out=$PWD/build/h13-compiler
mkdir -p "$out"
test "$(git -C "$src" rev-parse HEAD)" = 6f46c6a4d1af617cb190de38f14e444a66f2448f
# This GNUstep lacks sorted JSON output and the declaration for an unused
# bundle-loading method. Neither adjustment changes the HWX serializer.
cat > "$out/compat.h" <<'EOF'
#ifdef __OBJC__
#import <Foundation/Foundation.h>
#define NSJSONWritingSortedKeys 0
@interface NSData (LinuxDeclaration)
+ (instancetype)dataWithContentsOfURL:(NSURL *)url options:(NSUInteger)options error:(NSError **)error;
@end
#endif
EOF
make -C "$src" BUILD="$out" GNUSTEP_PREFIX="$prefix" \
    CXX="clang++ -include $out/compat.h -Wno-error=unused-parameter -Wl,-rpath-link,$icu" \
    "$out/mil-hwxc" >&2
export LD_LIBRARY_PATH="$prefix/lib:$icu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
runtime=${OMARCHY_ANE:-"$HOME/omarchy-ane"}
test "$(git -C "$runtime" rev-parse HEAD)" = 3da7be7410746a8f04b8f7922f12cf1bcda5fc77
cc -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections,--wrap=ioctl \
    -I/usr/include/drm -I/usr/include/libdrm -I"$runtime/libane" -I"$runtime/ane/src/uapi/drm" \
    silicon/check_anec.c -o "$out/check-anec"
python3 -m silicon.reconstruct_h13 "$out/mil-hwxc" --source "$src" \
    --check-anec "$out/check-anec" "$@"
