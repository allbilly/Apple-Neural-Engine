#!/usr/bin/env bash
# One privileged T6 batch: E1 at K=3072, E2 equal-byte factorizations, E3 input
# density, E4 buffer reuse and E5 split composition.  Run as the unprivileged
# device owner in an interactive terminal on an idle host; sudo asks once and
# each capture restores the baseline module.
set -euo pipefail
cd "$(dirname "$0")/.."
sudo -v
bash silicon/t6_sweep.sh --shapes \
    10240x3072,10592x3072,10912x3072,11264x3072,12288x3072 --repeats 2
bash silicon/t6_sweep.sh --shapes \
    8192x4096,16384x2048,4096x8192,9216x4096,18432x2048 --repeats 2
bash silicon/t6_sweep.sh --density
bash silicon/t6_sweep.sh --reuse
bash silicon/t6_sweep.sh --composition
