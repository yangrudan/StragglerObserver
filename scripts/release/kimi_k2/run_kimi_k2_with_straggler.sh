#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
ORIGINAL=${KIMI_K2_SCRIPT:-/home/yang/135-data/data/x1w-1000b/1000b-xy-0123/megatron-lm-musa-patch/examples/kimi-k2/kimi-k2/pretrain_kimi_platform_noforce_dailytest.sh}
[[ -f "$ORIGINAL" ]] || { echo "原始脚本不存在: $ORIGINAL" >&2; exit 2; }
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/source_kimi_k2_straggler.sh"
exec bash "$ORIGINAL" "$@"
