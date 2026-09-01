#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:-"$ROOT/dist"}
VERSION=${VERSION:-$(git -C "$ROOT" describe --tags --always 2>/dev/null || date +%Y%m%d)}
mkdir -p "$OUT"
if [[ ${SKIP_BUILD:-0} != 1 ]]; then cargo build --release --workspace --manifest-path "$ROOT/rust/Cargo.toml"; fi
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/straggler-observer/python" "$stage/straggler-observer/rust" "$stage/straggler-observer/scripts/bin"
cp -r "$ROOT/python/src" "$stage/straggler-observer/python/"
find "$stage/straggler-observer/python" -type d -name __pycache__ -prune -exec rm -rf {} +
cp "$ROOT/python/pyproject.toml" "$stage/straggler-observer/python/"
cp "$ROOT/rust/target/release/straggler-analyzer" "$ROOT/rust/target/release/straggler-node-agent" "$stage/straggler-observer/rust/"
cp "$ROOT/scripts/release/kimi_k2/source_kimi_k2_straggler.sh" \
  "$ROOT/scripts/release/kimi_k2/install-straggler-observer.sh" \
  "$ROOT/scripts/release/kimi_k2/run_kimi_k2_with_straggler.sh" \
  "$stage/straggler-observer/scripts/"
cp "$ROOT/scripts/release/kimi_k2/README.md" "$stage/straggler-observer/README-K8S.md"
cp "$ROOT/scripts/release/kimi_k2/bin/torchrun" "$stage/straggler-observer/scripts/bin/"
chmod +x "$stage/straggler-observer/scripts/"*.sh "$stage/straggler-observer/scripts/bin/torchrun"
(cd "$stage" && tar -czf "$OUT/straggler-observer-$VERSION.tar.gz" straggler-observer)
(cd "$OUT" && sha256sum "straggler-observer-$VERSION.tar.gz" > "straggler-observer-$VERSION.tar.gz.sha256")
echo "created $OUT/straggler-observer-$VERSION.tar.gz"
