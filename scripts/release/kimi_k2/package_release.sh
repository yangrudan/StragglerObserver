#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:-"$ROOT/dist"}

usage() {
  cat <<'EOF'
Build and package the Kimi-K2 Straggler Observer release.

Usage:
  scripts/release/kimi_k2/package_release.sh [output-directory]

Environment variables:
  VERSION=<name>         Set the archive base version explicitly.
  RELEASE_LABEL=<label>  Append a label to the Git revision-derived version.
  RELEASE_DATE=<YYYYMMDD> Override the date suffix (default: current local date).
  SKIP_BUILD=1           Reuse existing release binaries.
  FORCE=1                Replace an archive with the same name.

Examples:
  scripts/release/kimi_k2/package_release.sh
  RELEASE_LABEL=stat-denoise scripts/release/kimi_k2/package_release.sh
  VERSION=2f9452a-stat-denoise scripts/release/kimi_k2/package_release.sh
EOF
}

fail() {
  printf 'package_release: %s\n' "$*" >&2
  exit 1
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
esac

for command in cargo git tar sha256sum mktemp date; do
  command -v "$command" >/dev/null 2>&1 || fail "required command not found: $command"
done

git_revision=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
[[ -n "$git_revision" ]] || fail "cannot resolve the Git revision under $ROOT"

tree_state=clean
if [[ -n $(git -C "$ROOT" status --porcelain --untracked-files=normal) ]]; then
  tree_state=dirty
fi

release_date=${RELEASE_DATE:-$(date +%Y%m%d)}
[[ $release_date =~ ^[0-9]{8}$ ]] ||
  fail "invalid RELEASE_DATE '$release_date'; expected YYYYMMDD"
build_timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)

if [[ -n ${VERSION:-} ]]; then
  package_version="$VERSION-$release_date"
else
  package_version=$git_revision
  if [[ -n ${RELEASE_LABEL:-} ]]; then
    package_version+="-$RELEASE_LABEL"
  fi
  package_version+="-$release_date"
fi
if [[ $tree_state == dirty ]]; then
  package_version+="-dirty"
fi

[[ $package_version =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
  fail "invalid version '$package_version'; use only letters, digits, dot, underscore, and dash"

mkdir -p -- "$OUT"
OUT=$(cd -- "$OUT" && pwd)
archive_name="straggler-observer-$package_version.tar.gz"
checksum_name="$archive_name.sha256"
archive_path="$OUT/$archive_name"
checksum_path="$OUT/$checksum_name"

if [[ ${FORCE:-0} != 1 && ( -e $archive_path || -e $checksum_path ) ]]; then
  fail "$archive_path already exists; choose VERSION/RELEASE_LABEL or set FORCE=1"
fi

if [[ ${SKIP_BUILD:-0} != 1 ]]; then
  cargo build --release --workspace --manifest-path "$ROOT/rust/Cargo.toml"
fi

for binary in straggler-analyzer straggler-node-agent; do
  [[ -x "$ROOT/rust/target/release/$binary" ]] ||
    fail "missing release binary: rust/target/release/$binary"
done

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
release_root="$stage/straggler-observer"
mkdir -p -- "$release_root/python" "$release_root/rust" "$release_root/scripts/lib"

# Some shared /tmp filesystems reject preserving source metadata. Package
# contents do not depend on Python source modes, ownership, or timestamps.
cp -r --no-preserve=mode,ownership,timestamps -- "$ROOT/python/src" "$release_root/python/"
find "$release_root/python" -type d \( -name __pycache__ -o -name '*.egg-info' \) \
  -prune -exec rm -rf -- {} +
install -m 0644 -- \
  "$ROOT/python/pyproject.toml" "$ROOT/python/setup.py" "$ROOT/python/MANIFEST.in" \
  "$ROOT/python/megatron_straggler_patch.pth" "$ROOT/python/megatron_straggler_patch.start" \
  "$release_root/python/"
install -m 0755 -- "$ROOT/rust/target/release/straggler-analyzer" "$release_root/rust/"
install -m 0755 -- "$ROOT/rust/target/release/straggler-node-agent" "$release_root/rust/"
install -m 0644 -- "$ROOT/rust/analyzer/assets/FONT-LICENSE.txt" "$release_root/rust/CHART-FONT-LICENSE.txt"
install -m 0755 -- \
  "$ROOT/scripts/release/kimi_k2/source_kimi_k2_straggler.sh" \
  "$ROOT/scripts/release/kimi_k2/install-straggler-observer.sh" \
  "$ROOT/scripts/release/kimi_k2/run_kimi_k2_with_straggler.sh" \
  "$release_root/scripts/"
install -m 0644 -- "$ROOT/scripts/lib/wandb_exporter.sh" "$release_root/scripts/lib/"
install -m 0644 -- "$ROOT/scripts/release/kimi_k2/README.md" "$release_root/README-K8S.md"

cat >"$release_root/RELEASE-METADATA" <<EOF
package_version=$package_version
git_revision=$git_revision
git_tree_state=$tree_state
injection_mode=pth
release_date=$release_date
build_timestamp_utc=$build_timestamp_utc
EOF

temporary_archive="$stage/$archive_name"
tar --sort=name --owner=0 --group=0 --numeric-owner \
  -czf "$temporary_archive" -C "$stage" straggler-observer

listing=$(tar -tzf "$temporary_archive")
for required_path in \
  straggler-observer/README-K8S.md \
  straggler-observer/RELEASE-METADATA \
  straggler-observer/python/pyproject.toml \
  straggler-observer/python/setup.py \
  straggler-observer/python/megatron_straggler_patch.pth \
  straggler-observer/python/megatron_straggler_patch.start \
  straggler-observer/rust/straggler-analyzer \
  straggler-observer/rust/straggler-node-agent \
  straggler-observer/rust/CHART-FONT-LICENSE.txt \
  straggler-observer/scripts/install-straggler-observer.sh \
  straggler-observer/scripts/lib/wandb_exporter.sh \
  straggler-observer/python/src/_megatron_straggler_bootstrap.py \
  straggler-observer/python/src/_megatron_straggler_release_startup.py \
  straggler-observer/python/src/megatron_straggler_patch/wandb_exporter.py \
  straggler-observer/python/src/megatron_straggler_patch/wandb_workspace.py \
  straggler-observer/python/src/megatron_straggler_patch/install_startup.py; do
  grep -Fxq "$required_path" <<<"$listing" || fail "archive is missing $required_path"
done

mv -f -- "$temporary_archive" "$archive_path"
(
  cd -- "$OUT"
  sha256sum "$archive_name" >"$checksum_name.tmp"
  mv -f -- "$checksum_name.tmp" "$checksum_name"
  sha256sum -c "$checksum_name"
)

printf 'created %s\n' "$archive_path"
printf 'created %s\n' "$checksum_path"
printf 'version=%s release_date=%s build_timestamp_utc=%s git_revision=%s git_tree_state=%s\n' \
  "$package_version" "$release_date" "$build_timestamp_utc" "$git_revision" "$tree_state"
