#!/usr/bin/env bash
# K8S runs on every training node:
# source /shared/straggler-observer/scripts/install-straggler-observer.sh

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "[straggler] ERROR: this script must be sourced" >&2
  exit 1
fi

_straggler_fail() { echo "[straggler] ERROR: $*" >&2; return 1; }
_straggler_require_positive_integer() {
  if [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
    _straggler_fail "$1 must be a positive integer, got '$2'"
    return 1
  fi
}
_straggler_is_ipv4_literal() {
  local _straggler_octet
  local -a _straggler_octets
  IFS=. read -r -a _straggler_octets <<<"$1"
  (( ${#_straggler_octets[@]} == 4 )) || return 1
  for _straggler_octet in "${_straggler_octets[@]}"; do
    [[ "$_straggler_octet" =~ ^[0-9]{1,3}$ ]] || return 1
    (( 10#$_straggler_octet <= 255 )) || return 1
  done
}
_straggler_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$_straggler_dir/lib/wandb_exporter.sh" ]]; then
  _straggler_wandb_helper="$_straggler_dir/lib/wandb_exporter.sh"
else
  _straggler_wandb_helper="$_straggler_dir/../../lib/wandb_exporter.sh"
fi
source "$_straggler_wandb_helper" || return 1
export JOB_ID=${SLURM_JOB_ID:-${JOB_NAME:-${VC_MASTER_HOSTS:-${MASTER_ADDR:-kimi-k2}-${MASTER_PORT:-6000}}}}
source "$_straggler_dir/source_kimi_k2_straggler.sh" || return 1

_straggler_rank=${RANK:-${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-0}}}
_straggler_gpus=${TQ_GPU_NUM:-${GPUS_PER_NODE:-${LOCAL_WORLD_SIZE:-8}}}
_straggler_pp=${STRAGGLER_TOPOLOGY_PP:-${PP:-1}}
_straggler_ep=${STRAGGLER_TOPOLOGY_EP:-${EP:-1}}
for _straggler_name in _straggler_gpus _straggler_pp _straggler_ep; do
  _straggler_value=${!_straggler_name}
  _straggler_require_positive_integer "${_straggler_name#_straggler_}" "$_straggler_value" || return 1
done

# Kubernetes launchers historically expose WORLD_SIZE as a node count before
# torchrun starts. A standard torchrun environment exposes WORLD_SIZE as the
# total process count and LOCAL_WORLD_SIZE as the processes per node. Support
# both conventions, while allowing an explicit total-rank override.
if [[ -n ${STRAGGLER_TOPOLOGY_WORLD_SIZE:-} ]]; then
  _straggler_total=$STRAGGLER_TOPOLOGY_WORLD_SIZE
  _straggler_nodes=${NNODES:-1}
elif [[ -n ${NNODES:-} ]]; then
  _straggler_nodes=$NNODES
  _straggler_require_positive_integer nodes "$_straggler_nodes" || return 1
  _straggler_total=$((_straggler_nodes * _straggler_gpus))
elif [[ -n ${WORLD_SIZE:-} && -n ${LOCAL_WORLD_SIZE:-} ]]; then
  _straggler_total=$WORLD_SIZE
  _straggler_require_positive_integer WORLD_SIZE "$_straggler_total" || return 1
  _straggler_require_positive_integer LOCAL_WORLD_SIZE "$LOCAL_WORLD_SIZE" || return 1
  if (( _straggler_total % LOCAL_WORLD_SIZE != 0 )); then
    _straggler_fail "WORLD_SIZE=$_straggler_total is not divisible by LOCAL_WORLD_SIZE=$LOCAL_WORLD_SIZE"
    return 1
  fi
  _straggler_nodes=$((_straggler_total / LOCAL_WORLD_SIZE))
else
  _straggler_nodes=${WORLD_SIZE:-1}
  _straggler_require_positive_integer nodes "$_straggler_nodes" || return 1
  _straggler_total=$((_straggler_nodes * _straggler_gpus))
fi
for _straggler_name in _straggler_nodes _straggler_total; do
  _straggler_value=${!_straggler_name}
  _straggler_require_positive_integer "${_straggler_name#_straggler_}" "$_straggler_value" || return 1
done

# Actual parallel sizes and layout are reported by Megatron after initialization.
# Shell values only seed analyzer capacity before the first runtime record.

export MCORE_STRAGGLER_AGENT_SOCKET=${MCORE_STRAGGLER_AGENT_SOCKET:-/tmp/straggler-${JOB_ID}.sock}
_straggler_analyzer_host=${STRAGGLER_ANALYZER_HOST:-${MASTER_ADDR:-}}
[[ -n "$_straggler_analyzer_host" ]] || {
  _straggler_fail "MASTER_ADDR or STRAGGLER_ANALYZER_HOST is required"
  return 1
}
export STRAGGLER_ANALYZER_PORT=${STRAGGLER_ANALYZER_PORT:-39091}
if _straggler_is_ipv4_literal "$_straggler_analyzer_host"; then
  _straggler_analyzer_ip=$_straggler_analyzer_host
else
  _straggler_dns_retries=${STRAGGLER_DNS_RESOLVE_RETRIES:-30}
  _straggler_dns_interval=${STRAGGLER_DNS_RESOLVE_INTERVAL_SECONDS:-2}
  _straggler_require_positive_integer STRAGGLER_DNS_RESOLVE_RETRIES "$_straggler_dns_retries" || return 1
  _straggler_require_positive_integer STRAGGLER_DNS_RESOLVE_INTERVAL_SECONDS "$_straggler_dns_interval" || return 1
  _straggler_python=${PYTHON_BIN:-}
  if [[ -z "$_straggler_python" ]]; then
    _straggler_python=$(command -v python3 || command -v python || true)
  fi
  if [[ -z "$_straggler_python" ]]; then
    _straggler_fail "python3 or python is required to resolve MASTER_ADDR to IPv4"
    return 1
  fi

  _straggler_analyzer_ip=
  for ((_straggler_dns_attempt = 1; _straggler_dns_attempt <= _straggler_dns_retries; _straggler_dns_attempt++)); do
    if _straggler_analyzer_ip=$("$_straggler_python" -c '
import socket
import sys

addresses = socket.getaddrinfo(sys.argv[1], None, socket.AF_INET, socket.SOCK_STREAM)
print(addresses[0][4][0])
' "$_straggler_analyzer_host" 2>/dev/null); then
      break
    fi
    _straggler_analyzer_ip=
    if (( _straggler_dns_attempt < _straggler_dns_retries )); then
      if (( _straggler_dns_attempt == 1 )); then
        echo "[straggler] waiting for MASTER_ADDR IPv4 DNS: $_straggler_analyzer_host" >&2
      fi
      sleep "$_straggler_dns_interval"
    fi
  done
  if [[ -z "$_straggler_analyzer_ip" ]]; then
    _straggler_fail "cannot resolve MASTER_ADDR to IPv4 after $_straggler_dns_retries attempts: $_straggler_analyzer_host"
    return 1
  fi
fi
export STRAGGLER_ANALYZER_HOST="$_straggler_analyzer_ip"
export STRAGGLER_ANALYZER_ADDR="$_straggler_analyzer_ip:$STRAGGLER_ANALYZER_PORT"

_straggler_analyzer_src="$STRAGGLER_OBSERVER_ROOT/rust/straggler-analyzer"
_straggler_agent_src="$STRAGGLER_OBSERVER_ROOT/rust/straggler-node-agent"
[[ -f "$_straggler_analyzer_src" ]] || { _straggler_fail "missing file: $_straggler_analyzer_src"; return 1; }
[[ -f "$_straggler_agent_src" ]] || { _straggler_fail "missing file: $_straggler_agent_src"; return 1; }

# Shared object stores are commonly mounted noexec. Stage everything that must
# be executed into node-local storage; Python modules remain readable in place.
_straggler_safe_job=${JOB_ID//[^a-zA-Z0-9_.-]/_}
_straggler_local_root=${STRAGGLER_LOCAL_ROOT:-/tmp/straggler-observer-$_straggler_safe_job}
_straggler_local_bin="$_straggler_local_root/bin"
mkdir -p "$_straggler_local_bin" || return 1
cp -f "$_straggler_analyzer_src" "$_straggler_local_bin/straggler-analyzer" || return 1
cp -f "$_straggler_agent_src" "$_straggler_local_bin/straggler-node-agent" || return 1
chmod 0755 "$_straggler_local_bin/straggler-analyzer" || return 1
chmod 0755 "$_straggler_local_bin/straggler-node-agent" || return 1
_straggler_analyzer="$_straggler_local_bin/straggler-analyzer"
_straggler_agent="$_straggler_local_bin/straggler-node-agent"
# Install actual site startup files for the training interpreter. PYTHONPATH alone
# does not process .pth files, and no torchrun shim or launcher is involved.
_straggler_python=${PYTHON_BIN:-}
if [[ -z "$_straggler_python" ]]; then
  _straggler_python=$(command -v python || command -v python3 || true)
fi
[[ -n "$_straggler_python" ]] || { _straggler_fail "training python is required; set PYTHON_BIN"; return 1; }
"$_straggler_python" "$STRAGGLER_OBSERVER_ROOT/python/src/megatron_straggler_patch/install_startup.py" || return 1
"$_straggler_python" -c '
import json
import os
from pathlib import Path
import sys

enabled = os.getenv("MCORE_STRAGGLER_AUTO_INSTALL", "1").strip().lower() not in {"0", "false", "no", "off"}
if enabled:
    loader = sys.modules.get("_megatron_straggler_bootstrap")
    expected = Path(os.environ["STRAGGLER_OBSERVER_ROOT"]) / "python/src/_megatron_straggler_bootstrap.py"
    if loader is None or Path(loader.__file__).resolve() != expected.resolve() or loader._finder not in sys.meta_path:
        raise SystemExit("[straggler] .pth startup verification failed for " + sys.executable)
print(json.dumps({"event": "straggler_pth_ready", "injection": "pth", "python": sys.executable,
                  "enabled": enabled, "release_root": os.environ["STRAGGLER_OBSERVER_ROOT"]}, sort_keys=True))
' || return 1

export MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO="${MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO:-0.2}"
export MCORE_STRAGGLER_ITERATION_WARMUP="${MCORE_STRAGGLER_ITERATION_WARMUP:-5}"
export STRAGGLER_DEBUG_RECORDS="${STRAGGLER_DEBUG_RECORDS:-auto}"
export MCORE_STRAGGLER_STATS_EVERY_WINDOWS="${MCORE_STRAGGLER_STATS_EVERY_WINDOWS:-10}"

export STRAGGLER_DINGTALK_WEBHOOK=https://oapi.dingtalk.com/robot/send?access_token=a2462bdfae86e4dd0813650628296bf224fd2280869e3d9f82995d37a7d4f713

TIMESTAMP=$(date +%Y%m%d%H%M)
_straggler_log_base=${STRAGGLER_LOG_DIR:-${OUTPUT_DIR:-/tmp}/straggler-logs/$JOB_ID/$TIMESTAMP}
mkdir -p "$_straggler_log_base" || return 1
_straggler_suppressed_log=${STRAGGLER_SUPPRESSED_ANOMALY_LOG:-"$_straggler_log_base/suppressed-hook-anomalies.jsonl"}
_straggler_host=${HOSTNAME:-$(hostname)}
_straggler_expected=${STRAGGLER_EXPECTED_PER_COHORT:-$_straggler_total}
_straggler_min=${STRAGGLER_MIN_SAMPLES:-$_straggler_expected}

if (( _straggler_rank == 0 )); then
  _straggler_analyzer_pid="/tmp/straggler-analyzer-${JOB_ID}.pid"
  _straggler_analyzer_log_path="/tmp/straggler-analyzer-${JOB_ID}.log-path"
  if [[ ! -s "$_straggler_analyzer_pid" ]] || ! kill -0 "$(<"$_straggler_analyzer_pid")" 2>/dev/null; then
    _straggler_analyzer_args=(
      --bind "0.0.0.0:$STRAGGLER_ANALYZER_PORT"
      --propagation-enabled
      --propagation-dot-dir "${STRAGGLER_DINGTALK_CHART_DIR:-$_straggler_log_base}"
      --max-frame-bytes "${STRAGGLER_MAX_FRAME_BYTES:-65536}"
      --ingest-queue-capacity "${STRAGGLER_INGEST_QUEUE_CAPACITY:-4096}"
      --max-tcp-connections "${STRAGGLER_MAX_TCP_CONNECTIONS:-4096}"
      --agent-sequence-ttl-ms "${STRAGGLER_AGENT_SEQUENCE_TTL_MS:-3600000}"
      --max-agent-sequences "${STRAGGLER_MAX_AGENT_SEQUENCES:-100000}"
      --topology-world-size "${STRAGGLER_TOPOLOGY_WORLD_SIZE:-$_straggler_total}"
      --topology-pp "${STRAGGLER_TOPOLOGY_PP:-$_straggler_pp}"
      --topology-ep "${STRAGGLER_TOPOLOGY_EP:-$_straggler_ep}"
      --capacity-region-slots "${STRAGGLER_CAPACITY_REGION_SLOTS:-32}"
      --capacity-concurrent-windows "${STRAGGLER_CAPACITY_CONCURRENT_WINDOWS:-8}"
      --capacity-window-ms "${STRAGGLER_CAPACITY_WINDOW_MS:-1000}"
      --max-pending-cohorts "${STRAGGLER_MAX_PENDING_COHORTS:-0}"
      --max-finalized-tombstones "${STRAGGLER_MAX_FINALIZED_TOMBSTONES:-0}"
      --max-rank-histories "${STRAGGLER_MAX_RANK_HISTORIES:-0}"
      --max-iteration-states "${STRAGGLER_MAX_ITERATION_STATES:-50000}"
      --expected-per-cohort "$_straggler_expected"
      --min-samples "$_straggler_min"
      --window-timeout-ms "${STRAGGLER_WINDOW_TIMEOUT_MS:-60000}"
      --iteration-correlation-wait-ms "${STRAGGLER_ITERATION_CORRELATION_WAIT_MS:-65000}"
      --ratio-threshold "${STRAGGLER_RATIO_THRESHOLD:-1.30}"
      --transfer-ratio-threshold "${STRAGGLER_TRANSFER_RATIO_THRESHOLD:-2.0}"
      --robust-z-threshold "${STRAGGLER_ROBUST_Z_THRESHOLD:-5.0}"
      --history-windows "${STRAGGLER_HISTORY_WINDOWS:-5}"
      --required-bad-windows "${STRAGGLER_REQUIRED_BAD_WINDOWS:-3}"
      --transfer-min-bytes "${STRAGGLER_TRANSFER_MIN_BYTES:-16777216}"
      --transfer-min-excess-ms "${STRAGGLER_TRANSFER_MIN_EXCESS_MS:-0.10}"
      --temporal-baseline-windows "${STRAGGLER_TEMPORAL_BASELINE_WINDOWS:-32}"
      --temporal-min-samples "${STRAGGLER_TEMPORAL_MIN_SAMPLES:-8}"
      --temporal-z-threshold "${STRAGGLER_TEMPORAL_Z_THRESHOLD:-5.0}"
      --episode-recovery-windows "${STRAGGLER_EPISODE_RECOVERY_WINDOWS:-3}"
      --min-explanation-ratio "${STRAGGLER_MIN_EXPLANATION_RATIO:-0.05}"
      --required-slow-iterations "${STRAGGLER_REQUIRED_SLOW_ITERATIONS:-5}"
      --iteration-top-k "${STRAGGLER_ITERATION_TOP_K:-3}"
      --iteration-forward-top-k "${STRAGGLER_ITERATION_FORWARD_TOP_K:-12}"
      --iteration-auxiliary-top-k "${STRAGGLER_ITERATION_AUXILIARY_TOP_K:-3}"
      --iteration-candidate-capacity "${STRAGGLER_ITERATION_CANDIDATE_CAPACITY:-256}"
      --suppressed-anomaly-log "$_straggler_suppressed_log"
      --suppressed-anomaly-max-bytes "${STRAGGLER_SUPPRESSED_ANOMALY_MAX_BYTES:-67108864}"
      --suppressed-anomaly-retained-files "${STRAGGLER_SUPPRESSED_ANOMALY_RETAINED_FILES:-5}"
      --suppressed-anomaly-max-candidates-per-iteration "${STRAGGLER_SUPPRESSED_ANOMALY_MAX_CANDIDATES_PER_ITERATION:-64}"
      --auto-debug-buffer-bytes "${STRAGGLER_AUTO_DEBUG_BUFFER_BYTES:-67108864}"
      --auto-debug-recovery-iterations "${STRAGGLER_AUTO_DEBUG_RECOVERY_ITERATIONS:-3}"
      --auto-debug-post-alert-iterations "${STRAGGLER_AUTO_DEBUG_POST_ALERT_ITERATIONS:-3}"
    )
    if [[ -z ${STRAGGLER_EXPECTED_PER_COHORT:-} && -z ${STRAGGLER_MIN_SAMPLES:-} ]]; then
      _straggler_analyzer_args+=(--runtime-cohorts)
    fi
    case "${STRAGGLER_DEBUG_RECORDS:-0}" in
      1|true|TRUE|yes|YES|on|ON) _straggler_analyzer_args+=(--debug-records) ;;
      auto|AUTO|Auto) _straggler_analyzer_args+=(--auto-debug-records) ;;
      0|false|FALSE|no|NO|off|OFF|"") ;;
      *)
        _straggler_fail "STRAGGLER_DEBUG_RECORDS must be 0, 1, or auto"
        return 1
        ;;
    esac
    STRAGGLER_DINGTALK_CHART_DIR="${STRAGGLER_DINGTALK_CHART_DIR:-$_straggler_log_base}" \
      OUTPUT_DIR="${OUTPUT_DIR:-}" nohup "$_straggler_analyzer" "${_straggler_analyzer_args[@]}" >"$_straggler_log_base/analyzer.log" 2>&1 &
    echo $! >"$_straggler_analyzer_pid"
    echo "$_straggler_log_base/analyzer.log" >"$_straggler_analyzer_log_path"
  fi
  sleep 0.2
  kill -0 "$(<"$_straggler_analyzer_pid")" 2>/dev/null || {
    _straggler_fail "analyzer failed; see $_straggler_log_base/analyzer.log"
    return 1
  }
  _straggler_active_analyzer_log="$_straggler_log_base/analyzer.log"
  if [[ -s "$_straggler_analyzer_log_path" ]]; then
    _straggler_active_analyzer_log=$(<"$_straggler_analyzer_log_path")
  fi
  _straggler_active_log_dir=$(dirname -- "$_straggler_active_analyzer_log")
  _straggler_active_suppressed_log=${STRAGGLER_SUPPRESSED_ANOMALY_LOG:-"$_straggler_active_log_dir/suppressed-hook-anomalies.jsonl"}
  straggler_start_wandb_exporter \
    "$STRAGGLER_OBSERVER_ROOT" "$_straggler_active_analyzer_log" "$JOB_ID" \
    "$(<"$_straggler_analyzer_pid")" "${STRAGGLER_DINGTALK_CHART_DIR:-$_straggler_active_log_dir}" \
    "$_straggler_active_suppressed_log"
fi

_straggler_agent_pid="/tmp/straggler-agent-${JOB_ID}.pid"
if [[ ! -s "$_straggler_agent_pid" ]] || ! kill -0 "$(<"$_straggler_agent_pid")" 2>/dev/null; then
  _straggler_agent_args=(
    --socket-path "$MCORE_STRAGGLER_AGENT_SOCKET"
    --analyzer-addr "$STRAGGLER_ANALYZER_ADDR"
    --batch-size "${STRAGGLER_BATCH_SIZE:-64}"
    --flush-ms "${STRAGGLER_FLUSH_MS:-250}"
    --max-frame-bytes "${STRAGGLER_MAX_FRAME_BYTES:-65536}"
    --send-queue-capacity "${STRAGGLER_SEND_QUEUE_CAPACITY:-256}"
    --priority-queue-capacity "${STRAGGLER_PRIORITY_QUEUE_CAPACITY:-64}"
    --reconnect-initial-ms "${STRAGGLER_RECONNECT_INITIAL_MS:-100}"
    --reconnect-max-ms "${STRAGGLER_RECONNECT_MAX_MS:-5000}"
    --ack-timeout-ms "${STRAGGLER_ACK_TIMEOUT_MS:-5000}"
    --stats-interval-ms "${STRAGGLER_AGENT_STATS_INTERVAL_MS:-5000}"
  )
  nohup "$_straggler_agent" "${_straggler_agent_args[@]}" >"$_straggler_log_base/node-agent-${_straggler_host}.log" 2>&1 &
  echo $! >"$_straggler_agent_pid"
fi

_straggler_wait=50
while [[ ! -S "$MCORE_STRAGGLER_AGENT_SOCKET" ]] && (( _straggler_wait > 0 )); do
  sleep 0.1
  ((_straggler_wait--)) || true
done
if [[ ! -S "$MCORE_STRAGGLER_AGENT_SOCKET" ]]; then
  _straggler_fail "node agent failed; see $_straggler_log_base/node-agent-${_straggler_host}.log"
  return 1
fi

echo "[straggler] ready rank=$_straggler_rank analyzer=$STRAGGLER_ANALYZER_ADDR injection=pth topology=pending_runtime seed_world_size=$_straggler_total seed_PP=$_straggler_pp seed_EP=$_straggler_ep fallback_expected/cohort=$_straggler_expected logs=$_straggler_log_base suppressed=$_straggler_suppressed_log" >&2
unset _straggler_rank _straggler_nodes _straggler_gpus _straggler_pp _straggler_ep
unset _straggler_total _straggler_analyzer _straggler_agent
unset _straggler_analyzer_src _straggler_agent_src
unset _straggler_safe_job _straggler_local_root _straggler_local_bin
unset _straggler_analyzer_host _straggler_analyzer_ip _straggler_python
unset _straggler_dns_retries _straggler_dns_interval _straggler_dns_attempt
unset _straggler_log_base _straggler_host _straggler_expected _straggler_min _straggler_wait
unset _straggler_suppressed_log
unset _straggler_wandb_helper _straggler_analyzer_log_path _straggler_active_analyzer_log
unset _straggler_active_log_dir _straggler_active_suppressed_log
unset _straggler_analyzer_args _straggler_agent_args
unset _straggler_name _straggler_value
unset -f _straggler_require_positive_integer _straggler_is_ipv4_literal
