#!/usr/bin/env bash

# Optional, fail-open W&B exporter lifecycle shared by local and release scripts.
STRAGGLER_WANDB_EXPORTER_PID=${STRAGGLER_WANDB_EXPORTER_PID:-}

straggler_wandb_is_enabled() {
    case "${STRAGGLER_WANDB_ENABLED:-0}" in
        1|true|TRUE|yes|YES|on|ON) return 0 ;;
        0|false|FALSE|no|NO|off|OFF|"") return 1 ;;
        *)
            echo "[straggler] WARNING: invalid STRAGGLER_WANDB_ENABLED='${STRAGGLER_WANDB_ENABLED}'; W&B disabled" >&2
            return 1
            ;;
    esac
}

# Arguments: observer_root analyzer_log job_id analyzer_pid chart_dir [suppressed_log]
straggler_start_wandb_exporter() {
    straggler_wandb_is_enabled || return 0

    # Enable iteration wall timing for W&B overview unless the job already
    # supplied explicit timing settings. This runs before training starts.
    if [[ -z ${MCORE_STRAGGLER_EXPECTED_ITERATION_MS:-} &&
          -z ${MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO:-} &&
          -z ${MCORE_STRAGGLER_ITERATION_WARMUP:-} ]]; then
        export MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO=0.80
    fi

    local observer_root=$1
    local analyzer_log=$2
    local job_id=$3
    local analyzer_pid=$4
    local chart_dir=$5
    local suppressed_log=${6:-}
    local python_bin=${STRAGGLER_WANDB_PYTHON:-${PYTHON_BIN:-python3}}
    local safe_job=${job_id//[^a-zA-Z0-9_.-]/_}
    local pid_file=${STRAGGLER_WANDB_PID_FILE:-/tmp/straggler-wandb-${safe_job}.pid}
    local exporter_log=${STRAGGLER_WANDB_LOG:-$(dirname -- "$analyzer_log")/wandb-exporter.log}
    local python_path="$observer_root/python/src${PYTHONPATH:+:$PYTHONPATH}"
    local -a args=(
        --analyzer-log "$analyzer_log"
        --job-id "$job_id"
        --chart-dir "$chart_dir"
        --analyzer-pid "$analyzer_pid"
        --state-file "$(dirname -- "$analyzer_log")/.wandb-exporter-state.json"
    )

    if [[ -n "$suppressed_log" ]]; then
        args+=(--suppressed-log "$suppressed_log")
    fi
    if ! command -v "$python_bin" >/dev/null 2>&1; then
        echo "[straggler] WARNING: W&B exporter disabled; Python not found: $python_bin" >&2
        return 0
    fi
    if ! PYTHONPATH="$python_path" MCORE_STRAGGLER_AUTO_INSTALL=0 "$python_bin" -c \
        'import sys; assert sys.version_info >= (3, 10); import wandb' >/dev/null 2>&1; then
        echo "[straggler] WARNING: W&B exporter requires Python >=3.10 and the optional wandb package" >&2
        return 0
    fi

    if [[ -s "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
        STRAGGLER_WANDB_EXPORTER_PID=$(<"$pid_file")
        echo "[straggler] W&B exporter already running pid=$STRAGGLER_WANDB_EXPORTER_PID" >&2
        return 0
    fi

    PYTHONPATH="$python_path" MCORE_STRAGGLER_AUTO_INSTALL=0 \
        nohup "$python_bin" -m megatron_straggler_patch.wandb_exporter "${args[@]}" \
        >"$exporter_log" 2>&1 &
    STRAGGLER_WANDB_EXPORTER_PID=$!
    if ! echo "$STRAGGLER_WANDB_EXPORTER_PID" >"$pid_file"; then
        echo "[straggler] WARNING: cannot write W&B exporter PID file: $pid_file" >&2
    fi
    sleep 0.2
    if ! kill -0 "$STRAGGLER_WANDB_EXPORTER_PID" 2>/dev/null; then
        echo "[straggler] WARNING: W&B exporter exited; see $exporter_log" >&2
        STRAGGLER_WANDB_EXPORTER_PID=
        return 0
    fi
    echo "[straggler] W&B exporter ready pid=$STRAGGLER_WANDB_EXPORTER_PID log=$exporter_log" >&2
}

straggler_stop_wandb_exporter() {
    if [[ -n ${STRAGGLER_WANDB_EXPORTER_PID:-} ]]; then
        kill "$STRAGGLER_WANDB_EXPORTER_PID" 2>/dev/null || true
        wait "$STRAGGLER_WANDB_EXPORTER_PID" 2>/dev/null || true
        STRAGGLER_WANDB_EXPORTER_PID=
    fi
}
