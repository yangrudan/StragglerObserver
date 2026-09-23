#!/usr/bin/env bash

# Populate ANALYZER_DEBUG_ARGS for local scripts that start Analyzer directly.
# Keep this mapping aligned with scripts/release/kimi_k2/install-straggler-observer.sh.
straggler_configure_analyzer_debug_args() {
    ANALYZER_DEBUG_ARGS=(
        --auto-debug-buffer-bytes "${STRAGGLER_AUTO_DEBUG_BUFFER_BYTES:-67108864}"
        --auto-debug-recovery-iterations "${STRAGGLER_AUTO_DEBUG_RECOVERY_ITERATIONS:-3}"
        --auto-debug-post-alert-iterations "${STRAGGLER_AUTO_DEBUG_POST_ALERT_ITERATIONS:-3}"
    )

    case "${STRAGGLER_DEBUG_RECORDS:-0}" in
        1|true|TRUE|yes|YES|on|ON) ANALYZER_DEBUG_ARGS+=(--debug-records) ;;
        auto|AUTO|Auto) ANALYZER_DEBUG_ARGS+=(--auto-debug-records) ;;
        0|false|FALSE|no|NO|off|OFF|"") ;;
        *)
            echo "ERROR: STRAGGLER_DEBUG_RECORDS must be 0, 1, or auto" >&2
            return 2
            ;;
    esac
}
