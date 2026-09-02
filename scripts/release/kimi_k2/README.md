# Kimi-K2 K8S deployment

Extract this release into a shared directory mounted at the same path on every
training node. The platform command can then remain a single shell command:

```bash
source /shared/tools/straggler-observer/scripts/install-straggler-observer.sh && bash /path/to/pretrain_kimi_platform_noforce_dailytest.sh
```

The sourced script uses `RANK` as the node rank. Rank 0 starts the analyzer;
every node starts one node agent. It also prepends a transparent `torchrun`
shim so that the unchanged training script is launched through
`megatron_straggler_patch.x1w_launcher`. This preserves the Kimi-K2-specific
`musa_patch.training` implementation, including tuple-loss handling.
The shim also appends `--log-straggler` when the original command does not
contain it. Set `MCORE_STRAGGLER_AUTO_ENABLE=0` to suppress this behavior.

The release may be placed on a `noexec` shared mount. Each node automatically
copies the analyzer, node agent, and `torchrun` shim to
`/tmp/straggler-observer-$JOB_ID/bin`, applies executable permissions, and
runs them from there.

Required platform variables are `RANK`, `WORLD_SIZE` (number of nodes), and
`MASTER_ADDR`. Kimi-K2 defaults are 8 GPUs/node, PP=2, and EP=8. They can be
overridden with `TQ_GPU_NUM`, `PP`, and `EP`.
`MASTER_ADDR` may be either an IPv4 address or a Kubernetes DNS hostname; the
installer resolves hostnames to IPv4 before starting the Rust node agent.

Logs default to `$OUTPUT_DIR/straggler-logs/$JOB_ID`, or to
`/tmp/straggler-logs/$JOB_ID` when `OUTPUT_DIR` is unset. Useful overrides:

- `STRAGGLER_LOG_DIR`
- `STRAGGLER_ANALYZER_PORT` (default 39091/UDP)
- `STRAGGLER_EXPECTED_PER_COHORT`
- `STRAGGLER_MIN_SAMPLES`
- `STRAGGLER_RATIO_THRESHOLD` (default 1.30)
- `STRAGGLER_ROBUST_Z_THRESHOLD`
- `STRAGGLER_DINGTALK_WEBHOOK` (optional; inject the robot URL through a Secret)
- `STRAGGLER_DINGTALK_COOLDOWN_SECONDS` (default 300; 0 disables cooldown)

Only the rank-0 process starts Analyzer, and it inherits these variables from the
sourced installer. Do not put the webhook value in the release archive or training
script. DingTalk delivery is asynchronous and does not block Analyzer's UDP loop.
