# Kimi-K2 K8S deployment

## Build the release archive

Run from any working directory:

```bash
/path/to/straggler-observer/scripts/release/kimi_k2/package_release.sh
```

The script builds both Rust release binaries, writes the archive and its SHA-256 file under
`dist/`, verifies required package entries, and validates the checksum. Every version includes a
local build-date suffix in `YYYYMMDD` format. A dirty worktree also ends in `-dirty`, so an older
package is not silently overwritten. Use a label or an explicit base version when preparing a
named test release:

```bash
RELEASE_LABEL=stat-denoise ./scripts/release/kimi_k2/package_release.sh
VERSION=2f9452a-stat-denoise ./scripts/release/kimi_k2/package_release.sh
RELEASE_DATE=20260916 RELEASE_LABEL=stat-denoise ./scripts/release/kimi_k2/package_release.sh
```

`SKIP_BUILD=1` reuses existing release binaries. Existing output is refused by default;
`FORCE=1` explicitly allows replacement. The archive contains `RELEASE-METADATA` with the Git
revision, clean/dirty state, release date, and UTC build timestamp, but it never copies logs,
`.env` files, or webhook configuration.

Extract this release into a shared directory mounted at the same path on every
training node. The platform command can then remain a single shell command:

```bash
source /shared/tools/straggler-observer/scripts/install-straggler-observer.sh && bash /path/to/pretrain_kimi_platform_noforce_dailytest.sh
```

The sourced script uses `RANK` as the node rank. Rank 0 starts the analyzer;
every node starts one node agent. Python injection is **site startup only**:
the installer writes and verifies `.pth` startup files in the training Python
environment. It does not change `PATH` or `PYTHONPATH`, wrap `torchrun`, inject a
launcher module, or add training arguments. No pip invocation or network access
is required. The release archive contains no `scripts/bin/torchrun`.

Activate the training environment **before** sourcing the installer. By default
it selects `python` on the current PATH, falling back to `python3`; set
`PYTHON_BIN=/path/to/training/python` if the interpreter must be selected explicitly.
The actual training workers must use that same Python environment, with normal
site initialization enabled. If a training script activates a different
environment later, activate/select that environment before sourcing instead.
The interpreter's site-packages must be writable, or an enabled user site must
be writable. Installation or verification failure stops the installer.

The startup files select the release through the job's `STRAGGLER_OBSERVER_ROOT`
environment variable. They are inert outside a sourced job, can be reused by
concurrent jobs using different release directories, and are installed
idempotently. Python 3.15's `.start` entrypoint is installed alongside `.pth`.
Ordinary `torchrun`, absolute torchrun paths, NUMA wrappers, direct Python scripts,
and spawned Python workers all retain their original command and arguments.

At Python startup, the bootstrap waits for training imports. For MUSA it lets
`musa_patch` finish its platform changes before installing the observer, preserving
the original training loop and tuple-loss behavior. The first training hook after
distributed and model-parallel initialization configures the observer automatically;
`--log-straggler` is not required. `MCORE_STRAGGLER_AUTO_ENABLE=0` disables automatic
configuration while leaving explicit detector configuration intact.
The default `MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO=0.80` enables per-step window
advancement and learns the baseline from warmup iterations. Existing explicit
detector configuration and iteration settings are respected.

`straggler_pth_install` and `straggler_pth_ready` startup logs identify the Python
environment and release. Training `straggler_capabilities` reports contain
`injection=pth`. `MCORE_STRAGGLER_AUTO_INSTALL=0` opts out of automatic injection.

For current Kimi-K2/DeepEP jobs the patch samples these production transfer
paths in addition to compute regions:

- `batch_h2d`: CPU batch tensor `.cuda()`/`.musa()` calls inside the user batch
  callback invoked by `schedules.forward_step()`, or inside the current
  `megatron.core.utils`/legacy `megatron.training.utils`
  `get_batch_on_this_tp_rank()`;
- `deepep_metadata_d2h`: DeepEP token-count `.item()`;
- `expert_metadata_d2h`: Grouped/Sequential Expert token-count `.tolist()`;
- `checkpoint_d2h`: current Megatron and legacy X1W filesystem-async preload;
- `optimizer_d2h`/`optimizer_h2d`: only when optimizer CPU offload is enabled.

The transfer probes wrap the actual Tensor primitive only inside the named
method scope. They do not globally classify arbitrary Tensor copies, and they
do not insert device synchronization.

The release may be placed on a `noexec` shared mount. Each node automatically
copies the analyzer and node agent to
`/tmp/straggler-observer-$JOB_ID/bin`, applies executable permissions, and
runs them from there.

Required platform variables are `RANK` and `MASTER_ADDR`. Set the job size with
`NNODES` plus `TQ_GPU_NUM`/`GPUS_PER_NODE`. For compatibility with the existing
Kubernetes launcher, `WORLD_SIZE` is treated as the number of nodes when
`LOCAL_WORLD_SIZE` is absent. In a standard torchrun environment,
`WORLD_SIZE` plus `LOCAL_WORLD_SIZE` are interpreted as total and local process
counts respectively. `STRAGGLER_TOPOLOGY_WORLD_SIZE` can always provide the
total rank count explicitly.

Topology is discovered from `torch.distributed` and Megatron `parallel_state`
after initialization and included in metric records. The analyzer automatically
expands capacity and derives cohort sizes from the reported world size, PP and
EP. TP and CP sizes and each record's TP rank are also reported end to end.
No `PP`, `EP`, or `STRAGGLER_TOPOLOGY_*` exports are required for topology discovery. Optional topology values seed capacity before runtime records arrive;
explicit capacity limits remain authoritative. Setting `STRAGGLER_EXPECTED_PER_COHORT`
or `STRAGGLER_MIN_SAMPLES` preserves manual cohort configuration. Layout signatures
are generated from runtime TP/PP/EP/CP unless explicitly configured.
`MASTER_ADDR` may be either an IPv4 address or a Kubernetes DNS hostname; the
installer uses valid IPv4 literals directly without DNS resolution. Hostnames
are resolved to IPv4 before starting the Rust node agent, with 30 attempts at
two-second intervals by default so that a new Kubernetes headless-service
record has time to become visible. Override this with
`STRAGGLER_DNS_RESOLVE_RETRIES` and `STRAGGLER_DNS_RESOLVE_INTERVAL_SECONDS`
when necessary.

Logs default to `$OUTPUT_DIR/straggler-logs/$JOB_ID/<timestamp>`, or to
`/tmp/straggler-logs/$JOB_ID/<timestamp>` when `OUTPUT_DIR` is unset. The installer
prints the actual directory as `logs=...`. Useful overrides:

- `STRAGGLER_LOG_DIR`
- `STRAGGLER_SUPPRESSED_ANOMALY_LOG` (default `$STRAGGLER_LOG_DIR/suppressed-hook-anomalies.jsonl`)
- `STRAGGLER_SUPPRESSED_ANOMALY_MAX_BYTES` (default 67108864)
- `STRAGGLER_SUPPRESSED_ANOMALY_RETAINED_FILES` (default 5)
- `STRAGGLER_SUPPRESSED_ANOMALY_MAX_CANDIDATES_PER_ITERATION` (default 64)
- `STRAGGLER_ANALYZER_PORT` (default 39091/TCP)
- `STRAGGLER_MAX_FRAME_BYTES` (default 65536)
- `STRAGGLER_SEND_QUEUE_CAPACITY` (default 256 normal batches)
- `STRAGGLER_PRIORITY_QUEUE_CAPACITY` (default 64 iteration-timing batches)
- `STRAGGLER_INGEST_QUEUE_CAPACITY` (default 4096)
- `STRAGGLER_MAX_TCP_CONNECTIONS` (default 4096)
- `STRAGGLER_MAX_AGENT_SEQUENCES` (default 100000)
- `STRAGGLER_AGENT_SEQUENCE_TTL_MS` (default 3600000)
- `STRAGGLER_AGENT_STATS_INTERVAL_MS` (default 5000)
- `STRAGGLER_RECONNECT_INITIAL_MS` / `STRAGGLER_RECONNECT_MAX_MS` (defaults 100/5000)
- `STRAGGLER_ACK_TIMEOUT_MS` (default 5000)
- `STRAGGLER_CAPACITY_REGION_SLOTS` (default 32)
- `STRAGGLER_CAPACITY_CONCURRENT_WINDOWS` (default 8)
- `STRAGGLER_CAPACITY_WINDOW_MS` (default 1000)
- `STRAGGLER_MAX_PENDING_COHORTS` (default 0 = topology-derived)
- `STRAGGLER_MAX_FINALIZED_TOMBSTONES` (default 0 = cohort-rate/TTL-derived)
- `STRAGGLER_MAX_RANK_HISTORIES` (default 0 = world-size-derived, clamped to 200000..500000)
- `STRAGGLER_MAX_ITERATION_STATES` (default 50000; also limits pending per-rank device evidence windows)
- `STRAGGLER_WINDOW_TIMEOUT_MS` (default 60000; waits for cohort ranks to arrive)
- `STRAGGLER_ITERATION_CORRELATION_WAIT_MS` (default 65000; waits for iteration evidence before diagnosis)
- `STRAGGLER_ITERATION_TOP_K` (default 3 distinct ranks)
- `STRAGGLER_ITERATION_FORWARD_TOP_K` (default 12 forward-path ranks, kept separate from downstream waits)
- `STRAGGLER_ITERATION_AUXILIARY_TOP_K` (default 3 optimizer/device-synchronization ranks)
- `STRAGGLER_ITERATION_CANDIDATE_CAPACITY` (default 256 internal rank/region observations; separate from displayed Top-K)
- `STRAGGLER_EXPECTED_PER_COHORT`
- `STRAGGLER_MIN_SAMPLES`
- `STRAGGLER_RATIO_THRESHOLD` (default 1.30; non-transfer regions)
- `STRAGGLER_TRANSFER_RATIO_THRESHOLD` (default 2.0; H2D/D2H regions)
- `STRAGGLER_ROBUST_Z_THRESHOLD`
- `STRAGGLER_TRANSFER_MIN_BYTES` (default 16777216; smaller H2D/D2H records are not analyzed)
- `STRAGGLER_TRANSFER_MIN_EXCESS_MS` (default 0.10; H2D/D2H measurement-noise floor)
- `STRAGGLER_TEMPORAL_BASELINE_WINDOWS` (default 32)
- `STRAGGLER_TEMPORAL_MIN_SAMPLES` (default 8)
- `STRAGGLER_TEMPORAL_Z_THRESHOLD` (default 5.0)
- `STRAGGLER_EPISODE_RECOVERY_WINDOWS` (default 3)
- `STRAGGLER_MIN_EXPLANATION_RATIO` (default 0.05)
- `STRAGGLER_REQUIRED_SLOW_ITERATIONS` (default 5; Analyzer alert gate)
- `STRAGGLER_DINGTALK_WEBHOOK` (optional; inject the robot URL through a Secret)
- `STRAGGLER_DINGTALK_COOLDOWN_SECONDS` (default 300; 0 disables cooldown)
- `STRAGGLER_DINGTALK_CHART_ENABLED` (default true; renders per-rank forward timing charts for iteration alerts)
- `STRAGGLER_DINGTALK_CHART_DIR` (default: the same directory as `analyzer.log` with the release launcher)
- `STRAGGLER_DINGTALK_CHART_BASE_URL` (optional HTTP(S) directory URL serving the same PNG filenames;
  required for inline images with a Webhook-only robot)
- `STRAGGLER_WANDB_ENABLED` (default false; starts one fail-open exporter on rank 0)
- `STRAGGLER_WANDB_PYTHON` (optional Python 3.10+ interpreter with `wandb>=0.25,<0.32` installed)
- `STRAGGLER_WANDB_RUN_NAME`, `STRAGGLER_WANDB_GROUP`, `STRAGGLER_WANDB_TAGS` (optional run display metadata)
- `WANDB_PROJECT` (default `straggler-observer`), `WANDB_ENTITY`, `WANDB_API_KEY`, `WANDB_BASE_URL`, `WANDB_MODE`
- `STRAGGLER_DEBUG_RECORDS` (`0`, `1`, or `auto`; default auto)
- `MCORE_STRAGGLER_STATS_EVERY_WINDOWS` (default 10; 0 disables periodic per-rank collection statistics)
- `STRAGGLER_AUTO_DEBUG_BUFFER_BYTES` (default 67108864)
- `STRAGGLER_AUTO_DEBUG_RECOVERY_ITERATIONS` (default 3)
- `STRAGGLER_AUTO_DEBUG_POST_ALERT_ITERATIONS` (deprecated compatibility option; capture continues until recovery)

The release launcher enables rank propagation analysis and writes
`straggler-propagation-<hash>.dot` snapshots to the same directory as the PNG charts
(`STRAGGLER_DINGTALK_CHART_DIR`, default: beside `analyzer.log`). Snapshots update when
the propagation graph changes. Restart the analyzer to apply these launch settings;
sourcing the installer again reuses an existing analyzer process.

The 60s cohort timeout and 65s correlation wait target a single 10,240-rank
Kimi job with a 25s reporting interval and up to 50s delayed evidence. This
combination passed the production-region simulation; it also delays diagnosis
and retains device evidence longer. Multiple jobs sharing an analyzer or faster
iterations may exceed the default 50,000 device-window limit. Tune
`STRAGGLER_MAX_ITERATION_STATES` against rank count, job count and overlapping
iterations, and monitor capacity-eviction counters. Collection batch, flush and
queue defaults are unchanged. For the tested 32-rank topology with approximately
12s delayed evidence, a shorter wait can be selected before sourcing:

```bash
export STRAGGLER_WINDOW_TIMEOUT_MS=5000
export STRAGGLER_ITERATION_CORRELATION_WAIT_MS=15000
```

Raw records use `STRAGGLER_DEBUG_RECORDS=auto` by default to capture diagnostic
evidence on slow iterations; set `STRAGGLER_DEBUG_RECORDS=0` to disable them.
Per-rank collection statistics are emitted
every 10 windows by default so queue-full, Event-timeout and sink drops remain
observable. At 25s per iteration this is approximately once every 250s per rank.

Charts compare all sampled ranks in affected PP stages with the same rank's median of up to four
previous healthy iterations. They include peers outside the machine Top 3, paginate automatically,
and run inside the Rust notification worker with an embedded font; no Python plotting dependency
is needed. By default, PNGs are saved beside `analyzer.log` and the alert lists the absolute path
to each image; no image server configuration is needed for this mode. A server filesystem path
is displayed as text in DingTalk. To additionally display inline images, an optional existing
image server can serve `STRAGGLER_DINGTALK_CHART_DIR` at `STRAGGLER_DINGTALK_CHART_BASE_URL`.
A Webhook alone cannot upload local PNGs. Text alerts still send if chart rendering fails.
The chart directory retains at most 128 generated PNGs, without touching log files.

W&B support is optional and does not change the release's Python 3.8+ training instrumentation.
For the curated three-section view (overview, affected ranks, collapsed analyzer diagnostics),
install `./python[wandb-workspace]` in a logged-in Python 3.10+ environment, then run
`megatron-straggler-wandb-workspace --entity <team> --project straggler-observer` once.
Open the printed workspace URL; the command creates a new view and preserves existing views.
New runs include slowdown percentages and a dedicated affected-rank table. W&B-enabled launchers
enable iteration timing with an 80% overrun threshold when no timing configuration was supplied.
The table includes self-history ratios, peer ratios, PP/EP coordinates and evidence roles.
Dedicated per-rank forward/local-compute curves show self-history evidence even for singleton
cohorts whose peer ratio is always 1, without requiring DingTalk or PNG generation.
Use `megatron-straggler-wandb-export --analyzer-log <log> --job-id <job> --once` to import
an existing log into a new run and exit. Recreate the curated workspace and open its printed URL
to see new panels; an old automatic view is not changed by updating the exporter.
When enabled, the exporter itself requires Python 3.10+ and a preinstalled W&B SDK; the installer
never downloads packages at job startup. It tails `analyzer.log` from a separate process and uploads
iteration metrics, alerts, analyzer health, recent-event tables, and chart images to one independent
run per exporter invocation, with a random ID and `resume=never` even when `JOB_ID` is reused.
Display names have a random suffix and Artifacts are isolated by run ID. Restarting an exporter
replays the current log from the beginning into a new run. PID files are scoped to the log directory.
Raw metric lines are not logged individually; the analyzer log, suppressed-anomaly
JSONL, and PNGs are attached as an Artifact after auto-debug capture stops and on graceful exporter
shutdown. Missing dependencies, authentication, or network access only stop the exporter and are
reported in `wandb-exporter.log`.

```bash
python3.10 -m pip install 'wandb>=0.25,<0.32'
export STRAGGLER_WANDB_ENABLED=1
export STRAGGLER_WANDB_PYTHON=python3.10
export WANDB_PROJECT=straggler-observer
export WANDB_API_KEY='<secret>'
# Set WANDB_MODE=offline when the training cluster cannot reach W&B.
```

With `STRAGGLER_DEBUG_RECORDS=1`, Analyzer adds one `straggler_raw_metric` JSON line for every
valid incoming `MetricRecord`, including all normal peer ranks rather than only anomaly output.
The complete wire record is nested under `record`, with `agent_hostname` and `batch_sent_at_ns`
on the outer object. Analyzer adds `host_ip` from the TCP peer address it actually observes.
This can multiply `analyzer.log` volume and adds serialization/stdout work to the receive loop, so
disable it after collecting a short diagnostic interval.

With `STRAGGLER_DEBUG_RECORDS=auto`, Analyzer keeps a bounded 64 MiB pre-trigger ring buffer.
The first accepted slow iteration starts output only for that JOB and replays that JOB's buffered
records. Collection stops after three consecutive normal iterations by default.
A sustained slowdown continues writing raw records until recovery; the deprecated
post-alert iteration option does not impose a capture-length limit. Search for
`straggler_auto_debug_started`, `straggler_auto_debug_stopped`, and
`straggler_auto_debug_records_dropped` to see the exact range and buffer eviction counters.

All ranked alert entries mean **affected rank**, not proven fault source. DP2 pairwise output carries
`pair_peer`. DingTalk payloads use one vertical Markdown text block per candidate for the affected rank,
node, IP, topology ranks, peer, ratio, projected excess time, explanation ratio, and signal/impact confidence.
When the Analyzer process inherits a non-empty `OUTPUT_DIR`, both rank-level and iteration-slowdown
DingTalk messages append it as the final line for direct access to the training output location.
`forward_device_span` and `iteration_device_span` are synchronization-coupled and may identify
a waiter on the peer path. Larger median/MAD cohorts have no single fixed pair.
The alert body uses no table, image, or emoji arrow, so it remains readable, searchable, and copyable
across desktop and mobile clients.

The separate suppressed-anomaly JSONL contains confirmed hook episode starts whose iteration
stayed below the slowdown threshold. It does not trigger DingTalk, rotates at the configured size,
and retains the configured number of numbered backups.

DingTalk delivery runs in an asynchronous FIFO worker. Each delivery round makes at most three HTTP
attempts. If a round fails, the accepted message remains pending and is retried after exponential
backoff starting at 5 seconds and capped at 60 seconds, until delivery succeeds. A pending key is
coalesced instead of being enqueued repeatedly; successful delivery starts its normal cooldown.
Stats expose failed rounds, recovered messages, pending deliveries, and pending-key suppression.

This retry guarantee is process-local: restarting Analyzer loses the in-memory queue, and a new
notification can still be dropped when the bounded channel is full.

To make rank-level detection auxiliary evidence for a job-level slowdown, set the
following variables in the training container before sourcing the installer:

- `MCORE_STRAGGLER_EXPECTED_ITERATION_MS` (optional fixed milliseconds; use `7000`
  for 7 seconds; when unset while either setting below is provided, the warmup
  baseline is learned automatically)
- `MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO` (default `0.80`)
- `MCORE_STRAGGLER_ITERATION_WARMUP` (default `5`; automatic mode discards the first
  successful iteration and takes the median of the rest; minimum `2`; in fixed mode
  this remains the number of skipped initial iteration IDs)

With an expected time of 26000 ms and an overrun ratio of 0.80, only a successful
`train_step()` taking at least 46800 ms opens the DingTalk gate. Affected ranks are
then attached as Top-K evidence; a slow iteration without an affected-rank entry is still
reported as an unlocalized job-level slowdown. Normal iterations and affected-rank entries
continue to appear in Analyzer JSON output without producing DingTalk notifications.
Low-confidence Top-K entries are explicitly labeled as weakly related affected ranks.
By default, a slowdown notification requires five strictly consecutive slow iteration IDs for
the same job. A normal iteration or an iteration-ID gap resets the streak; duplicate and
out-of-order timing records do not advance it. Set `STRAGGLER_REQUIRED_SLOW_ITERATIONS` to tune
this Analyzer-side gate.

Transfer candidates use a context-local temporal baseline in addition to the cohort peer test.
The context separates provider, model layout, VP stage, call index, and transfer-size bucket.
Context histories survive sampling rotation and remain bounded by the global history capacity/TTL.
After at least eight baseline samples, an H2D/D2H signal must exceed the configured absolute
floor, its dynamic median/MAD excess threshold, its own historical robust-z threshold, and its
historical peer log-ratio threshold. A confirmed episode is emitted once and must observe three
clean samples before it can alert again.

Slow-iteration entries report statistical signal confidence and `impact_confidence`. The
single-sample excess is projected by `num_microbatches`; an entry explaining at least
`STRAGGLER_MIN_EXPLANATION_RATIO` of the iteration excess is considered strongly associated with
the slowdown, not a proven cause. Legacy `causal_confidence` fields remain same-value compatibility
aliases. A statistically unusual but operationally tiny transfer remains diagnostic evidence.

The X1W adapter instruments the module-local `musa_patch.training.train_step()` used
by the real training loop. It finishes timing after that loop's existing post-step
`torch.musa.synchronize()`, so device completion is included without adding another
synchronization.

Only the rank-0 process starts Analyzer, and it inherits these variables from the
sourced installer. Do not put the webhook value in the release archive or training
script. DingTalk delivery is asynchronous and does not block Analyzer's TCP ingest loop.

## Runtime topology diagnostics

Each training rank writes a structured `straggler_topology` JSON line to its
training stderr when topology is resolved. It includes `runtime_topology`
(`world_size`, `tp`, `pp`, `ep`, `cp`), `tp_rank`, PP/EP/expert-DP ranks, layout,
and the runtime source. Explicit layout signatures do not disable TP discovery.
If process groups are not ready, `status=pending` includes the error reason and
one-second retry interval; pending reminders appear at most once per minute per
rank. A successful retry emits `status=resolved` once.

The analyzer writes the same event with `stage=analyzer` to `analyzer.log` in the
log directory printed by the installer (`STRAGGLER_LOG_DIR` overrides it).
`status=applied` records runtime topology, automatic/manual cohort mode, effective
cohort size and sample threshold, and effective capacity limits. Missing or
invalid metadata logs `status=missing` or `status=invalid` and indicates the
startup fallback. Logs appear on first observation and topology/layout changes,
not on every metric. Older records preserve unknown TP values rather than
claiming TP=1. The installer's `seed_*` values are only startup estimates.

```bash
rg 'straggler_topology' /path/to/training.log
rg 'straggler_topology' /path/to/log-directory/analyzer.log
```
