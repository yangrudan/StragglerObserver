use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Parser;
use serde::Serialize;
use straggler_protocol::{BatchAck, MetricBatch, MetricRecord, NodeAlert, RankPeer};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, Semaphore};
use tokio::time;

mod charts;
mod dingtalk;
mod rotating_jsonl;

use dingtalk::{DingTalkCountersSnapshot, DingTalkNotifier};
use rotating_jsonl::RotatingJsonl;

const DEFAULT_TRANSFER_MIN_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Debug, Parser)]
#[command(about = "Node-level analyzer for Megatron compute and D2H stragglers")]
struct Args {
    #[arg(long, default_value = "0.0.0.0:39091")]
    bind: SocketAddr,

    #[arg(long, default_value_t = 65_536)]
    max_frame_bytes: usize,
    #[arg(long, default_value_t = 4_096)]
    ingest_queue_capacity: usize,
    #[arg(long, default_value_t = 4_096)]
    max_tcp_connections: usize,
    #[arg(long, default_value_t = 3_600_000)]
    agent_sequence_ttl_ms: u64,
    #[arg(long, default_value_t = 100_000)]
    max_agent_sequences: usize,

    #[arg(long, default_value_t = 48)]
    expected_per_cohort: usize,

    /// Derive cohort membership from each window's runtime topology.
    #[arg(long)]
    runtime_cohorts: bool,

    #[arg(long, default_value_t = 8)]
    min_samples: usize,

    #[arg(long, default_value_t = 5_000)]
    window_timeout_ms: u64,

    #[arg(long, default_value_t = 1.30)]
    ratio_threshold: f64,

    /// Minimum slowdown ratio for the second primary compute-region witness.
    #[arg(long, default_value_t = 1.10)]
    device_corroborating_ratio_threshold: f64,

    /// Relative slowdown threshold for H2D/D2H records that pass the size filter.
    #[arg(long, default_value_t = 2.0)]
    transfer_ratio_threshold: f64,

    #[arg(long, default_value_t = 5.0)]
    robust_z_threshold: f64,

    #[arg(long, default_value_t = 5)]
    history_windows: usize,

    #[arg(long, default_value_t = 3)]
    required_bad_windows: usize,

    /// Minimum transfer excess above its peer baseline before it can be anomalous.
    #[arg(long, default_value_t = 0.10)]
    transfer_min_excess_ms: f64,

    /// Ignore H2D/D2H records smaller than this many bytes during analysis.
    #[arg(long, default_value_t = DEFAULT_TRANSFER_MIN_BYTES)]
    transfer_min_bytes: u64,

    /// Number of healthy/context-local observations retained for temporal baselines.
    #[arg(long, default_value_t = 32)]
    temporal_baseline_windows: usize,

    /// Observations required before transfer temporal z-scores become authoritative.
    #[arg(long, default_value_t = 8)]
    temporal_min_samples: usize,

    /// Robust temporal z threshold applied to both self time and peer log-ratio.
    #[arg(long, default_value_t = 5.0)]
    temporal_z_threshold: f64,

    /// Consecutive clean observations required to close an active alert episode.
    #[arg(long, default_value_t = 3)]
    episode_recovery_windows: usize,

    /// Minimum projected fraction of iteration excess required for causal confidence.
    #[arg(long, default_value_t = 0.05)]
    min_explanation_ratio: f64,

    #[arg(long, default_value_t = 5_000)]
    stats_interval_ms: u64,

    /// Emit every valid incoming MetricRecord as a straggler_raw_metric JSON line.
    #[arg(long, conflicts_with = "auto_debug_records")]
    debug_records: bool,

    /// Buffer raw records and emit one job automatically when a slow iteration appears.
    #[arg(long, conflicts_with = "debug_records")]
    auto_debug_records: bool,

    /// Global byte limit for the automatic debug pre-trigger ring buffer.
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    auto_debug_buffer_bytes: usize,

    /// Consecutive clean iterations that stop an automatic debug session.
    #[arg(long, default_value_t = 3)]
    auto_debug_recovery_iterations: usize,

    /// Deprecated compatibility option; active captures now continue until recovery.
    #[arg(long, default_value_t = 3)]
    auto_debug_post_alert_iterations: usize,

    /// Zero selects the topology-derived automatic limit.
    #[arg(long, default_value_t = 0)]
    max_pending_cohorts: usize,
    /// Zero selects the cohort-rate/TTL-derived automatic limit.
    #[arg(long, default_value_t = 0)]
    max_finalized_tombstones: usize,
    /// Zero selects world-size × region-slots, clamped to 200k..500k.
    #[arg(long, default_value_t = 0)]
    max_rank_histories: usize,
    #[arg(long, default_value_t = 1)]
    topology_world_size: usize,
    #[arg(long, default_value_t = 1)]
    topology_pp: usize,
    #[arg(long, default_value_t = 1)]
    topology_ep: usize,
    #[arg(long, default_value_t = 32)]
    capacity_region_slots: usize,
    #[arg(long, default_value_t = 8)]
    capacity_concurrent_windows: usize,
    #[arg(long, default_value_t = 1_000)]
    capacity_window_ms: u64,
    #[arg(long, default_value_t = 10_000)]
    max_active_jobs: usize,
    #[arg(long, default_value_t = 60_000)]
    finalized_ttl_ms: u64,
    #[arg(long, default_value_t = 1_800_000)]
    rank_history_ttl_ms: u64,
    #[arg(long, default_value_t = 3_600_000)]
    job_idle_ttl_ms: u64,
    #[arg(long, default_value_t = 1_000)]
    state_gc_interval_ms: u64,
    #[arg(long, default_value_t = 50_000)]
    max_iteration_states: usize,
    #[arg(long, default_value_t = 300_000)]
    iteration_state_ttl_ms: u64,
    #[arg(long, default_value_t = 5_000)]
    iteration_correlation_wait_ms: u64,
    /// Strictly consecutive slow iterations required before slowdown notification.
    #[arg(long, default_value_t = 5)]
    required_slow_iterations: usize,
    #[arg(long, default_value_t = 3)]
    iteration_top_k: usize,

    /// Number of forward-path ranks retained in slowdown diagnostics.
    #[arg(long, default_value_t = 12)]
    iteration_forward_top_k: usize,

    /// Number of optimizer and synchronization ranks retained in slowdown diagnostics.
    #[arg(long, default_value_t = 3)]
    iteration_auxiliary_top_k: usize,

    /// Internal evidence capacity, independent of displayed distinct ranks.
    #[arg(long, default_value_t = 256)]
    iteration_candidate_capacity: usize,

    /// JSONL file for confirmed hook anomalies suppressed by a normal iteration.
    #[arg(long)]
    suppressed_anomaly_log: Option<PathBuf>,

    /// Rotate the suppressed hook anomaly JSONL file before it exceeds this size.
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    suppressed_anomaly_max_bytes: u64,

    /// Number of rotated suppressed hook anomaly files retained beside the active file.
    #[arg(long, default_value_t = 5)]
    suppressed_anomaly_retained_files: usize,

    /// Maximum confirmed hook anomalies retained for one normal iteration.
    #[arg(long, default_value_t = 64)]
    suppressed_anomaly_max_candidates_per_iteration: usize,

    /// Phase 2 (docs/rank-anomaly-propagation-design.md section 17): enable
    /// dynamic PP/EP propagation edge tracking and the
    /// `straggler_rank_propagation` output event. Disabled by default; only
    /// turn on for experiments that have validated the static topology
    /// association against the deployment's actual layout.
    #[arg(long, default_value_t = false)]
    propagation_enabled: bool,

    /// Rolling window (in finalized iterations) `K` used for
    /// `source_iterations`/`supporting_iterations`/`propagation_ratio`.
    #[arg(long, default_value_t = 10)]
    propagation_window_iterations: usize,

    /// Minimum `source_iterations` within the window before a propagation
    /// edge is reported (design section 8.2).
    #[arg(long, default_value_t = 3)]
    propagation_min_source_iterations: usize,

    /// Minimum `supporting_iterations` within the window before a
    /// propagation edge is reported (design section 8.2).
    #[arg(long, default_value_t = 3)]
    propagation_min_supporting_iterations: usize,

    /// `propagation_ratio` at/above which an edge is colored red instead of
    /// orange (design section 8.3).
    #[arg(long, default_value_t = 0.80)]
    propagation_red_ratio: f64,

    /// `propagation_ratio` at/above which an edge is colored orange instead
    /// of hidden/gray (design section 8.3).
    #[arg(long, default_value_t = 0.50)]
    propagation_orange_ratio: f64,

    /// Per-job cap on distinct ranks retained in propagation edge state.
    #[arg(long, default_value_t = 20_000)]
    max_propagation_ranks_per_job: usize,

    /// Per-job cap on distinct propagation edges retained.
    #[arg(long, default_value_t = 200_000)]
    max_propagation_edges_per_job: usize,

    /// Phase 3 (docs/rank-anomaly-propagation-design.md section 9): number
    /// of consecutive known-normal iterations for both endpoints before an
    /// `active`/`source_active_effect_absent`/`draining` edge transitions to
    /// `recovering`.
    #[arg(long, default_value_t = 3)]
    propagation_recovering_iterations: usize,

    /// Phase 3: number of consecutive known-normal iterations while
    /// `recovering` before an edge transitions to `hidden` (still retained
    /// in state, just not surfaced as currently active).
    #[arg(long, default_value_t = 5)]
    propagation_hide_iterations: usize,

    /// Phase 3: maximum number of iterations an edge may stay `draining`
    /// (source recovered, effect still abnormal) before the episode is
    /// closed and the edge transitions to `hidden`, so a stuck "draining"
    /// edge cannot linger forever.
    #[arg(long, default_value_t = 5)]
    propagation_draining_timeout_iterations: usize,

    /// Phase 4 (docs/rank-anomaly-propagation-design.md section 14):
    /// optional directory to write a per-job Graphviz DOT snapshot of the
    /// current propagation graph (`straggler-propagation-<hash>.dot`),
    /// overwritten whenever a `straggler_rank_propagation` event is
    /// emitted. Disabled by default; has no effect unless
    /// `propagation_enabled` is also set.
    #[arg(long)]
    propagation_dot_dir: Option<PathBuf>,
}

impl Args {
    fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("expected-per-cohort", self.expected_per_cohort),
            ("min-samples", self.min_samples),
            ("history-windows", self.history_windows),
            ("required-bad-windows", self.required_bad_windows),
            ("temporal-baseline-windows", self.temporal_baseline_windows),
            ("temporal-min-samples", self.temporal_min_samples),
            ("episode-recovery-windows", self.episode_recovery_windows),
            ("max-frame-bytes", self.max_frame_bytes),
            ("ingest-queue-capacity", self.ingest_queue_capacity),
            ("max-tcp-connections", self.max_tcp_connections),
            ("max-agent-sequences", self.max_agent_sequences),
            ("topology-world-size", self.topology_world_size),
            ("topology-pp", self.topology_pp),
            ("topology-ep", self.topology_ep),
            ("capacity-region-slots", self.capacity_region_slots),
            (
                "capacity-concurrent-windows",
                self.capacity_concurrent_windows,
            ),
            ("max-active-jobs", self.max_active_jobs),
            ("max-iteration-states", self.max_iteration_states),
            ("required-slow-iterations", self.required_slow_iterations),
            ("iteration-top-k", self.iteration_top_k),
            ("iteration-forward-top-k", self.iteration_forward_top_k),
            ("iteration-auxiliary-top-k", self.iteration_auxiliary_top_k),
            (
                "iteration-candidate-capacity",
                self.iteration_candidate_capacity,
            ),
            ("auto-debug-buffer-bytes", self.auto_debug_buffer_bytes),
            (
                "auto-debug-recovery-iterations",
                self.auto_debug_recovery_iterations,
            ),
            (
                "auto-debug-post-alert-iterations",
                self.auto_debug_post_alert_iterations,
            ),
            (
                "suppressed-anomaly-max-candidates-per-iteration",
                self.suppressed_anomaly_max_candidates_per_iteration,
            ),
            (
                "propagation-window-iterations",
                self.propagation_window_iterations,
            ),
            (
                "propagation-min-source-iterations",
                self.propagation_min_source_iterations,
            ),
            (
                "propagation-min-supporting-iterations",
                self.propagation_min_supporting_iterations,
            ),
            (
                "max-propagation-ranks-per-job",
                self.max_propagation_ranks_per_job,
            ),
            (
                "max-propagation-edges-per-job",
                self.max_propagation_edges_per_job,
            ),
            (
                "propagation-recovering-iterations",
                self.propagation_recovering_iterations,
            ),
            (
                "propagation-hide-iterations",
                self.propagation_hide_iterations,
            ),
            (
                "propagation-draining-timeout-iterations",
                self.propagation_draining_timeout_iterations,
            ),
        ] {
            if value == 0 {
                bail!("--{name} must be greater than zero");
            }
        }
        for (name, value) in [
            ("window-timeout-ms", self.window_timeout_ms),
            ("stats-interval-ms", self.stats_interval_ms),
            ("finalized-ttl-ms", self.finalized_ttl_ms),
            ("rank-history-ttl-ms", self.rank_history_ttl_ms),
            ("job-idle-ttl-ms", self.job_idle_ttl_ms),
            ("state-gc-interval-ms", self.state_gc_interval_ms),
            ("iteration-state-ttl-ms", self.iteration_state_ttl_ms),
            ("agent-sequence-ttl-ms", self.agent_sequence_ttl_ms),
            ("capacity-window-ms", self.capacity_window_ms),
        ] {
            if value == 0 {
                bail!("--{name} must be greater than zero");
            }
        }
        if self.min_samples > self.expected_per_cohort {
            bail!("--min-samples must not exceed --expected-per-cohort");
        }
        if self.expected_per_cohort == 2 && self.min_samples != 2 {
            bail!("--min-samples must be 2 when --expected-per-cohort is 2");
        }
        if self.required_bad_windows > self.history_windows {
            bail!("--required-bad-windows must not exceed --history-windows");
        }
        if self.temporal_min_samples > self.temporal_baseline_windows {
            bail!("--temporal-min-samples must not exceed --temporal-baseline-windows");
        }
        if !self.ratio_threshold.is_finite() || self.ratio_threshold <= 1.0 {
            bail!("--ratio-threshold must be finite and greater than 1");
        }
        if !self.device_corroborating_ratio_threshold.is_finite()
            || self.device_corroborating_ratio_threshold <= 1.0
            || self.device_corroborating_ratio_threshold > self.ratio_threshold
        {
            bail!("--device-corroborating-ratio-threshold must be finite, greater than 1, and no greater than --ratio-threshold");
        }
        if !self.transfer_ratio_threshold.is_finite() || self.transfer_ratio_threshold <= 1.0 {
            bail!("--transfer-ratio-threshold must be finite and greater than 1");
        }
        if !self.robust_z_threshold.is_finite() || self.robust_z_threshold < 0.0 {
            bail!("--robust-z-threshold must be finite and non-negative");
        }
        if !self.transfer_min_excess_ms.is_finite() || self.transfer_min_excess_ms < 0.0 {
            bail!("--transfer-min-excess-ms must be finite and non-negative");
        }
        if !self.temporal_z_threshold.is_finite() || self.temporal_z_threshold < 0.0 {
            bail!("--temporal-z-threshold must be finite and non-negative");
        }
        if !self.min_explanation_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.min_explanation_ratio)
        {
            bail!("--min-explanation-ratio must be finite and between 0 and 1");
        }
        if self.iteration_correlation_wait_ms > self.iteration_state_ttl_ms {
            bail!("--iteration-correlation-wait-ms must not exceed --iteration-state-ttl-ms");
        }
        if self.suppressed_anomaly_max_bytes == 0 {
            bail!("--suppressed-anomaly-max-bytes must be greater than zero");
        }
        if self.max_frame_bytes < 256 {
            bail!("--max-frame-bytes must be at least 256");
        }
        if self.propagation_min_source_iterations > self.propagation_window_iterations
            || self.propagation_min_supporting_iterations > self.propagation_window_iterations
        {
            bail!(
                "--propagation-min-source-iterations and --propagation-min-supporting-iterations must not exceed --propagation-window-iterations"
            );
        }
        if !self.propagation_orange_ratio.is_finite()
            || !self.propagation_red_ratio.is_finite()
            || !(0.0..=1.0).contains(&self.propagation_orange_ratio)
            || !(0.0..=1.0).contains(&self.propagation_red_ratio)
            || self.propagation_orange_ratio > self.propagation_red_ratio
        {
            bail!(
                "--propagation-orange-ratio and --propagation-red-ratio must be within [0, 1] with orange <= red"
            );
        }
        Ok(())
    }

    fn finalized_ttl(&self) -> Duration {
        Duration::from_millis(self.finalized_ttl_ms)
            .max(Duration::from_millis(self.window_timeout_ms).saturating_mul(4))
    }

    fn observe_topology(&mut self, record: &MetricRecord) {
        if let Some(topology) = record.runtime_topology.as_ref().filter(|t| t.is_valid()) {
            // Global capacities retain the largest dimensions observed across jobs.
            // Explicit max_* limits continue to override derived capacities.
            self.topology_world_size = self.topology_world_size.max(topology.world_size);
            self.topology_pp = self.topology_pp.max(topology.pp);
            self.topology_ep = self.topology_ep.max(topology.ep);
        }
    }

    fn for_record(&self, record: Option<&MetricRecord>) -> Self {
        let mut resolved = self.clone();
        if self.runtime_cohorts {
            if let Some(topology) = record
                .and_then(|r| r.runtime_topology.as_ref())
                .filter(|t| t.is_valid())
            {
                if let Some(group) = topology.pp.checked_mul(topology.ep) {
                    if group > 0 && topology.world_size % group == 0 {
                        resolved.expected_per_cohort = topology.world_size / group;
                        resolved.min_samples = resolved.expected_per_cohort;
                    }
                }
            }
        }
        resolved
    }

    fn cohort_stream_capacity(&self) -> usize {
        self.topology_pp
            .saturating_mul(self.topology_ep)
            .saturating_mul(self.capacity_region_slots)
    }

    fn resolved_max_pending_cohorts(&self) -> usize {
        if self.max_pending_cohorts > 0 {
            return self.max_pending_cohorts;
        }
        self.cohort_stream_capacity()
            .saturating_mul(self.capacity_concurrent_windows)
            .saturating_mul(2)
            .max(1_024)
    }

    fn resolved_max_finalized_tombstones(&self) -> usize {
        if self.max_finalized_tombstones > 0 {
            return self.max_finalized_tombstones;
        }
        let ttl_ms = self.finalized_ttl().as_millis().min(u64::MAX as u128) as u64;
        let retained_windows =
            ttl_ms.saturating_add(self.capacity_window_ms - 1) / self.capacity_window_ms;
        self.cohort_stream_capacity()
            .saturating_mul(retained_windows as usize)
            .saturating_mul(2)
            .max(10_000)
    }

    fn resolved_max_rank_histories(&self) -> usize {
        if self.max_rank_histories > 0 {
            return self.max_rank_histories;
        }
        self.topology_world_size
            .saturating_mul(self.capacity_region_slots)
            .clamp(200_000, 500_000)
    }
}

#[derive(Default)]
struct TopologyDiagnostics {
    observations: HashMap<String, (Option<straggler_protocol::RuntimeTopology>, String)>,
}

impl TopologyDiagnostics {
    fn observe(&mut self, record: &MetricRecord, args: &Args) -> Option<serde_json::Value> {
        if self
            .observations
            .get(&record.job_id)
            .is_some_and(|(topology, layout)| {
                topology == &record.runtime_topology && layout == &record.model_layout_signature
            })
        {
            return None;
        }
        let changed = self.observations.contains_key(&record.job_id);
        if !changed && self.observations.len() >= args.max_active_jobs {
            if let Some(oldest) = self.observations.keys().next().cloned() {
                self.observations.remove(&oldest);
            }
        }
        self.observations.insert(
            record.job_id.clone(),
            (
                record.runtime_topology.clone(),
                record.model_layout_signature.clone(),
            ),
        );
        let valid = record
            .runtime_topology
            .as_ref()
            .is_some_and(|t| t.is_valid());
        let resolved = args.for_record(Some(record));
        Some(serde_json::json!({
            "schema_version": 1,
            "event": "straggler_topology",
            "stage": "analyzer",
            "status": if valid { "applied" } else if record.runtime_topology.is_some() { "invalid" } else { "missing" },
            "changed": changed,
            "job_id": record.job_id,
            "hostname": record.hostname,
            "global_rank": record.global_rank,
            "tp_rank": record.tp_rank,
            "timestamp_ns": record.timestamp_ns,
            "source": if valid { "training_runtime" } else { "startup_fallback" },
            "runtime_topology": record.runtime_topology,
            "model_layout_signature": record.model_layout_signature,
            "cohort_mode": if args.runtime_cohorts && valid { "runtime" } else { "configured" },
            "expected_per_cohort": resolved.expected_per_cohort,
            "min_samples": resolved.min_samples,
            "max_pending_cohorts": args.resolved_max_pending_cohorts(),
            "max_finalized_tombstones": args.resolved_max_finalized_tombstones(),
            "max_rank_histories": args.resolved_max_rank_histories(),
        }))
    }
}

#[derive(Clone, Debug, Default, Serialize)]
struct RegionStats {
    records_received: u64,
    records_filtered_below_min_bytes: u64,
    cohorts_complete: u64,
    cohorts_partial: u64,
    cohorts_insufficient: u64,
    cohorts_analyzed_raw: u64,
    cohorts_analyzed_per_work_unit: u64,
    cohorts_zero_work_units_fallback: u64,
    cohorts_analyzed_median_mad: u64,
    cohorts_analyzed_pairwise_ratio: u64,
    decisions_median_nonpositive: u64,
    decisions_ratio_below_threshold: u64,
    decisions_robust_z_below_threshold: u64,
    decisions_transfer_excess_below_threshold: u64,
    decisions_temporal_baseline_warming: u64,
    decisions_temporal_z_below_threshold: u64,
    decisions_streak_below_required: u64,
    alerts_emitted: u64,
    alerts_suppressed_active_episode: u64,
    alert_episodes_recovered: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
struct ResourceCounters {
    pending_evicted_capacity: u64,
    finalized_evicted_capacity: u64,
    finalized_expired: u64,
    rank_histories_evicted_capacity: u64,
    rank_histories_expired: u64,
    jobs_evicted_capacity: u64,
    jobs_expired: u64,
    late_records_rejected: u64,
    records_ignored_cohort_full: u64,
    iteration_states_evicted_capacity: u64,
    iteration_states_expired: u64,
    device_windows_evicted_capacity: u64,
    device_windows_expired: u64,
    device_rank_states_evicted_capacity: u64,
    device_rank_states_expired: u64,
    /// Candidates dropped by `iteration_candidate_capacity` truncation
    /// within a single iteration window. At `world_size=10000`, the default
    /// capacity (256) only bounds already-anomalous candidates (healthy
    /// ranks are filtered before reaching this list), so this should stay
    /// near zero unless an unusually large fraction of ranks degrade in the
    /// same iteration; a sustained nonzero rate signals the operator should
    /// raise `--iteration-candidate-capacity` for the deployment's expected
    /// blast radius (docs/rank-anomaly-propagation-design.md section 19).
    iteration_candidates_evicted_capacity: u64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DeviceRegionEvidence {
    pub(crate) region: String,
    pub(crate) elapsed_ms: f64,
    pub(crate) cohort_median_ms: f64,
    pub(crate) ratio: f64,
    pub(crate) robust_z: f64,
    pub(crate) robust_z_applied: bool,
    pub(crate) iteration_id: i64,
    pub(crate) microbatch_id: i32,
    pub(crate) vp_stage: i32,
    pub(crate) call_index: i32,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DeviceDegradationAlert {
    schema_version: u16,
    event: &'static str,
    pub(crate) alert_type: &'static str,
    pub(crate) job_id: String,
    pub(crate) hostname: String,
    pub(crate) host_ip: String,
    pub(crate) global_rank: i64,
    pub(crate) local_rank: i32,
    pub(crate) pp_rank: i32,
    pub(crate) ep_rank: i32,
    pub(crate) expert_dp_rank: i32,
    pub(crate) attribution_role: &'static str,
    pub(crate) attribution_scope: &'static str,
    pub(crate) window_id: u64,
    pub(crate) iteration_id: i64,
    pub(crate) consecutive_bad_windows: usize,
    pub(crate) required_bad_windows: usize,
    pub(crate) strongest_ratio: f64,
    pub(crate) corroborating_ratio: f64,
    pub(crate) evidence: Vec<DeviceRegionEvidence>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct DeviceGateStats {
    evidence_observations: u64,
    windows_evaluated: u64,
    windows_inconclusive: u64,
    windows_bad: u64,
    windows_good: u64,
    windows_ignored_out_of_order: u64,
    alerts_emitted: u64,
    alerts_suppressed_active_episode: u64,
    alert_episodes_recovered: u64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct IterationCandidate {
    hostname: String,
    host_ip: String,
    global_rank: i64,
    local_rank: i32,
    pp_rank: i32,
    ep_rank: i32,
    expert_dp_rank: i32,
    attribution_role: &'static str,
    attribution_scope: &'static str,
    pair_peer: Option<RankPeer>,
    region: String,
    window_id: u64,
    elapsed_ms: f64,
    work_units: u64,
    analysis_mode: String,
    detection_method: String,
    comparison_baseline: f64,
    ratio: f64,
    robust_z: f64,
    estimated_excess_ms: f64,
    dynamic_excess_threshold_ms: f64,
    temporal_self_z: Option<f64>,
    temporal_peer_z: Option<f64>,
    temporal_samples: usize,
    bad_windows: usize,
    high_confidence: bool,
    #[serde(skip)]
    episode_start: bool,
    projected_iteration_excess_ms: f64,
    explanation_ratio: f64,
    impact_confidence: bool,
    /// Ratio to the same call-site healthy historical baseline, in analysis units.
    self_baseline_ratio: Option<f64>,
    source_evidence_regions: Vec<String>,
    /// Compatibility field: impact alone never proves causality.
    causal_confidence: bool,
    microbatch_id: i32,
    num_microbatches: i32,
    vp_stage: i32,
    call_index: i32,
    /// True when this rank's own temporal history (self_z + self_baseline_ratio)
    /// shows degradation, independent of any peer/cohort ratio. Stays
    /// meaningful when `expected_per_cohort == 1` (docs/rank-anomaly-propagation-design.md 5.4).
    self_bad: bool,
    /// Consecutive self_bad windows observed so far for this history key.
    self_streak: usize,
    /// self_bad sustained for at least `required_bad_windows`, usable as a
    /// peer-independent corroboration signal in `annotate_source_evidence`.
    self_high_confidence: bool,
    /// Number of records actually received for this cohort/window; `1` means
    /// peer/cohort ratio is not informative and must not gate self evidence.
    cohort_received: usize,
    /// All non-default attribution roles observed for this rank across
    /// regions in the same window (design section 4.4). Empty when the rank
    /// only has `"affected_rank"` evidence.
    role_tags: Vec<&'static str>,
    /// Highest-priority role among `role_tags`, or `"affected_rank"` when empty.
    primary_role: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct TopologyResidualCandidate {
    hostname: String,
    host_ip: String,
    pp_rank: i32,
    direction: &'static str,
    host_median_change_ms: f64,
    peer_median_change_ms: f64,
    signed_residual_ms: f64,
    deviation_score: f64,
    rank_samples: usize,
    ep_ranks: Vec<i32>,
    consecutive_iterations: usize,
}

#[derive(Clone, Debug)]
struct TopologySpanObservation {
    hostname: String,
    host_ip: String,
    global_rank: i64,
    pp_rank: i32,
    ep_rank: i32,
    elapsed_ms: f64,
    self_baseline_ms: f64,
}

struct TopologyHostDelta {
    hostname: String,
    host_ip: String,
    change_ms: f64,
    rank_samples: usize,
    ep_ranks: Vec<i32>,
}

fn candidate_evidence_order(
    left: &IterationCandidate,
    right: &IterationCandidate,
) -> std::cmp::Ordering {
    // `estimated_excess_ms`/`ratio` are peer/cohort-derived and degenerate to
    // ~0/~1.0 whenever a cohort has only one reporting rank
    // (`expected_per_cohort == 1`). Without this, a single-rank-cohort
    // source candidate would always sort last and get evicted by
    // `iteration_candidate_capacity` before `annotate_source_evidence` runs
    // (docs/rank-anomaly-propagation-design.md 5.4).
    let left_strong = left.high_confidence || left.self_high_confidence;
    let right_strong = right.high_confidence || right.self_high_confidence;
    right_strong
        .cmp(&left_strong)
        .then_with(|| right.high_confidence.cmp(&left.high_confidence))
        .then_with(|| {
            (right.estimated_excess_ms * right.num_microbatches.max(1) as f64)
                .total_cmp(&(left.estimated_excess_ms * left.num_microbatches.max(1) as f64))
        })
        .then_with(|| {
            let left_self = left.self_baseline_ratio.unwrap_or(left.ratio);
            let right_self = right.self_baseline_ratio.unwrap_or(right.ratio);
            right_self.total_cmp(&left_self)
        })
        .then_with(|| right.ratio.total_cmp(&left.ratio))
        .then_with(|| left.global_rank.cmp(&right.global_rank))
        .then_with(|| left.region.cmp(&right.region))
}

fn is_forward_path_region(region: &str) -> bool {
    is_source_evidence_region(region)
        || region == "forward_callback_span"
        || is_transfer_region(region)
}

fn iteration_candidate_group(region: &str) -> usize {
    match region {
        "loss_callback_span" => 1,
        "optimizer_update_compute" | "forward_device_span" | "iteration_device_span" => 2,
        _ if is_forward_path_region(region) => 0,
        _ => 2,
    }
}

fn annotate_source_evidence(candidates: &mut [IterationCandidate], args: &Args) {
    let mut witnesses: HashMap<(String, i64, u64), (Vec<String>, bool)> = HashMap::new();
    for candidate in candidates.iter() {
        // Peer/cohort ratio is only informative when more than one rank
        // reported into this cohort window; when `expected_per_cohort == 1`
        // (or a window degraded to a single report) the ratio degenerates to
        // 1 and must not disqualify otherwise-valid self-history evidence
        // (docs/rank-anomaly-propagation-design.md 5.4).
        let peer_ratio_informative = candidate.cohort_received > 1;
        if !is_source_evidence_region(&candidate.region)
            || candidate.temporal_samples < args.temporal_min_samples
            || !candidate
                .temporal_self_z
                .is_some_and(|z| z >= args.temporal_z_threshold)
            || !candidate
                .self_baseline_ratio
                .is_some_and(|r| r >= args.device_corroborating_ratio_threshold)
            || (peer_ratio_informative
                && candidate.ratio < args.device_corroborating_ratio_threshold)
        {
            continue;
        }
        let entry = witnesses
            .entry((
                candidate.hostname.clone(),
                candidate.global_rank,
                candidate.window_id,
            ))
            .or_default();
        if !entry.0.contains(&candidate.region) {
            entry.0.push(candidate.region.clone());
        }
        let peer_strong = peer_ratio_informative
            && candidate.high_confidence
            && candidate.ratio >= args.ratio_threshold;
        entry.1 |= peer_strong || candidate.self_high_confidence;
    }
    for candidate in candidates.iter_mut() {
        candidate.source_evidence_regions.clear();
        candidate.attribution_role = "affected_rank";
        if is_source_evidence_region(&candidate.region) {
            if let Some((regions, strong)) = witnesses.get(&(
                candidate.hostname.clone(),
                candidate.global_rank,
                candidate.window_id,
            )) {
                if *strong && regions.len() >= 2 {
                    candidate.source_evidence_regions = regions.clone();
                    candidate.source_evidence_regions.sort();
                    candidate.attribution_role = "suspected_source";
                }
            }
            continue;
        }
        // forward_callback_span and downstream sync/device regions are not
        // multi-region source evidence; they only get a non-default role
        // when this rank's own path/sync envelope is actually degraded
        // (self history) or strongly corroborated by peers. A normal rank
        // (e.g. a PP neighbour with a short callback) must stay
        // "affected_rank" rather than being force-labeled as affected
        // (docs/rank-anomaly-propagation-design.md 4.2, 4.3, section 15).
        let peer_affected = candidate.cohort_received > 1
            && candidate.high_confidence
            && candidate.ratio >= args.ratio_threshold;
        let affected = candidate.self_bad || peer_affected;
        if candidate.region == "forward_callback_span" {
            if affected {
                candidate.attribution_role = "forward_path_affected";
            }
        } else if is_downstream_sync_region(&candidate.region) && affected {
            candidate.attribution_role = "downstream_sync_affected";
        }
    }
    // A rank can simultaneously carry multiple evidence roles across its
    // regions in the same window (e.g. its own forward_callback_span also
    // degrading alongside a suspected_source direct-compute region). Keep
    // the full set as `role_tags` and pick a single `primary_role` using the
    // priority order from docs/rank-anomaly-propagation-design.md section 4.4:
    // suspected_source > forward_path_affected (affected_path) >
    // downstream_sync_affected.
    fn role_priority(role: &str) -> u8 {
        match role {
            "suspected_source" => 0,
            "forward_path_affected" => 1,
            "downstream_sync_affected" => 2,
            _ => 3,
        }
    }
    let mut rank_roles: HashMap<(String, i64, u64), Vec<&'static str>> = HashMap::new();
    for candidate in candidates.iter() {
        if candidate.attribution_role != "affected_rank" {
            let entry = rank_roles
                .entry((
                    candidate.hostname.clone(),
                    candidate.global_rank,
                    candidate.window_id,
                ))
                .or_default();
            if !entry.contains(&candidate.attribution_role) {
                entry.push(candidate.attribution_role);
            }
        }
    }
    for candidate in candidates.iter_mut() {
        let key = (
            candidate.hostname.clone(),
            candidate.global_rank,
            candidate.window_id,
        );
        let mut tags = rank_roles.get(&key).cloned().unwrap_or_default();
        tags.sort_by_key(|role| role_priority(role));
        candidate.primary_role = tags.first().copied().unwrap_or("affected_rank");
        candidate.role_tags = tags;
    }
}

fn finalize_iteration_candidates(
    candidates: &mut Vec<IterationCandidate>,
    iteration_excess_ms: f64,
    args: &Args,
) {
    annotate_source_evidence(candidates, args);
    for candidate in candidates.iter_mut() {
        let projected_repetitions = candidate.num_microbatches.max(1) as f64;
        candidate.projected_iteration_excess_ms =
            candidate.estimated_excess_ms * projected_repetitions;
        candidate.explanation_ratio = candidate.projected_iteration_excess_ms / iteration_excess_ms;
        candidate.impact_confidence =
            candidate.high_confidence && candidate.explanation_ratio >= args.min_explanation_ratio;
        // Peer imbalance and extrapolated waiting time do not establish a source.
        candidate.causal_confidence = false;
    }
    candidates.sort_by(|left, right| {
        (!right.source_evidence_regions.is_empty())
            .cmp(&(!left.source_evidence_regions.is_empty()))
            .then_with(|| {
                iteration_candidate_group(&left.region)
                    .cmp(&iteration_candidate_group(&right.region))
            })
            .then_with(|| {
                (!right.source_evidence_regions.is_empty()
                    && is_source_evidence_region(&right.region))
                .cmp(
                    &(!left.source_evidence_regions.is_empty()
                        && is_source_evidence_region(&left.region)),
                )
            })
            .then_with(|| right.impact_confidence.cmp(&left.impact_confidence))
            .then_with(|| right.explanation_ratio.total_cmp(&left.explanation_ratio))
            .then_with(|| right.ratio.total_cmp(&left.ratio))
    });
    // Keep forward-path evidence, downstream loss waits, and auxiliary/device
    // synchronization observations in separate budgets.
    let mut selected = Vec::with_capacity(
        args.iteration_top_k
            .saturating_add(args.iteration_forward_top_k)
            .saturating_add(args.iteration_auxiliary_top_k),
    );
    let mut counts = [0_usize; 3];
    let mut seen = std::collections::HashSet::new();
    for candidate in candidates.drain(..) {
        let group = iteration_candidate_group(&candidate.region);
        let key = (candidate.hostname.clone(), candidate.global_rank, group);
        let group_limit = match group {
            0 => args.iteration_forward_top_k,
            1 => args.iteration_top_k,
            _ => args.iteration_auxiliary_top_k,
        };
        if counts[group] < group_limit && seen.insert(key) {
            counts[group] += 1;
            selected.push(candidate);
        }
    }
    *candidates = selected;
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct IterationSlowdownAlert {
    schema_version: u16,
    event: &'static str,
    pub(crate) job_id: String,
    pub(crate) iteration_id: i64,
    actual_iteration_ms: f64,
    expected_iteration_ms: f64,
    overrun_ratio: f64,
    overrun_threshold: f64,
    consecutive_slow_iterations: usize,
    required_slow_iterations: usize,
    signal_confidence_candidates: usize,
    high_confidence_candidates: usize,
    impact_confidence_candidates: usize,
    /// Number of candidates with proven causal evidence (currently zero).
    causal_confidence_candidates: usize,
    max_candidate_explanation_ratio: f64,
    pub(crate) candidates: Vec<IterationCandidate>,
    pub(crate) topology_residual_candidates: Vec<TopologyResidualCandidate>,
    #[serde(skip)]
    pub(crate) chart: Option<charts::ChartSnapshot>,
}

#[derive(Clone, Debug, Default, Serialize)]
struct IterationGateStats {
    timing_records_received: u64,
    timing_records_ignored_out_of_order: u64,
    normal_iterations: u64,
    slow_iterations: u64,
    slow_iterations_below_required: u64,
    slow_streaks_confirmed: u64,
    candidate_observations: u64,
    candidates_suppressed_normal_iteration: u64,
    hook_anomalies_recorded: u64,
    hook_anomalies_write_failed: u64,
    hook_anomalies_dropped_capacity: u64,
    hook_anomaly_log_rotations: u64,
    candidate_alerts_gated: u64,
    candidate_alerts_legacy_notified: u64,
    candidate_observations_late: u64,
    diagnostics_emitted: u64,
    notifications_emitted: u64,
    notifications_with_high_confidence: u64,
    notifications_without_high_confidence: u64,
    notifications_with_causal_confidence: u64,
    notifications_without_causal_confidence: u64,
    /// Phase 2 propagation bookkeeping evicted a rank's coordinate/source
    /// window entry due to `max_propagation_ranks_per_job`.
    propagation_ranks_evicted_capacity: u64,
    /// Phase 2 propagation bookkeeping evicted an edge due to
    /// `max_propagation_edges_per_job`.
    propagation_edges_evicted_capacity: u64,
    /// Number of `straggler_rank_propagation` events emitted.
    propagation_events_emitted: u64,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct IterationKey {
    job_id: String,
    iteration_id: i64,
}

#[derive(Clone, Debug)]
struct IterationTiming {
    actual_ms: f64,
    expected_ms: f64,
    overrun_ratio: f64,
    threshold: f64,
    slow: bool,
    consecutive_slow_iterations: usize,
    received_at: Instant,
}

#[derive(Clone, Debug)]
struct SlowIterationStreak {
    last_iteration_id: i64,
    consecutive_slow_iterations: usize,
    last_seen: Instant,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct SuppressedCandidateKey {
    hostname: String,
    global_rank: i64,
    region: String,
}

impl From<&IterationCandidate> for SuppressedCandidateKey {
    fn from(candidate: &IterationCandidate) -> Self {
        Self {
            hostname: candidate.hostname.clone(),
            global_rank: candidate.global_rank,
            region: candidate.region.clone(),
        }
    }
}

struct IterationState {
    last_seen: Instant,
    timing: Option<IterationTiming>,
    candidates: Vec<IterationCandidate>,
    propagation_ranks: HashMap<i64, PropagationRankObservation>,
    topology_observations: Vec<TopologySpanObservation>,
    suppressed_candidates: Vec<IterationCandidate>,
    suppressed_written: HashSet<SuppressedCandidateKey>,
    propagation_processed: bool,
    diagnosed: bool,
    notified: bool,
}

#[derive(Clone, Debug)]
struct PropagationRankObservation {
    hostname: String,
    global_rank: i64,
    pp_rank: i32,
    ep_rank: i32,
}

const TOPOLOGY_RESIDUAL_MIN_MS: f64 = 25.0;
const TOPOLOGY_RESIDUAL_MAD_MULTIPLIER: f64 = 4.5;
const TOPOLOGY_RESIDUAL_REQUIRED_ITERATIONS: usize = 3;
const TOPOLOGY_MIN_EP_SAMPLES_PER_HOST: usize = 4;
const TOPOLOGY_MACHINE_TOP_K: usize = 3;

/// Phase 2 propagation-edge data-structure preparation
/// (docs/rank-anomaly-propagation-design.md 7.1/7.2). This is an in-process,
/// unserialized grouping of global ranks by PP stage and by (PP stage, EP
/// rank) "virtual group node" — it does not emit `pp_group_ranks`/
/// `ep_group_ranks` on the wire and does not build any propagation edges.
/// `pp_group_ranks` keys by `pp_rank` and lists every global rank observed at
/// that pipeline stage; `ep_group_ranks` keys by `(pp_rank, ep_rank)` and
/// lists the global ranks sharing that stage/expert coordinate, matching the
/// "EP group(pp=k)" virtual node in design section 7.2.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)] // Phase 2 edge construction will consume this; Phase 1 only prepares it.
struct TopologyGroups {
    pp_group_ranks: BTreeMap<i32, Vec<i64>>,
    ep_group_ranks: BTreeMap<(i32, i32), Vec<i64>>,
}

/// Builds `TopologyGroups` from topology span observations. Pure and
/// side-effect free so it can be reused for any retained observation set
/// (current per-job iteration states, or a synthetic/test set) without
/// introducing a separate cache or TTL: callers derive groups on demand from
/// observations that are already bounded by `iteration_state_ttl_ms` /
/// `max_iteration_states`, so grouping inherits the existing eviction
/// guarantees instead of duplicating them.
#[allow(dead_code)] // Phase 2 edge construction will consume this; Phase 1 only prepares it.
fn build_topology_groups<'a, I>(observations: I) -> TopologyGroups
where
    I: IntoIterator<Item = &'a TopologySpanObservation>,
{
    let mut pp: BTreeMap<i32, BTreeSet<i64>> = BTreeMap::new();
    let mut ep: BTreeMap<(i32, i32), BTreeSet<i64>> = BTreeMap::new();
    for observation in observations {
        pp.entry(observation.pp_rank)
            .or_default()
            .insert(observation.global_rank);
        ep.entry((observation.pp_rank, observation.ep_rank))
            .or_default()
            .insert(observation.global_rank);
    }
    TopologyGroups {
        pp_group_ranks: pp
            .into_iter()
            .map(|(pp_rank, ranks)| (pp_rank, ranks.into_iter().collect()))
            .collect(),
        ep_group_ranks: ep
            .into_iter()
            .map(|(key, ranks)| (key, ranks.into_iter().collect()))
            .collect(),
    }
}

/// Phase 2 static topology relation between two global ranks
/// (docs/rank-anomaly-propagation-design.md 7.1/7.2). MVP coordinate-based
/// reconstruction: `ep_rank` stands in for the "lane" coordinate needed to
/// match adjacent PP stages (no dedicated lane/tp coordinate is currently
/// recorded on `TopologySpanObservation`), and ranks sharing a PP stage but
/// differing `ep_rank` are treated as belonging to the same EP group.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
enum TopologyRelation {
    PpAdjacent,
    EpAssociated,
}

impl TopologyRelation {
    fn as_str(self) -> &'static str {
        match self {
            TopologyRelation::PpAdjacent => "pp_adjacent",
            TopologyRelation::EpAssociated => "ep_associated",
        }
    }
}

/// Determines the Phase 2 static topology relation between two ranks from
/// their `(pp_rank, ep_rank)` coordinates, or `None` when they are
/// topologically unrelated under the MVP rule (section 7.2: propagation
/// edges only connect ranks with an explicit PP-adjacency or EP-group
/// relation, never an all-pairs connection).
fn topology_relation(u: (i32, i32), v: (i32, i32)) -> Option<TopologyRelation> {
    let (u_pp, u_ep) = u;
    let (v_pp, v_ep) = v;
    if u_ep == v_ep && (u_pp - v_pp).abs() == 1 {
        Some(TopologyRelation::PpAdjacent)
    } else if u_pp == v_pp && u_ep != v_ep {
        Some(TopologyRelation::EpAssociated)
    } else {
        None
    }
}

/// Roles counted as "affected" evidence for Phase 2 propagation edges
/// (docs/rank-anomaly-propagation-design.md 8.2's A(v,i)). Deliberately
/// excludes the default `"affected_rank"` tag, which merely means "no
/// stronger role applied" rather than confirmed propagated impact.
fn is_propagation_affected_role(role: &str) -> bool {
    matches!(role, "forward_path_affected" | "downstream_sync_affected")
}

#[derive(Clone, Copy, Debug)]
struct RankCoord {
    pp_rank: i32,
    ep_rank: i32,
    last_touch_iteration: i64,
}

/// Phase 3 (docs/rank-anomaly-propagation-design.md section 9) per-edge
/// episode state machine.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
enum EdgeState {
    InsufficientEvidence,
    Active,
    SourceActiveEffectAbsent,
    Draining,
    Recovering,
    Hidden,
}

impl EdgeState {
    fn as_str(self) -> &'static str {
        match self {
            EdgeState::InsufficientEvidence => "insufficient_evidence",
            EdgeState::Active => "active",
            EdgeState::SourceActiveEffectAbsent => "source_active_effect_absent",
            EdgeState::Draining => "draining",
            EdgeState::Recovering => "recovering",
            EdgeState::Hidden => "hidden",
        }
    }

    /// States surfaced in `straggler_rank_propagation` output (design
    /// section 9.1): `insufficient_evidence` stays hidden by default (only a
    /// debug mode would show it), and `hidden` is, by definition, not shown
    /// on the current graph even though its history is retained internally.
    fn is_visible(self) -> bool {
        !matches!(self, EdgeState::InsufficientEvidence | EdgeState::Hidden)
    }
}

/// Computes the next Phase 3 edge state (docs/rank-anomaly-propagation-design.md
/// section 9.2) from the current state and this iteration's known evidence.
/// Only called when both endpoints are "known" this iteration (see
/// `PropagationGate::observe_iteration`); callers must leave the state
/// untouched on `unknown` iterations.
#[allow(clippy::too_many_arguments)]
fn next_edge_state(
    current: EdgeState,
    u_abnormal: bool,
    v_abnormal: bool,
    evidence_sufficient: bool,
    clean_streak: usize,
    draining_iterations: &mut usize,
    args: &Args,
) -> EdgeState {
    let both_normal = !u_abnormal && !v_abnormal;
    match current {
        EdgeState::InsufficientEvidence => {
            if evidence_sufficient && u_abnormal && v_abnormal {
                EdgeState::Active
            } else {
                EdgeState::InsufficientEvidence
            }
        }
        EdgeState::Active => {
            if u_abnormal && v_abnormal {
                EdgeState::Active
            } else if u_abnormal {
                EdgeState::SourceActiveEffectAbsent
            } else if v_abnormal {
                *draining_iterations = 0;
                EdgeState::Draining
            } else if clean_streak >= args.propagation_recovering_iterations {
                EdgeState::Recovering
            } else {
                EdgeState::Active
            }
        }
        EdgeState::SourceActiveEffectAbsent => {
            if u_abnormal && v_abnormal {
                EdgeState::Active
            } else if both_normal && clean_streak >= args.propagation_recovering_iterations {
                EdgeState::Recovering
            } else {
                EdgeState::SourceActiveEffectAbsent
            }
        }
        EdgeState::Draining => {
            if u_abnormal && v_abnormal {
                EdgeState::Active
            } else if both_normal && clean_streak >= args.propagation_recovering_iterations {
                EdgeState::Recovering
            } else {
                *draining_iterations = draining_iterations.saturating_add(1);
                if *draining_iterations > args.propagation_draining_timeout_iterations {
                    EdgeState::Hidden
                } else {
                    EdgeState::Draining
                }
            }
        }
        EdgeState::Recovering => {
            if u_abnormal && v_abnormal {
                EdgeState::Active
            } else if both_normal && clean_streak >= args.propagation_hide_iterations {
                EdgeState::Hidden
            } else {
                EdgeState::Recovering
            }
        }
        EdgeState::Hidden => {
            if u_abnormal && v_abnormal {
                EdgeState::Active
            } else {
                EdgeState::Hidden
            }
        }
    }
}

/// One candidate (u -> v, relation) propagation edge's rolling evidence
/// window (docs/rank-anomaly-propagation-design.md 8.2/8.3) plus its Phase 3
/// episode state (section 9). `supporting_iterations` holds the subset of a
/// job's currently retained `evaluated_iterations` (see
/// `JobPropagationState`) in which `u` was a source AND `v` was
/// simultaneously affected; it is always a subset of `source_iterations[u]`,
/// which is itself always a subset of `evaluated_iterations`.
struct PropagationEdgeState {
    supporting_iterations: BTreeSet<i64>,
    last_updated_iteration: i64,
    state: EdgeState,
    /// Consecutive known-evaluated iterations where both endpoints were
    /// simultaneously known-normal (design 9.1's "clean streak"); reset to 0
    /// whenever either endpoint is abnormal, left unchanged on `unknown`
    /// iterations.
    clean_streak: usize,
    /// Iterations spent continuously in `Draining` since it was last
    /// (re-)entered; bounds how long a "source recovered, effect still
    /// abnormal" edge can linger before the episode is force-closed.
    draining_iterations: usize,
    source_onset_iteration: Option<i64>,
    affected_onset_iteration: Option<i64>,
    source_last_abnormal_iteration: Option<i64>,
    affected_last_abnormal_iteration: Option<i64>,
    /// Number of times this edge has gone `Hidden -> Active` (i.e. started a
    /// new episode after a prior one fully recovered/expired).
    episodes_seen: u64,
    /// `(state, propagation_ratio)` as of the last emitted
    /// `straggler_rank_propagation` event, used to detect "state changed
    /// since last round" (design section 11) without re-emitting an
    /// unchanged graph every iteration.
    last_emitted: Option<(EdgeState, OrderedF64)>,
}

/// Thin wrapper so `(EdgeState, f64)` can be compared/stored as a dedup key;
/// `propagation_ratio` is always finite (a ratio of two bounded counters).
#[derive(Clone, Copy, Debug, PartialEq)]
struct OrderedF64(f64);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct PropagationEdgeKey {
    from_rank: i64,
    to_rank: i64,
    relation: TopologyRelation,
}

/// Per-job Phase 2/3 propagation bookkeeping. `evaluated_iterations`,
/// `source_iterations`, and each edge's `supporting_iterations` are kept
/// synchronized: whenever an iteration id ages out of the rolling window, it
/// is removed from every rank's `source_iterations` set and every edge's
/// `supporting_iterations` set in the same step, so `propagation_ratio` is
/// always computed over a consistent window rather than independently-aged
/// counters drifting apart. The Phase 3 state machine fields on each edge
/// are not windowed (they track the edge's current/ongoing episode, not a
/// rolling count).
#[derive(Default)]
struct JobPropagationState {
    last_evaluated_iteration: Option<i64>,
    evaluated_iterations: BTreeSet<i64>,
    source_iterations: HashMap<i64, BTreeSet<i64>>,
    rank_coords: HashMap<i64, RankCoord>,
    edges: HashMap<PropagationEdgeKey, PropagationEdgeState>,
}

#[derive(Clone, Debug, Serialize)]
struct PropagationEdgeReport {
    from_rank: i64,
    to_rank: i64,
    relation: &'static str,
    state: &'static str,
    source_iterations: usize,
    supporting_iterations: usize,
    propagation_ratio: f64,
    source_onset_iteration: Option<i64>,
    affected_onset_iteration: Option<i64>,
    /// `affected_onset_iteration - source_onset_iteration` (design 8.4):
    /// positive means the affected rank lagged the source, `0` means same
    /// iteration, negative means the "affected" rank actually showed
    /// evidence first (a contradiction of the propagation hypothesis).
    onset_lag: Option<i64>,
    source_last_abnormal_iteration: Option<i64>,
    affected_last_abnormal_iteration: Option<i64>,
    /// `affected_last_abnormal_iteration - source_last_abnormal_iteration`
    /// (design 8.5).
    recovery_lag: Option<i64>,
    /// Fixed `true`: every edge here was inferred from co-occurring
    /// evidence rather than an observed wait/dependency signal
    /// (docs/rank-anomaly-propagation-design.md section 11).
    inferred: bool,
    /// Fixed `false`: no communication-hook-derived wait signal exists yet
    /// (design section 3/11); reassess if that data source is ever added.
    observed_wait: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeEvidenceStatus {
    Abnormal,
    Normal,
    Unknown,
}

impl NodeEvidenceStatus {
    fn as_str(self) -> &'static str {
        match self {
            NodeEvidenceStatus::Abnormal => "abnormal",
            NodeEvidenceStatus::Normal => "normal",
            NodeEvidenceStatus::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct PropagationNodeReport {
    global_rank: i64,
    hostname: String,
    pp_rank: i32,
    ep_rank: i32,
    primary_role: &'static str,
    role_tags: Vec<&'static str>,
    /// Strongest `ratio` among this rank's candidates this iteration, or
    /// `0.0` when the rank was not observed this iteration (`unknown`).
    strongest_ratio: f64,
    /// Approximated from `bad_windows` (consecutive bad peer/cohort windows)
    /// as the closest existing per-rank streak counter; Phase 3 does not
    /// introduce a separate node-level streak tracker.
    streak: usize,
    evidence_status: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct RankPropagationEvent {
    schema_version: u32,
    event: &'static str,
    job_id: String,
    iteration_id: i64,
    nodes: Vec<PropagationNodeReport>,
    edges: Vec<PropagationEdgeReport>,
}

/// Phase 2/3 propagation-edge tracking across all active jobs
/// (docs/rank-anomaly-propagation-design.md 7-9).
#[derive(Default)]
struct PropagationGate {
    jobs: HashMap<String, JobPropagationState>,
}

impl PropagationGate {
    /// Updates propagation bookkeeping for one finalized iteration and
    /// returns the qualifying nodes/edges (if any, and if changed since the
    /// last emission) as a ready-to-serialize report. Must only be called
    /// when `args.propagation_enabled` is true; callers are responsible for
    /// that gate so the default-disabled configuration never allocates or
    /// mutates any propagation state.
    #[cfg(test)]
    fn observe_iteration(
        &mut self,
        job_id: &str,
        iteration_id: i64,
        candidates: &[IterationCandidate],
        stats: &mut IterationGateStats,
        args: &Args,
    ) -> (Vec<PropagationNodeReport>, Vec<PropagationEdgeReport>) {
        let ranks: Vec<_> = candidates
            .iter()
            .map(|candidate| PropagationRankObservation {
                hostname: candidate.hostname.clone(),
                global_rank: candidate.global_rank,
                pp_rank: candidate.pp_rank,
                ep_rank: candidate.ep_rank,
            })
            .collect();
        let (nodes, edges, _) = self.observe_iteration_with_ranks(
            job_id,
            iteration_id,
            &ranks,
            candidates,
            stats,
            args,
        );
        (nodes, edges)
    }

    fn observe_iteration_with_ranks(
        &mut self,
        job_id: &str,
        iteration_id: i64,
        ranks: &[PropagationRankObservation],
        candidates: &[IterationCandidate],
        stats: &mut IterationGateStats,
        args: &Args,
    ) -> (Vec<PropagationNodeReport>, Vec<PropagationEdgeReport>, bool) {
        let job = self.jobs.entry(job_id.to_string()).or_default();
        if job
            .last_evaluated_iteration
            .is_some_and(|last| iteration_id <= last)
        {
            return (Vec::new(), Vec::new(), false);
        }
        job.last_evaluated_iteration = Some(iteration_id);

        // 1. Refresh coordinate cache for every rank seen this iteration,
        // evicting the least-recently-touched rank when at capacity.
        for observation in ranks {
            let rank = observation.global_rank;
            if !job.rank_coords.contains_key(&rank)
                && job.rank_coords.len() >= args.max_propagation_ranks_per_job
            {
                if let Some(evict_rank) = job
                    .rank_coords
                    .iter()
                    .min_by_key(|(_, coord)| coord.last_touch_iteration)
                    .map(|(rank, _)| *rank)
                {
                    job.rank_coords.remove(&evict_rank);
                    job.source_iterations.remove(&evict_rank);
                    job.edges
                        .retain(|key, _| key.from_rank != evict_rank && key.to_rank != evict_rank);
                    stats.propagation_ranks_evicted_capacity += 1;
                }
            }
            job.rank_coords
                .entry(rank)
                .and_modify(|coord| {
                    coord.pp_rank = observation.pp_rank;
                    coord.ep_rank = observation.ep_rank;
                    coord.last_touch_iteration = iteration_id;
                })
                .or_insert(RankCoord {
                    pp_rank: observation.pp_rank,
                    ep_rank: observation.ep_rank,
                    last_touch_iteration: iteration_id,
                });
        }

        // 2. Record this iteration as evaluated, trimming the rolling window
        // and cascading removal into source_iterations/edges so everything
        // stays synchronized to the same set of retained iteration ids.
        job.evaluated_iterations.insert(iteration_id);
        while job.evaluated_iterations.len() > args.propagation_window_iterations {
            let Some(&oldest) = job.evaluated_iterations.iter().next() else {
                break;
            };
            job.evaluated_iterations.remove(&oldest);
            for window in job.source_iterations.values_mut() {
                window.remove(&oldest);
            }
            for edge in job.edges.values_mut() {
                edge.supporting_iterations.remove(&oldest);
            }
        }

        // 3. Determine this iteration's known/source/affected ranks from the
        // already-computed `primary_role` (annotate_source_evidence).
        // "known" = this rank was present in the finalized candidates list
        // for this iteration (docs/rank-anomaly-propagation-design.md 8.2's
        // tri-state evidence: absence is treated as `unknown`, never as a
        // confirmed-normal counter-example).
        let known_ranks: HashSet<i64> = ranks.iter().map(|rank| rank.global_rank).collect();
        let mut source_ranks: HashSet<i64> = HashSet::new();
        let mut affected_ranks: HashSet<i64> = HashSet::new();
        for candidate in candidates {
            if candidate.primary_role == "suspected_source" {
                source_ranks.insert(candidate.global_rank);
            } else if is_propagation_affected_role(candidate.primary_role) {
                affected_ranks.insert(candidate.global_rank);
            }
        }

        for &source_rank in &source_ranks {
            job.source_iterations
                .entry(source_rank)
                .or_default()
                .insert(iteration_id);
        }

        // 4. Only materialize/refresh an edge when source and affected ranks
        // are simultaneously present in this iteration and topologically
        // related (docs/rank-anomaly-propagation-design.md 7.2: never build
        // an all-pairs EP group connection).
        for &source_rank in &source_ranks {
            let Some(source_coord) = job.rank_coords.get(&source_rank).copied() else {
                continue;
            };
            for &affected_rank in &affected_ranks {
                if affected_rank == source_rank {
                    continue;
                }
                let Some(affected_coord) = job.rank_coords.get(&affected_rank).copied() else {
                    continue;
                };
                let Some(relation) = topology_relation(
                    (source_coord.pp_rank, source_coord.ep_rank),
                    (affected_coord.pp_rank, affected_coord.ep_rank),
                ) else {
                    continue;
                };
                let key = PropagationEdgeKey {
                    from_rank: source_rank,
                    to_rank: affected_rank,
                    relation,
                };
                if !job.edges.contains_key(&key)
                    && job.edges.len() >= args.max_propagation_edges_per_job
                {
                    if let Some(evict_key) = job
                        .edges
                        .iter()
                        .min_by_key(|(_, edge)| edge.last_updated_iteration)
                        .map(|(key, _)| *key)
                    {
                        job.edges.remove(&evict_key);
                        stats.propagation_edges_evicted_capacity += 1;
                    }
                }
                let edge = job
                    .edges
                    .entry(key)
                    .or_insert_with(|| PropagationEdgeState {
                        supporting_iterations: BTreeSet::new(),
                        last_updated_iteration: iteration_id,
                        state: EdgeState::InsufficientEvidence,
                        clean_streak: 0,
                        draining_iterations: 0,
                        source_onset_iteration: None,
                        affected_onset_iteration: None,
                        source_last_abnormal_iteration: None,
                        affected_last_abnormal_iteration: None,
                        episodes_seen: 0,
                        last_emitted: None,
                    });
                edge.supporting_iterations.insert(iteration_id);
                edge.last_updated_iteration = iteration_id;
            }
        }

        // 5. Phase 3 state machine pass (docs/rank-anomaly-propagation-design.md
        // 9.2): re-evaluate every existing edge whose endpoints are both
        // known this iteration, independent of whether they co-occurred as
        // a source/affected pair this round (needed to detect e.g. a
        // recovered source with an effect that is still abnormal).
        let JobPropagationState {
            edges,
            source_iterations,
            ..
        } = job;
        let mut visibility_changed = false;
        for (key, edge) in edges.iter_mut() {
            let u_known = known_ranks.contains(&key.from_rank);
            let v_known = known_ranks.contains(&key.to_rank);
            if !u_known || !v_known {
                // Unknown (missing sample) iterations neither advance nor
                // reset the clean streak and leave state untouched (design
                // 8.2/9.1).
                continue;
            }
            let u_abnormal = source_ranks.contains(&key.from_rank);
            let v_abnormal = affected_ranks.contains(&key.to_rank);
            if u_abnormal {
                edge.source_last_abnormal_iteration = Some(iteration_id);
                edge.source_onset_iteration.get_or_insert(iteration_id);
            }
            if v_abnormal {
                edge.affected_last_abnormal_iteration = Some(iteration_id);
                edge.affected_onset_iteration.get_or_insert(iteration_id);
            }
            edge.clean_streak = if !u_abnormal && !v_abnormal {
                edge.clean_streak.saturating_add(1)
            } else {
                0
            };
            let source_count = source_iterations
                .get(&key.from_rank)
                .map(BTreeSet::len)
                .unwrap_or(0);
            let supporting_count = edge.supporting_iterations.len();
            let evidence_sufficient = source_count >= args.propagation_min_source_iterations
                && supporting_count >= args.propagation_min_supporting_iterations;
            let previous_state = edge.state;
            edge.state = next_edge_state(
                previous_state,
                u_abnormal,
                v_abnormal,
                evidence_sufficient,
                edge.clean_streak,
                &mut edge.draining_iterations,
                args,
            );
            visibility_changed |= previous_state.is_visible() != edge.state.is_visible();
            if edge.state != EdgeState::Draining {
                edge.draining_iterations = 0;
            }
            if previous_state != EdgeState::Hidden && edge.state == EdgeState::Hidden {
                // Episode closed: clear this episode's onset/last-abnormal
                // bookkeeping (while `episodes_seen` and the windowed
                // supporting-iteration counters persist) so that if either
                // endpoint shows abnormal evidence again while the edge is
                // still `Hidden` (before co-occurrence is re-confirmed and
                // the edge returns to `Active`), that evidence is recorded
                // as the *new* episode's onset rather than inheriting the
                // just-closed episode's iteration ids. Without this, onset
                // tracking would stay frozen at the old episode's value and
                // `onset_lag` could never reflect a real source/affected
                // delay across episodes.
                edge.source_onset_iteration = None;
                edge.affected_onset_iteration = None;
                edge.source_last_abnormal_iteration = None;
                edge.affected_last_abnormal_iteration = None;
                edge.clean_streak = 0;
            }
            if previous_state == EdgeState::Hidden && edge.state == EdgeState::Active {
                // A fresh episode's co-occurrence has just been reconfirmed;
                // only the episode counter advances here; onset bookkeeping
                // was already reset when the prior episode became hidden
                // (see above) and may already hold earlier-than-`iteration_id`
                // values if either endpoint turned abnormal before this
                // exact iteration while still nominally `Hidden`.
                edge.episodes_seen = edge.episodes_seen.saturating_add(1);
            }
        }

        // 6. Build the report: only edges in a visible state (design 9.1;
        // `insufficient_evidence`/`hidden` are suppressed from output but
        // retained internally) are included, and only when they changed
        // state or ratio since the last emission for this job.
        let mut reports: Vec<PropagationEdgeReport> = Vec::new();
        let mut changed = visibility_changed;
        for (key, edge) in job.edges.iter_mut() {
            if !edge.state.is_visible() {
                continue;
            }
            let source_count = job
                .source_iterations
                .get(&key.from_rank)
                .map(BTreeSet::len)
                .unwrap_or(0);
            let supporting_count = edge.supporting_iterations.len();
            let ratio = if source_count == 0 {
                0.0
            } else {
                supporting_count as f64 / source_count as f64
            };
            let onset_lag = match (edge.source_onset_iteration, edge.affected_onset_iteration) {
                (Some(source), Some(affected)) => Some(affected - source),
                _ => None,
            };
            let recovery_lag = match (
                edge.source_last_abnormal_iteration,
                edge.affected_last_abnormal_iteration,
            ) {
                (Some(source), Some(affected)) => Some(affected - source),
                _ => None,
            };
            let signature = (edge.state, OrderedF64(ratio));
            if edge.last_emitted != Some(signature) {
                changed = true;
            }
            edge.last_emitted = Some(signature);
            reports.push(PropagationEdgeReport {
                from_rank: key.from_rank,
                to_rank: key.to_rank,
                relation: key.relation.as_str(),
                state: edge.state.as_str(),
                source_iterations: source_count,
                supporting_iterations: supporting_count,
                propagation_ratio: ratio,
                source_onset_iteration: edge.source_onset_iteration,
                affected_onset_iteration: edge.affected_onset_iteration,
                onset_lag,
                source_last_abnormal_iteration: edge.source_last_abnormal_iteration,
                affected_last_abnormal_iteration: edge.affected_last_abnormal_iteration,
                recovery_lag,
                inferred: true,
                observed_wait: false,
            });
        }
        reports.sort_by(|left, right| {
            right
                .propagation_ratio
                .total_cmp(&left.propagation_ratio)
                .then_with(|| left.from_rank.cmp(&right.from_rank))
                .then_with(|| left.to_rank.cmp(&right.to_rank))
        });

        if !changed {
            return (Vec::new(), Vec::new(), false);
        }

        // 7. Build node entries for every rank referenced by a reported edge
        // (design section 11): prefer this iteration's live candidate data,
        // falling back to the cached coordinate (and `unknown` status) when
        // the rank wasn't known this round but its edge still changed.
        let mut referenced_ranks: BTreeSet<i64> = BTreeSet::new();
        for report in &reports {
            referenced_ranks.insert(report.from_rank);
            referenced_ranks.insert(report.to_rank);
        }
        let mut nodes = Vec::with_capacity(referenced_ranks.len());
        for rank in referenced_ranks {
            let best_candidate = candidates
                .iter()
                .filter(|c| c.global_rank == rank)
                .max_by(|left, right| left.ratio.total_cmp(&right.ratio));
            if let Some(candidate) = best_candidate {
                let evidence_status =
                    if source_ranks.contains(&rank) || affected_ranks.contains(&rank) {
                        NodeEvidenceStatus::Abnormal
                    } else {
                        NodeEvidenceStatus::Normal
                    };
                nodes.push(PropagationNodeReport {
                    global_rank: rank,
                    hostname: candidate.hostname.clone(),
                    pp_rank: candidate.pp_rank,
                    ep_rank: candidate.ep_rank,
                    primary_role: candidate.primary_role,
                    role_tags: candidate.role_tags.clone(),
                    strongest_ratio: candidate.ratio,
                    streak: candidate.bad_windows,
                    evidence_status: evidence_status.as_str(),
                });
            } else if let Some(observation) = ranks.iter().find(|item| item.global_rank == rank) {
                nodes.push(PropagationNodeReport {
                    global_rank: rank,
                    hostname: observation.hostname.clone(),
                    pp_rank: observation.pp_rank,
                    ep_rank: observation.ep_rank,
                    primary_role: "affected_rank",
                    role_tags: Vec::new(),
                    strongest_ratio: 0.0,
                    streak: 0,
                    evidence_status: NodeEvidenceStatus::Normal.as_str(),
                });
            } else if let Some(coord) = job.rank_coords.get(&rank) {
                nodes.push(PropagationNodeReport {
                    global_rank: rank,
                    hostname: String::new(),
                    pp_rank: coord.pp_rank,
                    ep_rank: coord.ep_rank,
                    primary_role: "unknown",
                    role_tags: Vec::new(),
                    strongest_ratio: 0.0,
                    streak: 0,
                    evidence_status: NodeEvidenceStatus::Unknown.as_str(),
                });
            }
        }

        (nodes, reports, true)
    }

    fn remove_jobs(&mut self, jobs: &HashSet<String>) {
        self.jobs.retain(|job_id, _| !jobs.contains(job_id));
    }
}

/// Phase 4 (docs/rank-anomaly-propagation-design.md section 14): escapes a
/// string for safe use inside a Graphviz DOT quoted label/id.
fn dot_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Phase 4: node fill color per design section 14 ("红色实心：
/// suspected_source / 橙色实心：affected_path / 蓝色实心：
/// downstream_sync_affected / 灰色：正常、warming up 或 unknown"). The design's
/// three-way gray distinction (normal/warming_up/unknown) collapses here to
/// two styles, since `PropagationNodeReport` does not carry a separate
/// warming-up flag: `unknown` (rank absent this iteration) gets a dashed
/// border, everything else known-but-not-abnormal gets a solid border.
fn dot_node_style(node: &PropagationNodeReport) -> (&'static str, &'static str) {
    match node.primary_role {
        "suspected_source" => ("solid", "#d62728"),         // red
        "forward_path_affected" => ("solid", "#ff8c00"),    // orange
        "downstream_sync_affected" => ("solid", "#1f77b4"), // blue
        _ if node.evidence_status == "unknown" => ("dashed", "#bdbdbd"), // gray, dashed border
        _ => ("solid", "#bdbdbd"),                          // gray, solid border (normal)
    }
}

/// Phase 4: edge color/style per design section 14. `draining`/`recovering`
/// get their own fixed dotted styles regardless of ratio; all other visible
/// states (`active`/`source_active_effect_absent`) are colored by
/// `propagation_ratio` against the configured red/orange thresholds.
fn dot_edge_style(edge: &PropagationEdgeReport, args: &Args) -> (&'static str, &'static str) {
    match edge.state {
        "draining" => ("dotted", "#ffb066"),   // light orange dotted
        "recovering" => ("dotted", "#9e9e9e"), // gray dotted
        _ => {
            if edge.propagation_ratio >= args.propagation_red_ratio {
                ("dashed", "#d62728") // red dashed
            } else if edge.propagation_ratio >= args.propagation_orange_ratio {
                ("dashed", "#ff8c00") // orange dashed
            } else {
                ("dashed", "#bdbdbd") // gray dashed
            }
        }
    }
}

/// Phase 4 (docs/rank-anomaly-propagation-design.md section 14): renders a
/// Graphviz DOT snapshot of the current propagation graph for one job. Edge
/// labels deliberately show raw counts first ("7/8 iterations · onset +1 ·
/// inferred") rather than only a percentage, so a reader is not tempted to
/// misread `propagation_ratio` as a causal probability.
fn render_propagation_dot(
    job_id: &str,
    iteration_id: i64,
    nodes: &[PropagationNodeReport],
    edges: &[PropagationEdgeReport],
    args: &Args,
) -> String {
    let mut dot = String::new();
    dot.push_str("digraph propagation {\n");
    dot.push_str(&format!(
        "  label=\"job={} iteration={}\";\n  labelloc=t;\n  rankdir=LR;\n",
        dot_escape(job_id),
        iteration_id
    ));
    for node in nodes {
        let (border_style, color) = dot_node_style(node);
        let label = format!(
            "rank {}\\n{}\\n{}",
            node.global_rank,
            dot_escape(&node.hostname),
            dot_escape(node.primary_role)
        );
        dot.push_str(&format!(
            "  \"{}\" [label=\"{}\", style=\"filled,{}\", fillcolor=\"{}\", color=\"#333333\"];\n",
            node.global_rank, label, border_style, color
        ));
    }
    for edge in edges {
        let (style, color) = dot_edge_style(edge, args);
        let onset_segment = match edge.onset_lag {
            Some(lag) if lag >= 0 => format!(" · onset +{lag}"),
            Some(lag) => format!(" · onset {lag}"),
            None => String::new(),
        };
        let label = format!(
            "{}/{} iterations{} · inferred",
            edge.supporting_iterations, edge.source_iterations, onset_segment
        );
        dot.push_str(&format!(
            "  \"{}\" -> \"{}\" [label=\"{}\", style=\"{}\", color=\"{}\"];\n",
            edge.from_rank,
            edge.to_rank,
            dot_escape(&label),
            style,
            color
        ));
    }
    dot.push_str("}\n");
    dot
}

/// Phase 4: writes (overwriting) a per-job DOT snapshot into `directory`,
/// mirroring `charts::ChartPublisher::publish`'s hash-filename,
/// create_dir_all, and write-to-temp-then-rename pattern for atomicity. Any
/// failure here is non-fatal to the caller: the `straggler_rank_propagation`
/// JSON event is the primary output and must still be printed even if this
/// best-effort visualization artifact cannot be written.
fn write_propagation_dot(
    directory: &std::path::Path,
    job_id: &str,
    dot: &str,
) -> std::io::Result<()> {
    std::fs::create_dir_all(directory)?;
    let hash = job_id.bytes().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
    let path = directory.join(format!("straggler-propagation-{hash:016x}.dot"));
    let temporary = path.with_extension("dot.tmp");
    std::fs::write(&temporary, dot)?;
    std::fs::rename(&temporary, &path)
}

fn topology_residuals(observations: &[TopologySpanObservation]) -> Vec<TopologyResidualCandidate> {
    let mut by_host: BTreeMap<(i32, String), Vec<&TopologySpanObservation>> = BTreeMap::new();
    for observation in observations {
        by_host
            .entry((observation.pp_rank, observation.hostname.clone()))
            .or_default()
            .push(observation);
    }

    let mut hosts_by_pp: BTreeMap<i32, Vec<TopologyHostDelta>> = BTreeMap::new();
    for ((pp_rank, hostname), samples) in by_host {
        let ep_ranks: HashSet<_> = samples.iter().map(|sample| sample.ep_rank).collect();
        if ep_ranks.len() < TOPOLOGY_MIN_EP_SAMPLES_PER_HOST {
            continue;
        }
        let mut changes: Vec<_> = samples
            .iter()
            .map(|sample| sample.elapsed_ms - sample.self_baseline_ms)
            .collect();
        let host_change = median(&mut changes);
        let host_ip = samples
            .iter()
            .find(|sample| !sample.host_ip.is_empty())
            .map(|sample| sample.host_ip.clone())
            .unwrap_or_default();
        let mut ep_ranks: Vec<_> = ep_ranks.into_iter().collect();
        ep_ranks.sort_unstable();
        hosts_by_pp
            .entry(pp_rank)
            .or_default()
            .push(TopologyHostDelta {
                hostname,
                host_ip,
                change_ms: host_change,
                rank_samples: samples.len(),
                ep_ranks,
            });
    }

    let mut candidates = Vec::new();
    for (pp_rank, hosts) in hosts_by_pp {
        if hosts.len() < 4 {
            continue;
        }
        for (index, host) in hosts.iter().enumerate() {
            // Compare against the other hosts, excluding this host from its peer baseline.
            let mut peer_changes: Vec<_> = hosts
                .iter()
                .enumerate()
                .filter(|(peer_index, _)| peer_index != &index)
                .map(|(_, peer)| peer.change_ms)
                .collect();
            let peer_median = median(&mut peer_changes);
            let mut deviations: Vec<_> = peer_changes
                .iter()
                .map(|change| (change - peer_median).abs())
                .collect();
            let peer_mad = median(&mut deviations);
            let threshold =
                TOPOLOGY_RESIDUAL_MIN_MS.max(TOPOLOGY_RESIDUAL_MAD_MULTIPLIER * 1.4826 * peer_mad);
            let residual = host.change_ms - peer_median;
            if residual.abs() < threshold {
                continue;
            }
            candidates.push(TopologyResidualCandidate {
                hostname: host.hostname.clone(),
                host_ip: host.host_ip.clone(),
                pp_rank,
                direction: if residual < 0.0 {
                    "lower_change_than_peer_hosts"
                } else {
                    "higher_change_than_peer_hosts"
                },
                host_median_change_ms: host.change_ms,
                peer_median_change_ms: peer_median,
                signed_residual_ms: residual,
                deviation_score: residual.abs() / threshold,
                rank_samples: host.rank_samples,
                ep_ranks: host.ep_ranks.clone(),
                consecutive_iterations: 1,
            });
        }
    }
    candidates
}

fn topology_machine_top_k(
    mut candidates: Vec<TopologyResidualCandidate>,
) -> Vec<TopologyResidualCandidate> {
    candidates.sort_by(|left, right| {
        right
            .deviation_score
            .total_cmp(&left.deviation_score)
            .then_with(|| {
                right
                    .consecutive_iterations
                    .cmp(&left.consecutive_iterations)
            })
            .then_with(|| {
                right
                    .signed_residual_ms
                    .abs()
                    .total_cmp(&left.signed_residual_ms.abs())
            })
    });
    let mut seen_hosts = HashSet::new();
    candidates
        .into_iter()
        .filter(|candidate| seen_hosts.insert(candidate.hostname.clone()))
        .take(TOPOLOGY_MACHINE_TOP_K)
        .collect()
}

fn persistent_topology_residuals(
    states: &HashMap<IterationKey, IterationState>,
    key: &IterationKey,
    current: &[TopologySpanObservation],
) -> Vec<TopologyResidualCandidate> {
    let mut candidates = topology_residuals(current);
    for candidate in &mut candidates {
        let sign = candidate.signed_residual_ms.signum();
        for offset in 1..TOPOLOGY_RESIDUAL_REQUIRED_ITERATIONS {
            let Some(previous_id) = key.iteration_id.checked_sub(offset as i64) else {
                break;
            };
            let previous_key = IterationKey {
                job_id: key.job_id.clone(),
                iteration_id: previous_id,
            };
            let Some(previous) = states.get(&previous_key) else {
                break;
            };
            let matched = topology_residuals(&previous.topology_observations)
                .into_iter()
                .any(|previous_candidate| {
                    previous_candidate.hostname == candidate.hostname
                        && previous_candidate.pp_rank == candidate.pp_rank
                        && previous_candidate.signed_residual_ms.signum() == sign
                });
            if !matched {
                break;
            }
            candidate.consecutive_iterations += 1;
        }
    }
    candidates.retain(|candidate| {
        candidate.consecutive_iterations >= TOPOLOGY_RESIDUAL_REQUIRED_ITERATIONS
    });
    topology_machine_top_k(candidates)
}

#[derive(Serialize)]
struct IterationTimingReport<'a> {
    schema_version: u16,
    event: &'static str,
    job_id: &'a str,
    iteration_id: i64,
    actual_iteration_ms: f64,
    expected_iteration_ms: f64,
    overrun_ratio: f64,
    overrun_threshold: f64,
    slow: bool,
    consecutive_slow_iterations: usize,
    required_slow_iterations: usize,
}

#[derive(Serialize)]
struct RawMetricDebugReport<'a> {
    schema_version: u16,
    event: &'static str,
    agent_hostname: &'a str,
    batch_sent_at_ns: u64,
    record: &'a MetricRecord,
}

fn raw_metric_debug_line(
    agent_hostname: &str,
    batch_sent_at_ns: u64,
    record: &MetricRecord,
) -> serde_json::Result<String> {
    serde_json::to_string(&RawMetricDebugReport {
        schema_version: 1,
        event: "straggler_raw_metric",
        agent_hostname,
        batch_sent_at_ns,
        record,
    })
}

struct BufferedRawMetric {
    job_id: String,
    line: String,
    retained_bytes: usize,
}

struct AutoDebugSession {
    trigger_iteration_id: i64,
    last_iteration_id: i64,
    consecutive_clean_iterations: usize,
}

#[derive(Serialize)]
struct AutoDebugLifecycleReport<'a> {
    schema_version: u16,
    event: &'static str,
    job_id: &'a str,
    trigger_iteration_id: i64,
    current_iteration_id: i64,
    reason: &'static str,
    buffered_records_emitted: usize,
    buffered_bytes_emitted: usize,
    buffer_records_dropped_total: u64,
    buffer_bytes_dropped_total: u64,
    active_jobs: usize,
}

#[derive(Serialize)]
struct AutoDebugDropReport {
    schema_version: u16,
    event: &'static str,
    buffer_records_dropped_total: u64,
    buffer_bytes_dropped_total: u64,
    buffered_records: usize,
    buffered_bytes: usize,
    max_buffer_bytes: usize,
}

struct AutoDebugController {
    max_buffer_bytes: usize,
    buffer_bytes: usize,
    buffer: VecDeque<BufferedRawMetric>,
    active: HashMap<String, AutoDebugSession>,
    buffer_records_dropped: u64,
    buffer_bytes_dropped: u64,
    next_drop_report: u64,
}

impl AutoDebugController {
    fn new(max_buffer_bytes: usize) -> Self {
        Self {
            max_buffer_bytes,
            buffer_bytes: 0,
            buffer: VecDeque::new(),
            active: HashMap::new(),
            buffer_records_dropped: 0,
            buffer_bytes_dropped: 0,
            next_drop_report: 1,
        }
    }

    fn retained_bytes(job_id: &str, line: &str) -> usize {
        std::mem::size_of::<BufferedRawMetric>()
            .saturating_add(job_id.len())
            .saturating_add(line.len())
    }

    fn observe_record(
        &mut self,
        agent_hostname: &str,
        batch_sent_at_ns: u64,
        record: &MetricRecord,
    ) -> Option<String> {
        let line = raw_metric_debug_line(agent_hostname, batch_sent_at_ns, record).ok()?;
        if self.active.contains_key(&record.job_id) {
            return Some(line);
        }

        let retained_bytes = Self::retained_bytes(&record.job_id, &line);
        if retained_bytes > self.max_buffer_bytes {
            self.buffer_records_dropped = self.buffer_records_dropped.saturating_add(1);
            self.buffer_bytes_dropped = self
                .buffer_bytes_dropped
                .saturating_add(retained_bytes as u64);
            return self.take_drop_report();
        }
        while self.buffer_bytes.saturating_add(retained_bytes) > self.max_buffer_bytes {
            let Some(expired) = self.buffer.pop_front() else {
                break;
            };
            self.buffer_bytes = self.buffer_bytes.saturating_sub(expired.retained_bytes);
            self.buffer_records_dropped = self.buffer_records_dropped.saturating_add(1);
            self.buffer_bytes_dropped = self
                .buffer_bytes_dropped
                .saturating_add(expired.retained_bytes as u64);
        }
        self.buffer_bytes = self.buffer_bytes.saturating_add(retained_bytes);
        self.buffer.push_back(BufferedRawMetric {
            job_id: record.job_id.clone(),
            line,
            retained_bytes,
        });
        self.take_drop_report()
    }

    fn take_drop_report(&mut self) -> Option<String> {
        if self.buffer_records_dropped < self.next_drop_report {
            return None;
        }
        while self.next_drop_report <= self.buffer_records_dropped {
            self.next_drop_report = self.next_drop_report.saturating_mul(2);
            if self.next_drop_report == u64::MAX {
                break;
            }
        }
        Some(
            serde_json::to_string(&AutoDebugDropReport {
                schema_version: 1,
                event: "straggler_auto_debug_records_dropped",
                buffer_records_dropped_total: self.buffer_records_dropped,
                buffer_bytes_dropped_total: self.buffer_bytes_dropped,
                buffered_records: self.buffer.len(),
                buffered_bytes: self.buffer_bytes,
                max_buffer_bytes: self.max_buffer_bytes,
            })
            .expect("auto debug drop report is serializable"),
        )
    }

    fn observe_timing(
        &mut self,
        job_id: &str,
        iteration_id: i64,
        slow: bool,
        _required_slow_iterations: usize,
        recovery_iterations: usize,
        _post_alert_iterations: usize,
    ) -> Vec<String> {
        if self.active.contains_key(job_id) {
            let (trigger_iteration_id, stop_reason) = {
                let session = self.active.get_mut(job_id).expect("active session exists");
                if iteration_id <= session.last_iteration_id {
                    return Vec::new();
                }
                session.last_iteration_id = iteration_id;
                session.consecutive_clean_iterations = if slow {
                    0
                } else {
                    session.consecutive_clean_iterations.saturating_add(1)
                };
                let reason = (session.consecutive_clean_iterations >= recovery_iterations)
                    .then_some("recovered");
                (session.trigger_iteration_id, reason)
            };
            let Some(reason) = stop_reason else {
                return Vec::new();
            };
            self.active.remove(job_id);
            return vec![self.lifecycle_line(
                "straggler_auto_debug_stopped",
                job_id,
                trigger_iteration_id,
                iteration_id,
                reason,
                0,
                0,
            )];
        }

        if !slow {
            return Vec::new();
        }

        let mut retained = VecDeque::with_capacity(self.buffer.len());
        let mut buffered_lines = Vec::new();
        let mut buffered_bytes = 0_usize;
        while let Some(entry) = self.buffer.pop_front() {
            if entry.job_id == job_id {
                self.buffer_bytes = self.buffer_bytes.saturating_sub(entry.retained_bytes);
                buffered_bytes = buffered_bytes.saturating_add(entry.retained_bytes);
                buffered_lines.push(entry.line);
            } else {
                retained.push_back(entry);
            }
        }
        self.buffer = retained;
        self.active.insert(
            job_id.to_string(),
            AutoDebugSession {
                trigger_iteration_id: iteration_id,
                last_iteration_id: iteration_id,
                consecutive_clean_iterations: 0,
            },
        );

        let mut output = Vec::with_capacity(buffered_lines.len().saturating_add(1));
        output.push(self.lifecycle_line(
            "straggler_auto_debug_started",
            job_id,
            iteration_id,
            iteration_id,
            "slow_iteration",
            buffered_lines.len(),
            buffered_bytes,
        ));
        output.extend(buffered_lines);
        output
    }

    #[allow(clippy::too_many_arguments)]
    fn lifecycle_line(
        &self,
        event: &'static str,
        job_id: &str,
        trigger_iteration_id: i64,
        current_iteration_id: i64,
        reason: &'static str,
        buffered_records_emitted: usize,
        buffered_bytes_emitted: usize,
    ) -> String {
        serde_json::to_string(&AutoDebugLifecycleReport {
            schema_version: 1,
            event,
            job_id,
            trigger_iteration_id,
            current_iteration_id,
            reason,
            buffered_records_emitted,
            buffered_bytes_emitted,
            buffer_records_dropped_total: self.buffer_records_dropped,
            buffer_bytes_dropped_total: self.buffer_bytes_dropped,
            active_jobs: self.active.len(),
        })
        .expect("auto debug lifecycle report is serializable")
    }

    fn remove_jobs(&mut self, jobs: &HashSet<String>) {
        self.active.retain(|job_id, _| !jobs.contains(job_id));
        self.buffer.retain(|entry| !jobs.contains(&entry.job_id));
        self.buffer_bytes = self.buffer.iter().map(|entry| entry.retained_bytes).sum();
    }
}

fn stamp_source_ip(records: &mut [MetricRecord], source_ip: &str) {
    for record in records {
        record.host_ip.clear();
        record.host_ip.push_str(source_ip);
    }
}

#[derive(Serialize)]
struct SuppressedHookAnomalyReport<'a> {
    schema_version: u16,
    event: &'static str,
    reason: &'static str,
    job_id: &'a str,
    iteration_id: i64,
    actual_iteration_ms: f64,
    expected_iteration_ms: f64,
    overrun_ratio: f64,
    overrun_threshold: f64,
    alert_type: String,
    hostname: &'a str,
    host_ip: &'a str,
    global_rank: i64,
    local_rank: i32,
    pp_rank: i32,
    ep_rank: i32,
    expert_dp_rank: i32,
    attribution_role: &'a str,
    attribution_scope: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pair_peer: Option<&'a RankPeer>,
    region: &'a str,
    window_id: u64,
    elapsed_ms: f64,
    work_units: u64,
    analysis_mode: &'a str,
    detection_method: &'a str,
    comparison_baseline: f64,
    ratio: f64,
    robust_z: f64,
    estimated_excess_ms: f64,
    dynamic_excess_threshold_ms: f64,
    temporal_self_z: Option<f64>,
    temporal_peer_z: Option<f64>,
    temporal_samples: usize,
    bad_windows: usize,
    high_confidence: bool,
    microbatch_id: i32,
    num_microbatches: i32,
    vp_stage: i32,
    call_index: i32,
}

impl<'a> SuppressedHookAnomalyReport<'a> {
    fn new(
        key: &'a IterationKey,
        timing: &'a IterationTiming,
        candidate: &'a IterationCandidate,
    ) -> Self {
        Self {
            schema_version: 1,
            event: "straggler_hook_anomaly_suppressed",
            reason: "iteration_below_threshold",
            job_id: &key.job_id,
            iteration_id: key.iteration_id,
            actual_iteration_ms: timing.actual_ms,
            expected_iteration_ms: timing.expected_ms,
            overrun_ratio: timing.overrun_ratio,
            overrun_threshold: timing.threshold,
            alert_type: alert_type(&candidate.region),
            hostname: &candidate.hostname,
            host_ip: &candidate.host_ip,
            global_rank: candidate.global_rank,
            local_rank: candidate.local_rank,
            pp_rank: candidate.pp_rank,
            ep_rank: candidate.ep_rank,
            expert_dp_rank: candidate.expert_dp_rank,
            attribution_role: candidate.attribution_role,
            attribution_scope: candidate.attribution_scope,
            pair_peer: candidate.pair_peer.as_ref(),
            region: &candidate.region,
            window_id: candidate.window_id,
            elapsed_ms: candidate.elapsed_ms,
            work_units: candidate.work_units,
            analysis_mode: &candidate.analysis_mode,
            detection_method: &candidate.detection_method,
            comparison_baseline: candidate.comparison_baseline,
            ratio: candidate.ratio,
            robust_z: candidate.robust_z,
            estimated_excess_ms: candidate.estimated_excess_ms,
            dynamic_excess_threshold_ms: candidate.dynamic_excess_threshold_ms,
            temporal_self_z: candidate.temporal_self_z,
            temporal_peer_z: candidate.temporal_peer_z,
            temporal_samples: candidate.temporal_samples,
            bad_windows: candidate.bad_windows,
            high_confidence: candidate.high_confidence,
            microbatch_id: candidate.microbatch_id,
            num_microbatches: candidate.num_microbatches,
            vp_stage: candidate.vp_stage,
            call_index: candidate.call_index,
        }
    }
}

enum TimingObservation {
    Ignored,
    Observed { slow: bool },
}

#[derive(Default)]
struct IterationGate {
    states: HashMap<IterationKey, IterationState>,
    charts: charts::ChartStore,
    suppressed_log: RotatingJsonl,
    slow_streaks: HashMap<String, SlowIterationStreak>,
    stats: IterationGateStats,
    propagation: PropagationGate,
}

impl IterationGate {
    fn observe_slow_streak(
        &mut self,
        job_id: &str,
        iteration_id: i64,
        slow: bool,
        now: Instant,
        args: &Args,
    ) -> Option<usize> {
        if !self.slow_streaks.contains_key(job_id)
            && self.slow_streaks.len() >= args.max_active_jobs
        {
            if let Some(oldest_job) = self
                .slow_streaks
                .iter()
                .min_by_key(|(_, streak)| streak.last_seen)
                .map(|(job_id, _)| job_id.clone())
            {
                self.slow_streaks.remove(&oldest_job);
            }
        }

        let Some(streak) = self.slow_streaks.get_mut(job_id) else {
            let consecutive_slow_iterations = usize::from(slow);
            self.slow_streaks.insert(
                job_id.to_string(),
                SlowIterationStreak {
                    last_iteration_id: iteration_id,
                    consecutive_slow_iterations,
                    last_seen: now,
                },
            );
            return Some(consecutive_slow_iterations);
        };

        if iteration_id <= streak.last_iteration_id {
            return None;
        }
        let is_next = streak.last_iteration_id.checked_add(1) == Some(iteration_id);
        streak.last_iteration_id = iteration_id;
        streak.last_seen = now;
        streak.consecutive_slow_iterations = if slow {
            if is_next {
                streak.consecutive_slow_iterations.saturating_add(1)
            } else {
                1
            }
        } else {
            0
        };
        Some(streak.consecutive_slow_iterations)
    }

    /// Derives PP/EP topology groups (docs/rank-anomaly-propagation-design.md
    /// 7.1/7.2) for a job from the topology observations of its currently
    /// retained iteration states. Deliberately recomputed on demand rather
    /// than cached, so grouping always reflects the already TTL/capacity
    /// bounded `states` map and never outlives it.
    #[allow(dead_code)] // Phase 2 edge construction will consume this; Phase 1 only prepares it.
    fn topology_groups_for_job(&self, job_id: &str) -> TopologyGroups {
        build_topology_groups(
            self.states
                .iter()
                .filter(|(key, _)| key.job_id == job_id)
                .flat_map(|(_, state)| state.topology_observations.iter()),
        )
    }

    fn ensure_capacity(&mut self, resources: &mut ResourceCounters, args: &Args) {
        if self.states.len() < args.max_iteration_states {
            return;
        }
        let remove_count = self
            .states
            .len()
            .saturating_sub(low_watermark(args.max_iteration_states))
            .max(1);
        let mut ordered: Vec<_> = self
            .states
            .iter()
            .map(|(key, state)| (key.clone(), state.last_seen))
            .collect();
        ordered.sort_unstable_by_key(|(_, at)| *at);
        for (key, _) in ordered.into_iter().take(remove_count) {
            if self.states.remove(&key).is_some() {
                resources.iteration_states_evicted_capacity += 1;
            }
        }
    }

    fn state_mut(
        &mut self,
        key: IterationKey,
        now: Instant,
        resources: &mut ResourceCounters,
        args: &Args,
    ) -> &mut IterationState {
        if !self.states.contains_key(&key) {
            self.ensure_capacity(resources, args);
            self.states.insert(
                key.clone(),
                IterationState {
                    last_seen: now,
                    timing: None,
                    candidates: Vec::new(),
                    propagation_ranks: HashMap::new(),
                    topology_observations: Vec::new(),
                    suppressed_candidates: Vec::new(),
                    suppressed_written: HashSet::new(),
                    propagation_processed: false,
                    diagnosed: false,
                    notified: false,
                },
            );
        }
        let state = self.states.get_mut(&key).expect("iteration state exists");
        state.last_seen = now;
        state
    }

    fn observe_topology_sample(
        &mut self,
        key: IterationKey,
        observation: TopologySpanObservation,
        warmup: u64,
        now: Instant,
        resources: &mut ResourceCounters,
        args: &Args,
    ) {
        if key.iteration_id < 0 || key.iteration_id < warmup as i64 {
            return;
        }
        let state = self.state_mut(key, now, resources, args);
        if state.diagnosed
            || state
                .topology_observations
                .iter()
                .any(|existing| existing.global_rank == observation.global_rank)
        {
            return;
        }
        state.topology_observations.push(observation);
    }

    fn observe_timing(
        &mut self,
        record: MetricRecord,
        now: Instant,
        resources: &mut ResourceCounters,
        args: &Args,
    ) -> TimingObservation {
        let (Some(expected_ms), Some(threshold)) =
            (record.expected_iteration_ms, record.iteration_overrun_ratio)
        else {
            return TimingObservation::Ignored;
        };
        let overrun_ratio = record.elapsed_ms / expected_ms - 1.0;
        let slow = overrun_ratio >= threshold;
        self.stats.timing_records_received += 1;
        let Some(consecutive_slow_iterations) =
            self.observe_slow_streak(&record.job_id, record.iteration_id, slow, now, args)
        else {
            self.stats.timing_records_ignored_out_of_order += 1;
            return TimingObservation::Ignored;
        };
        if slow {
            self.stats.slow_iterations += 1;
            if consecutive_slow_iterations < args.required_slow_iterations {
                self.stats.slow_iterations_below_required += 1;
            } else if consecutive_slow_iterations == args.required_slow_iterations {
                self.stats.slow_streaks_confirmed += 1;
            }
        } else {
            self.stats.normal_iterations += 1;
        }
        let report = IterationTimingReport {
            schema_version: 1,
            event: "straggler_iteration_timing",
            job_id: &record.job_id,
            iteration_id: record.iteration_id,
            actual_iteration_ms: record.elapsed_ms,
            expected_iteration_ms: expected_ms,
            overrun_ratio,
            overrun_threshold: threshold,
            slow,
            consecutive_slow_iterations,
            required_slow_iterations: args.required_slow_iterations,
        };
        if let Ok(line) = serde_json::to_string(&report) {
            println!("{line}");
        }
        let key = IterationKey {
            job_id: record.job_id,
            iteration_id: record.iteration_id,
        };
        let suppressed = {
            let state = self.state_mut(key, now, resources, args);
            state.timing = Some(IterationTiming {
                actual_ms: record.elapsed_ms,
                expected_ms,
                overrun_ratio,
                threshold,
                slow,
                consecutive_slow_iterations,
                received_at: now,
            });
            if slow {
                state.suppressed_candidates.clear();
                0
            } else {
                let count = state.candidates.len() as u64;
                state.candidates.clear();
                count
            }
        };
        self.stats.candidates_suppressed_normal_iteration += suppressed;
        TimingObservation::Observed { slow }
    }

    fn upsert_suppressed_candidate(
        candidates: &mut Vec<IterationCandidate>,
        candidate: IterationCandidate,
        limit: usize,
    ) -> bool {
        if let Some(existing) = candidates.iter_mut().find(|existing| {
            existing.hostname == candidate.hostname
                && existing.global_rank == candidate.global_rank
                && existing.region == candidate.region
        }) {
            if candidate.estimated_excess_ms > existing.estimated_excess_ms
                || (candidate.estimated_excess_ms == existing.estimated_excess_ms
                    && candidate.ratio > existing.ratio)
            {
                *existing = candidate;
            }
            return false;
        }
        if candidates.len() >= limit {
            let replace_weakest = candidates.last().is_some_and(|weakest| {
                candidate.estimated_excess_ms > weakest.estimated_excess_ms
                    || (candidate.estimated_excess_ms == weakest.estimated_excess_ms
                        && candidate.ratio > weakest.ratio)
            });
            if replace_weakest {
                candidates.pop();
                candidates.push(candidate);
                candidates.sort_by(|left, right| {
                    right
                        .estimated_excess_ms
                        .total_cmp(&left.estimated_excess_ms)
                        .then_with(|| right.ratio.total_cmp(&left.ratio))
                });
            }
            return true;
        }
        candidates.push(candidate);
        candidates.sort_by(|left, right| {
            right
                .estimated_excess_ms
                .total_cmp(&left.estimated_excess_ms)
                .then_with(|| right.ratio.total_cmp(&left.ratio))
        });
        false
    }

    fn observe_candidate(
        &mut self,
        key: IterationKey,
        candidate: IterationCandidate,
        warmup: u64,
        now: Instant,
        resources: &mut ResourceCounters,
        args: &Args,
    ) {
        if key.iteration_id < 0 || key.iteration_id < warmup as i64 {
            return;
        }
        if args.propagation_enabled {
            let state = self.state_mut(key.clone(), now, resources, args);
            if !state.diagnosed
                && (state.propagation_ranks.contains_key(&candidate.global_rank)
                    || state.propagation_ranks.len() < args.max_propagation_ranks_per_job)
            {
                state.propagation_ranks.insert(
                    candidate.global_rank,
                    PropagationRankObservation {
                        hostname: candidate.hostname.clone(),
                        global_rank: candidate.global_rank,
                        pp_rank: candidate.pp_rank,
                        ep_rank: candidate.ep_rank,
                    },
                );
            }
        }
        if candidate.ratio <= 1.0 && !candidate.self_bad {
            return;
        }
        self.stats.candidate_observations += 1;
        let retain_suppressed = self.suppressed_log.enabled() && candidate.episode_start;
        let state = self.state_mut(key, now, resources, args);
        if state.diagnosed {
            self.stats.candidate_observations_late += 1;
            return;
        }

        let suppressed_key = retain_suppressed.then(|| SuppressedCandidateKey::from(&candidate));
        let timing_slow = state.timing.as_ref().is_some_and(|timing| timing.slow);
        let timing_normal = state.timing.as_ref().is_some_and(|timing| !timing.slow);
        let already_written = suppressed_key
            .as_ref()
            .is_some_and(|key| state.suppressed_written.contains(key));
        let remaining_suppressed_capacity = args
            .suppressed_anomaly_max_candidates_per_iteration
            .saturating_sub(state.suppressed_written.len());
        let dropped_capacity = retain_suppressed
            && !timing_slow
            && !already_written
            && Self::upsert_suppressed_candidate(
                &mut state.suppressed_candidates,
                candidate.clone(),
                remaining_suppressed_capacity,
            );
        if timing_normal {
            self.stats.candidates_suppressed_normal_iteration += 1;
            if dropped_capacity {
                self.stats.hook_anomalies_dropped_capacity += 1;
            }
            return;
        }

        if let Some(existing) = state.candidates.iter_mut().find(|existing| {
            existing.hostname == candidate.hostname
                && existing.global_rank == candidate.global_rank
                && existing.region == candidate.region
        }) {
            if candidate.estimated_excess_ms > existing.estimated_excess_ms
                || (candidate.estimated_excess_ms == existing.estimated_excess_ms
                    && candidate.ratio > existing.ratio)
            {
                *existing = candidate;
            }
        } else {
            state.candidates.push(candidate);
        }
        // Do not let a long, statistically normal span evict confirmed evidence.
        state.candidates.sort_by(candidate_evidence_order);
        let capacity = args
            .iteration_candidate_capacity
            .max(args.iteration_top_k)
            .max(args.iteration_forward_top_k)
            .max(args.iteration_auxiliary_top_k);
        if state.candidates.len() > capacity {
            resources.iteration_candidates_evicted_capacity +=
                (state.candidates.len() - capacity) as u64;
        }
        state.candidates.truncate(capacity);
        if dropped_capacity {
            self.stats.hook_anomalies_dropped_capacity += 1;
        }
    }

    fn flush_due(&mut self, now: Instant, dingtalk: &DingTalkNotifier, args: &Args) {
        // Freeze the last healthy baselines before building this alert. Timings and
        // rank metrics may arrive in either order, so use the same correlation wait.
        let mut chart_due: Vec<_> = if self.charts.is_empty() {
            Vec::new()
        } else {
            self.states
                .iter()
                .filter_map(|(key, state)| {
                    let timing = state.timing.as_ref()?;
                    (now.saturating_duration_since(timing.received_at)
                        >= Duration::from_millis(args.iteration_correlation_wait_ms))
                    .then(|| (key.clone(), timing.slow))
                })
                .collect()
        };
        chart_due.sort_by(|(left, _), (right, _)| {
            left.job_id
                .cmp(&right.job_id)
                .then_with(|| left.iteration_id.cmp(&right.iteration_id))
        });
        let mut chart_snapshots = HashMap::new();
        for (key, slow) in chart_due {
            if let Some(snapshot) = self.charts.finish(&key.job_id, key.iteration_id, slow) {
                chart_snapshots.insert(key, snapshot);
            }
        }
        let wait = Duration::from_millis(args.iteration_correlation_wait_ms);
        let suppressed_ready: Vec<_> = self
            .states
            .iter()
            .filter(|(_, state)| {
                state.timing.as_ref().is_some_and(|timing| {
                    !timing.slow
                        && !state.suppressed_candidates.is_empty()
                        && now.saturating_duration_since(timing.received_at) >= wait
                })
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in suppressed_ready {
            let Some((timing, candidates)) = self.states.get_mut(&key).and_then(|state| {
                state.timing.as_ref().map(|timing| {
                    (
                        timing.clone(),
                        std::mem::take(&mut state.suppressed_candidates),
                    )
                })
            }) else {
                continue;
            };
            for candidate in candidates {
                let report = SuppressedHookAnomalyReport::new(&key, &timing, &candidate);
                match self.suppressed_log.write(&report) {
                    Ok(rotated) => {
                        self.stats.hook_anomalies_recorded += 1;
                        self.stats.hook_anomaly_log_rotations += u64::from(rotated);
                        if let Some(state) = self.states.get_mut(&key) {
                            state.suppressed_written.insert((&candidate).into());
                        }
                    }
                    Err(error) => {
                        self.stats.hook_anomalies_write_failed += 1;
                        let path = self
                            .suppressed_log
                            .path()
                            .map(|path| path.display().to_string())
                            .unwrap_or_else(|| "disabled".to_string());
                        eprintln!("straggler-analyzer suppressed_anomaly_write_failed path={path} reason={error}");
                    }
                }
            }
        }
        let mut ready: Vec<_> = self
            .states
            .iter()
            .filter(|(_, state)| {
                state.timing.as_ref().is_some_and(|timing| {
                    now.saturating_duration_since(timing.received_at) >= wait
                        && if timing.slow {
                            !state.diagnosed
                        } else {
                            args.propagation_enabled && !state.propagation_processed
                        }
                })
            })
            .map(|(key, _)| key.clone())
            .collect();
        ready.sort_by(|left, right| {
            left.job_id
                .cmp(&right.job_id)
                .then_with(|| left.iteration_id.cmp(&right.iteration_id))
        });
        for key in ready {
            let Some((timing, mut candidates, propagation_ranks, topology_observations)) =
                self.states.get(&key).and_then(|state| {
                    state.timing.as_ref().map(|timing| {
                        (
                            timing.clone(),
                            state.candidates.clone(),
                            state
                                .propagation_ranks
                                .values()
                                .cloned()
                                .collect::<Vec<_>>(),
                            state.topology_observations.clone(),
                        )
                    })
                })
            else {
                continue;
            };
            let iteration_excess_ms = (timing.actual_ms - timing.expected_ms).max(f64::EPSILON);
            finalize_iteration_candidates(&mut candidates, iteration_excess_ms, args);
            if args.propagation_enabled {
                let (nodes, edges, graph_changed) = self.propagation.observe_iteration_with_ranks(
                    &key.job_id,
                    key.iteration_id,
                    &propagation_ranks,
                    &candidates,
                    &mut self.stats,
                    args,
                );
                if graph_changed {
                    if let Some(dot_dir) = args.propagation_dot_dir.as_ref() {
                        let dot = render_propagation_dot(
                            &key.job_id,
                            key.iteration_id,
                            &nodes,
                            &edges,
                            args,
                        );
                        if let Err(error) = write_propagation_dot(dot_dir, &key.job_id, &dot) {
                            eprintln!(
                                "straggler-analyzer propagation dot export failed job={} dir={} reason={error:?}",
                                key.job_id,
                                dot_dir.display()
                            );
                        }
                    }
                    let event = RankPropagationEvent {
                        schema_version: 1,
                        event: "straggler_rank_propagation",
                        job_id: key.job_id.clone(),
                        iteration_id: key.iteration_id,
                        nodes,
                        edges,
                    };
                    if let Ok(line) = serde_json::to_string(&event) {
                        println!("{line}");
                    }
                    self.stats.propagation_events_emitted += 1;
                }
                if let Some(state) = self.states.get_mut(&key) {
                    state.propagation_processed = true;
                }
            }
            if !timing.slow {
                continue;
            }
            let topology_residual_candidates =
                persistent_topology_residuals(&self.states, &key, &topology_observations);
            let signal_confidence_candidates = candidates
                .iter()
                .filter(|candidate| candidate.high_confidence)
                .count();
            let impact_confidence_candidates = candidates
                .iter()
                .filter(|candidate| candidate.impact_confidence)
                .count();
            let causal_confidence_candidates =
                candidates.iter().filter(|c| c.causal_confidence).count();
            let max_candidate_explanation_ratio = candidates
                .iter()
                .map(|candidate| candidate.explanation_ratio)
                .max_by(f64::total_cmp)
                .unwrap_or(0.0);
            let notification_eligible =
                timing.consecutive_slow_iterations >= args.required_slow_iterations;
            let alert = IterationSlowdownAlert {
                schema_version: 1,
                event: if notification_eligible {
                    "straggler_iteration_slowdown"
                } else {
                    "straggler_iteration_diagnostic"
                },
                job_id: key.job_id.clone(),
                iteration_id: key.iteration_id,
                actual_iteration_ms: timing.actual_ms,
                expected_iteration_ms: timing.expected_ms,
                overrun_ratio: timing.overrun_ratio,
                overrun_threshold: timing.threshold,
                consecutive_slow_iterations: timing.consecutive_slow_iterations,
                required_slow_iterations: args.required_slow_iterations,
                signal_confidence_candidates,
                high_confidence_candidates: signal_confidence_candidates,
                impact_confidence_candidates,
                causal_confidence_candidates,
                max_candidate_explanation_ratio,
                candidates,
                topology_residual_candidates,
                chart: chart_snapshots.remove(&key),
            };
            if let Ok(line) = serde_json::to_string(&alert) {
                println!("{line}");
            }
            if let Some(state) = self.states.get_mut(&key) {
                state.diagnosed = true;
            }
            if !notification_eligible {
                self.stats.diagnostics_emitted += 1;
                continue;
            }
            dingtalk.enqueue_iteration(&alert);
            if let Some(state) = self.states.get_mut(&key) {
                state.notified = true;
            }
            self.stats.notifications_emitted += 1;
            if signal_confidence_candidates > 0 {
                self.stats.notifications_with_high_confidence += 1;
            } else {
                self.stats.notifications_without_high_confidence += 1;
            }
            if causal_confidence_candidates > 0 {
                self.stats.notifications_with_causal_confidence += 1;
            } else {
                self.stats.notifications_without_causal_confidence += 1;
            }
        }
    }

    fn gc(&mut self, now: Instant, resources: &mut ResourceCounters, args: &Args) {
        self.charts
            .gc(now, Duration::from_millis(args.job_idle_ttl_ms));
        let before = self.states.len();
        self.states.retain(|_, state| {
            now.saturating_duration_since(state.last_seen)
                < Duration::from_millis(args.iteration_state_ttl_ms)
        });
        resources.iteration_states_expired += before.saturating_sub(self.states.len()) as u64;
        self.states
            .shrink_to(self.states.len().saturating_mul(2).max(16));
    }

    fn remove_jobs(&mut self, jobs: &HashSet<String>) {
        self.charts.remove_jobs(jobs);
        self.states.retain(|key, _| !jobs.contains(&key.job_id));
        self.slow_streaks.retain(|job_id, _| !jobs.contains(job_id));
        self.propagation.remove_jobs(jobs);
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct DeviceWindowKey {
    job_id: String,
    hostname: String,
    global_rank: i64,
    window_id: u64,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct DeviceRankKey {
    job_id: String,
    hostname: String,
    global_rank: i64,
}

struct DeviceWindowState {
    first_seen: Instant,
    last_seen: Instant,
    host_ip: String,
    local_rank: i32,
    pp_rank: i32,
    ep_rank: i32,
    expert_dp_rank: i32,
    evidence: HashMap<String, DeviceRegionEvidence>,
}

struct DeviceRankState {
    last_window_id: u64,
    last_seen: Instant,
    consecutive_bad_windows: usize,
    episode_active: bool,
    recovery_good_windows: usize,
}

#[derive(Default)]
struct DeviceDegradationGate {
    windows: HashMap<DeviceWindowKey, DeviceWindowState>,
    ranks: HashMap<DeviceRankKey, DeviceRankState>,
    stats: DeviceGateStats,
}

fn is_primary_compute_region(region: &str) -> bool {
    matches!(
        region,
        "mlp_compute" | "local_expert_compute" | "attention_core_compute"
    )
}

/// Direct compute regions that can corroborate a source candidate. The broader
/// forward callback helps identify an affected forward/EP path, but includes
/// communication and peer waits and cannot alone identify the source rank.
fn is_source_evidence_region(region: &str) -> bool {
    is_primary_compute_region(region)
}

/// Regions whose downstream/synchronization envelopes may reflect propagated
/// impact rather than the rank's own compute degradation. Self-history is
/// still tracked for these so a rank can be labeled `downstream_sync_affected`
/// without requiring peer/cohort corroboration (see
/// docs/rank-anomaly-propagation-design.md section 4.3).
fn is_downstream_sync_region(region: &str) -> bool {
    matches!(
        region,
        "loss_callback_span"
            | "forward_device_span"
            | "iteration_device_span"
            | "optimizer_update_compute"
    )
}

fn is_temporal_baseline_region(region: &str) -> bool {
    is_source_evidence_region(region)
        || region == "forward_callback_span"
        || is_downstream_sync_region(region)
}

fn iteration_gate_configured(
    expected_iteration_ms: Option<f64>,
    iteration_overrun_ratio: Option<f64>,
    iteration_warmup: Option<u64>,
) -> bool {
    iteration_overrun_ratio.is_some()
        && (expected_iteration_ms.is_some() || iteration_warmup.is_some())
}

fn is_device_compute_region(region: &str) -> bool {
    is_primary_compute_region(region) || region == "optimizer_update_compute"
}

impl DeviceDegradationGate {
    fn observe(
        &mut self,
        record: &MetricRecord,
        evidence: DeviceRegionEvidence,
        now: Instant,
        resources: &mut ResourceCounters,
        args: &Args,
    ) {
        if !is_device_compute_region(&record.region) {
            return;
        }
        self.stats.evidence_observations += 1;
        let key = DeviceWindowKey {
            job_id: record.job_id.clone(),
            hostname: record.hostname.clone(),
            global_rank: record.global_rank,
            window_id: record.window_id,
        };
        if !self.windows.contains_key(&key) && self.windows.len() >= args.max_iteration_states {
            if let Some(oldest) = self
                .windows
                .iter()
                .min_by_key(|(_, state)| state.last_seen)
                .map(|(key, _)| key.clone())
            {
                self.windows.remove(&oldest);
                resources.device_windows_evicted_capacity += 1;
            }
        }
        let state = self
            .windows
            .entry(key)
            .or_insert_with(|| DeviceWindowState {
                first_seen: now,
                last_seen: now,
                host_ip: record.host_ip.clone(),
                local_rank: record.local_rank,
                pp_rank: record.pp_rank,
                ep_rank: record.ep_rank,
                expert_dp_rank: record.expert_dp_rank,
                evidence: HashMap::new(),
            });
        state.last_seen = now;
        match state.evidence.get_mut(&record.region) {
            Some(existing) if existing.ratio < evidence.ratio => *existing = evidence,
            None => {
                state.evidence.insert(record.region.clone(), evidence);
            }
            _ => {}
        }
    }

    fn ensure_rank_capacity(&mut self, resources: &mut ResourceCounters, args: &Args) {
        if self.ranks.len() < args.resolved_max_rank_histories() {
            return;
        }
        if let Some(oldest) = self
            .ranks
            .iter()
            .min_by_key(|(_, state)| state.last_seen)
            .map(|(key, _)| key.clone())
        {
            self.ranks.remove(&oldest);
            resources.device_rank_states_evicted_capacity += 1;
        }
    }

    fn flush_due(
        &mut self,
        now: Instant,
        resources: &mut ResourceCounters,
        args: &Args,
    ) -> Vec<DeviceDegradationAlert> {
        let wait = Duration::from_millis(args.iteration_correlation_wait_ms);
        let mut ready: Vec<_> = self
            .windows
            .iter()
            .filter(|(_, state)| now.saturating_duration_since(state.first_seen) >= wait)
            .map(|(key, _)| key.clone())
            .collect();
        ready.sort_by_key(|key| key.window_id);
        let mut alerts = Vec::new();
        for key in ready {
            let Some(state) = self.windows.remove(&key) else {
                continue;
            };
            let primary_count = state
                .evidence
                .values()
                .filter(|item| is_primary_compute_region(&item.region))
                .count();
            if primary_count < 2 {
                self.stats.windows_inconclusive += 1;
                continue;
            }
            let mut qualifying: Vec<_> = state
                .evidence
                .values()
                .filter(|item| {
                    is_primary_compute_region(&item.region)
                        && item.ratio >= args.device_corroborating_ratio_threshold
                        && (!item.robust_z_applied || item.robust_z >= args.robust_z_threshold)
                })
                .cloned()
                .collect();
            qualifying.sort_by(|left, right| right.ratio.total_cmp(&left.ratio));
            let bad = qualifying.len() >= 2 && qualifying[0].ratio >= args.ratio_threshold;
            self.stats.windows_evaluated += 1;
            if bad {
                self.stats.windows_bad += 1;
            } else {
                self.stats.windows_good += 1;
            }

            let rank_key = DeviceRankKey {
                job_id: key.job_id.clone(),
                hostname: key.hostname.clone(),
                global_rank: key.global_rank,
            };
            if !self.ranks.contains_key(&rank_key) {
                self.ensure_rank_capacity(resources, args);
                self.ranks.insert(
                    rank_key.clone(),
                    DeviceRankState {
                        last_window_id: key.window_id,
                        last_seen: now,
                        consecutive_bad_windows: 0,
                        episode_active: false,
                        recovery_good_windows: 0,
                    },
                );
            }
            let rank = self
                .ranks
                .get_mut(&rank_key)
                .expect("device rank state exists");
            if key.window_id < rank.last_window_id {
                self.stats.windows_ignored_out_of_order += 1;
                continue;
            }
            rank.last_window_id = key.window_id;
            rank.last_seen = now;
            if bad {
                rank.consecutive_bad_windows = rank.consecutive_bad_windows.saturating_add(1);
                rank.recovery_good_windows = 0;
            } else {
                rank.consecutive_bad_windows = 0;
                if rank.episode_active {
                    rank.recovery_good_windows = rank.recovery_good_windows.saturating_add(1);
                    if rank.recovery_good_windows >= args.episode_recovery_windows {
                        rank.episode_active = false;
                        rank.recovery_good_windows = 0;
                        self.stats.alert_episodes_recovered += 1;
                    }
                }
            }
            if !bad || rank.consecutive_bad_windows < args.required_bad_windows {
                continue;
            }
            if rank.episode_active {
                self.stats.alerts_suppressed_active_episode += 1;
                continue;
            }
            rank.episode_active = true;
            rank.recovery_good_windows = 0;
            let mut evidence: Vec<_> = state.evidence.into_values().collect();
            evidence.sort_by(|left, right| right.ratio.total_cmp(&left.ratio));
            let strongest_ratio = qualifying[0].ratio;
            let corroborating_ratio = qualifying[1].ratio;
            let iteration_id = qualifying[0].iteration_id;
            alerts.push(DeviceDegradationAlert {
                schema_version: 1,
                event: "straggler_device_compute_degradation",
                alert_type: "suspected_device_compute_degradation",
                job_id: key.job_id,
                hostname: key.hostname,
                host_ip: state.host_ip,
                global_rank: key.global_rank,
                local_rank: state.local_rank,
                pp_rank: state.pp_rank,
                ep_rank: state.ep_rank,
                expert_dp_rank: state.expert_dp_rank,
                attribution_role: "affected_rank",
                attribution_scope: "corroborated_direct_compute",
                window_id: key.window_id,
                iteration_id,
                consecutive_bad_windows: rank.consecutive_bad_windows,
                required_bad_windows: args.required_bad_windows,
                strongest_ratio,
                corroborating_ratio,
                evidence,
            });
            self.stats.alerts_emitted += 1;
        }
        alerts
    }

    fn gc(&mut self, now: Instant, resources: &mut ResourceCounters, args: &Args) {
        let before = self.windows.len();
        self.windows.retain(|_, state| {
            now.saturating_duration_since(state.last_seen)
                < Duration::from_millis(args.iteration_state_ttl_ms)
        });
        resources.device_windows_expired += before.saturating_sub(self.windows.len()) as u64;
        let before = self.ranks.len();
        self.ranks.retain(|_, state| {
            now.saturating_duration_since(state.last_seen)
                < Duration::from_millis(args.rank_history_ttl_ms)
        });
        resources.device_rank_states_expired += before.saturating_sub(self.ranks.len()) as u64;
    }

    fn remove_jobs(&mut self, jobs: &HashSet<String>) {
        self.windows.retain(|key, _| !jobs.contains(&key.job_id));
        self.ranks.retain(|key, _| !jobs.contains(&key.job_id));
    }
}

#[derive(Serialize)]
struct AnalyzerStateReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    rss_kib: Option<u64>,
    pending_cohorts: usize,
    max_pending_cohorts: usize,
    finalized_tombstones: usize,
    max_finalized_tombstones: usize,
    rank_histories: usize,
    max_rank_histories: usize,
    active_jobs: usize,
    max_active_jobs: usize,
    iteration_states: usize,
    max_iteration_states: usize,
    device_windows: usize,
    device_rank_states: usize,
}

#[derive(Default)]
struct TcpTransportCounters {
    connections_accepted: AtomicU64,
    connections_rejected: AtomicU64,
    connections_active: AtomicU64,
    connections_closed: AtomicU64,
    frame_read_errors: AtomicU64,
    invalid_frames: AtomicU64,
    oversized_frames: AtomicU64,
    batches_received: AtomicU64,
    batches_processed: AtomicU64,
    duplicate_batches: AtomicU64,
    sequence_gaps: AtomicU64,
    agent_sequence_evictions: AtomicU64,
    records_processed: AtomicU64,
    acks_sent: AtomicU64,
    ack_write_failures: AtomicU64,
}

#[derive(Serialize)]
struct TcpTransportSnapshot {
    protocol: &'static str,
    ingest_queue_depth: usize,
    tracked_agent_sequences: usize,
    connections_accepted: u64,
    connections_rejected: u64,
    connections_active: u64,
    connections_closed: u64,
    frame_read_errors: u64,
    invalid_frames: u64,
    oversized_frames: u64,
    batches_received: u64,
    batches_processed: u64,
    duplicate_batches: u64,
    sequence_gaps: u64,
    agent_sequence_evictions: u64,
    records_processed: u64,
    acks_sent: u64,
    ack_write_failures: u64,
}

impl TcpTransportCounters {
    fn snapshot(
        &self,
        ingest_queue_depth: usize,
        tracked_agent_sequences: usize,
    ) -> TcpTransportSnapshot {
        TcpTransportSnapshot {
            protocol: "tcp",
            ingest_queue_depth,
            tracked_agent_sequences,
            connections_accepted: self.connections_accepted.load(Ordering::Relaxed),
            connections_rejected: self.connections_rejected.load(Ordering::Relaxed),
            connections_active: self.connections_active.load(Ordering::Relaxed),
            connections_closed: self.connections_closed.load(Ordering::Relaxed),
            frame_read_errors: self.frame_read_errors.load(Ordering::Relaxed),
            invalid_frames: self.invalid_frames.load(Ordering::Relaxed),
            oversized_frames: self.oversized_frames.load(Ordering::Relaxed),
            batches_received: self.batches_received.load(Ordering::Relaxed),
            batches_processed: self.batches_processed.load(Ordering::Relaxed),
            duplicate_batches: self.duplicate_batches.load(Ordering::Relaxed),
            sequence_gaps: self.sequence_gaps.load(Ordering::Relaxed),
            agent_sequence_evictions: self.agent_sequence_evictions.load(Ordering::Relaxed),
            records_processed: self.records_processed.load(Ordering::Relaxed),
            acks_sent: self.acks_sent.load(Ordering::Relaxed),
            ack_write_failures: self.ack_write_failures.load(Ordering::Relaxed),
        }
    }
}
#[derive(Serialize)]
struct AnalyzerStatsReport<'a> {
    schema_version: u16,
    event: &'static str,
    regions: &'a BTreeMap<String, RegionStats>,
    state: AnalyzerStateReport,
    resource_counters: &'a ResourceCounters,
    iteration_gate: &'a IterationGateStats,
    device_gate: &'a DeviceGateStats,
    transport: TcpTransportSnapshot,
    dingtalk: DingTalkCountersSnapshot,
}

fn parse_rss_kib(status: &str) -> Option<u64> {
    status.lines().find_map(|line| {
        let value = line.strip_prefix("VmRSS:")?;
        value.split_whitespace().next()?.parse().ok()
    })
}

fn read_rss_kib() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| parse_rss_kib(&status))
}

#[allow(clippy::too_many_arguments)]
fn emit_analyzer_stats(
    stats: &BTreeMap<String, RegionStats>,
    windows: &HashMap<CohortKey, WindowState>,
    finalized: &HashMap<CohortKey, Instant>,
    histories: &HashMap<RankHistoryKey, RankHistory>,
    jobs: &HashMap<String, Instant>,
    resources: &ResourceCounters,
    iteration_gate: &IterationGate,
    device_gate: &DeviceDegradationGate,
    dingtalk: &DingTalkNotifier,
    transport: &TcpTransportCounters,
    ingest_queue_depth: usize,
    tracked_agent_sequences: usize,
    args: &Args,
) {
    let report = AnalyzerStatsReport {
        schema_version: 1,
        event: "straggler_analyzer_stats",
        regions: stats,
        state: AnalyzerStateReport {
            rss_kib: read_rss_kib(),
            pending_cohorts: windows.len(),
            max_pending_cohorts: args.resolved_max_pending_cohorts(),
            finalized_tombstones: finalized.len(),
            max_finalized_tombstones: args.resolved_max_finalized_tombstones(),
            rank_histories: histories.len(),
            max_rank_histories: args.resolved_max_rank_histories(),
            active_jobs: jobs.len(),
            max_active_jobs: args.max_active_jobs,
            iteration_states: iteration_gate.states.len(),
            max_iteration_states: args.max_iteration_states,
            device_windows: device_gate.windows.len(),
            device_rank_states: device_gate.ranks.len(),
        },
        resource_counters: resources,
        iteration_gate: &iteration_gate.stats,
        device_gate: &device_gate.stats,
        transport: transport.snapshot(ingest_queue_depth, tracked_agent_sequences),
        dingtalk: dingtalk.snapshot(),
    };
    if let Ok(line) = serde_json::to_string(&report) {
        eprintln!("{line}");
    }
}

fn observe_cohort(
    stats: &mut BTreeMap<String, RegionStats>,
    region: &str,
    received: usize,
    args: &Args,
) -> bool {
    let region_stats = stats.entry(region.to_string()).or_default();
    if received >= args.expected_per_cohort {
        region_stats.cohorts_complete += 1;
    } else if received >= args.min_samples {
        region_stats.cohorts_partial += 1;
    } else {
        region_stats.cohorts_insufficient += 1;
    }
    received >= args.min_samples
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct CohortKey {
    job_id: String,
    window_id: u64,
    pp_rank: i32,
    ep_rank: i32,
    region: String,
    model_layout_signature: String,
    iteration_id: i64,
    microbatch_id: i32,
    num_microbatches: i32,
    vp_stage: i32,
    call_index: i32,
}

impl From<&MetricRecord> for CohortKey {
    fn from(value: &MetricRecord) -> Self {
        Self {
            job_id: value.job_id.clone(),
            window_id: value.window_id,
            pp_rank: value.pp_rank,
            ep_rank: value.ep_rank,
            region: value.region.clone(),
            model_layout_signature: value.model_layout_signature.clone(),
            iteration_id: value.iteration_id,
            microbatch_id: value.microbatch_id,
            num_microbatches: value.num_microbatches,
            vp_stage: value.vp_stage,
            call_index: value.call_index,
        }
    }
}

struct WindowState {
    first_seen: Instant,
    records: HashMap<i64, MetricRecord>,
}

#[allow(clippy::too_many_arguments)]
fn insert_record(
    windows: &mut HashMap<CohortKey, WindowState>,
    finalized: &mut HashMap<CohortKey, Instant>,
    histories: &mut HashMap<RankHistoryKey, RankHistory>,
    jobs: &mut HashMap<String, Instant>,
    resources: &mut ResourceCounters,
    record: MetricRecord,
    now: Instant,
    args: &Args,
) -> bool {
    touch_job(
        jobs,
        windows,
        finalized,
        histories,
        resources,
        &record.job_id,
        now,
        args,
    );
    let resolved_args = args.for_record(Some(&record));
    let args = &resolved_args;
    let key = CohortKey::from(&record);
    if finalized.contains_key(&key) {
        resources.late_records_rejected += 1;
        return false;
    }
    if !windows.contains_key(&key) {
        ensure_pending_capacity(windows, finalized, resources, now, args);
        windows.insert(
            key.clone(),
            WindowState {
                first_seen: now,
                records: HashMap::new(),
            },
        );
    }
    let state = windows.get_mut(&key).expect("window exists");
    if !state.records.contains_key(&record.global_rank)
        && state.records.len() >= args.expected_per_cohort
    {
        resources.records_ignored_cohort_full += 1;
        return false;
    }
    state.records.insert(record.global_rank, record);
    true
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RankHistoryKey {
    job_id: String,
    hostname: String,
    global_rank: i64,
    region: String,
    context: HistoryContext,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct HistoryContext {
    provider: String,
    model_layout_signature: String,
    vp_stage: i32,
    call_index: i32,
    work_units_bucket: u8,
}

impl HistoryContext {
    fn from_record(record: &MetricRecord) -> Self {
        if !is_transfer_region(&record.region) && !is_temporal_baseline_region(&record.region) {
            return Self {
                provider: String::new(),
                model_layout_signature: String::new(),
                vp_stage: 0,
                call_index: 0,
                work_units_bucket: 0,
            };
        }
        Self {
            provider: record.provider.clone(),
            model_layout_signature: record.model_layout_signature.clone(),
            vp_stage: record.vp_stage,
            call_index: record.call_index,
            work_units_bucket: work_units_bucket(record.work_units),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TemporalAssessment {
    ready: bool,
    samples: usize,
    self_z: Option<f64>,
    peer_z: Option<f64>,
    dynamic_excess_threshold_ms: f64,
}

#[derive(Clone, Copy, Debug)]
struct HistoryDecision {
    bad_windows: usize,
    history_windows: usize,
    emit_episode: bool,
    suppressed_active_episode: bool,
    recovered_episode: bool,
}

struct RankHistory {
    last_window_id: Option<u64>,
    last_seen: Instant,
    decisions: VecDeque<bool>,
    log_values: VecDeque<f64>,
    log_peer_ratios: VecDeque<f64>,
    excess_values_ms: VecDeque<f64>,
    episode_active: bool,
    recovery_good_windows: usize,
    /// Consecutive self-history "bad" observations, independent of any
    /// peer/cohort comparison. Used to require a short streak (section 5.3)
    /// before a rank's own temporal degradation is treated as source/affected
    /// evidence, so a single noisy iteration cannot flip the role.
    self_bad_streak: usize,
}

impl RankHistory {
    fn new(now: Instant) -> Self {
        Self {
            last_window_id: None,
            last_seen: now,
            decisions: VecDeque::new(),
            log_values: VecDeque::new(),
            log_peer_ratios: VecDeque::new(),
            excess_values_ms: VecDeque::new(),
            episode_active: false,
            recovery_good_windows: 0,
            self_bad_streak: 0,
        }
    }

    fn prepare_window(&mut self, window_id: u64, now: Instant) {
        let reordered = self.last_window_id.is_some_and(|last| window_id <= last);
        if reordered {
            self.decisions.clear();
            self.log_values.clear();
            self.log_peer_ratios.clear();
            self.excess_values_ms.clear();
            self.episode_active = false;
            self.recovery_good_windows = 0;
            self.self_bad_streak = 0;
        }
        self.last_window_id = Some(window_id);
        self.last_seen = now;
    }

    /// Updates the self-only consecutive-bad streak and returns its new
    /// value. Unlike `observe_decision`, this never depends on peer/cohort
    /// ratio, so it stays meaningful even when `expected_per_cohort == 1`.
    fn observe_self_decision(&mut self, self_bad: bool) -> usize {
        self.self_bad_streak = if self_bad {
            self.self_bad_streak.saturating_add(1)
        } else {
            0
        };
        self.self_bad_streak
    }

    fn temporal_assessment(
        &self,
        log_value: f64,
        log_peer_ratio: f64,
        args: &Args,
    ) -> TemporalAssessment {
        let samples = self
            .log_values
            .len()
            .min(self.log_peer_ratios.len())
            .min(self.excess_values_ms.len());
        if samples < args.temporal_min_samples {
            return TemporalAssessment {
                ready: false,
                samples,
                self_z: None,
                peer_z: None,
                dynamic_excess_threshold_ms: args.transfer_min_excess_ms,
            };
        }

        let self_z = historical_robust_z(log_value, &self.log_values);
        let peer_z = historical_robust_z(log_peer_ratio, &self.log_peer_ratios);
        let excess_values: Vec<_> = self.excess_values_ms.iter().copied().collect();
        let (excess_median, excess_mad) = stats(&excess_values).unwrap_or((0.0, 0.0));
        let dynamic_excess_threshold_ms = args
            .transfer_min_excess_ms
            .max(excess_median + args.temporal_z_threshold * 1.4826 * excess_mad);
        TemporalAssessment {
            ready: true,
            samples,
            self_z: Some(self_z),
            peer_z: Some(peer_z),
            dynamic_excess_threshold_ms,
        }
    }

    fn record_temporal_baseline(
        &mut self,
        log_value: f64,
        log_peer_ratio: f64,
        excess_ms: f64,
        limit: usize,
    ) {
        self.log_values.push_back(log_value);
        self.log_peer_ratios.push_back(log_peer_ratio);
        self.excess_values_ms.push_back(excess_ms);
        while self.log_values.len() > limit.max(1) {
            self.log_values.pop_front();
            self.log_peer_ratios.pop_front();
            self.excess_values_ms.pop_front();
        }
    }

    fn observe_decision(&mut self, bad: bool, args: &Args) -> HistoryDecision {
        self.decisions.push_back(bad);
        while self.decisions.len() > args.history_windows.max(1) {
            self.decisions.pop_front();
        }
        let bad_windows = self
            .decisions
            .iter()
            .rev()
            .take_while(|value| **value)
            .count();
        let high_confidence = bad && bad_windows >= args.required_bad_windows.max(1);
        let mut recovered_episode = false;
        if self.episode_active {
            if bad {
                self.recovery_good_windows = 0;
            } else {
                self.recovery_good_windows += 1;
                if self.recovery_good_windows >= args.episode_recovery_windows {
                    self.episode_active = false;
                    self.recovery_good_windows = 0;
                    recovered_episode = true;
                }
            }
        }
        let emit_episode = high_confidence && !self.episode_active;
        let suppressed_active_episode = high_confidence && self.episode_active;
        if emit_episode {
            self.episode_active = true;
            self.recovery_good_windows = 0;
        }
        HistoryDecision {
            bad_windows,
            history_windows: self.decisions.len(),
            emit_episode,
            suppressed_active_episode,
            recovered_episode,
        }
    }
}

fn work_units_bucket(work_units: u64) -> u8 {
    if work_units == 0 {
        0
    } else {
        (u64::BITS - (work_units - 1).leading_zeros()) as u8
    }
}

fn historical_robust_z(current: f64, history: &VecDeque<f64>) -> f64 {
    const LOG_SCALE_FLOOR: f64 = 0.009_950_330_853_168_092; // ln(1.01)
    let values: Vec<_> = history.iter().copied().collect();
    let Some((median, mad)) = stats(&values) else {
        return 0.0;
    };
    (current - median) / (1.4826 * mad).max(LOG_SCALE_FLOOR)
}

fn low_watermark(limit: usize) -> usize {
    limit.saturating_mul(90) / 100
}

fn add_finalized(
    finalized: &mut HashMap<CohortKey, Instant>,
    resources: &mut ResourceCounters,
    key: CohortKey,
    now: Instant,
    args: &Args,
) {
    if !finalized.contains_key(&key) && finalized.len() >= args.resolved_max_finalized_tombstones()
    {
        let remove_count = finalized
            .len()
            .saturating_sub(low_watermark(args.resolved_max_finalized_tombstones()))
            .max(1);
        let mut ordered: Vec<_> = finalized
            .iter()
            .map(|(key, at)| (key.clone(), *at))
            .collect();
        ordered.sort_unstable_by_key(|(_, at)| *at);
        for (victim, _) in ordered.into_iter().take(remove_count) {
            if finalized.remove(&victim).is_some() {
                resources.finalized_evicted_capacity += 1;
            }
        }
    }
    finalized.insert(key, now);
}

fn ensure_pending_capacity(
    windows: &mut HashMap<CohortKey, WindowState>,
    finalized: &mut HashMap<CohortKey, Instant>,
    resources: &mut ResourceCounters,
    now: Instant,
    args: &Args,
) {
    if windows.len() < args.resolved_max_pending_cohorts() {
        return;
    }
    let remove_count = windows
        .len()
        .saturating_sub(low_watermark(args.resolved_max_pending_cohorts()))
        .max(1);
    let mut ordered: Vec<_> = windows
        .iter()
        .map(|(key, state)| (key.clone(), state.first_seen))
        .collect();
    ordered.sort_unstable_by_key(|(_, at)| *at);
    for (victim, _) in ordered.into_iter().take(remove_count) {
        if windows.remove(&victim).is_some() {
            resources.pending_evicted_capacity += 1;
            add_finalized(finalized, resources, victim, now, args);
        }
    }
}

fn ensure_history_capacity(
    histories: &mut HashMap<RankHistoryKey, RankHistory>,
    resources: &mut ResourceCounters,
    args: &Args,
) {
    if histories.len() < args.resolved_max_rank_histories() {
        return;
    }
    let remove_count = histories
        .len()
        .saturating_sub(low_watermark(args.resolved_max_rank_histories()))
        .max(1);
    let mut ordered: Vec<_> = histories
        .iter()
        .map(|(key, history)| (key.clone(), history.last_seen))
        .collect();
    ordered.sort_unstable_by_key(|(_, at)| *at);
    for (victim, _) in ordered.into_iter().take(remove_count) {
        if histories.remove(&victim).is_some() {
            resources.rank_histories_evicted_capacity += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn touch_job(
    jobs: &mut HashMap<String, Instant>,
    windows: &mut HashMap<CohortKey, WindowState>,
    finalized: &mut HashMap<CohortKey, Instant>,
    histories: &mut HashMap<RankHistoryKey, RankHistory>,
    resources: &mut ResourceCounters,
    job_id: &str,
    now: Instant,
    args: &Args,
) {
    if let Some(last_seen) = jobs.get_mut(job_id) {
        *last_seen = now;
        return;
    }
    if jobs.len() >= args.max_active_jobs {
        let remove_count = jobs
            .len()
            .saturating_sub(low_watermark(args.max_active_jobs))
            .max(1);
        let mut ordered: Vec<_> = jobs.iter().map(|(job, at)| (job.clone(), *at)).collect();
        ordered.sort_unstable_by_key(|(_, at)| *at);
        let victims: HashSet<_> = ordered
            .into_iter()
            .take(remove_count)
            .map(|(job, _)| job)
            .collect();
        for victim in &victims {
            if jobs.remove(victim).is_some() {
                resources.jobs_evicted_capacity += 1;
            }
        }
        windows.retain(|key, _| !victims.contains(&key.job_id));
        finalized.retain(|key, _| !victims.contains(&key.job_id));
        histories.retain(|key, _| !victims.contains(&key.job_id));
    }
    jobs.insert(job_id.to_string(), now);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() & 1 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn stats(values: &[f64]) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }
    let mut values = values.to_vec();
    let med = median(&mut values);
    let mut deviations: Vec<f64> = values.iter().map(|v| (v - med).abs()).collect();
    let mad = median(&mut deviations);
    Some((med, mad))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AnalysisMode {
    ElapsedMs,
    ElapsedMsPerWorkUnit,
}

impl AnalysisMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::ElapsedMs => "elapsed_ms",
            Self::ElapsedMsPerWorkUnit => "elapsed_ms_per_work_unit",
        }
    }

    fn value(self, record: &MetricRecord) -> f64 {
        match self {
            Self::ElapsedMs => record.elapsed_ms,
            Self::ElapsedMsPerWorkUnit => record.elapsed_ms / record.work_units as f64,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DetectionMethod {
    MedianMad,
    PairwiseRatio,
}

impl DetectionMethod {
    fn as_str(self) -> &'static str {
        match self {
            Self::MedianMad => "median_mad",
            Self::PairwiseRatio => "pairwise_ratio",
        }
    }

    fn robust_z_applied(self) -> bool {
        self == Self::MedianMad
    }
}

fn detection_method(args: &Args, cohort_received: usize) -> DetectionMethod {
    if args.expected_per_cohort == 2 && cohort_received == 2 {
        DetectionMethod::PairwiseRatio
    } else {
        DetectionMethod::MedianMad
    }
}

fn is_transfer_region(region: &str) -> bool {
    let region = region.to_ascii_lowercase();
    region.contains("d2h") || region.contains("h2d")
}

fn ratio_threshold_for_region(region: &str, args: &Args) -> f64 {
    if is_transfer_region(region) {
        args.transfer_ratio_threshold
    } else {
        args.ratio_threshold
    }
}

fn admit_record_for_analysis(
    observability: &mut BTreeMap<String, RegionStats>,
    record: &MetricRecord,
    args: &Args,
) -> bool {
    let region_stats = observability.entry(record.region.clone()).or_default();
    region_stats.records_received += 1;
    if is_transfer_region(&record.region) && record.work_units < args.transfer_min_bytes {
        region_stats.records_filtered_below_min_bytes += 1;
        return false;
    }
    true
}

fn prefers_work_unit_normalization(region: &str) -> bool {
    region.eq_ignore_ascii_case("local_expert_compute") || is_transfer_region(region)
}

fn analysis_mode(region: &str, records: &[MetricRecord]) -> AnalysisMode {
    if prefers_work_unit_normalization(region) && records.iter().all(|record| record.work_units > 0)
    {
        AnalysisMode::ElapsedMsPerWorkUnit
    } else {
        AnalysisMode::ElapsedMs
    }
}

fn alert_type(region: &str) -> String {
    let region = region.to_ascii_lowercase();
    if region.contains("d2h") {
        "d2h_slow_node".to_string()
    } else if region.contains("h2d") {
        "h2d_slow_node".to_string()
    } else {
        "compute_slow_node".to_string()
    }
}

fn attribution_scope(region: &str) -> &'static str {
    match region.to_ascii_lowercase().as_str() {
        "forward_callback_span" => "forward_path_ep_coupled",
        "loss_callback_span" => "downstream_sync_wait",
        "forward_device_span" | "iteration_device_span" => "synchronization_coupled",
        "optimizer_update_compute" => "auxiliary_synchronization_possible",
        "mlp_compute" | "local_expert_compute" | "attention_core_compute" => {
            "direct_compute_observation"
        }
        region if region.contains("d2h") || region.contains("h2d") => "direct_transfer_observation",
        _ => "region_observation",
    }
}

fn rank_peer(record: &MetricRecord) -> RankPeer {
    RankPeer {
        hostname: record.hostname.clone(),
        host_ip: record.host_ip.clone(),
        global_rank: record.global_rank,
        local_rank: record.local_rank,
        tp_rank: record.tp_rank,
        pp_rank: record.pp_rank,
        ep_rank: record.ep_rank,
        expert_dp_rank: record.expert_dp_rank,
        elapsed_ms: record.elapsed_ms,
        work_units: record.work_units,
    }
}

fn pairwise_peers(detection: DetectionMethod, records: &[MetricRecord]) -> HashMap<i64, RankPeer> {
    if detection != DetectionMethod::PairwiseRatio || records.len() != 2 {
        return HashMap::new();
    }
    HashMap::from([
        (records[0].global_rank, rank_peer(&records[1])),
        (records[1].global_rank, rank_peer(&records[0])),
    ])
}

#[allow(clippy::too_many_arguments)]
fn analyze_window(
    key: &CohortKey,
    state: WindowState,
    args: &Args,
    histories: &mut HashMap<RankHistoryKey, RankHistory>,
    observability: &mut BTreeMap<String, RegionStats>,
    resources: &mut ResourceCounters,
    iteration_gate: &mut IterationGate,
    device_gate: &mut DeviceDegradationGate,
    dingtalk: Option<&DingTalkNotifier>,
    now: Instant,
) {
    let records: Vec<MetricRecord> = state.records.into_values().collect();
    let cohort_received = records.len();
    let raw_values: Vec<f64> = records.iter().map(|record| record.elapsed_ms).collect();
    let Some((raw_med, _)) = stats(&raw_values) else {
        return;
    };
    let mode = analysis_mode(&key.region, &records);
    let values: Vec<f64> = records.iter().map(|record| mode.value(record)).collect();
    let Some((med, mad)) = stats(&values) else {
        return;
    };
    let detection = detection_method(args, cohort_received);
    let ratio_threshold = ratio_threshold_for_region(&key.region, args);
    let region_stats = observability.entry(key.region.clone()).or_default();
    match mode {
        AnalysisMode::ElapsedMsPerWorkUnit => region_stats.cohorts_analyzed_per_work_unit += 1,
        AnalysisMode::ElapsedMs => {
            region_stats.cohorts_analyzed_raw += 1;
            if prefers_work_unit_normalization(&key.region)
                && records.iter().any(|record| record.work_units == 0)
            {
                region_stats.cohorts_zero_work_units_fallback += 1;
            }
        }
    }
    let comparison_baseline = match detection {
        DetectionMethod::MedianMad => {
            region_stats.cohorts_analyzed_median_mad += 1;
            med
        }
        DetectionMethod::PairwiseRatio => {
            region_stats.cohorts_analyzed_pairwise_ratio += 1;
            values.iter().copied().min_by(f64::total_cmp).unwrap_or(0.0)
        }
    };
    if comparison_baseline <= 0.0 {
        region_stats.decisions_median_nonpositive += records.len() as u64;
        return;
    }
    let pair_peers = pairwise_peers(detection, &records);
    let epsilon = (med.abs() * 1e-9).max(f64::EPSILON);
    for record in records {
        let value = mode.value(&record);
        let ratio = value / comparison_baseline;
        let robust_z = (value - med) / (1.4826 * mad + epsilon);
        let ratio_bad = ratio >= ratio_threshold;
        let robust_z_applied = detection.robust_z_applied();
        let z_bad = !robust_z_applied || robust_z >= args.robust_z_threshold;
        let bad = ratio_bad && z_bad;
        let estimated_baseline_ms = match mode {
            AnalysisMode::ElapsedMs => comparison_baseline,
            AnalysisMode::ElapsedMsPerWorkUnit => comparison_baseline * record.work_units as f64,
        };
        let estimated_excess_ms = (record.elapsed_ms - estimated_baseline_ms).max(0.0);
        device_gate.observe(
            &record,
            DeviceRegionEvidence {
                region: record.region.clone(),
                elapsed_ms: record.elapsed_ms,
                cohort_median_ms: raw_med,
                ratio,
                robust_z,
                robust_z_applied,
                iteration_id: record.iteration_id,
                microbatch_id: record.microbatch_id,
                vp_stage: record.vp_stage,
                call_index: record.call_index,
            },
            now,
            resources,
            args,
        );
        let transfer = is_transfer_region(&record.region);
        let region_stats = observability.entry(record.region.clone()).or_default();
        if !ratio_bad {
            region_stats.decisions_ratio_below_threshold += 1;
        } else if !z_bad {
            region_stats.decisions_robust_z_below_threshold += 1;
        }
        let history_key = RankHistoryKey {
            job_id: record.job_id.clone(),
            hostname: record.hostname.clone(),
            global_rank: record.global_rank,
            region: record.region.clone(),
            context: HistoryContext::from_record(&record),
        };
        if !histories.contains_key(&history_key) {
            ensure_history_capacity(histories, resources, args);
            histories.insert(history_key.clone(), RankHistory::new(now));
        }
        let history = histories.get_mut(&history_key).expect("history exists");
        history.prepare_window(key.window_id, now);
        let log_value = value.ln();
        let log_peer_ratio = ratio.ln();
        let temporal_baseline_region = is_temporal_baseline_region(&record.region);
        let self_baseline_ms =
            if temporal_baseline_region && history.log_values.len() >= args.temporal_min_samples {
                let mut baseline: Vec<_> = history.log_values.iter().copied().collect();
                Some(median(&mut baseline).exp())
            } else {
                None
            };
        let self_baseline_ratio = self_baseline_ms.map(|baseline| value / baseline);
        let temporal = if transfer || temporal_baseline_region {
            history.temporal_assessment(log_value, log_peer_ratio, args)
        } else {
            TemporalAssessment {
                ready: true,
                samples: 0,
                self_z: None,
                peer_z: None,
                dynamic_excess_threshold_ms: 0.0,
            }
        };
        if record.region == "forward_callback_span"
            && iteration_gate_configured(
                record.expected_iteration_ms,
                record.iteration_overrun_ratio,
                record.iteration_warmup,
            )
        {
            if let Some(self_baseline_ms) = self_baseline_ms {
                iteration_gate.observe_topology_sample(
                    IterationKey {
                        job_id: record.job_id.clone(),
                        iteration_id: record.iteration_id,
                    },
                    TopologySpanObservation {
                        hostname: record.hostname.clone(),
                        host_ip: record.host_ip.clone(),
                        global_rank: record.global_rank,
                        pp_rank: record.pp_rank,
                        ep_rank: record.ep_rank,
                        elapsed_ms: record.elapsed_ms,
                        self_baseline_ms,
                    },
                    record.iteration_warmup.unwrap_or_default(),
                    now,
                    resources,
                    args,
                );
            }
        }
        let absolute_excess_bad =
            !transfer || estimated_excess_ms >= temporal.dynamic_excess_threshold_ms;
        let temporal_bad = !transfer
            || (temporal.ready
                && temporal
                    .self_z
                    .is_some_and(|z| z >= args.temporal_z_threshold)
                && temporal
                    .peer_z
                    .is_some_and(|z| z >= args.temporal_z_threshold));
        let signal_bad = bad && absolute_excess_bad && temporal_bad;
        let self_bad = temporal_baseline_region
            && temporal.ready
            && temporal
                .self_z
                .is_some_and(|z| z >= args.temporal_z_threshold)
            && self_baseline_ratio.is_some_and(|r| r >= args.device_corroborating_ratio_threshold);
        let self_streak = history.observe_self_decision(self_bad);
        let self_high_confidence = self_bad && self_streak >= args.required_bad_windows.max(1);
        if bad && transfer {
            if !absolute_excess_bad {
                region_stats.decisions_transfer_excess_below_threshold += 1;
            } else if !temporal.ready {
                region_stats.decisions_temporal_baseline_warming += 1;
            } else if !temporal_bad {
                region_stats.decisions_temporal_z_below_threshold += 1;
            }
        }
        let decision = history.observe_decision(signal_bad, args);
        if (transfer && (!temporal.ready || !signal_bad))
            || (temporal_baseline_region
                && !signal_bad
                && self_baseline_ratio
                    .is_none_or(|ratio| ratio < args.device_corroborating_ratio_threshold))
        {
            history.record_temporal_baseline(
                log_value,
                log_peer_ratio,
                estimated_excess_ms,
                args.temporal_baseline_windows,
            );
        }
        if decision.recovered_episode {
            region_stats.alert_episodes_recovered += 1;
        }
        if decision.suppressed_active_episode {
            region_stats.alerts_suppressed_active_episode += 1;
        }
        let high_confidence =
            signal_bad && decision.bad_windows >= args.required_bad_windows.max(1);
        let iteration_gated = iteration_gate_configured(
            record.expected_iteration_ms,
            record.iteration_overrun_ratio,
            record.iteration_warmup,
        );
        if iteration_gated {
            iteration_gate.observe_candidate(
                IterationKey {
                    job_id: record.job_id.clone(),
                    iteration_id: record.iteration_id,
                },
                IterationCandidate {
                    hostname: record.hostname.clone(),
                    host_ip: record.host_ip.clone(),
                    global_rank: record.global_rank,
                    local_rank: record.local_rank,
                    pp_rank: record.pp_rank,
                    ep_rank: record.ep_rank,
                    expert_dp_rank: record.expert_dp_rank,
                    attribution_role: "affected_rank",
                    attribution_scope: attribution_scope(&record.region),
                    pair_peer: pair_peers.get(&record.global_rank).cloned(),
                    region: record.region.clone(),
                    window_id: key.window_id,
                    elapsed_ms: record.elapsed_ms,
                    work_units: record.work_units,
                    analysis_mode: mode.as_str().to_string(),
                    detection_method: detection.as_str().to_string(),
                    comparison_baseline,
                    ratio,
                    robust_z,
                    estimated_excess_ms,
                    dynamic_excess_threshold_ms: temporal.dynamic_excess_threshold_ms,
                    temporal_self_z: temporal.self_z,
                    temporal_peer_z: temporal.peer_z,
                    temporal_samples: temporal.samples,
                    bad_windows: decision.bad_windows,
                    high_confidence,
                    episode_start: decision.emit_episode,
                    projected_iteration_excess_ms: 0.0,
                    explanation_ratio: 0.0,
                    impact_confidence: false,
                    causal_confidence: false,
                    self_baseline_ratio,
                    source_evidence_regions: Vec::new(),
                    microbatch_id: record.microbatch_id,
                    num_microbatches: record.num_microbatches,
                    vp_stage: record.vp_stage,
                    call_index: record.call_index,
                    self_bad,
                    self_streak,
                    self_high_confidence,
                    cohort_received,
                    role_tags: Vec::new(),
                    primary_role: "affected_rank",
                },
                record.iteration_warmup.unwrap_or_default(),
                now,
                resources,
                args,
            );
        }
        if decision.emit_episode {
            region_stats.alerts_emitted += 1;
            let alert = NodeAlert {
                schema_version: 1,
                job_id: record.job_id.clone(),
                hostname: record.hostname.clone(),
                host_ip: record.host_ip.clone(),
                alert_type: alert_type(&record.region),
                region: record.region.clone(),
                global_rank: record.global_rank,
                local_rank: record.local_rank,
                tp_rank: record.tp_rank,
                pp_rank: record.pp_rank,
                ep_rank: record.ep_rank,
                expert_dp_rank: record.expert_dp_rank,
                attribution_role: "affected_rank".to_string(),
                attribution_scope: attribution_scope(&record.region).to_string(),
                pair_peer: pair_peers.get(&record.global_rank).cloned(),
                window_id: key.window_id,
                elapsed_ms: record.elapsed_ms,
                work_units: record.work_units,
                analysis_mode: mode.as_str().to_string(),
                detection_method: detection.as_str().to_string(),
                robust_z_applied,
                comparison_baseline,
                normalized_ms_per_work_unit: (mode == AnalysisMode::ElapsedMsPerWorkUnit)
                    .then_some(value),
                cohort_median_normalized_ms_per_work_unit: (mode
                    == AnalysisMode::ElapsedMsPerWorkUnit)
                    .then_some(med),
                cohort_median_ms: raw_med,
                ratio,
                robust_z,
                estimated_excess_ms,
                dynamic_excess_threshold_ms: temporal.dynamic_excess_threshold_ms,
                temporal_self_z: temporal.self_z,
                temporal_peer_z: temporal.peer_z,
                temporal_samples: temporal.samples,
                bad_windows: decision.bad_windows,
                history_windows: decision.history_windows,
                cohort_received,
                cohort_expected: args.expected_per_cohort,
                iteration_id: record.iteration_id,
                microbatch_id: record.microbatch_id,
                num_microbatches: record.num_microbatches,
                vp_stage: record.vp_stage,
                call_index: record.call_index,
                expected_iteration_ms: record.expected_iteration_ms,
                iteration_overrun_ratio: record.iteration_overrun_ratio,
                iteration_warmup: record.iteration_warmup,
            };
            if let Ok(line) = serde_json::to_string(&alert) {
                println!("{line}");
            }
            if iteration_gated {
                iteration_gate.stats.candidate_alerts_gated += 1;
            } else if !is_device_compute_region(&alert.region) {
                let Some(dingtalk) = dingtalk else { continue };
                dingtalk.enqueue(&alert);
                iteration_gate.stats.candidate_alerts_legacy_notified += 1;
            }
        } else if signal_bad && !high_confidence {
            region_stats.decisions_streak_below_required += 1;
        }
    }
}

struct IncomingBatch {
    peer: SocketAddr,
    batch: MetricBatch,
    processed: oneshot::Sender<()>,
}

struct AgentSequenceState {
    highest_processed: u64,
    last_seen: Instant,
}

async fn handle_framed_connection<S>(
    mut stream: S,
    peer: SocketAddr,
    ingest_tx: mpsc::Sender<IncomingBatch>,
    counters: Arc<TcpTransportCounters>,
    max_frame_bytes: usize,
    _permit: tokio::sync::OwnedSemaphorePermit,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    counters.connections_active.fetch_add(1, Ordering::Relaxed);
    loop {
        let length = match stream.read_u32().await {
            Ok(length) => length as usize,
            Err(error) => {
                if error.kind() != std::io::ErrorKind::UnexpectedEof {
                    counters.frame_read_errors.fetch_add(1, Ordering::Relaxed);
                }
                break;
            }
        };
        if length == 0 || length > max_frame_bytes {
            counters.oversized_frames.fetch_add(1, Ordering::Relaxed);
            break;
        }

        let mut payload = vec![0_u8; length];
        if stream.read_exact(&mut payload).await.is_err() {
            counters.frame_read_errors.fetch_add(1, Ordering::Relaxed);
            break;
        }
        let Ok(batch) = serde_json::from_slice::<MetricBatch>(&payload) else {
            counters.invalid_frames.fetch_add(1, Ordering::Relaxed);
            break;
        };
        if batch.schema_version != 1
            || batch.agent_instance_id.is_empty()
            || batch.agent_instance_id.len() > 512
            || batch.batch_seq == 0
            || batch.agent_hostname.is_empty()
            || batch.records.is_empty()
        {
            counters.invalid_frames.fetch_add(1, Ordering::Relaxed);
            break;
        }

        let ack = BatchAck {
            schema_version: 1,
            agent_instance_id: batch.agent_instance_id.clone(),
            batch_seq: batch.batch_seq,
        };
        let (processed_tx, processed_rx) = oneshot::channel();
        counters.batches_received.fetch_add(1, Ordering::Relaxed);
        if ingest_tx
            .send(IncomingBatch {
                peer,
                batch,
                processed: processed_tx,
            })
            .await
            .is_err()
        {
            break;
        }
        if processed_rx.await.is_err() {
            break;
        }

        let Ok(ack_payload) = serde_json::to_vec(&ack) else {
            break;
        };
        let Ok(ack_length) = u32::try_from(ack_payload.len()) else {
            break;
        };
        if stream.write_u32(ack_length).await.is_err()
            || stream.write_all(&ack_payload).await.is_err()
            || stream.flush().await.is_err()
        {
            counters.ack_write_failures.fetch_add(1, Ordering::Relaxed);
            break;
        }
        counters.acks_sent.fetch_add(1, Ordering::Relaxed);
    }

    counters.connections_active.fetch_sub(1, Ordering::Relaxed);
    counters.connections_closed.fetch_add(1, Ordering::Relaxed);
}

async fn handle_tcp_connection(
    stream: TcpStream,
    peer: SocketAddr,
    ingest_tx: mpsc::Sender<IncomingBatch>,
    counters: Arc<TcpTransportCounters>,
    max_frame_bytes: usize,
    permit: tokio::sync::OwnedSemaphorePermit,
) {
    let _ = stream.set_nodelay(true);
    handle_framed_connection(stream, peer, ingest_tx, counters, max_frame_bytes, permit).await;
}

async fn tcp_accept_loop(
    listener: TcpListener,
    ingest_tx: mpsc::Sender<IncomingBatch>,
    counters: Arc<TcpTransportCounters>,
    max_frame_bytes: usize,
    max_connections: usize,
) {
    let permits = Arc::new(Semaphore::new(max_connections));
    loop {
        let Ok((stream, peer)) = listener.accept().await else {
            continue;
        };
        let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
            counters
                .connections_rejected
                .fetch_add(1, Ordering::Relaxed);
            drop(stream);
            continue;
        };
        counters
            .connections_accepted
            .fetch_add(1, Ordering::Relaxed);
        tokio::spawn(handle_tcp_connection(
            stream,
            peer,
            ingest_tx.clone(),
            Arc::clone(&counters),
            max_frame_bytes,
            permit,
        ));
    }
}
#[tokio::main]
async fn main() -> Result<()> {
    let mut args = Args::parse();
    args.validate()?;
    let dingtalk = DingTalkNotifier::from_env()?;
    let suppressed_log = match args.suppressed_anomaly_log.clone() {
        Some(path) => RotatingJsonl::open(
            path,
            args.suppressed_anomaly_max_bytes,
            args.suppressed_anomaly_retained_files,
        )?,
        None => RotatingJsonl::default(),
    };
    let suppressed_log_path = suppressed_log
        .path()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "disabled".to_string());
    let listener = TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("bind analyzer TCP {}", args.bind))?;
    let (ingest_tx, mut ingest_rx) = mpsc::channel(args.ingest_queue_capacity);
    let transport = Arc::new(TcpTransportCounters::default());
    let accept_task = tokio::spawn(tcp_accept_loop(
        listener,
        ingest_tx,
        Arc::clone(&transport),
        args.max_frame_bytes,
        args.max_tcp_connections,
    ));
    let mut topology_diagnostics = TopologyDiagnostics::default();
    let mut agent_sequences: HashMap<String, AgentSequenceState> = HashMap::new();
    let mut windows: HashMap<CohortKey, WindowState> = HashMap::new();
    let mut finalized: HashMap<CohortKey, Instant> = HashMap::new();
    let mut histories: HashMap<RankHistoryKey, RankHistory> = HashMap::new();
    let mut jobs: HashMap<String, Instant> = HashMap::new();
    let mut observability: BTreeMap<String, RegionStats> = BTreeMap::new();
    let mut resources = ResourceCounters::default();
    let mut iteration_gate = IterationGate {
        suppressed_log,
        ..IterationGate::default()
    };
    let mut auto_debug = args
        .auto_debug_records
        .then(|| AutoDebugController::new(args.auto_debug_buffer_bytes));
    let mut device_gate = DeviceDegradationGate::default();
    let mut ticker = time::interval(Duration::from_millis(200));
    ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let mut stats_ticker = time::interval(Duration::from_millis(args.stats_interval_ms));
    stats_ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let mut gc_ticker = time::interval(Duration::from_millis(args.state_gc_interval_ms));
    gc_ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let timeout = Duration::from_millis(args.window_timeout_ms);

    let debug_records_mode = if args.debug_records {
        "always"
    } else if args.auto_debug_records {
        "auto"
    } else {
        "off"
    };
    let propagation_dot_dir_path = args
        .propagation_dot_dir
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "disabled".to_string());
    eprintln!(
        "straggler-analyzer bind={} pending_limit={} finalized_limit={} history_limit={} job_limit={} iteration_state_limit={} window_timeout_ms={} finalized_ttl_ms={} history_ttl_ms={} job_idle_ttl_ms={} iteration_state_ttl_ms={} iteration_correlation_wait_ms={} required_slow_iterations={} iteration_top_k={} iteration_forward_top_k={} iteration_auxiliary_top_k={} ratio_threshold={} device_corroborating_ratio_threshold={} transfer_ratio_threshold={} robust_z_threshold={} history_windows={} required_bad_windows={} transfer_min_bytes={} transfer_min_excess_ms={} temporal_baseline_windows={} temporal_min_samples={} temporal_z_threshold={} episode_recovery_windows={} min_explanation_ratio={} debug_records_mode={} auto_debug_buffer_bytes={} auto_debug_recovery_iterations={} auto_debug_post_alert_iterations={} dingtalk_enabled={} suppressed_anomaly_log={} suppressed_anomaly_max_bytes={} suppressed_anomaly_retained_files={} suppressed_anomaly_max_candidates_per_iteration={} propagation_enabled={} propagation_window_iterations={} propagation_min_source_iterations={} propagation_min_supporting_iterations={} propagation_recovering_iterations={} propagation_hide_iterations={} propagation_draining_timeout_iterations={} propagation_dot_dir={}",
        args.bind, args.resolved_max_pending_cohorts(), args.resolved_max_finalized_tombstones(),
        args.resolved_max_rank_histories(), args.max_active_jobs, args.max_iteration_states, args.window_timeout_ms,
        args.finalized_ttl().as_millis(), args.rank_history_ttl_ms, args.job_idle_ttl_ms,
        args.iteration_state_ttl_ms, args.iteration_correlation_wait_ms,
        args.required_slow_iterations, args.iteration_top_k, args.iteration_forward_top_k,
        args.iteration_auxiliary_top_k,
        args.ratio_threshold,
        args.device_corroborating_ratio_threshold,
        args.transfer_ratio_threshold, args.robust_z_threshold,
        args.history_windows, args.required_bad_windows, args.transfer_min_bytes,
        args.transfer_min_excess_ms, args.temporal_baseline_windows, args.temporal_min_samples,
        args.temporal_z_threshold, args.episode_recovery_windows, args.min_explanation_ratio,
        debug_records_mode, args.auto_debug_buffer_bytes,
        args.auto_debug_recovery_iterations, args.auto_debug_post_alert_iterations,
        dingtalk.enabled(), suppressed_log_path,
        args.suppressed_anomaly_max_bytes, args.suppressed_anomaly_retained_files,
        args.suppressed_anomaly_max_candidates_per_iteration,
        args.propagation_enabled, args.propagation_window_iterations,
        args.propagation_min_source_iterations, args.propagation_min_supporting_iterations,
        args.propagation_recovering_iterations, args.propagation_hide_iterations,
        args.propagation_draining_timeout_iterations, propagation_dot_dir_path,
    );

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = stats_ticker.tick() => emit_analyzer_stats(
                &observability, &windows, &finalized, &histories, &jobs, &resources,
                &iteration_gate, &device_gate, &dingtalk, &transport,
                args.ingest_queue_capacity.saturating_sub(ingest_rx.capacity()),
                agent_sequences.len(), &args
            ),
            _ = gc_ticker.tick() => {
                let now = Instant::now();
                let expired_jobs: HashSet<_> = jobs.iter()
                    .filter(|(_, at)| now.saturating_duration_since(**at) >= Duration::from_millis(args.job_idle_ttl_ms))
                    .map(|(job, _)| job.clone()).collect();
                for job in &expired_jobs {
                    if jobs.remove(job).is_some() { resources.jobs_expired += 1; }
                }
                windows.retain(|key, _| !expired_jobs.contains(&key.job_id));
                finalized.retain(|key, _| !expired_jobs.contains(&key.job_id));
                histories.retain(|key, _| !expired_jobs.contains(&key.job_id));
                topology_diagnostics.observations.retain(|job, _| !expired_jobs.contains(job));
                iteration_gate.remove_jobs(&expired_jobs);
                device_gate.remove_jobs(&expired_jobs);
                if let Some(controller) = auto_debug.as_mut() {
                    controller.remove_jobs(&expired_jobs);
                }

                let before = finalized.len();
                finalized.retain(|_, at| now.saturating_duration_since(*at) < args.finalized_ttl());
                resources.finalized_expired += before.saturating_sub(finalized.len()) as u64;
                let before = histories.len();
                histories.retain(|_, history| {
                    now.saturating_duration_since(history.last_seen) < Duration::from_millis(args.rank_history_ttl_ms)
                });
                resources.rank_histories_expired += before.saturating_sub(histories.len()) as u64;
                windows.shrink_to(windows.len().saturating_mul(2).max(16));
                finalized.shrink_to(finalized.len().saturating_mul(2).max(16));
                histories.shrink_to(histories.len().saturating_mul(2).max(16));
                jobs.shrink_to(jobs.len().saturating_mul(2).max(16));
                agent_sequences.retain(|_, state| {
                    now.saturating_duration_since(state.last_seen)
                        < Duration::from_millis(args.agent_sequence_ttl_ms)
                });
                agent_sequences.shrink_to(agent_sequences.len().saturating_mul(2).max(16));
                iteration_gate.gc(now, &mut resources, &args);
                device_gate.gc(now, &mut resources, &args);
            }
            _ = ticker.tick() => {
                let now = Instant::now();
                let mut ready: Vec<CohortKey> = windows.iter()
                    .filter(|(_, state)| {
                        state.records.len() >= args.for_record(state.records.values().next()).expected_per_cohort
                            || now.saturating_duration_since(state.first_seen) >= timeout
                    })
                    .map(|(key, _)| key.clone()).collect();
                ready.sort_by_key(|key| key.window_id);
                for key in ready {
                    if let Some(state) = windows.remove(&key) {
                        let args = args.for_record(state.records.values().next());
                        add_finalized(&mut finalized, &mut resources, key.clone(), now, &args);
                        if observe_cohort(&mut observability, &key.region, state.records.len(), &args) {
                            analyze_window(
                                &key, state, &args, &mut histories, &mut observability,
                                &mut resources, &mut iteration_gate, &mut device_gate,
                                Some(&dingtalk), now,
                            );
                        }
                    }
                }
                iteration_gate.flush_due(now, &dingtalk, &args);
                for alert in device_gate.flush_due(now, &mut resources, &args) {
                    if let Ok(line) = serde_json::to_string(&alert) { println!("{line}"); }
                }
            }
            incoming = ingest_rx.recv() => {
                let Some(IncomingBatch { peer, batch, processed }) = incoming else {
                    break;
                };
                let instance_id = batch.agent_instance_id.clone();
                let batch_seq = batch.batch_seq;
                let now = Instant::now();
                if agent_sequences
                    .get(&instance_id)
                    .is_some_and(|state| batch_seq <= state.highest_processed)
                {
                    transport.duplicate_batches.fetch_add(1, Ordering::Relaxed);
                    if let Some(state) = agent_sequences.get_mut(&instance_id) {
                        state.last_seen = now;
                    }
                    let _ = processed.send(());
                    continue;
                }

                let previous = agent_sequences
                    .get(&instance_id)
                    .map_or(0, |state| state.highest_processed);
                if batch_seq > previous.saturating_add(1) {
                    transport
                        .sequence_gaps
                        .fetch_add(batch_seq - previous - 1, Ordering::Relaxed);
                }

                let MetricBatch {
                    agent_hostname,
                    sent_at_ns,
                    mut records,
                    ..
                } = batch;
                let source_ip = peer.ip().to_string();
                stamp_source_ip(&mut records, &source_ip);
                for record in records.into_iter().filter(MetricRecord::is_valid) {
                    args.observe_topology(&record);
                    if let Some(report) = topology_diagnostics.observe(&record, &args) {
                        println!("{report}");
                    }
                    transport.records_processed.fetch_add(1, Ordering::Relaxed);
                    if args.debug_records {
                        if let Ok(line) = raw_metric_debug_line(&agent_hostname, sent_at_ns, &record) {
                            println!("{line}");
                        }
                    } else if let Some(controller) = auto_debug.as_mut() {
                        if let Some(line) =
                            controller.observe_record(&agent_hostname, sent_at_ns, &record)
                        {
                            println!("{line}");
                        }
                    }
                    let now = Instant::now();
                    if dingtalk.charts_enabled() {
                        iteration_gate.charts.observe(&record, now);
                    }
                    if record.is_iteration_timing() {
                        let job_id = record.job_id.clone();
                        let iteration_id = record.iteration_id;
                        touch_job(
                            &mut jobs, &mut windows, &mut finalized, &mut histories,
                            &mut resources, &record.job_id, now, &args,
                        );
                        let observation =
                            iteration_gate.observe_timing(record, now, &mut resources, &args);
                        if let (
                            Some(controller),
                            TimingObservation::Observed { slow },
                        ) = (auto_debug.as_mut(), observation)
                        {
                            for line in controller.observe_timing(
                                &job_id,
                                iteration_id,
                                slow,
                                args.required_slow_iterations,
                                args.auto_debug_recovery_iterations,
                                args.auto_debug_post_alert_iterations,
                            ) {
                                println!("{line}");
                            }
                        }
                    } else {
                        if !admit_record_for_analysis(&mut observability, &record, &args) {
                            continue;
                        }
                        insert_record(
                            &mut windows, &mut finalized, &mut histories, &mut jobs,
                            &mut resources, record, now, &args,
                        );
                    }
                }
                if !agent_sequences.contains_key(&instance_id)
                    && agent_sequences.len() >= args.max_agent_sequences
                {
                    if let Some(oldest) = agent_sequences
                        .iter()
                        .min_by_key(|(_, state)| state.last_seen)
                        .map(|(key, _)| key.clone())
                    {
                        agent_sequences.remove(&oldest);
                        transport
                            .agent_sequence_evictions
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                agent_sequences.insert(
                    instance_id,
                    AgentSequenceState {
                        highest_processed: batch_seq,
                        last_seen: Instant::now(),
                    },
                );
                transport.batches_processed.fetch_add(1, Ordering::Relaxed);
                let _ = processed.send(());
            }
        }
    }
    emit_analyzer_stats(
        &observability,
        &windows,
        &finalized,
        &histories,
        &jobs,
        &resources,
        &iteration_gate,
        &device_gate,
        &dingtalk,
        &transport,
        args.ingest_queue_capacity
            .saturating_sub(ingest_rx.capacity()),
        agent_sequences.len(),
        &args,
    );
    accept_task.abort();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_diagnostics_logs_first_change_and_invalid_without_per_metric_spam() {
        let mut config = args();
        config.runtime_cohorts = true;
        config.max_active_jobs = 1;
        let mut diagnostics = TopologyDiagnostics::default();
        let mut record = metric(1.0);
        let missing = diagnostics.observe(&record, &config).unwrap();
        assert_eq!(missing["status"], "missing");
        assert_eq!(missing["source"], "startup_fallback");
        assert!(diagnostics.observe(&record, &config).is_none());
        record.tp_rank = 1;
        record.runtime_topology = Some(straggler_protocol::RuntimeTopology {
            world_size: 64,
            tp: Some(2),
            cp: Some(1),
            pp: 4,
            ep: 8,
        });
        config.observe_topology(&record);
        let applied = diagnostics.observe(&record, &config).unwrap();
        assert_eq!(applied["status"], "applied");
        assert_eq!(applied["changed"], true);
        assert_eq!(applied["runtime_topology"]["tp"], 2);
        assert_eq!(applied["tp_rank"], 1);
        assert_eq!(applied["expected_per_cohort"], 2);
        assert_eq!(
            applied["max_pending_cohorts"],
            config.resolved_max_pending_cohorts()
        );
        record.tp_rank = 0; // A different rank with the same topology is not a topology change.
        assert!(diagnostics.observe(&record, &config).is_none());
        record.runtime_topology.as_mut().unwrap().tp = Some(0);
        let invalid = diagnostics.observe(&record, &config).unwrap();
        assert_eq!(invalid["status"], "invalid");
        assert_eq!(invalid["cohort_mode"], "configured");
        record.job_id = "second-job".into();
        diagnostics.observe(&record, &config).unwrap();
        assert_eq!(diagnostics.observations.len(), 1);
    }

    #[test]
    fn runtime_topology_resolves_each_job_and_preserves_explicit_limits() {
        let mut config = args();
        config.runtime_cohorts = true;
        config.max_pending_cohorts = 77;
        let mut record = metric(1.0);
        record.runtime_topology = Some(straggler_protocol::RuntimeTopology {
            world_size: 64,
            tp: Some(2),
            cp: Some(1),
            pp: 4,
            ep: 8,
        });
        config.observe_topology(&record);
        let resolved = config.for_record(Some(&record));
        assert_eq!(resolved.expected_per_cohort, 2);
        assert_eq!(resolved.min_samples, 2);
        assert_eq!(config.resolved_max_pending_cohorts(), 77);
        assert!(config.topology_world_size >= 64);
        assert!(config.topology_pp >= 4);
        assert!(config.topology_ep >= 8);
        record.runtime_topology.as_mut().unwrap().world_size = 128;
        assert_eq!(config.for_record(Some(&record)).expected_per_cohort, 4);
        assert_eq!(
            config.for_record(None).expected_per_cohort,
            config.expected_per_cohort
        );
        config.runtime_cohorts = false;
        assert_eq!(
            config.for_record(Some(&record)).expected_per_cohort,
            config.expected_per_cohort
        );
        config.runtime_cohorts = true;
        record.runtime_topology.as_mut().unwrap().pp = 0;
        assert_eq!(
            config.for_record(Some(&record)).expected_per_cohort,
            config.expected_per_cohort
        );
    }

    fn metric(value: f64) -> MetricRecord {
        MetricRecord {
            tp_rank: -1,
            runtime_topology: None,
            schema_version: 1,
            job_id: "job".into(),
            window_id: 1,
            timestamp_ns: 1,
            hostname: "node".into(),
            host_ip: String::new(),
            global_rank: 1,
            local_rank: 1,
            pp_rank: 1,
            ep_rank: 1,
            expert_dp_rank: 1,
            model_layout_signature: "layout".into(),
            region: "mlp_compute".into(),
            elapsed_ms: value,
            work_units: 10,
            provider: "musa".into(),
            iteration_id: 5,
            microbatch_id: 2,
            num_microbatches: 8,
            vp_stage: 0,
            call_index: 3,
            expected_iteration_ms: None,
            iteration_overrun_ratio: None,
            iteration_warmup: None,
        }
    }

    fn expert_records(samples: &[(f64, u64)]) -> HashMap<i64, MetricRecord> {
        samples
            .iter()
            .enumerate()
            .map(|(rank, (elapsed_ms, work_units))| {
                let mut record = metric(*elapsed_ms);
                record.global_rank = rank as i64;
                record.local_rank = rank as i32;
                record.region = "local_expert_compute".into();
                record.work_units = *work_units;
                (record.global_rank, record)
            })
            .collect()
    }

    fn analyze_h2d_pair(
        window_id: u64,
        call_index: i32,
        elapsed_ms: [f64; 2],
        args: &Args,
        histories: &mut HashMap<RankHistoryKey, RankHistory>,
        observability: &mut BTreeMap<String, RegionStats>,
    ) {
        let records: HashMap<i64, MetricRecord> = elapsed_ms
            .into_iter()
            .enumerate()
            .map(|(rank, elapsed_ms)| {
                let mut record = metric(elapsed_ms);
                record.window_id = window_id;
                record.iteration_id = window_id as i64;
                record.global_rank = rank as i64;
                record.local_rank = rank as i32;
                record.expert_dp_rank = rank as i32;
                record.region = "batch_h2d".into();
                record.work_units = 32_768;
                record.call_index = call_index;
                (record.global_rank, record)
            })
            .collect();
        let key = CohortKey::from(records.values().next().unwrap());
        let now = Instant::now() + Duration::from_millis(window_id);
        analyze_window(
            &key,
            WindowState {
                first_seen: now,
                records,
            },
            args,
            histories,
            observability,
            &mut ResourceCounters::default(),
            &mut IterationGate::default(),
            &mut DeviceDegradationGate::default(),
            None,
            now,
        );
    }

    fn args() -> Args {
        Args {
            bind: "127.0.0.1:0".parse().unwrap(),
            max_frame_bytes: 1_048_576,
            ingest_queue_capacity: 4_096,
            max_tcp_connections: 4_096,
            agent_sequence_ttl_ms: 3_600_000,
            max_agent_sequences: 100_000,
            expected_per_cohort: 4,
            runtime_cohorts: false,
            min_samples: 4,
            window_timeout_ms: 5_000,
            ratio_threshold: 1.10,
            device_corroborating_ratio_threshold: 1.05,
            transfer_ratio_threshold: 2.0,
            robust_z_threshold: 5.0,
            history_windows: 5,
            required_bad_windows: 1,
            transfer_min_excess_ms: 0.10,
            transfer_min_bytes: DEFAULT_TRANSFER_MIN_BYTES,
            temporal_baseline_windows: 32,
            temporal_min_samples: 8,
            temporal_z_threshold: 5.0,
            episode_recovery_windows: 3,
            min_explanation_ratio: 0.05,
            stats_interval_ms: 5_000,
            debug_records: false,
            auto_debug_records: false,
            auto_debug_buffer_bytes: 64 * 1024 * 1024,
            auto_debug_recovery_iterations: 3,
            auto_debug_post_alert_iterations: 3,
            max_pending_cohorts: 50_000,
            max_finalized_tombstones: 250_000,
            max_rank_histories: 50_000,
            topology_world_size: 32,
            topology_pp: 2,
            topology_ep: 8,
            capacity_region_slots: 32,
            capacity_concurrent_windows: 8,
            capacity_window_ms: 1_000,
            max_active_jobs: 10_000,
            finalized_ttl_ms: 60_000,
            rank_history_ttl_ms: 1_800_000,
            job_idle_ttl_ms: 3_600_000,
            state_gc_interval_ms: 1_000,
            max_iteration_states: 50_000,
            iteration_state_ttl_ms: 300_000,
            iteration_correlation_wait_ms: 5_000,
            required_slow_iterations: 1,
            iteration_top_k: 3,
            iteration_forward_top_k: 12,
            iteration_auxiliary_top_k: 3,
            iteration_candidate_capacity: 256,
            suppressed_anomaly_log: None,
            suppressed_anomaly_max_bytes: 64 * 1024 * 1024,
            suppressed_anomaly_retained_files: 5,
            suppressed_anomaly_max_candidates_per_iteration: 64,
            propagation_enabled: false,
            propagation_window_iterations: 10,
            propagation_min_source_iterations: 3,
            propagation_min_supporting_iterations: 3,
            propagation_red_ratio: 0.80,
            propagation_orange_ratio: 0.50,
            max_propagation_ranks_per_job: 20_000,
            max_propagation_edges_per_job: 200_000,
            propagation_recovering_iterations: 3,
            propagation_hide_iterations: 5,
            propagation_draining_timeout_iterations: 5,
            propagation_dot_dir: None,
        }
    }

    fn iteration_record(iteration_id: i64, actual_ms: f64) -> MetricRecord {
        let mut record = metric(actual_ms);
        record.window_id = iteration_id as u64;
        record.iteration_id = iteration_id;
        record.global_rank = 0;
        record.local_rank = 0;
        record.region = "iteration_wall_time".into();
        record.provider = "host_wall_clock".into();
        record.work_units = 0;
        record.expected_iteration_ms = Some(26_000.0);
        record.iteration_overrun_ratio = Some(0.8);
        record.iteration_warmup = Some(5);
        record
    }

    fn tcp_test_batch(instance_id: &str, batch_seq: u64) -> MetricBatch {
        MetricBatch {
            schema_version: 1,
            agent_instance_id: instance_id.to_string(),
            batch_seq,
            agent_hostname: format!("node-{instance_id}"),
            sent_at_ns: 1,
            records: vec![metric(1.0)],
        }
    }

    async fn write_test_batch<S>(stream: &mut S, batch: &MetricBatch)
    where
        S: tokio::io::AsyncWrite + Unpin,
    {
        let payload = serde_json::to_vec(batch).unwrap();
        stream.write_u32(payload.len() as u32).await.unwrap();
        stream.write_all(&payload).await.unwrap();
        stream.flush().await.unwrap();
    }

    async fn read_test_ack<S>(stream: &mut S) -> BatchAck
    where
        S: tokio::io::AsyncRead + Unpin,
    {
        let length = stream.read_u32().await.unwrap() as usize;
        let mut payload = vec![0_u8; length];
        stream.read_exact(&mut payload).await.unwrap();
        serde_json::from_slice(&payload).unwrap()
    }

    async fn try_test_batch_round_trip(
        address: SocketAddr,
        batch: &MetricBatch,
    ) -> Option<BatchAck> {
        let mut stream = TcpStream::connect(address).await.ok()?;
        let result = async {
            let payload = serde_json::to_vec(batch).ok()?;
            stream.write_u32(payload.len() as u32).await.ok()?;
            stream.write_all(&payload).await.ok()?;
            stream.flush().await.ok()?;

            let length = stream.read_u32().await.ok()? as usize;
            if length > 65_536 {
                return None;
            }
            let mut payload = vec![0_u8; length];
            stream.read_exact(&mut payload).await.ok()?;
            serde_json::from_slice(&payload).ok()
        }
        .await;
        let _ = stream.shutdown().await;
        result
    }

    fn spawn_duplex_connection(
        ingest_tx: mpsc::Sender<IncomingBatch>,
        counters: Arc<TcpTransportCounters>,
        max_frame_bytes: usize,
    ) -> (tokio::io::DuplexStream, tokio::task::JoinHandle<()>) {
        let (client, server_stream) = tokio::io::duplex(max_frame_bytes * 2);
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let task = tokio::spawn(handle_framed_connection(
            server_stream,
            "127.0.0.1:12345".parse().unwrap(),
            ingest_tx,
            counters,
            max_frame_bytes,
            permit,
        ));
        (client, task)
    }

    async fn wait_for_counter(counter: &AtomicU64, expected: u64) {
        time::timeout(Duration::from_secs(10), async {
            while counter.load(Ordering::Relaxed) < expected {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
    #[tokio::test]
    async fn tcp_batch_is_acked_only_after_processing() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let permit = Arc::new(Semaphore::new(1)).acquire_owned().await.unwrap();
        let server_counters = Arc::clone(&counters);
        let server = tokio::spawn(async move {
            let (stream, peer) = listener.accept().await.unwrap();
            handle_tcp_connection(stream, peer, ingest_tx, server_counters, 65_536, permit).await;
        });

        let mut client = TcpStream::connect(address).await.unwrap();
        let batch = MetricBatch {
            schema_version: 1,
            agent_instance_id: "agent-test".into(),
            batch_seq: 7,
            agent_hostname: "node-test".into(),
            sent_at_ns: 1,
            records: vec![metric(1.0)],
        };
        let payload = serde_json::to_vec(&batch).unwrap();
        client.write_u32(payload.len() as u32).await.unwrap();
        client.write_all(&payload).await.unwrap();
        client.flush().await.unwrap();

        let incoming = ingest_rx.recv().await.unwrap();
        assert_eq!(incoming.batch.batch_seq, 7);
        assert!(time::timeout(Duration::from_millis(20), client.read_u32())
            .await
            .is_err());

        incoming.processed.send(()).unwrap();
        let ack_length = client.read_u32().await.unwrap() as usize;
        let mut ack_payload = vec![0_u8; ack_length];
        client.read_exact(&mut ack_payload).await.unwrap();
        let ack: BatchAck = serde_json::from_slice(&ack_payload).unwrap();
        assert_eq!(ack.agent_instance_id, "agent-test");
        assert_eq!(ack.batch_seq, 7);

        drop(client);
        server.await.unwrap();
        assert_eq!(counters.batches_received.load(Ordering::Relaxed), 1);
        assert_eq!(counters.acks_sent.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn disconnect_after_send_before_processing_is_fail_safe() {
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let (mut client, server) =
            spawn_duplex_connection(ingest_tx, Arc::clone(&counters), 65_536);

        write_test_batch(&mut client, &tcp_test_batch("before-processing", 1)).await;
        drop(client);

        let incoming = ingest_rx.recv().await.unwrap();
        assert_eq!(incoming.batch.agent_instance_id, "before-processing");
        incoming.processed.send(()).unwrap();
        server.await.unwrap();

        assert_eq!(counters.batches_received.load(Ordering::Relaxed), 1);
        assert_eq!(counters.acks_sent.load(Ordering::Relaxed), 0);
        assert_eq!(counters.ack_write_failures.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn disconnect_after_processing_before_ack_is_fail_safe() {
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let (mut client, server) =
            spawn_duplex_connection(ingest_tx, Arc::clone(&counters), 65_536);

        write_test_batch(&mut client, &tcp_test_batch("before-ack", 2)).await;
        let incoming = ingest_rx.recv().await.unwrap();
        assert_eq!(incoming.batch.batch_seq, 2);

        drop(client);
        incoming.processed.send(()).unwrap();
        server.await.unwrap();

        assert_eq!(counters.batches_received.load(Ordering::Relaxed), 1);
        assert_eq!(counters.acks_sent.load(Ordering::Relaxed), 0);
        assert_eq!(counters.ack_write_failures.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn ack_received_then_disconnect_completes_cleanly() {
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let (mut client, server) =
            spawn_duplex_connection(ingest_tx, Arc::clone(&counters), 65_536);

        write_test_batch(&mut client, &tcp_test_batch("after-ack", 3)).await;
        let incoming = ingest_rx.recv().await.unwrap();
        incoming.processed.send(()).unwrap();

        let ack = read_test_ack(&mut client).await;
        assert_eq!(ack.agent_instance_id, "after-ack");
        assert_eq!(ack.batch_seq, 3);
        drop(client);
        server.await.unwrap();

        assert_eq!(counters.acks_sent.load(Ordering::Relaxed), 1);
        assert_eq!(counters.ack_write_failures.load(Ordering::Relaxed), 0);
        assert_eq!(counters.connections_active.load(Ordering::Relaxed), 0);
        assert_eq!(counters.connections_closed.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn half_frame_is_rejected_without_ingest() {
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let (mut client, server) =
            spawn_duplex_connection(ingest_tx, Arc::clone(&counters), 65_536);

        client.write_u32(100).await.unwrap();
        client.write_all(b"{").await.unwrap();
        drop(client);
        server.await.unwrap();

        assert!(ingest_rx.try_recv().is_err());
        assert_eq!(counters.frame_read_errors.load(Ordering::Relaxed), 1);
        assert_eq!(counters.batches_received.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn oversized_frame_is_rejected_before_allocation() {
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let (mut client, server) = spawn_duplex_connection(ingest_tx, Arc::clone(&counters), 256);

        client.write_u32(257).await.unwrap();
        client.flush().await.unwrap();
        server.await.unwrap();

        assert!(ingest_rx.try_recv().is_err());
        assert_eq!(counters.oversized_frames.load(Ordering::Relaxed), 1);
        assert_eq!(counters.batches_received.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn full_ingest_queue_backpressures_instead_of_dropping() {
        let (ingest_tx, mut ingest_rx) = mpsc::channel(1);
        let counters = Arc::new(TcpTransportCounters::default());
        let (mut client_one, server_one) =
            spawn_duplex_connection(ingest_tx.clone(), Arc::clone(&counters), 65_536);
        let (mut client_two, server_two) =
            spawn_duplex_connection(ingest_tx, Arc::clone(&counters), 65_536);

        write_test_batch(&mut client_one, &tcp_test_batch("queue-one", 1)).await;
        wait_for_counter(&counters.batches_received, 1).await;
        write_test_batch(&mut client_two, &tcp_test_batch("queue-two", 1)).await;
        wait_for_counter(&counters.batches_received, 2).await;
        tokio::task::yield_now().await;

        assert_eq!(ingest_rx.len(), 1);
        let first = ingest_rx.recv().await.unwrap();
        let second = time::timeout(Duration::from_secs(1), ingest_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let mut instances = [
            first.batch.agent_instance_id.clone(),
            second.batch.agent_instance_id.clone(),
        ];
        instances.sort();
        assert_eq!(instances, ["queue-one", "queue-two"]);

        first.processed.send(()).unwrap();
        second.processed.send(()).unwrap();
        assert_eq!(read_test_ack(&mut client_one).await.batch_seq, 1);
        assert_eq!(read_test_ack(&mut client_two).await.batch_seq, 1);
        drop(client_one);
        drop(client_two);
        server_one.await.unwrap();
        server_two.await.unwrap();

        assert_eq!(counters.batches_received.load(Ordering::Relaxed), 2);
        assert_eq!(counters.acks_sent.load(Ordering::Relaxed), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn thousand_agents_can_reconnect_concurrently() {
        time::timeout(Duration::from_secs(30), async {
            const AGENTS: usize = 1_000;
            const FRAME_LIMIT: usize = 65_536;
            const TEST_STREAM_CAPACITY: usize = 4_096;
            let (ingest_tx, mut ingest_rx) = mpsc::channel(AGENTS);
            let counters = Arc::new(TcpTransportCounters::default());

            let mut disconnected_servers = Vec::with_capacity(AGENTS);
            for agent in 0..AGENTS {
                let (client, server_stream) = tokio::io::duplex(TEST_STREAM_CAPACITY);
                let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
                counters
                    .connections_accepted
                    .fetch_add(1, Ordering::Relaxed);
                disconnected_servers.push(tokio::spawn(handle_framed_connection(
                    server_stream,
                    format!("127.0.0.1:{}", 10_000 + agent).parse().unwrap(),
                    ingest_tx.clone(),
                    Arc::clone(&counters),
                    FRAME_LIMIT,
                    permit,
                )));
                drop(client);
            }
            for task in disconnected_servers {
                task.await.unwrap();
            }

            let processor = tokio::spawn(async move {
                for _ in 0..AGENTS {
                    let incoming = ingest_rx.recv().await.unwrap();
                    incoming.processed.send(()).unwrap();
                }
            });
            let mut reconnected_clients = Vec::with_capacity(AGENTS);
            let mut reconnected_servers = Vec::with_capacity(AGENTS);
            for agent in 0..AGENTS {
                let (mut client, server_stream) = tokio::io::duplex(TEST_STREAM_CAPACITY);
                let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
                counters
                    .connections_accepted
                    .fetch_add(1, Ordering::Relaxed);
                reconnected_servers.push(tokio::spawn(handle_framed_connection(
                    server_stream,
                    format!("127.0.0.1:{}", 20_000 + agent).parse().unwrap(),
                    ingest_tx.clone(),
                    Arc::clone(&counters),
                    FRAME_LIMIT,
                    permit,
                )));
                reconnected_clients.push(tokio::spawn(async move {
                    let instance_id = format!("reconnected-{agent}");
                    write_test_batch(&mut client, &tcp_test_batch(&instance_id, 1)).await;
                    let ack = read_test_ack(&mut client).await;
                    assert_eq!(ack.agent_instance_id, instance_id);
                    assert_eq!(ack.batch_seq, 1);
                }));
            }
            drop(ingest_tx);
            for task in reconnected_clients {
                task.await.unwrap();
            }
            processor.await.unwrap();
            for task in reconnected_servers {
                task.await.unwrap();
            }

            assert_eq!(
                counters.connections_accepted.load(Ordering::Relaxed),
                (AGENTS * 2) as u64
            );
            assert_eq!(
                counters.connections_closed.load(Ordering::Relaxed),
                (AGENTS * 2) as u64
            );
            assert_eq!(counters.connections_active.load(Ordering::Relaxed), 0);
            assert_eq!(
                counters.batches_received.load(Ordering::Relaxed),
                AGENTS as u64
            );
            assert_eq!(counters.acks_sent.load(Ordering::Relaxed), AGENTS as u64);
            assert_eq!(counters.invalid_frames.load(Ordering::Relaxed), 0);
            assert_eq!(counters.frame_read_errors.load(Ordering::Relaxed), 0);
        })
        .await
        .unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "scale test requires a soft nofile limit of at least 4096"]
    async fn thousand_real_tcp_connections_can_reconnect_concurrently() {
        time::timeout(Duration::from_secs(60), async {
            const AGENTS: usize = 1_000;
            const FRAME_LIMIT: usize = 65_536;
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (ingest_tx, mut ingest_rx) = mpsc::channel(AGENTS);
            let counters = Arc::new(TcpTransportCounters::default());
            let permits = Arc::new(Semaphore::new(4_096));

            let server_counters = Arc::clone(&counters);
            let server = tokio::spawn(async move {
                loop {
                    let (stream, peer) = match listener.accept().await {
                        Ok(connection) => connection,
                        Err(_) => break,
                    };
                    let permit = Arc::clone(&permits).acquire_owned().await.unwrap();
                    server_counters
                        .connections_accepted
                        .fetch_add(1, Ordering::Relaxed);
                    tokio::spawn(handle_tcp_connection(
                        stream,
                        peer,
                        ingest_tx.clone(),
                        Arc::clone(&server_counters),
                        FRAME_LIMIT,
                        permit,
                    ));
                }
            });

            let processor = tokio::spawn(async move {
                while let Some(incoming) = ingest_rx.recv().await {
                    let _ = incoming.processed.send(());
                }
            });

            let mut initial_connections = Vec::with_capacity(AGENTS);
            for _ in 0..AGENTS {
                initial_connections.push(tokio::spawn(async move {
                    drop(TcpStream::connect(address).await.unwrap());
                }));
            }
            for connection in initial_connections {
                connection.await.unwrap();
            }
            wait_for_counter(&counters.connections_accepted, AGENTS as u64).await;
            wait_for_counter(&counters.connections_closed, AGENTS as u64).await;

            let mut reconnected_agents = Vec::with_capacity(AGENTS);
            for agent in 0..AGENTS {
                reconnected_agents.push(tokio::spawn(async move {
                    let instance_id = format!("real-reconnected-{agent}");
                    let batch = tcp_test_batch(&instance_id, 1);
                    for attempt in 0..50 {
                        if let Some(ack) = try_test_batch_round_trip(address, &batch).await {
                            if ack.agent_instance_id == instance_id && ack.batch_seq == 1 {
                                return attempt;
                            }
                        }
                        time::sleep(Duration::from_millis(1)).await;
                    }
                    panic!("agent {agent} did not receive a valid ACK after 50 attempts");
                }));
            }
            let mut retry_count = 0_usize;
            for agent in reconnected_agents {
                retry_count += agent.await.unwrap();
            }

            wait_for_counter(&counters.acks_sent, AGENTS as u64).await;
            tokio::task::yield_now().await;
            server.abort();
            processor.abort();

            let accepted = counters.connections_accepted.load(Ordering::Relaxed);
            let closed = counters.connections_closed.load(Ordering::Relaxed);
            let active = counters.connections_active.load(Ordering::Relaxed);
            assert!(accepted >= (AGENTS * 2) as u64);
            assert!(closed >= (AGENTS * 2) as u64);
            assert_eq!(accepted - closed, active);
            assert!(counters.batches_received.load(Ordering::Relaxed) >= AGENTS as u64);
            assert!(counters.acks_sent.load(Ordering::Relaxed) >= AGENTS as u64);
            eprintln!(
                "1,000-agent reconnect storm completed with {retry_count} retries and {active} connections awaiting peer-close detection"
            );
        })
        .await
        .unwrap();
    }

    #[test]
    fn automatic_capacity_defaults_scale_for_ten_thousand_ranks() {
        let mut args = args();
        args.max_pending_cohorts = 0;
        args.max_finalized_tombstones = 0;
        args.max_rank_histories = 0;
        args.topology_world_size = 10_000;
        args.topology_pp = 2;
        args.topology_ep = 8;
        args.capacity_region_slots = 32;
        args.capacity_concurrent_windows = 8;
        args.capacity_window_ms = 1_000;
        args.finalized_ttl_ms = 60_000;

        assert_eq!(args.resolved_max_pending_cohorts(), 8_192);
        assert_eq!(args.resolved_max_finalized_tombstones(), 61_440);
        assert_eq!(args.resolved_max_rank_histories(), 320_000);

        args.topology_world_size = 32;
        assert_eq!(args.resolved_max_rank_histories(), 200_000);
        args.topology_world_size = 100_000;
        assert_eq!(args.resolved_max_rank_histories(), 500_000);
    }

    /// Phase 1 PP/EP topology group preparation (design section 7.1/7.2):
    /// groups must key by `pp_rank` (PP lanes) and `(pp_rank, ep_rank)` (EP
    /// virtual group nodes) and list exactly the distinct global ranks
    /// observed at each coordinate, with no propagation edges derived.
    #[test]
    fn topology_groups_key_by_pp_rank_and_pp_ep_rank_pair() {
        let observation = |global_rank: i64, pp_rank: i32, ep_rank: i32| TopologySpanObservation {
            hostname: format!("host-{global_rank}"),
            host_ip: String::new(),
            global_rank,
            pp_rank,
            ep_rank,
            elapsed_ms: 10.0,
            self_baseline_ms: 10.0,
        };
        let observations = vec![
            observation(8, 1, 0),
            observation(9, 1, 1),
            observation(10, 1, 0),
            observation(26, 3, 0),
        ];
        let groups = build_topology_groups(observations.iter());
        assert_eq!(groups.pp_group_ranks[&1], vec![8, 9, 10]);
        assert_eq!(groups.pp_group_ranks[&3], vec![26]);
        assert_eq!(groups.ep_group_ranks[&(1, 0)], vec![8, 10]);
        assert_eq!(groups.ep_group_ranks[&(1, 1)], vec![9]);
        assert_eq!(groups.ep_group_ranks[&(3, 0)], vec![26]);
    }

    /// Capacity/TTL evaluation for `world_size=10000` (design section 7.1/7.2
    /// prep): grouping a full 10000-rank topology must stay cheap (groups are
    /// bounded by `world_size` entries, never by iteration count) and must
    /// only reflect ranks reachable through the already TTL/capacity bounded
    /// `IterationGate::states`, so no separate unbounded cache is needed.
    #[test]
    fn topology_groups_for_job_scale_to_ten_thousand_ranks_without_separate_cache() {
        let pp = 4;
        let ep = 8;
        let world_size = 10_000usize;
        let mut gate = IterationGate::default();
        let now = Instant::now();
        let mut args = args();
        args.max_iteration_states = world_size; // avoid eviction during setup
        let mut resources = ResourceCounters::default();
        for global_rank in 0..world_size as i64 {
            let pp_rank = (global_rank / (world_size as i64 / pp as i64)) as i32;
            let ep_rank = (global_rank % ep as i64) as i32;
            let key = IterationKey {
                job_id: "job".into(),
                iteration_id: global_rank,
            };
            let state = gate.state_mut(key, now, &mut resources, &args);
            state.topology_observations.push(TopologySpanObservation {
                hostname: format!("host-{global_rank}"),
                host_ip: String::new(),
                global_rank,
                pp_rank,
                ep_rank,
                elapsed_ms: 10.0,
                self_baseline_ms: 10.0,
            });
        }
        let groups = gate.topology_groups_for_job("job");
        assert_eq!(groups.pp_group_ranks.len(), pp);
        assert_eq!(groups.ep_group_ranks.len(), pp * ep);
        let total_pp_ranks: usize = groups.pp_group_ranks.values().map(Vec::len).sum();
        let total_ep_ranks: usize = groups.ep_group_ranks.values().map(Vec::len).sum();
        assert_eq!(total_pp_ranks, world_size);
        assert_eq!(total_ep_ranks, world_size);
        // A job with no retained states contributes no groups: grouping is
        // derived, not cached, so it cannot outlive evicted iteration state.
        assert!(gate
            .topology_groups_for_job("other-job")
            .pp_group_ranks
            .is_empty());
    }

    #[test]
    fn transfer_threshold_defaults_are_production_values() {
        let args = Args::try_parse_from(["straggler-analyzer"]).unwrap();

        assert_eq!(args.transfer_min_bytes, 16_777_216);
        assert_eq!(args.transfer_ratio_threshold, 2.0);
        assert_eq!(args.required_slow_iterations, 5);
        assert!(args.validate().is_ok());
    }

    #[test]
    fn automatic_warmup_metadata_enables_iteration_gate_without_expected_time() {
        assert!(iteration_gate_configured(None, Some(0.3), Some(5)));
        assert!(iteration_gate_configured(Some(7_000.0), Some(0.3), Some(5)));
        assert!(!iteration_gate_configured(None, None, None));
    }

    #[test]
    fn transfer_ratio_threshold_must_be_finite_and_greater_than_one() {
        for threshold in [1.0, 0.5, f64::INFINITY, f64::NAN] {
            let mut args = args();
            args.transfer_ratio_threshold = threshold;
            assert!(args.validate().is_err());
        }
    }

    #[test]
    fn required_slow_iterations_must_be_positive() {
        let mut args = args();
        args.required_slow_iterations = 0;

        assert!(args.validate().is_err());
    }

    #[test]
    fn transfer_size_filter_is_inclusive_and_does_not_filter_compute() {
        let args = args();
        let mut observability = BTreeMap::new();

        let mut small_h2d = metric(1.0);
        small_h2d.region = "batch_h2d".into();
        small_h2d.work_units = DEFAULT_TRANSFER_MIN_BYTES - 1;
        assert!(!admit_record_for_analysis(
            &mut observability,
            &small_h2d,
            &args
        ));

        let mut boundary_h2d = small_h2d.clone();
        boundary_h2d.work_units = DEFAULT_TRANSFER_MIN_BYTES;
        assert!(admit_record_for_analysis(
            &mut observability,
            &boundary_h2d,
            &args
        ));

        let mut small_d2h = metric(1.0);
        small_d2h.region = "expert_metadata_d2h".into();
        small_d2h.work_units = 32_768;
        assert!(!admit_record_for_analysis(
            &mut observability,
            &small_d2h,
            &args
        ));

        let mut small_compute = metric(1.0);
        small_compute.work_units = 1;
        assert!(admit_record_for_analysis(
            &mut observability,
            &small_compute,
            &args
        ));

        assert_eq!(observability["batch_h2d"].records_received, 2);
        assert_eq!(
            observability["batch_h2d"].records_filtered_below_min_bytes,
            1
        );
        assert_eq!(observability["expert_metadata_d2h"].records_received, 1);
        assert_eq!(
            observability["expert_metadata_d2h"].records_filtered_below_min_bytes,
            1
        );
        assert_eq!(observability["mlp_compute"].records_received, 1);
        assert_eq!(
            observability["mlp_compute"].records_filtered_below_min_bytes,
            0
        );
    }

    #[test]
    fn transfer_and_compute_regions_use_separate_ratio_thresholds() {
        let args = args();

        assert_eq!(ratio_threshold_for_region("batch_h2d", &args), 2.0);
        assert_eq!(ratio_threshold_for_region("offload_d2h", &args), 2.0);
        assert_eq!(ratio_threshold_for_region("mlp_compute", &args), 1.10);
    }

    #[test]
    fn debug_records_modes_are_off_always_or_auto() {
        let defaults = Args::try_parse_from(["straggler-analyzer"]).unwrap();
        assert!(!defaults.debug_records);
        assert!(!defaults.auto_debug_records);

        let always = Args::try_parse_from(["straggler-analyzer", "--debug-records"]).unwrap();
        assert!(always.debug_records);
        assert!(!always.auto_debug_records);

        let auto = Args::try_parse_from(["straggler-analyzer", "--auto-debug-records"]).unwrap();
        assert!(!auto.debug_records);
        assert!(auto.auto_debug_records);

        assert!(Args::try_parse_from([
            "straggler-analyzer",
            "--debug-records",
            "--auto-debug-records",
        ])
        .is_err());
    }

    #[test]
    fn raw_metric_debug_json_preserves_batch_and_rank_fields() {
        let record = metric(12.5);
        let line = raw_metric_debug_line("agent-node", 99, &record).unwrap();
        let value: serde_json::Value = serde_json::from_str(&line).unwrap();

        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["event"], "straggler_raw_metric");
        assert_eq!(value["agent_hostname"], "agent-node");
        assert_eq!(value["batch_sent_at_ns"], 99);
        assert_eq!(value["record"]["global_rank"], 1);
        assert_eq!(value["record"]["region"], "mlp_compute");
        assert_eq!(value["record"]["elapsed_ms"], 12.5);
        assert_eq!(value["record"]["work_units"], 10);
    }

    #[test]
    fn auto_debug_replays_only_the_slow_jobs_buffer_then_streams_it() {
        let mut controller = AutoDebugController::new(1024 * 1024);
        let mut alpha = metric(10.0);
        alpha.job_id = "alpha".into();
        alpha.iteration_id = 41;
        let mut beta = metric(11.0);
        beta.job_id = "beta".into();
        beta.iteration_id = 41;
        assert!(controller.observe_record("agent-a", 1, &alpha).is_none());
        assert!(controller.observe_record("agent-b", 2, &beta).is_none());

        let mut timing = iteration_record(41, 48_000.0);
        timing.job_id = "alpha".into();
        assert!(controller.observe_record("agent-a", 3, &timing).is_none());
        let output = controller.observe_timing("alpha", 41, true, 5, 3, 3);

        assert_eq!(output.len(), 3);
        let started: serde_json::Value = serde_json::from_str(&output[0]).unwrap();
        assert_eq!(started["event"], "straggler_auto_debug_started");
        assert_eq!(started["job_id"], "alpha");
        assert_eq!(started["buffered_records_emitted"], 2);
        for line in &output[1..] {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(value["event"], "straggler_raw_metric");
            assert_eq!(value["record"]["job_id"], "alpha");
        }
        assert_eq!(controller.buffer.len(), 1);
        assert_eq!(controller.buffer.front().unwrap().job_id, "beta");

        let streamed = controller
            .observe_record("agent-a", 4, &alpha)
            .expect("active job streams raw records");
        let streamed: serde_json::Value = serde_json::from_str(&streamed).unwrap();
        assert_eq!(streamed["record"]["job_id"], "alpha");
    }

    #[test]
    fn auto_debug_stops_after_three_clean_iterations() {
        let mut controller = AutoDebugController::new(1024 * 1024);
        controller.observe_timing("job", 10, true, 5, 3, 3);
        assert!(controller.active.contains_key("job"));

        assert!(controller
            .observe_timing("job", 11, false, 5, 3, 3)
            .is_empty());
        assert!(controller
            .observe_timing("job", 12, false, 5, 3, 3)
            .is_empty());
        let stopped = controller.observe_timing("job", 13, false, 5, 3, 3);

        assert_eq!(stopped.len(), 1);
        let stopped: serde_json::Value = serde_json::from_str(&stopped[0]).unwrap();
        assert_eq!(stopped["event"], "straggler_auto_debug_stopped");
        assert_eq!(stopped["reason"], "recovered");
        assert!(!controller.active.contains_key("job"));
    }

    #[test]
    fn auto_debug_keeps_entire_long_fault_and_stops_after_recovery() {
        let mut controller = AutoDebugController::new(1024 * 1024);
        controller.observe_timing("job", 10, true, 5, 3, 3);
        for iteration_id in 11..=50 {
            assert!(controller
                .observe_timing("job", iteration_id, true, 5, 3, 3)
                .is_empty());
            let mut record = metric(10.0);
            record.iteration_id = iteration_id;
            assert!(controller.observe_record("agent", 1, &record).is_some());
            assert!(controller.buffer.is_empty());
        }
        for iteration_id in 51..=52 {
            assert!(controller
                .observe_timing("job", iteration_id, false, 5, 3, 3)
                .is_empty());
        }
        let stopped = controller.observe_timing("job", 53, false, 5, 3, 3);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&stopped[0]).unwrap()["reason"],
            "recovered"
        );
        assert!(!controller.active.contains_key("job"));
        assert_eq!(controller.observe_timing("job", 54, true, 5, 3, 3).len(), 1);
    }

    #[test]
    fn auto_debug_buffer_is_bounded_and_reports_evictions() {
        let mut first = metric(10.0);
        first.job_id = "job".into();
        first.iteration_id = 1;
        let first_line = raw_metric_debug_line("agent", 1, &first).unwrap();
        let capacity = AutoDebugController::retained_bytes(&first.job_id, &first_line);
        let mut controller = AutoDebugController::new(capacity);
        assert!(controller.observe_record("agent", 1, &first).is_none());

        let mut second = first.clone();
        second.iteration_id = 2;
        let dropped = controller
            .observe_record("agent", 2, &second)
            .expect("first eviction emits an aggregate event");
        let dropped: serde_json::Value = serde_json::from_str(&dropped).unwrap();
        assert_eq!(dropped["event"], "straggler_auto_debug_records_dropped");
        assert_eq!(controller.buffer.len(), 1);
        assert_eq!(controller.buffer_records_dropped, 1);
        assert!(controller.buffer_bytes <= capacity);

        let output = controller.observe_timing("job", 2, true, 5, 3, 3);
        let started: serde_json::Value = serde_json::from_str(&output[0]).unwrap();
        assert_eq!(started["buffered_records_emitted"], 1);
        assert_eq!(started["buffer_records_dropped_total"], 1);
    }

    #[test]
    fn source_ip_is_authoritative_for_every_record_in_batch() {
        let mut records = vec![metric(10.0), metric(11.0)];
        records[0].host_ip = "spoofed".into();
        stamp_source_ip(&mut records, "10.24.3.18");

        assert!(records.iter().all(|record| record.host_ip == "10.24.3.18"));
    }

    #[test]
    fn regions_expose_attribution_limits() {
        assert_eq!(
            attribution_scope("forward_callback_span"),
            "forward_path_ep_coupled"
        );
        assert_eq!(
            attribution_scope("loss_callback_span"),
            "downstream_sync_wait"
        );
        for region in ["forward_callback_span", "loss_callback_span"] {
            assert!(!is_primary_compute_region(region));
            assert!(!is_device_compute_region(region));
        }
        assert_eq!(
            attribution_scope("mlp_compute"),
            "direct_compute_observation"
        );
        assert_eq!(
            attribution_scope("batch_h2d"),
            "direct_transfer_observation"
        );
        assert_eq!(
            attribution_scope("forward_device_span"),
            "synchronization_coupled"
        );
        assert_eq!(
            attribution_scope("optimizer_update_compute"),
            "auxiliary_synchronization_possible"
        );
    }

    #[test]
    fn pairwise_detection_exposes_the_other_rank_and_ip() {
        let mut left = metric(10.0);
        left.global_rank = 18;
        left.hostname = "node-a".into();
        left.host_ip = "10.0.0.18".into();
        let mut right = metric(20.0);
        right.global_rank = 26;
        right.hostname = "node-b".into();
        right.host_ip = "10.0.0.26".into();

        let peers = pairwise_peers(DetectionMethod::PairwiseRatio, &[left, right]);
        assert_eq!(peers[&18].global_rank, 26);
        assert_eq!(peers[&18].host_ip, "10.0.0.26");
        assert_eq!(peers[&26].global_rank, 18);
        assert_eq!(peers[&26].host_ip, "10.0.0.18");
    }

    fn iteration_candidate(rank: i64, excess_ms: f64, high_confidence: bool) -> IterationCandidate {
        IterationCandidate {
            hostname: format!("node-{rank}"),
            host_ip: format!("10.0.0.{rank}"),
            global_rank: rank,
            local_rank: rank as i32,
            pp_rank: 0,
            ep_rank: 0,
            expert_dp_rank: rank as i32,
            attribution_role: "affected_rank",
            attribution_scope: "direct_compute_observation",
            pair_peer: None,
            region: "mlp_compute".into(),
            window_id: 7,
            elapsed_ms: 12.0 + excess_ms,
            work_units: 1024,
            analysis_mode: "elapsed_ms".into(),
            detection_method: "median_mad".into(),
            comparison_baseline: 12.0,
            ratio: (12.0 + excess_ms) / 12.0,
            robust_z: 8.0,
            estimated_excess_ms: excess_ms,
            dynamic_excess_threshold_ms: 0.1,
            temporal_self_z: Some(8.0),
            temporal_peer_z: Some(8.0),
            temporal_samples: 16,
            bad_windows: usize::from(high_confidence) * 3,
            high_confidence,
            episode_start: high_confidence,
            projected_iteration_excess_ms: 0.0,
            explanation_ratio: 0.0,
            impact_confidence: false,
            causal_confidence: false,
            self_baseline_ratio: None,
            source_evidence_regions: Vec::new(),
            microbatch_id: 1,
            num_microbatches: 4,
            vp_stage: 0,
            call_index: 2,
            self_bad: false,
            self_streak: 0,
            self_high_confidence: false,
            cohort_received: 2,
            role_tags: Vec::new(),
            primary_role: "affected_rank",
        }
    }

    /// world_size=10000 capacity evaluation (design section 19,
    /// plan 3.4/4): `iteration_candidate_capacity` only bounds candidates
    /// that already passed `observe_candidate`'s bad-signal gate, so a
    /// correlated blast radius larger than the configured capacity must
    /// truncate observably (via `iteration_candidates_evicted_capacity`)
    /// rather than silently vanish, and must keep the strongest
    /// (`self_high_confidence`/`high_confidence`) evidence over weaker
    /// marginal candidates.
    #[test]
    fn iteration_candidate_capacity_truncation_is_observable_and_keeps_strongest_evidence() {
        let mut args = args();
        args.iteration_candidate_capacity = 64;
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        let now = Instant::now();
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 1,
        };
        let total_candidates = 200usize;
        let strong_count = 10usize;
        for rank in 0..total_candidates as i64 {
            let mut candidate = iteration_candidate(rank, 5.0, false);
            if (rank as usize) < strong_count {
                // Single-rank-cohort-style strong self evidence: weak ratio,
                // but must still be retained over the many weak/marginal
                // high_confidence candidates below.
                candidate.ratio = 1.0;
                candidate.self_bad = true;
                candidate.self_high_confidence = true;
            }
            gate.observe_candidate(key.clone(), candidate, 0, now, &mut resources, &args);
        }
        let retained = &gate.states[&key].candidates;
        assert_eq!(retained.len(), args.iteration_candidate_capacity);
        assert_eq!(
            resources.iteration_candidates_evicted_capacity,
            (total_candidates - args.iteration_candidate_capacity) as u64
        );
        let retained_strong = retained.iter().filter(|c| c.self_high_confidence).count();
        assert_eq!(
            retained_strong, strong_count,
            "all self-high-confidence evidence must survive truncation even at 10000-rank-scale blast radii"
        );
    }

    #[test]
    fn topology_relation_matches_pp_adjacency_and_ep_association_mutually_exclusively() {
        // Same lane (ep_rank), adjacent PP stage.
        assert_eq!(
            topology_relation((1, 3), (2, 3)),
            Some(TopologyRelation::PpAdjacent)
        );
        assert_eq!(
            topology_relation((2, 3), (1, 3)),
            Some(TopologyRelation::PpAdjacent)
        );
        // Same PP stage, different ep_rank: same EP group.
        assert_eq!(
            topology_relation((1, 3), (1, 5)),
            Some(TopologyRelation::EpAssociated)
        );
        // Same lane, non-adjacent PP stage: unrelated.
        assert_eq!(topology_relation((1, 3), (3, 3)), None);
        // Adjacent PP stage but different lane: unrelated (MVP coordinate rule).
        assert_eq!(topology_relation((1, 3), (2, 5)), None);
        // Identical coordinates: no relation (would otherwise self-loop).
        assert_eq!(topology_relation((1, 3), (1, 3)), None);
    }

    /// docs/rank-anomaly-propagation-design.md section 16.1 item 6: a source
    /// rank with 8 evaluated source iterations and 7 iterations where a
    /// topologically related rank was simultaneously affected must report
    /// `propagation_ratio == 7/8 == 0.875`.
    #[test]
    fn propagation_ratio_reflects_supporting_over_source_iterations_within_window() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 10;
        args.propagation_min_source_iterations = 3;
        args.propagation_min_supporting_iterations = 3;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        let mut reports = Vec::new();
        for iteration in 0..8i64 {
            let mut source = iteration_candidate(2, 5.0, true);
            source.pp_rank = 1;
            source.ep_rank = 0;
            source.primary_role = "suspected_source";
            let mut candidates = vec![source];
            // Affected rank co-occurs in every iteration except index 3
            // (7 of the 8 evaluated iterations).
            if iteration != 3 {
                let mut affected = iteration_candidate(10, 3.0, false);
                affected.pp_rank = 2;
                affected.ep_rank = 0;
                affected.primary_role = "forward_path_affected";
                candidates.push(affected);
            }
            (_, reports) = gate.observe_iteration("job", iteration, &candidates, &mut stats, &args);
        }

        let edge = reports
            .iter()
            .find(|edge| edge.from_rank == 2 && edge.to_rank == 10)
            .expect("pp_adjacent edge from source to affected rank must be reported");
        assert_eq!(edge.relation, "pp_adjacent");
        assert_eq!(edge.source_iterations, 8);
        assert_eq!(edge.supporting_iterations, 7);
        assert!((edge.propagation_ratio - 0.875).abs() < 1e-9);
        assert!(edge.inferred);
    }

    #[test]
    fn out_of_order_iteration_cannot_reenter_propagation_window() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 2;
        args.propagation_min_source_iterations = 1;
        args.propagation_min_supporting_iterations = 1;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        for iteration in [10, 11] {
            gate.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(true, true),
                &mut stats,
                &args,
            );
        }
        gate.observe_iteration(
            "job",
            9,
            &propagation_pair_candidates(true, true),
            &mut stats,
            &args,
        );

        let job = &gate.jobs["job"];
        assert_eq!(job.last_evaluated_iteration, Some(11));
        assert_eq!(
            job.evaluated_iterations.iter().copied().collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert_eq!(
            job.source_iterations[&2]
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert_eq!(
            job.edges
                .values()
                .next()
                .unwrap()
                .supporting_iterations
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![10, 11]
        );
    }

    #[test]
    fn edges_below_minimum_evidence_thresholds_are_not_reported() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 10;
        args.propagation_min_source_iterations = 3;
        args.propagation_min_supporting_iterations = 5;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        let mut reports = Vec::new();
        for iteration in 0..6i64 {
            let mut source = iteration_candidate(2, 5.0, true);
            source.pp_rank = 1;
            source.ep_rank = 0;
            source.primary_role = "suspected_source";
            let mut candidates = vec![source];
            // Only 3 of 6 iterations co-occur with affected evidence: below
            // the configured `propagation_min_supporting_iterations` of 5.
            if iteration < 3 {
                let mut affected = iteration_candidate(10, 3.0, false);
                affected.pp_rank = 2;
                affected.ep_rank = 0;
                affected.primary_role = "forward_path_affected";
                candidates.push(affected);
            }
            (_, reports) = gate.observe_iteration("job", iteration, &candidates, &mut stats, &args);
        }

        assert!(
            !reports.iter().any(|edge| edge.from_rank == 2 && edge.to_rank == 10),
            "edge with only 3 supporting iterations must stay below the min-supporting-iterations=5 threshold"
        );
    }

    /// Builds a `(source, affected)` candidate pair for one iteration of a
    /// Phase 3 state-machine test, with `source_abnormal`/`affected_abnormal`
    /// controlling whether each rank's role makes it count as abnormal this
    /// iteration. Both ranks are always present (i.e. "known").
    fn propagation_pair_candidates(
        source_abnormal: bool,
        affected_abnormal: bool,
    ) -> Vec<IterationCandidate> {
        let mut source = iteration_candidate(2, 5.0, true);
        source.pp_rank = 1;
        source.ep_rank = 0;
        source.primary_role = if source_abnormal {
            "suspected_source"
        } else {
            "affected_rank"
        };
        let mut affected = iteration_candidate(10, 3.0, false);
        affected.pp_rank = 2;
        affected.ep_rank = 0;
        affected.primary_role = if affected_abnormal {
            "forward_path_affected"
        } else {
            "affected_rank"
        };
        vec![source, affected]
    }

    /// docs/rank-anomaly-propagation-design.md section 9.2: a propagation
    /// edge must progress `insufficient_evidence -> active -> recovering ->
    /// hidden`, and then start a fresh episode (`episodes_seen` incrementing)
    /// when the same source/affected pair co-occurs again after `hidden`.
    #[test]
    fn propagation_edge_state_machine_progresses_through_full_episode_lifecycle() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 20;
        args.propagation_min_source_iterations = 2;
        args.propagation_min_supporting_iterations = 2;
        args.propagation_recovering_iterations = 2;
        args.propagation_hide_iterations = 2;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        // iter0, iter1: co-occurring abnormal -> insufficient_evidence, then active.
        gate.observe_iteration(
            "job",
            0,
            &propagation_pair_candidates(true, true),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::InsufficientEvidence);

        gate.observe_iteration(
            "job",
            1,
            &propagation_pair_candidates(true, true),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Active);

        // iter2, iter3: both ranks recover (known-normal) for
        // propagation_recovering_iterations=2 -> active -> recovering.
        gate.observe_iteration(
            "job",
            2,
            &propagation_pair_candidates(false, false),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Active);

        gate.observe_iteration(
            "job",
            3,
            &propagation_pair_candidates(false, false),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Recovering);

        // iter4: another clean iteration pushes clean_streak past
        // propagation_hide_iterations=2 -> recovering -> hidden.
        gate.observe_iteration(
            "job",
            4,
            &propagation_pair_candidates(false, false),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Hidden);
        assert_eq!(
            edge.episodes_seen, 0,
            "first episode never fully recorded as 'seen' until a new one starts"
        );
        assert_eq!(
            edge.source_onset_iteration, None,
            "onset bookkeeping must clear once the episode is hidden"
        );

        // iter5: co-occurring abnormal again starts a fresh episode.
        gate.observe_iteration(
            "job",
            5,
            &propagation_pair_candidates(true, true),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Active);
        assert_eq!(
            edge.episodes_seen, 1,
            "hidden -> active must start a new episode"
        );
        assert_eq!(
            edge.source_onset_iteration,
            Some(5),
            "onset starts fresh for the new episode"
        );
        assert_eq!(edge.affected_onset_iteration, Some(5));
    }

    #[test]
    fn normal_iterations_advance_propagation_recovery_through_flush_due() {
        let mut args = args();
        args.propagation_enabled = true;
        args.iteration_correlation_wait_ms = 1;
        args.propagation_min_source_iterations = 2;
        args.propagation_min_supporting_iterations = 2;
        args.propagation_recovering_iterations = 2;
        args.propagation_hide_iterations = 3;
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        let mut stats = IterationGateStats::default();

        for iteration in 10..12 {
            gate.propagation.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(true, true),
                &mut stats,
                &args,
            );
        }
        assert_eq!(
            gate.propagation.jobs["job"]
                .edges
                .values()
                .next()
                .unwrap()
                .state,
            EdgeState::Active
        );

        for iteration in 12..15 {
            let observed_at = Instant::now();
            for mut candidate in propagation_pair_candidates(false, false) {
                candidate.ratio = 1.0;
                candidate.self_bad = false;
                gate.observe_candidate(
                    IterationKey {
                        job_id: "job".into(),
                        iteration_id: iteration,
                    },
                    candidate,
                    5,
                    observed_at,
                    &mut resources,
                    &args,
                );
            }
            gate.observe_timing(
                iteration_record(iteration, 26_000.0),
                observed_at,
                &mut resources,
                &args,
            );
            gate.flush_due(
                observed_at + Duration::from_millis(2),
                &DingTalkNotifier::disabled(),
                &args,
            );
        }

        let edge = gate.propagation.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Hidden);
        assert_eq!(edge.clean_streak, 0);
    }

    #[test]
    fn hiding_last_propagation_edge_emits_empty_graph_snapshot() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_min_source_iterations = 1;
        args.propagation_min_supporting_iterations = 1;
        args.propagation_recovering_iterations = 1;
        args.propagation_hide_iterations = 2;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        let (_, active) = gate.observe_iteration(
            "job",
            0,
            &propagation_pair_candidates(true, true),
            &mut stats,
            &args,
        );
        assert_eq!(active.len(), 1);

        gate.observe_iteration(
            "job",
            1,
            &propagation_pair_candidates(false, false),
            &mut stats,
            &args,
        );
        let normal = propagation_pair_candidates(false, false);
        let ranks: Vec<_> = normal
            .iter()
            .map(|candidate| PropagationRankObservation {
                hostname: candidate.hostname.clone(),
                global_rank: candidate.global_rank,
                pp_rank: candidate.pp_rank,
                ep_rank: candidate.ep_rank,
            })
            .collect();
        let (nodes, edges, graph_changed) =
            gate.observe_iteration_with_ranks("job", 2, &ranks, &normal, &mut stats, &args);

        assert!(
            graph_changed,
            "visible-to-hidden transition must publish a snapshot"
        );
        assert!(nodes.is_empty());
        assert!(
            edges.is_empty(),
            "the snapshot must clear the last visible edge"
        );
    }

    /// docs/rank-anomaly-propagation-design.md section 8.4: `onset_lag` is
    /// `affected_onset_iteration - source_onset_iteration`, i.e. how many
    /// iterations after the source first showed evidence before the
    /// affected rank did. Exercised across an episode boundary: the source
    /// flickers abnormal alone while the edge is still `hidden` (before
    /// co-occurrence resumes), so its onset is recorded earlier than the
    /// affected rank's.
    #[test]
    fn onset_lag_reflects_delay_between_source_and_affected_first_evidence() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 20;
        args.propagation_min_source_iterations = 2;
        args.propagation_min_supporting_iterations = 2;
        args.propagation_recovering_iterations = 2;
        args.propagation_hide_iterations = 2;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        // First episode: co-occur to Active, then recover all the way to Hidden.
        for iteration in 0..2i64 {
            gate.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(true, true),
                &mut stats,
                &args,
            );
        }
        for iteration in 2..5i64 {
            gate.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(false, false),
                &mut stats,
                &args,
            );
        }
        assert_eq!(
            gate.jobs["job"].edges.values().next().unwrap().state,
            EdgeState::Hidden
        );

        // iteration 5: source alone goes abnormal again while still hidden.
        gate.observe_iteration(
            "job",
            5,
            &propagation_pair_candidates(true, false),
            &mut stats,
            &args,
        );
        // iteration 6: affected catches up, reconfirming co-occurrence and
        // starting the new episode.
        let (_, reports) = gate.observe_iteration(
            "job",
            6,
            &propagation_pair_candidates(true, true),
            &mut stats,
            &args,
        );
        let edge = reports
            .iter()
            .find(|edge| edge.from_rank == 2 && edge.to_rank == 10)
            .expect("edge must qualify once both endpoints co-occur again");
        assert_eq!(edge.source_onset_iteration, Some(5));
        assert_eq!(edge.affected_onset_iteration, Some(6));
        assert_eq!(edge.onset_lag, Some(1));
    }

    /// docs/rank-anomaly-propagation-design.md section 9.2: once the source
    /// recovers but the affected rank stays abnormal for more than
    /// `propagation_draining_timeout_iterations`, the episode must be forced
    /// closed to `hidden` rather than lingering in `draining` forever.
    #[test]
    fn draining_edge_exceeding_timeout_is_forced_hidden() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 20;
        args.propagation_min_source_iterations = 2;
        args.propagation_min_supporting_iterations = 2;
        args.propagation_recovering_iterations = 100; // never reached in this test
        args.propagation_draining_timeout_iterations = 2;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        for iteration in 0..2i64 {
            gate.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(true, true),
                &mut stats,
                &args,
            );
        }
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Active);

        // Source recovers, affected rank stays abnormal: active -> draining,
        // then draining for 3 more iterations exceeds the timeout of 2.
        for iteration in 2..6i64 {
            gate.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(false, true),
                &mut stats,
                &args,
            );
        }
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(
            edge.state,
            EdgeState::Hidden,
            "draining beyond the timeout must force-close the episode"
        );
    }

    /// docs/rank-anomaly-propagation-design.md 8.2/9.1: an iteration where
    /// either endpoint is absent from the finalized candidates list
    /// (`unknown`) must leave the edge's state and clean streak untouched.
    #[test]
    fn unknown_iteration_leaves_edge_state_and_clean_streak_untouched() {
        let mut args = args();
        args.propagation_enabled = true;
        args.propagation_window_iterations = 20;
        args.propagation_min_source_iterations = 2;
        args.propagation_min_supporting_iterations = 2;
        args.propagation_recovering_iterations = 2;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        for iteration in 0..2i64 {
            gate.observe_iteration(
                "job",
                iteration,
                &propagation_pair_candidates(true, true),
                &mut stats,
                &args,
            );
        }
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.state, EdgeState::Active);

        // iteration 2: both ranks known-normal, advancing clean_streak to 1.
        gate.observe_iteration(
            "job",
            2,
            &propagation_pair_candidates(false, false),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.clean_streak, 1);

        // iteration 3: affected rank missing entirely (unknown) -> must not
        // advance or reset clean_streak, and state must stay Active.
        let mut source_only = propagation_pair_candidates(false, false);
        source_only.truncate(1);
        gate.observe_iteration("job", 3, &source_only, &mut stats, &args);
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(
            edge.clean_streak, 1,
            "unknown iterations must not change clean_streak"
        );
        assert_eq!(edge.state, EdgeState::Active);

        // iteration 4: both known-normal again resumes the streak from where
        // it left off, reaching propagation_recovering_iterations=2.
        gate.observe_iteration(
            "job",
            4,
            &propagation_pair_candidates(false, false),
            &mut stats,
            &args,
        );
        let edge = gate.jobs["job"].edges.values().next().unwrap();
        assert_eq!(edge.clean_streak, 2);
        assert_eq!(edge.state, EdgeState::Recovering);
    }

    fn sample_node(
        global_rank: i64,
        primary_role: &'static str,
        evidence_status: &'static str,
    ) -> PropagationNodeReport {
        PropagationNodeReport {
            global_rank,
            hostname: format!("host-{global_rank}"),
            pp_rank: 0,
            ep_rank: 0,
            primary_role,
            role_tags: vec![primary_role],
            strongest_ratio: 1.5,
            streak: 3,
            evidence_status,
        }
    }

    fn sample_edge(
        state: &'static str,
        propagation_ratio: f64,
        onset_lag: Option<i64>,
    ) -> PropagationEdgeReport {
        PropagationEdgeReport {
            from_rank: 1,
            to_rank: 2,
            relation: "pp_adjacent",
            state,
            source_iterations: 8,
            supporting_iterations: 7,
            propagation_ratio,
            source_onset_iteration: Some(10),
            affected_onset_iteration: onset_lag.map(|lag| 10 + lag),
            onset_lag,
            source_last_abnormal_iteration: None,
            affected_last_abnormal_iteration: None,
            recovery_lag: None,
            inferred: true,
            observed_wait: false,
        }
    }

    /// Phase 4 (docs/rank-anomaly-propagation-design.md section 14): node
    /// fill color/border must follow the role-based rules, with the
    /// `unknown` evidence status producing a dashed gray border distinct
    /// from a known-normal (solid gray) node.
    #[test]
    fn dot_node_style_follows_primary_role_and_evidence_status() {
        assert_eq!(
            dot_node_style(&sample_node(1, "suspected_source", "abnormal")),
            ("solid", "#d62728")
        );
        assert_eq!(
            dot_node_style(&sample_node(2, "forward_path_affected", "abnormal")),
            ("solid", "#ff8c00")
        );
        assert_eq!(
            dot_node_style(&sample_node(3, "downstream_sync_affected", "abnormal")),
            ("solid", "#1f77b4")
        );
        assert_eq!(
            dot_node_style(&sample_node(4, "affected_rank", "normal")),
            ("solid", "#bdbdbd")
        );
        assert_eq!(
            dot_node_style(&sample_node(5, "unknown", "unknown")),
            ("dashed", "#bdbdbd")
        );
    }

    /// Phase 4: `draining`/`recovering` states use their own fixed dotted
    /// styles regardless of `propagation_ratio`, while other visible states
    /// are colored by the ratio thresholds (section 14 color bands).
    #[test]
    fn dot_edge_style_prioritizes_state_overrides_over_ratio_bands() {
        let mut args = args();
        args.propagation_red_ratio = 0.80;
        args.propagation_orange_ratio = 0.50;

        assert_eq!(
            dot_edge_style(&sample_edge("draining", 0.95, None), &args),
            ("dotted", "#ffb066")
        );
        assert_eq!(
            dot_edge_style(&sample_edge("recovering", 0.95, None), &args),
            ("dotted", "#9e9e9e")
        );
        assert_eq!(
            dot_edge_style(&sample_edge("active", 0.90, None), &args),
            ("dashed", "#d62728")
        );
        assert_eq!(
            dot_edge_style(&sample_edge("active", 0.60, None), &args),
            ("dashed", "#ff8c00")
        );
        assert_eq!(
            dot_edge_style(&sample_edge("active", 0.10, None), &args),
            ("dashed", "#bdbdbd")
        );
    }

    /// Phase 4: edge label must show raw supporting/source counts and a
    /// signed onset lag rather than only a percentage
    /// (docs/rank-anomaly-propagation-design.md section 14 explicitly warns
    /// against a bare "87.5%" being misread as a causal probability).
    #[test]
    fn render_propagation_dot_formats_edge_label_with_counts_and_signed_onset() {
        let args = args();
        let nodes = vec![
            sample_node(1, "suspected_source", "abnormal"),
            sample_node(2, "forward_path_affected", "abnormal"),
        ];
        let edges = vec![sample_edge("active", 0.90, Some(1))];
        let dot = render_propagation_dot("job-1", 42, &nodes, &edges, &args);

        assert!(dot.contains("7/8 iterations · onset +1 · inferred"));
        assert!(dot.contains("digraph propagation"));
        assert!(dot.contains("job=job-1 iteration=42"));

        let negative_edges = vec![sample_edge("active", 0.90, Some(-2))];
        let dot_negative = render_propagation_dot("job-1", 42, &nodes, &negative_edges, &args);
        assert!(dot_negative.contains("7/8 iterations · onset -2 · inferred"));

        let no_onset_edges = vec![sample_edge("active", 0.90, None)];
        let dot_no_onset = render_propagation_dot("job-1", 42, &nodes, &no_onset_edges, &args);
        assert!(!dot_no_onset.contains("onset"));
        assert!(dot_no_onset.contains("7/8 iterations · inferred"));
    }

    /// Phase 4: DOT output must escape quotes/backslashes in attacker- or
    /// operator-controlled strings (hostname, job_id) so a crafted value
    /// cannot break out of a quoted DOT attribute.
    #[test]
    fn dot_escape_neutralizes_quotes_and_backslashes() {
        assert_eq!(dot_escape(r#"host"1\2"#), r#"host\"1\\2"#);
    }

    /// Phase 4: `write_propagation_dot` must create the target directory,
    /// write content atomically (no partial file visible under the final
    /// name), and overwrite on repeated calls for the same job_id.
    #[test]
    fn write_propagation_dot_creates_directory_and_overwrites_on_repeat() {
        let base = std::env::temp_dir().join(format!(
            "straggler-propagation-dot-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);

        write_propagation_dot(&base, "job-a", "digraph propagation {}\n").unwrap();
        let entries: Vec<_> = std::fs::read_dir(&base).unwrap().collect();
        assert_eq!(entries.len(), 1);
        let path = entries[0].as_ref().unwrap().path();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "digraph propagation {}\n"
        );

        write_propagation_dot(&base, "job-a", "digraph propagation { updated }\n").unwrap();
        let entries_after: Vec<_> = std::fs::read_dir(&base).unwrap().collect();
        assert_eq!(
            entries_after.len(),
            1,
            "same job_id must overwrite, not accumulate files"
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "digraph propagation { updated }\n"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    /// Default configuration must never build or report any propagation
    /// state: `propagation_enabled` defaults to `false`, so existing
    /// NodeAlert/dingtalk/signal_bad behavior is unaffected unless an
    /// operator explicitly opts in (docs/rank-anomaly-propagation-design.md
    /// section 17 phased rollout).
    #[test]
    fn propagation_disabled_by_default_builds_no_state_through_flush_due() {
        let mut args = args();
        assert!(
            !args.propagation_enabled,
            "propagation must default to disabled"
        );
        args.iteration_correlation_wait_ms = 0;
        args.iteration_top_k = 2;
        args.min_explanation_ratio = 0.001;
        let now = Instant::now();
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 7,
        };
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        gate.observe_timing(iteration_record(7, 48_000.0), now, &mut resources, &args);
        for (rank, excess, high_confidence) in [(1, 2.0, false), (2, 8.0, true), (3, 5.0, false)] {
            gate.observe_candidate(
                key.clone(),
                iteration_candidate(rank, excess, high_confidence),
                5,
                now,
                &mut resources,
                &args,
            );
        }

        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert_eq!(gate.stats.notifications_emitted, 1);
        assert!(
            gate.propagation.jobs.is_empty(),
            "propagation gate must stay untouched when propagation_enabled is false"
        );
        assert_eq!(gate.stats.propagation_events_emitted, 0);
    }

    /// At `world_size=10000`, feeding every rank as a candidate in a single
    /// iteration must not grow `rank_coords` unbounded: capacity eviction
    /// (`max_propagation_ranks_per_job`) keeps per-job propagation state
    /// bounded regardless of job size, and the eviction is observable via
    /// `propagation_ranks_evicted_capacity`
    /// (docs/rank-anomaly-propagation-design.md section 19).
    #[test]
    fn propagation_rank_bookkeeping_is_capacity_bounded_at_ten_thousand_ranks() {
        let mut args = args();
        args.propagation_enabled = true;
        args.max_propagation_ranks_per_job = 50;
        let mut gate = PropagationGate::default();
        let mut stats = IterationGateStats::default();

        let world_size = 10_000i64;
        let candidates: Vec<IterationCandidate> = (0..world_size)
            .map(|rank| {
                let mut candidate = iteration_candidate(rank, 1.0, false);
                candidate.pp_rank = (rank % 4) as i32;
                candidate.ep_rank = (rank / 4) as i32;
                candidate
            })
            .collect();
        gate.observe_iteration("job", 0, &candidates, &mut stats, &args);

        let job = gate.jobs.get("job").expect("job propagation state exists");
        assert_eq!(job.rank_coords.len(), args.max_propagation_ranks_per_job);
        assert_eq!(
            stats.propagation_ranks_evicted_capacity,
            world_size as u64 - args.max_propagation_ranks_per_job as u64
        );
    }

    #[test]
    fn robust_stats_reject_single_slow_value() {
        let values = [10.0, 10.1, 9.9, 20.0];
        let (med, mad) = stats(&values).unwrap();
        assert!((med - 10.05).abs() < 1e-9);
        assert!(mad > 0.0);
        let ratio = values[3] / med;
        let z = (values[3] - med) / (1.4826 * mad);
        assert!(ratio > 1.1);
        assert!(z > 5.0);
    }

    #[test]
    fn normal_iteration_suppresses_rank_candidates() {
        let args = args();
        let now = Instant::now();
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 7,
        };
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        gate.observe_candidate(
            key.clone(),
            iteration_candidate(3, 8.0, true),
            5,
            now,
            &mut resources,
            &args,
        );
        gate.observe_timing(iteration_record(7, 40_000.0), now, &mut resources, &args);

        assert_eq!(gate.stats.normal_iterations, 1);
        assert_eq!(gate.stats.slow_iterations, 0);
        assert_eq!(gate.stats.candidates_suppressed_normal_iteration, 1);
        assert!(gate.states[&key].candidates.is_empty());
    }

    fn suppressed_test_path(name: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "straggler-suppressed-{name}-{}-{nonce}.jsonl",
            std::process::id()
        ))
    }

    #[test]
    fn normal_iteration_records_suppressed_episode_for_both_arrival_orders() {
        let mut args = args();
        args.iteration_correlation_wait_ms = 0;
        args.suppressed_anomaly_max_candidates_per_iteration = 1;
        let path = suppressed_test_path("arrival-orders");
        let mut gate = IterationGate {
            suppressed_log: RotatingJsonl::open(
                path.clone(),
                args.suppressed_anomaly_max_bytes,
                args.suppressed_anomaly_retained_files,
            )
            .unwrap(),
            ..IterationGate::default()
        };
        let mut resources = ResourceCounters::default();
        let now = Instant::now();

        let candidate_first = IterationKey {
            job_id: "job".into(),
            iteration_id: 7,
        };
        gate.observe_candidate(
            candidate_first,
            iteration_candidate(3, 8.0, true),
            5,
            now,
            &mut resources,
            &args,
        );
        gate.observe_timing(iteration_record(7, 40_000.0), now, &mut resources, &args);

        let timing_first = IterationKey {
            job_id: "job".into(),
            iteration_id: 8,
        };
        gate.observe_timing(iteration_record(8, 40_000.0), now, &mut resources, &args);
        gate.observe_candidate(
            timing_first,
            iteration_candidate(4, 6.0, true),
            6,
            now,
            &mut resources,
            &args,
        );
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        gate.observe_candidate(
            IterationKey {
                job_id: "job".into(),
                iteration_id: 8,
            },
            iteration_candidate(4, 6.0, true),
            6,
            now,
            &mut resources,
            &args,
        );
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);
        gate.observe_candidate(
            IterationKey {
                job_id: "job".into(),
                iteration_id: 8,
            },
            iteration_candidate(5, 9.0, true),
            6,
            now,
            &mut resources,
            &args,
        );

        let contents = std::fs::read_to_string(&path).unwrap();
        let mut reports: Vec<serde_json::Value> = contents
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(reports.len(), 2);
        reports.sort_by_key(|report| report["iteration_id"].as_i64().unwrap());
        assert_eq!(reports[0]["event"], "straggler_hook_anomaly_suppressed");
        assert_eq!(reports[0]["reason"], "iteration_below_threshold");
        assert_eq!(reports[0]["iteration_id"], 7);
        assert_eq!(reports[0]["global_rank"], 3);
        assert_eq!(reports[1]["iteration_id"], 8);
        assert_eq!(reports[0]["host_ip"], "10.0.0.3");
        assert_eq!(reports[0]["attribution_role"], "affected_rank");
        assert_eq!(
            reports[0]["attribution_scope"],
            "direct_compute_observation"
        );
        assert!(reports[0].get("pair_peer").is_none());
        assert_eq!(reports[1]["global_rank"], 4);
        assert_eq!(reports[1]["overrun_ratio"], 40_000.0 / 26_000.0 - 1.0);
        assert_eq!(reports[1]["overrun_threshold"], 0.8);
        assert_eq!(gate.stats.hook_anomalies_recorded, 2);
        assert_eq!(gate.stats.hook_anomalies_write_failed, 0);

        assert_eq!(gate.stats.hook_anomalies_dropped_capacity, 1);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn slow_iteration_does_not_write_suppressed_hook_anomaly() {
        let mut args = args();
        args.iteration_correlation_wait_ms = 0;
        let path = suppressed_test_path("slow-iteration");
        let mut gate = IterationGate {
            suppressed_log: RotatingJsonl::open(
                path.clone(),
                args.suppressed_anomaly_max_bytes,
                args.suppressed_anomaly_retained_files,
            )
            .unwrap(),
            ..IterationGate::default()
        };
        let mut resources = ResourceCounters::default();
        let now = Instant::now();
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 7,
        };

        gate.observe_candidate(
            key,
            iteration_candidate(3, 8.0, true),
            5,
            now,
            &mut resources,
            &args,
        );
        gate.observe_timing(iteration_record(7, 48_000.0), now, &mut resources, &args);
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert!(std::fs::read_to_string(&path).unwrap().is_empty());
        assert_eq!(gate.stats.hook_anomalies_recorded, 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn suppressed_candidate_capacity_keeps_strongest_evidence() {
        let mut candidates = Vec::new();
        assert!(!IterationGate::upsert_suppressed_candidate(
            &mut candidates,
            iteration_candidate(1, 1.0, true),
            2,
        ));
        assert!(!IterationGate::upsert_suppressed_candidate(
            &mut candidates,
            iteration_candidate(2, 2.0, true),
            2,
        ));
        assert!(IterationGate::upsert_suppressed_candidate(
            &mut candidates,
            iteration_candidate(3, 3.0, true),
            2,
        ));
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].global_rank, 3);
        assert_eq!(candidates[1].global_rank, 2);
    }

    #[test]
    fn compute_samples_learn_healthy_baseline_and_freeze_during_degradation() {
        let mut args = args();
        args.expected_per_cohort = 2;
        args.min_samples = 2;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        let mut gate = IterationGate::default();
        let mut device = DeviceDegradationGate::default();
        let now = Instant::now();
        for window in 0..=10 {
            for region in ["mlp_compute", "attention_core_compute"] {
                let records: HashMap<_, _> = (0..2)
                    .map(|rank| {
                        let mut record = metric(if window >= 8 && rank == 0 { 20.0 } else { 10.0 });
                        record.global_rank = rank;
                        record.region = region.into();
                        record.iteration_id = window;
                        record.window_id = window as u64;
                        record.iteration_warmup = Some(0);
                        record.iteration_overrun_ratio = Some(0.2);
                        (rank, record)
                    })
                    .collect();
                let key = CohortKey::from(records.values().next().unwrap());
                analyze_window(
                    &key,
                    WindowState {
                        first_seen: now,
                        records,
                    },
                    &args,
                    &mut histories,
                    &mut observability,
                    &mut resources,
                    &mut gate,
                    &mut device,
                    None,
                    now,
                );
            }
        }
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 10,
        };
        let mut candidates = gate.states[&key].candidates.clone();
        finalize_iteration_candidates(&mut candidates, 100.0, &args);
        assert_eq!(candidates[0].attribution_role, "suspected_source");
        assert!((candidates[0].self_baseline_ratio.unwrap() - 2.0).abs() < 1e-6);
        assert_eq!(candidates[0].temporal_samples, 8);
        assert_eq!(candidates[0].source_evidence_regions.len(), 2);
    }

    /// Phase 1 validation criterion 1 (docs/rank-anomaly-propagation-design.md
    /// section 19): with `expected_per_cohort == 1`, peer ratio is always 1.0
    /// and must not block `suspected_source` detection driven purely by
    /// self-history degradation across two direct compute regions.
    #[test]
    fn single_rank_cohort_detects_suspected_source_from_self_history_alone() {
        let mut args = args();
        args.expected_per_cohort = 1;
        args.min_samples = 1;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        let mut gate = IterationGate::default();
        let mut device = DeviceDegradationGate::default();
        let now = Instant::now();
        for window in 0..=10 {
            for region in ["mlp_compute", "attention_core_compute"] {
                let mut record = metric(if window >= 8 { 20.0 } else { 10.0 });
                record.region = region.into();
                record.iteration_id = window;
                record.window_id = window as u64;
                record.iteration_warmup = Some(0);
                record.iteration_overrun_ratio = Some(0.2);
                let records: HashMap<_, _> =
                    std::iter::once((record.global_rank, record)).collect();
                let key = CohortKey::from(records.values().next().unwrap());
                analyze_window(
                    &key,
                    WindowState {
                        first_seen: now,
                        records,
                    },
                    &args,
                    &mut histories,
                    &mut observability,
                    &mut resources,
                    &mut gate,
                    &mut device,
                    None,
                    now,
                );
            }
        }
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 10,
        };
        let mut candidates = gate.states[&key].candidates.clone();
        assert!(
            candidates.iter().all(|c| c.cohort_received == 1),
            "single-rank cohort candidates must record cohort_received == 1"
        );
        finalize_iteration_candidates(&mut candidates, 100.0, &args);
        // Both direct-compute regions share the same (hostname, rank, group)
        // truncation slot (docs/rank-anomaly-propagation-design.md 4.4), so
        // only one representative candidate survives; its region identity is
        // not load-bearing, only that the surviving evidence is correctly
        // attributed as `suspected_source` across both corroborating regions.
        assert_eq!(candidates.len(), 1);
        let survivor = &candidates[0];
        assert!(survivor.region == "mlp_compute" || survivor.region == "attention_core_compute");
        assert_eq!(survivor.attribution_role, "suspected_source");
        assert_eq!(survivor.primary_role, "suspected_source");
        assert_eq!(survivor.source_evidence_regions.len(), 2);
        assert!(
            (survivor.ratio - 1.0).abs() < 1e-9,
            "peer ratio degenerates to 1.0 for a single-rank cohort"
        );
    }

    /// A single direct compute region degrading alone must not escalate to
    /// `suspected_source`, even with strong self-history evidence and a
    /// single-rank cohort (design section 5.3).
    #[test]
    fn single_rank_cohort_single_region_degradation_does_not_escalate() {
        let mut args = args();
        args.expected_per_cohort = 1;
        args.min_samples = 1;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        let mut gate = IterationGate::default();
        let mut device = DeviceDegradationGate::default();
        let now = Instant::now();
        for window in 0..=10 {
            let mut record = metric(if window >= 8 { 20.0 } else { 10.0 });
            record.region = "mlp_compute".into();
            record.iteration_id = window;
            record.window_id = window as u64;
            record.iteration_warmup = Some(0);
            record.iteration_overrun_ratio = Some(0.2);
            let records: HashMap<_, _> = std::iter::once((record.global_rank, record)).collect();
            let key = CohortKey::from(records.values().next().unwrap());
            analyze_window(
                &key,
                WindowState {
                    first_seen: now,
                    records,
                },
                &args,
                &mut histories,
                &mut observability,
                &mut resources,
                &mut gate,
                &mut device,
                None,
                now,
            );
        }
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 10,
        };
        let mut candidates = gate.states[&key].candidates.clone();
        finalize_iteration_candidates(&mut candidates, 100.0, &args);
        assert!(candidates
            .iter()
            .all(|c| c.attribution_role != "suspected_source"));
    }

    /// Design section 4.3: a `loss_callback_span`/device/optimizer region
    /// degrading against its own history (independent of peer ratio) becomes
    /// `downstream_sync_affected`, not `suspected_source` or the generic
    /// `affected_rank` default.
    #[test]
    fn downstream_sync_region_self_degradation_becomes_downstream_sync_affected() {
        let mut args = args();
        args.expected_per_cohort = 1;
        args.min_samples = 1;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        let mut gate = IterationGate::default();
        let mut device = DeviceDegradationGate::default();
        let now = Instant::now();
        for window in 0..=10 {
            let mut record = metric(if window >= 8 { 50.0 } else { 10.0 });
            record.region = "loss_callback_span".into();
            record.iteration_id = window;
            record.window_id = window as u64;
            record.iteration_warmup = Some(0);
            record.iteration_overrun_ratio = Some(0.2);
            let records: HashMap<_, _> = std::iter::once((record.global_rank, record)).collect();
            let key = CohortKey::from(records.values().next().unwrap());
            analyze_window(
                &key,
                WindowState {
                    first_seen: now,
                    records,
                },
                &args,
                &mut histories,
                &mut observability,
                &mut resources,
                &mut gate,
                &mut device,
                None,
                now,
            );
        }
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 10,
        };
        let mut candidates = gate.states[&key].candidates.clone();
        finalize_iteration_candidates(&mut candidates, 100.0, &args);
        let loss = candidates
            .iter()
            .find(|c| c.region == "loss_callback_span")
            .expect("loss_callback_span candidate must survive capacity truncation");
        assert_eq!(loss.attribution_role, "downstream_sync_affected");
        assert_eq!(loss.primary_role, "downstream_sync_affected");
        assert!(loss.self_bad);
    }

    /// Before the self-history window warms up, a rank must not be labeled
    /// as source evidence even if the raw value looks elevated.
    #[test]
    fn single_rank_cohort_warming_up_suppresses_suspected_source() {
        let mut args = args();
        args.expected_per_cohort = 1;
        args.min_samples = 1;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        let mut gate = IterationGate::default();
        let mut device = DeviceDegradationGate::default();
        let now = Instant::now();
        // Only 3 windows: below `temporal_min_samples` (8), so history stays
        // "warming_up" and self_z/self_baseline_ratio remain unavailable.
        for window in 0..3 {
            for region in ["mlp_compute", "attention_core_compute"] {
                let mut record = metric(20.0);
                record.region = region.into();
                record.iteration_id = window;
                record.window_id = window as u64;
                record.iteration_warmup = Some(0);
                record.iteration_overrun_ratio = Some(0.2);
                let records: HashMap<_, _> =
                    std::iter::once((record.global_rank, record)).collect();
                let key = CohortKey::from(records.values().next().unwrap());
                analyze_window(
                    &key,
                    WindowState {
                        first_seen: now,
                        records,
                    },
                    &args,
                    &mut histories,
                    &mut observability,
                    &mut resources,
                    &mut gate,
                    &mut device,
                    None,
                    now,
                );
            }
        }
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 2,
        };
        // Before self-history warms up, `self_bad` stays false and the
        // peer-degenerate ratio (1.0) never qualifies on its own, so
        // `observe_candidate` drops every candidate before a state entry is
        // even created (docs/rank-anomaly-propagation-design.md 5.4). Lacking
        // an entry is itself proof the rank was correctly suppressed.
        let mut candidates = gate
            .states
            .get(&key)
            .map(|state| state.candidates.clone())
            .unwrap_or_default();
        finalize_iteration_candidates(&mut candidates, 100.0, &args);
        assert!(candidates
            .iter()
            .all(|c| c.attribution_role != "suspected_source"));
    }

    #[test]
    fn suspected_source_requires_two_direct_self_degradations() {
        let args = args();
        let mut source = iteration_candidate(10, 20.0, true);
        source.self_baseline_ratio = Some(2.0);
        let mut second = source.clone();
        second.region = "attention_core_compute".into();
        let mut waiter = iteration_candidate(2, 400.0, true);
        waiter.region = "loss_callback_span".into();
        waiter.attribution_scope = "synchronization_coupled";
        let mut candidates = vec![source.clone(), waiter.clone()];
        finalize_iteration_candidates(&mut candidates, 1000.0, &args);
        assert!(candidates
            .iter()
            .all(|c| c.source_evidence_regions.is_empty()));
        let mut candidates = vec![source.clone(), second.clone(), waiter.clone()];
        finalize_iteration_candidates(&mut candidates, 1000.0, &args);
        assert_eq!(candidates[0].global_rank, 10);
        assert_eq!(candidates[0].attribution_role, "suspected_source");
        assert_eq!(candidates[0].source_evidence_regions.len(), 2);
        assert!(!candidates[0].causal_confidence);
        second.self_baseline_ratio = Some(1.0);
        let mut candidates = vec![source, second, waiter];
        finalize_iteration_candidates(&mut candidates, 1000.0, &args);
        assert!(candidates
            .iter()
            .all(|c| c.source_evidence_regions.is_empty()));
    }

    #[test]
    fn forward_path_evidence_is_kept_separate_from_downstream_loss_waits() {
        let args = args();
        let mut source_expert = iteration_candidate(18, 3.0, true);
        source_expert.region = "local_expert_compute".into();
        source_expert.self_baseline_ratio = Some(1.35);
        let mut source_forward = source_expert.clone();
        source_forward.region = "forward_callback_span".into();
        source_forward.self_baseline_ratio = Some(1.84);
        source_forward.estimated_excess_ms = 90.0;

        let mut waiter_forward = iteration_candidate(26, 0.0, true);
        waiter_forward.region = "forward_callback_span".into();
        waiter_forward.self_baseline_ratio = Some(0.99);
        waiter_forward.ratio = 0.99;
        let mut waiter_loss = iteration_candidate(26, 375.0, true);
        waiter_loss.region = "loss_callback_span".into();
        waiter_loss.attribution_scope = "downstream_sync_wait";
        waiter_loss.ratio = 62.0;

        let mut candidates = vec![source_expert, source_forward, waiter_forward, waiter_loss];
        finalize_iteration_candidates(&mut candidates, 500.0, &args);

        let source_callback = candidates
            .iter()
            .find(|c| c.global_rank == 18 && c.region == "forward_callback_span")
            .unwrap();
        assert_eq!(source_callback.attribution_role, "forward_path_affected");
        assert!(source_callback.source_evidence_regions.is_empty());
        assert!(candidates.iter().any(|c| {
            c.global_rank == 26
                && c.region == "loss_callback_span"
                && c.attribution_scope == "downstream_sync_wait"
        }));
        assert!(candidates
            .iter()
            .all(|c| c.attribution_role != "suspected_source"));
    }

    #[test]
    fn forward_path_limit_keeps_rank_evidence_beyond_downstream_top_k() {
        let args = args();
        let mut candidates = (0..8)
            .map(|rank| {
                let mut candidate = iteration_candidate(rank, 100.0 - rank as f64, true);
                candidate.region = "forward_callback_span".into();
                candidate
            })
            .collect::<Vec<_>>();
        let mut rank18 = iteration_candidate(18, 50.0, true);
        rank18.region = "forward_callback_span".into();
        candidates.push(rank18);
        for rank in 20..25 {
            let mut waiter = iteration_candidate(rank, 200.0 - rank as f64, true);
            waiter.region = "loss_callback_span".into();
            candidates.push(waiter);
        }

        finalize_iteration_candidates(&mut candidates, 1_000.0, &args);

        assert!(candidates.iter().any(|candidate| {
            candidate.global_rank == 18 && candidate.region == "forward_callback_span"
        }));
        assert_eq!(
            candidates
                .iter()
                .filter(|candidate| candidate.region == "loss_callback_span")
                .count(),
            args.iteration_top_k
        );
    }

    #[test]
    fn auxiliary_and_device_sync_candidates_do_not_consume_path_or_loss_slots() {
        let args = args();
        let mut candidates = Vec::new();
        for rank in 0..5 {
            let mut optimizer = iteration_candidate(rank, 500.0 - rank as f64, true);
            optimizer.region = "optimizer_update_compute".into();
            candidates.push(optimizer);
        }
        for rank in 50..55 {
            let mut forward = iteration_candidate(rank, 50.0 - (rank - 50) as f64, true);
            forward.region = "forward_callback_span".into();
            candidates.push(forward);
        }
        for rank in 60..65 {
            let mut loss = iteration_candidate(rank, 400.0 - rank as f64, true);
            loss.region = "loss_callback_span".into();
            candidates.push(loss);
            let mut device = iteration_candidate(rank + 10, 300.0 - rank as f64, true);
            device.region = "forward_device_span".into();
            candidates.push(device);
        }

        finalize_iteration_candidates(&mut candidates, 1_000.0, &args);

        assert_eq!(
            candidates
                .iter()
                .filter(|candidate| candidate.region == "forward_callback_span")
                .count(),
            5
        );
        assert_eq!(
            candidates
                .iter()
                .filter(|candidate| candidate.region == "loss_callback_span")
                .count(),
            args.iteration_top_k
        );
        assert_eq!(
            candidates
                .iter()
                .filter(|candidate| {
                    matches!(
                        candidate.region.as_str(),
                        "optimizer_update_compute" | "forward_device_span"
                    )
                })
                .count(),
            args.iteration_auxiliary_top_k
        );
        assert_eq!(iteration_candidate_group("optimizer_update_compute"), 2);
        assert_eq!(iteration_candidate_group("forward_device_span"), 2);
        assert_eq!(iteration_candidate_group("loss_callback_span"), 1);
    }

    #[test]
    fn primary_compute_history_is_local_to_call_site_and_layout() {
        let mut a = metric(10.0);
        a.region = "mlp_compute".into();
        let mut b = a.clone();
        b.call_index += 1;
        assert_ne!(
            HistoryContext::from_record(&a),
            HistoryContext::from_record(&b)
        );
        b = a.clone();
        b.model_layout_signature.push_str("-different");
        assert_ne!(
            HistoryContext::from_record(&a),
            HistoryContext::from_record(&b)
        );
    }

    #[test]
    fn synchronization_impact_and_direct_signal_do_not_prove_causality() {
        let mut candidates = vec![
            iteration_candidate(26, 441.0, true),
            iteration_candidate(18, 100.0, true),
        ];
        candidates[0].region = "loss_callback_span".into();
        candidates[0].attribution_scope = "synchronization_coupled";
        finalize_iteration_candidates(&mut candidates, 1000.0, &args());
        assert!(candidates.iter().all(|c| c.impact_confidence));
        assert!(candidates.iter().all(|c| !c.causal_confidence));
        // Extrapolation is intentionally not disguised as a bounded probability.
        assert!(candidates
            .iter()
            .find(|candidate| candidate.global_rank == 26)
            .is_some_and(|candidate| candidate.explanation_ratio > 1.0));
    }

    #[test]
    fn confirmed_rank_survives_long_normal_span_and_nested_duplicates() {
        let args = args();
        let mut candidates = vec![
            iteration_candidate(2, 194.0, false),
            iteration_candidate(15, 137.29, true),
            iteration_candidate(15, 137.28, true),
            iteration_candidate(10, 38.64, true),
        ];
        candidates[0].num_microbatches = 1;
        candidates[1].region = "forward_device_span".into();
        candidates[2].region = "forward_callback_span".into();
        finalize_iteration_candidates(&mut candidates, 1800.0, &args);
        assert_eq!(
            candidates.iter().map(|c| c.global_rank).collect::<Vec<_>>(),
            vec![15, 10, 2, 15]
        );
        assert!(!candidates[2].high_confidence);
    }

    #[test]
    fn slow_iteration_notifies_with_top_rank_evidence() {
        let mut args = args();
        args.iteration_correlation_wait_ms = 0;
        args.iteration_top_k = 2;
        args.min_explanation_ratio = 0.001;
        let now = Instant::now();
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 7,
        };
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        gate.observe_timing(iteration_record(7, 48_000.0), now, &mut resources, &args);
        for (rank, excess, high_confidence) in [(1, 2.0, false), (2, 8.0, true), (3, 5.0, false)] {
            gate.observe_candidate(
                key.clone(),
                iteration_candidate(rank, excess, high_confidence),
                5,
                now,
                &mut resources,
                &args,
            );
        }
        assert_eq!(gate.states[&key].candidates.len(), 3);
        assert_eq!(gate.states[&key].candidates[0].global_rank, 2);
        assert_eq!(gate.states[&key].candidates[1].global_rank, 3);

        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert_eq!(gate.stats.slow_iterations, 1);
        assert_eq!(gate.stats.notifications_emitted, 1);
        assert_eq!(gate.stats.notifications_with_high_confidence, 1);
        assert_eq!(gate.stats.notifications_with_causal_confidence, 0);
        assert!(gate.states[&key].notified);
    }

    #[test]
    fn statistical_signal_without_iteration_impact_is_not_causal() {
        let mut args = args();
        args.iteration_correlation_wait_ms = 0;
        let now = Instant::now();
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 7,
        };
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        gate.observe_timing(iteration_record(7, 48_000.0), now, &mut resources, &args);
        gate.observe_candidate(
            key,
            iteration_candidate(2, 0.1, true),
            5,
            now,
            &mut resources,
            &args,
        );
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert_eq!(gate.stats.notifications_with_high_confidence, 1);
        assert_eq!(gate.stats.notifications_without_high_confidence, 0);
        assert_eq!(gate.stats.notifications_with_causal_confidence, 0);
        assert_eq!(gate.stats.notifications_without_causal_confidence, 1);
    }

    #[test]
    fn slow_iteration_without_candidate_still_notifies() {
        let mut args = args();
        args.iteration_correlation_wait_ms = 0;
        let now = Instant::now();
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        gate.observe_timing(iteration_record(8, 47_000.0), now, &mut resources, &args);
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert_eq!(gate.stats.notifications_emitted, 1);
        assert_eq!(gate.stats.notifications_without_high_confidence, 1);
        assert_eq!(gate.stats.notifications_without_causal_confidence, 1);
    }

    #[test]
    fn short_fault_keeps_diagnostics_without_notifying_or_repeating() {
        let mut args = args();
        args.required_slow_iterations = 5;
        args.iteration_correlation_wait_ms = 100;
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        let now = Instant::now();
        for iteration in 85..=86 {
            gate.observe_timing(
                iteration_record(iteration, 48_000.0),
                now,
                &mut resources,
                &args,
            );
            gate.observe_candidate(
                IterationKey {
                    job_id: "job".into(),
                    iteration_id: iteration,
                },
                iteration_candidate(26, 20.0, false),
                5,
                now,
                &mut resources,
                &args,
            );
        }
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);
        assert_eq!(gate.stats.diagnostics_emitted, 0);
        gate.flush_due(
            now + Duration::from_millis(100),
            &DingTalkNotifier::disabled(),
            &args,
        );
        assert_eq!(gate.stats.diagnostics_emitted, 2);
        assert_eq!(gate.stats.notifications_emitted, 0);
        assert!(gate
            .states
            .values()
            .all(|state| state.diagnosed && !state.notified && !state.candidates.is_empty()));
        gate.flush_due(
            now + Duration::from_secs(1),
            &DingTalkNotifier::disabled(),
            &args,
        );
        assert_eq!(gate.stats.diagnostics_emitted, 2);
    }

    #[test]
    fn slowdown_notification_requires_three_consecutive_slow_iterations() {
        let mut args = args();
        args.required_slow_iterations = 3;
        args.iteration_correlation_wait_ms = 0;
        let now = Instant::now();
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();

        for iteration_id in 415..=416 {
            gate.observe_timing(
                iteration_record(iteration_id, 48_000.0),
                now,
                &mut resources,
                &args,
            );
            gate.flush_due(now, &DingTalkNotifier::disabled(), &args);
        }
        assert_eq!(gate.stats.notifications_emitted, 0);

        gate.observe_timing(iteration_record(417, 48_000.0), now, &mut resources, &args);
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 417,
        };
        assert_eq!(gate.stats.slow_iterations, 3);
        assert_eq!(gate.stats.slow_iterations_below_required, 2);
        assert_eq!(gate.stats.slow_streaks_confirmed, 1);
        assert_eq!(gate.stats.notifications_emitted, 1);
        assert_eq!(
            gate.states[&key]
                .timing
                .as_ref()
                .unwrap()
                .consecutive_slow_iterations,
            3
        );
        assert!(gate.states[&key].notified);
    }

    #[test]
    fn normal_iteration_and_iteration_gap_reset_slow_streak() {
        let mut args = args();
        args.required_slow_iterations = 3;
        args.iteration_correlation_wait_ms = 0;
        let now = Instant::now();
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();

        for (iteration_id, elapsed_ms) in [
            (5, 48_000.0),
            (6, 40_000.0),
            (7, 48_000.0),
            (8, 48_000.0),
            (10, 48_000.0),
            (11, 48_000.0),
        ] {
            gate.observe_timing(
                iteration_record(iteration_id, elapsed_ms),
                now,
                &mut resources,
                &args,
            );
            gate.flush_due(now, &DingTalkNotifier::disabled(), &args);
        }
        assert_eq!(gate.stats.notifications_emitted, 0);

        gate.observe_timing(iteration_record(12, 48_000.0), now, &mut resources, &args);
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert_eq!(gate.stats.notifications_emitted, 1);
        assert_eq!(gate.slow_streaks["job"].consecutive_slow_iterations, 3);
    }

    #[test]
    fn duplicate_and_out_of_order_timings_do_not_advance_slow_streak() {
        let mut args = args();
        args.required_slow_iterations = 3;
        args.iteration_correlation_wait_ms = 0;
        let now = Instant::now();
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();

        for iteration_id in [5, 5, 4, 6, 7] {
            gate.observe_timing(
                iteration_record(iteration_id, 48_000.0),
                now,
                &mut resources,
                &args,
            );
        }
        gate.flush_due(now, &DingTalkNotifier::disabled(), &args);

        assert_eq!(gate.stats.timing_records_received, 5);
        assert_eq!(gate.stats.timing_records_ignored_out_of_order, 2);
        assert_eq!(gate.stats.slow_iterations, 3);
        assert_eq!(gate.stats.notifications_emitted, 1);
    }

    #[test]
    fn iteration_states_have_capacity_and_ttl_bounds() {
        let mut args = args();
        args.max_iteration_states = 2;
        args.iteration_state_ttl_ms = 1;
        args.iteration_correlation_wait_ms = 0;
        let now = Instant::now();
        let mut gate = IterationGate::default();
        let mut resources = ResourceCounters::default();
        for iteration_id in 5..=7 {
            gate.observe_timing(
                iteration_record(iteration_id, 30_000.0),
                now + Duration::from_micros(iteration_id as u64),
                &mut resources,
                &args,
            );
        }
        assert_eq!(gate.states.len(), 2);
        assert_eq!(resources.iteration_states_evicted_capacity, 1);

        gate.gc(now + Duration::from_millis(2), &mut resources, &args);
        assert!(gate.states.is_empty());
        assert_eq!(resources.iteration_states_expired, 2);
    }

    #[test]
    fn transfer_regions_have_directional_alert_types() {
        assert_eq!(alert_type("optimizer_d2h"), "d2h_slow_node");
        assert_eq!(alert_type("optimizer_h2d"), "h2d_slow_node");
        assert_eq!(alert_type("mlp_compute"), "compute_slow_node");
    }

    #[test]
    fn compute_history_isolates_different_shapes_and_sites() {
        let mut left = metric(10.0);
        left.call_index = 1;
        left.work_units = 1_024;
        let mut right = left.clone();
        right.call_index = 9;
        right.work_units = 1_048_576;

        assert_ne!(
            HistoryContext::from_record(&left),
            HistoryContext::from_record(&right)
        );
    }

    #[test]
    fn variable_work_units_share_cohort_and_avoid_raw_time_false_positive() {
        let mut args = args();
        args.robust_z_threshold = 0.5;
        let records = expert_records(&[(10.0, 1_000), (20.0, 2_000), (30.0, 3_000), (40.0, 4_000)]);
        let mut keys = records.values().map(CohortKey::from);
        let key = keys.next().unwrap();
        assert!(keys.all(|candidate| candidate == key));

        let now = Instant::now();
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        analyze_window(
            &key,
            WindowState {
                first_seen: now,
                records,
            },
            &args,
            &mut histories,
            &mut observability,
            &mut resources,
            &mut IterationGate::default(),
            &mut DeviceDegradationGate::default(),
            None,
            now,
        );

        let stats = &observability["local_expert_compute"];
        assert_eq!(stats.cohorts_analyzed_per_work_unit, 1);
        assert_eq!(stats.cohorts_analyzed_raw, 0);
        assert_eq!(stats.decisions_ratio_below_threshold, 4);
        assert_eq!(stats.alerts_emitted, 0);
    }

    #[test]
    fn normalized_cost_detects_slow_expert_with_more_work() {
        let args = args();
        let records = expert_records(&[(10.0, 1_000), (20.0, 2_000), (30.0, 3_000), (80.0, 4_000)]);
        let key = CohortKey::from(records.values().next().unwrap());
        let now = Instant::now();
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        analyze_window(
            &key,
            WindowState {
                first_seen: now,
                records,
            },
            &args,
            &mut histories,
            &mut observability,
            &mut resources,
            &mut IterationGate::default(),
            &mut DeviceDegradationGate::default(),
            None,
            now,
        );

        let stats = &observability["local_expert_compute"];
        assert_eq!(stats.cohorts_analyzed_per_work_unit, 1);
        assert_eq!(stats.alerts_emitted, 1);
    }

    #[test]
    fn expected_two_uses_pairwise_ratio_without_robust_z_gate() {
        let mut args = args();
        args.expected_per_cohort = 2;
        args.min_samples = 2;
        let records = expert_records(&[(10.0, 1_000), (15.0, 1_000)]);
        let key = CohortKey::from(records.values().next().unwrap());
        let now = Instant::now();
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();
        let mut resources = ResourceCounters::default();
        analyze_window(
            &key,
            WindowState {
                first_seen: now,
                records,
            },
            &args,
            &mut histories,
            &mut observability,
            &mut resources,
            &mut IterationGate::default(),
            &mut DeviceDegradationGate::default(),
            None,
            now,
        );

        let stats = &observability["local_expert_compute"];
        assert_eq!(stats.cohorts_analyzed_pairwise_ratio, 1);
        assert_eq!(stats.cohorts_analyzed_median_mad, 0);
        assert_eq!(stats.decisions_ratio_below_threshold, 1);
        assert_eq!(stats.decisions_robust_z_below_threshold, 0);
        assert_eq!(stats.alerts_emitted, 1);
    }

    #[test]
    fn stable_dp2_transfer_asymmetry_becomes_temporal_baseline_not_alert() {
        let mut args = args();
        args.expected_per_cohort = 2;
        args.min_samples = 2;
        args.required_bad_windows = 3;
        args.temporal_min_samples = 4;
        args.temporal_baseline_windows = 8;
        args.transfer_min_excess_ms = 0.05;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();

        for window_id in 0..10 {
            analyze_h2d_pair(
                window_id,
                0,
                [0.10, 0.20],
                &args,
                &mut histories,
                &mut observability,
            );
        }

        let stats = &observability["batch_h2d"];
        assert_eq!(stats.alerts_emitted, 0);
        assert!(stats.decisions_temporal_baseline_warming >= 4);
        assert!(stats.decisions_temporal_z_below_threshold >= 1);
    }

    #[test]
    fn persistent_topology_residual_finds_host_with_lower_callback_change() {
        fn observations(changes: [f64; 4]) -> Vec<TopologySpanObservation> {
            let mut result = Vec::new();
            for (dp, change) in changes.into_iter().enumerate() {
                for ep in 0..8 {
                    result.push(TopologySpanObservation {
                        hostname: format!("host-{dp}"),
                        host_ip: format!("10.0.{dp}.1"),
                        global_rank: (32 + dp * 8 + ep) as i64,
                        pp_rank: 1,
                        ep_rank: ep as i32,
                        elapsed_ms: 100.0 + change,
                        self_baseline_ms: 100.0,
                    });
                }
            }
            result
        }

        let now = Instant::now();
        let mut states = HashMap::new();
        for iteration_id in [10, 11] {
            states.insert(
                IterationKey {
                    job_id: "job".into(),
                    iteration_id,
                },
                IterationState {
                    last_seen: now,
                    timing: None,
                    candidates: Vec::new(),
                    propagation_ranks: HashMap::new(),
                    topology_observations: observations([260.0, 270.0, 145.0, 260.0]),
                    suppressed_candidates: Vec::new(),
                    suppressed_written: HashSet::new(),
                    propagation_processed: false,
                    diagnosed: true,
                    notified: false,
                },
            );
        }
        let key = IterationKey {
            job_id: "job".into(),
            iteration_id: 12,
        };
        let candidates = persistent_topology_residuals(
            &states,
            &key,
            &observations([260.0, 270.0, 145.0, 260.0]),
        );

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].hostname, "host-2");
        assert_eq!(candidates[0].direction, "lower_change_than_peer_hosts");
        assert_eq!(candidates[0].consecutive_iterations, 3);
        assert!((candidates[0].signed_residual_ms + 115.0).abs() < f64::EPSILON);
    }

    #[test]
    fn topology_machine_top_k_returns_three_distinct_hosts_by_threshold_score() {
        let candidate = |hostname: &str, pp_rank: i32, score: f64| TopologyResidualCandidate {
            hostname: hostname.into(),
            host_ip: String::new(),
            pp_rank,
            direction: "lower_change_than_peer_hosts",
            host_median_change_ms: 0.0,
            peer_median_change_ms: 0.0,
            signed_residual_ms: -score * 25.0,
            deviation_score: score,
            rank_samples: 8,
            ep_ranks: (0..8).collect(),
            consecutive_iterations: 3,
        };
        let candidates = topology_machine_top_k(vec![
            candidate("host-a", 0, 5.0),
            candidate("host-a", 1, 6.0),
            candidate("host-b", 0, 4.0),
            candidate("host-c", 0, 3.0),
            candidate("host-d", 0, 2.0),
        ]);

        assert_eq!(candidates.len(), 3);
        assert_eq!(candidates[0].hostname, "host-a");
        assert_eq!(candidates[0].pp_rank, 1);
        assert_eq!(candidates[1].hostname, "host-b");
        assert_eq!(candidates[2].hostname, "host-c");
    }

    #[test]
    fn dp2_transfer_regression_alerts_once_after_temporal_confirmation() {
        let mut args = args();
        args.expected_per_cohort = 2;
        args.min_samples = 2;
        args.required_bad_windows = 3;
        args.temporal_min_samples = 4;
        args.temporal_baseline_windows = 16;
        args.transfer_min_excess_ms = 0.05;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();

        for window_id in 0..4 {
            analyze_h2d_pair(
                window_id,
                0,
                [0.10, 0.10],
                &args,
                &mut histories,
                &mut observability,
            );
        }
        for window_id in 4..8 {
            analyze_h2d_pair(
                window_id,
                0,
                [0.10, 0.50],
                &args,
                &mut histories,
                &mut observability,
            );
        }

        let stats = &observability["batch_h2d"];
        assert_eq!(stats.alerts_emitted, 1);
        assert_eq!(stats.alerts_suppressed_active_episode, 1);
        assert_eq!(stats.decisions_streak_below_required, 2);
    }

    #[test]
    fn transfer_absolute_floor_filters_large_ratio_with_tiny_excess() {
        let mut args = args();
        args.expected_per_cohort = 2;
        args.min_samples = 2;
        args.required_bad_windows = 1;
        args.temporal_min_samples = 1;
        args.temporal_baseline_windows = 8;
        args.transfer_min_excess_ms = 0.10;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();

        analyze_h2d_pair(
            0,
            0,
            [0.01, 0.01],
            &args,
            &mut histories,
            &mut observability,
        );
        analyze_h2d_pair(
            1,
            0,
            [0.01, 0.05],
            &args,
            &mut histories,
            &mut observability,
        );

        let stats = &observability["batch_h2d"];
        assert_eq!(stats.alerts_emitted, 0);
        assert_eq!(stats.decisions_transfer_excess_below_threshold, 1);
    }

    #[test]
    fn transfer_call_sites_keep_independent_temporal_baselines() {
        let mut args = args();
        args.expected_per_cohort = 2;
        args.min_samples = 2;
        args.required_bad_windows = 1;
        args.temporal_min_samples = 2;
        args.temporal_baseline_windows = 8;
        args.transfer_min_excess_ms = 0.05;
        let mut histories = HashMap::new();
        let mut observability = BTreeMap::new();

        analyze_h2d_pair(
            0,
            0,
            [0.10, 0.10],
            &args,
            &mut histories,
            &mut observability,
        );
        analyze_h2d_pair(
            1,
            0,
            [0.10, 0.10],
            &args,
            &mut histories,
            &mut observability,
        );
        analyze_h2d_pair(
            2,
            1,
            [0.10, 0.50],
            &args,
            &mut histories,
            &mut observability,
        );
        analyze_h2d_pair(
            3,
            0,
            [0.10, 0.50],
            &args,
            &mut histories,
            &mut observability,
        );

        let stats = &observability["batch_h2d"];
        assert_eq!(stats.alerts_emitted, 1);
        assert_eq!(stats.decisions_temporal_baseline_warming, 1);
    }

    #[test]
    fn pairwise_is_only_selected_for_an_expected_two_rank_cohort() {
        let mut args = args();
        args.expected_per_cohort = 2;
        assert_eq!(detection_method(&args, 2), DetectionMethod::PairwiseRatio);
        args.expected_per_cohort = 30;
        assert_eq!(detection_method(&args, 2), DetectionMethod::MedianMad);
        assert_eq!(detection_method(&args, 30), DetectionMethod::MedianMad);
    }

    #[test]
    fn zero_work_units_falls_back_to_raw_elapsed_time() {
        let records = expert_records(&[(10.0, 0), (10.0, 1_000)]);
        assert_eq!(
            analysis_mode(
                "local_expert_compute",
                &records.into_values().collect::<Vec<_>>()
            ),
            AnalysisMode::ElapsedMs
        );
    }

    #[test]
    fn history_requires_consecutive_observations_and_rejects_reordering() {
        let now = Instant::now();
        let args = args();
        let mut history = RankHistory::new(now);
        history.prepare_window(1, now);
        assert_eq!(history.observe_decision(true, &args).bad_windows, 1);
        history.prepare_window(2, now);
        assert_eq!(history.observe_decision(false, &args).bad_windows, 0);
        history.prepare_window(4, now);
        assert_eq!(history.observe_decision(true, &args).bad_windows, 1);
        history.prepare_window(6, now);
        assert_eq!(history.observe_decision(true, &args).bad_windows, 2);
        history.prepare_window(5, now);
        assert_eq!(history.observe_decision(true, &args).bad_windows, 1);
    }

    #[test]
    fn alert_episode_recovers_after_configured_clean_windows() {
        let now = Instant::now();
        let mut args = args();
        args.required_bad_windows = 1;
        args.episode_recovery_windows = 2;
        let mut history = RankHistory::new(now);

        let first = history.observe_decision(true, &args);
        assert!(first.emit_episode);
        assert!(!first.suppressed_active_episode);

        let repeated = history.observe_decision(true, &args);
        assert!(!repeated.emit_episode);
        assert!(repeated.suppressed_active_episode);

        let first_clean = history.observe_decision(false, &args);
        assert!(!first_clean.recovered_episode);
        let recovered = history.observe_decision(false, &args);
        assert!(recovered.recovered_episode);

        let new_episode = history.observe_decision(true, &args);
        assert!(new_episode.emit_episode);
        assert!(!new_episode.suppressed_active_episode);
    }

    #[test]
    fn finalized_window_rejects_late_records() {
        let args = args();
        let now = Instant::now();
        let record = metric(10.0);
        let key = CohortKey::from(&record);
        let mut finalized = HashMap::new();
        finalized.insert(key, now);
        let mut windows = HashMap::new();
        let mut histories = HashMap::new();
        let mut jobs = HashMap::new();
        let mut resources = ResourceCounters::default();
        assert!(!insert_record(
            &mut windows,
            &mut finalized,
            &mut histories,
            &mut jobs,
            &mut resources,
            record,
            now,
            &args
        ));
        assert!(windows.is_empty());
        assert_eq!(resources.late_records_rejected, 1);
    }

    #[test]
    fn observability_counts_cohort_and_decision_reasons() {
        let args = args();
        let mut records = HashMap::new();
        for (rank, value) in [10.0, 10.1, 9.9, 20.0].into_iter().enumerate() {
            let mut record = metric(value);
            record.global_rank = rank as i64;
            records.insert(record.global_rank, record);
        }
        let key = CohortKey::from(records.values().next().unwrap());
        let mut observability = BTreeMap::new();
        assert!(observe_cohort(
            &mut observability,
            &key.region,
            records.len(),
            &args,
        ));
        let now = Instant::now();
        let mut histories = HashMap::new();
        let mut resources = ResourceCounters::default();
        analyze_window(
            &key,
            WindowState {
                first_seen: now,
                records,
            },
            &args,
            &mut histories,
            &mut observability,
            &mut resources,
            &mut IterationGate::default(),
            &mut DeviceDegradationGate::default(),
            None,
            now,
        );

        let stats = &observability["mlp_compute"];
        assert_eq!(stats.cohorts_complete, 1);
        assert_eq!(stats.decisions_ratio_below_threshold, 3);
        assert_eq!(stats.alerts_emitted, 1);
    }
    #[test]
    fn pending_capacity_evicts_oldest_and_tombstones_it() {
        let mut args = args();
        args.max_pending_cohorts = 2;
        let base = Instant::now();
        let mut windows = HashMap::new();
        let mut finalized = HashMap::new();
        let mut histories = HashMap::new();
        let mut jobs = HashMap::new();
        let mut resources = ResourceCounters::default();
        for window_id in 1..=3 {
            let mut record = metric(10.0);
            record.window_id = window_id;
            insert_record(
                &mut windows,
                &mut finalized,
                &mut histories,
                &mut jobs,
                &mut resources,
                record,
                base + Duration::from_millis(window_id),
                &args,
            );
        }
        let mut oldest = metric(10.0);
        oldest.window_id = 1;
        let oldest_key = CohortKey::from(&oldest);
        assert_eq!(windows.len(), 2);
        assert!(!windows.contains_key(&oldest_key));
        assert!(finalized.contains_key(&oldest_key));
        assert_eq!(resources.pending_evicted_capacity, 1);
    }

    #[test]
    fn finalized_and_history_capacities_evict_oldest() {
        let mut args = args();
        args.max_finalized_tombstones = 2;
        args.max_rank_histories = 2;
        let base = Instant::now();
        let mut finalized = HashMap::new();
        let mut histories = HashMap::new();
        let mut resources = ResourceCounters::default();
        for window_id in 1..=3 {
            let mut record = metric(10.0);
            record.window_id = window_id;
            add_finalized(
                &mut finalized,
                &mut resources,
                CohortKey::from(&record),
                base + Duration::from_millis(window_id),
                &args,
            );
            let key = RankHistoryKey {
                job_id: "job".into(),
                hostname: "node".into(),
                global_rank: window_id as i64,
                region: "mlp_compute".into(),
                context: HistoryContext::from_record(&record),
            };
            ensure_history_capacity(&mut histories, &mut resources, &args);
            histories.insert(
                key,
                RankHistory::new(base + Duration::from_millis(window_id)),
            );
        }
        assert_eq!(finalized.len(), 2);
        assert_eq!(histories.len(), 2);
        assert_eq!(resources.finalized_evicted_capacity, 1);
        assert_eq!(resources.rank_histories_evicted_capacity, 1);
    }

    #[test]
    fn parses_linux_rss_and_rejects_zero_limits() {
        assert_eq!(parse_rss_kib("Name:\ta\nVmRSS:\t 9876 kB\n"), Some(9876));
        assert_eq!(parse_rss_kib("Name:\ta\n"), None);
        let mut invalid_args = args();
        invalid_args.max_tcp_connections = 0;
        assert!(invalid_args.validate().is_err());

        let mut pairwise_args = args();
        pairwise_args.expected_per_cohort = 2;
        pairwise_args.min_samples = 1;
        assert!(pairwise_args.validate().is_err());

        let mut temporal_args = args();
        temporal_args.temporal_min_samples = temporal_args.temporal_baseline_windows + 1;
        assert!(temporal_args.validate().is_err());

        let mut explanation_args = args();
        explanation_args.min_explanation_ratio = 1.01;
        assert!(explanation_args.validate().is_err());
    }

    fn observe_device_region(
        gate: &mut DeviceDegradationGate,
        resources: &mut ResourceCounters,
        args: &Args,
        base: Instant,
        window_id: u64,
        region: &str,
        ratio: f64,
    ) {
        let mut record = metric(10.0 * ratio);
        record.window_id = window_id;
        record.iteration_id = window_id as i64;
        record.region = region.to_string();
        gate.observe(
            &record,
            DeviceRegionEvidence {
                region: region.to_string(),
                elapsed_ms: record.elapsed_ms,
                cohort_median_ms: 10.0,
                ratio,
                robust_z: 10.0,
                robust_z_applied: true,
                iteration_id: record.iteration_id,
                microbatch_id: record.microbatch_id,
                vp_stage: record.vp_stage,
                call_index: record.call_index,
            },
            base + Duration::from_millis(window_id),
            resources,
            args,
        );
    }

    #[test]
    fn device_gate_requires_two_primary_regions_for_three_windows() {
        let mut args = args();
        args.ratio_threshold = 1.30;
        args.device_corroborating_ratio_threshold = 1.10;
        args.required_bad_windows = 3;
        let base = Instant::now();
        let mut gate = DeviceDegradationGate::default();
        let mut resources = ResourceCounters::default();
        for window_id in 1..=3 {
            observe_device_region(
                &mut gate,
                &mut resources,
                &args,
                base,
                window_id,
                "mlp_compute",
                1.35,
            );
            observe_device_region(
                &mut gate,
                &mut resources,
                &args,
                base,
                window_id,
                "attention_core_compute",
                1.12,
            );
            observe_device_region(
                &mut gate,
                &mut resources,
                &args,
                base,
                window_id,
                "optimizer_update_compute",
                2.0,
            );
        }
        let alerts = gate.flush_due(base + Duration::from_secs(6), &mut resources, &args);
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].alert_type, "suspected_device_compute_degradation");
        assert_eq!(alerts[0].strongest_ratio, 1.35);
        assert_eq!(alerts[0].corroborating_ratio, 1.12);
        assert_eq!(alerts[0].consecutive_bad_windows, 3);

        for window_id in 4..=6 {
            for region in ["mlp_compute", "attention_core_compute"] {
                observe_device_region(
                    &mut gate,
                    &mut resources,
                    &args,
                    base,
                    window_id,
                    region,
                    1.0,
                );
            }
        }
        assert!(gate
            .flush_due(base + Duration::from_secs(12), &mut resources, &args)
            .is_empty());
        assert_eq!(gate.stats.alert_episodes_recovered, 1);

        for window_id in 7..=9 {
            observe_device_region(
                &mut gate,
                &mut resources,
                &args,
                base,
                window_id,
                "mlp_compute",
                1.35,
            );
            observe_device_region(
                &mut gate,
                &mut resources,
                &args,
                base,
                window_id,
                "attention_core_compute",
                1.12,
            );
        }
        let alerts = gate.flush_due(base + Duration::from_secs(18), &mut resources, &args);
        assert_eq!(alerts.len(), 1);
        assert_eq!(gate.stats.alerts_emitted, 2);
    }

    #[test]
    fn optimizer_is_auxiliary_and_cannot_confirm_device_degradation() {
        let mut args = args();
        args.ratio_threshold = 1.30;
        args.device_corroborating_ratio_threshold = 1.10;
        let base = Instant::now();
        let mut gate = DeviceDegradationGate::default();
        let mut resources = ResourceCounters::default();
        observe_device_region(
            &mut gate,
            &mut resources,
            &args,
            base,
            1,
            "mlp_compute",
            1.40,
        );
        observe_device_region(
            &mut gate,
            &mut resources,
            &args,
            base,
            1,
            "optimizer_update_compute",
            1.80,
        );
        let alerts = gate.flush_due(base + Duration::from_secs(6), &mut resources, &args);
        assert!(alerts.is_empty());
        assert_eq!(gate.stats.windows_inconclusive, 1);
        assert_eq!(gate.stats.windows_evaluated, 0);
    }
}
