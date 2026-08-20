use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use straggler_protocol::{MetricBatch, MetricRecord, NodeAlert};
use tokio::net::UdpSocket;
use tokio::time;

#[derive(Debug, Parser)]
#[command(about = "Node-level analyzer for Megatron compute and D2H stragglers")]
struct Args {
    #[arg(long, default_value = "0.0.0.0:39091")]
    bind: SocketAddr,

    #[arg(long, default_value_t = 48)]
    expected_per_cohort: usize,

    #[arg(long, default_value_t = 8)]
    min_samples: usize,

    #[arg(long, default_value_t = 5_000)]
    window_timeout_ms: u64,

    #[arg(long, default_value_t = 1.10)]
    ratio_threshold: f64,

    #[arg(long, default_value_t = 5.0)]
    robust_z_threshold: f64,

    #[arg(long, default_value_t = 5)]
    history_windows: usize,

    #[arg(long, default_value_t = 3)]
    required_bad_windows: usize,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct CohortKey {
    job_id: String,
    window_id: u64,
    pp_rank: i32,
    ep_rank: i32,
    region: String,
    model_layout_signature: String,
    work_units: u64,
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
            work_units: value.work_units,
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

fn insert_record(
    windows: &mut HashMap<CohortKey, WindowState>,
    finalized: &HashMap<CohortKey, Instant>,
    record: MetricRecord,
) -> bool {
    let key = CohortKey::from(&record);
    if finalized.contains_key(&key) {
        return false;
    }
    windows
        .entry(key)
        .or_insert_with(|| WindowState {
            first_seen: Instant::now(),
            records: HashMap::new(),
        })
        .records
        .insert(record.global_rank, record);
    true
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct RankHistoryKey {
    job_id: String,
    hostname: String,
    global_rank: i64,
    region: String,
}

#[derive(Default)]
struct RankHistory {
    last_window_id: Option<u64>,
    values: VecDeque<bool>,
}

impl RankHistory {
    fn observe(&mut self, window_id: u64, bad: bool, history_windows: usize) -> (usize, usize) {
        let is_forward = self
            .last_window_id
            .map(|last| window_id > last)
            .unwrap_or(true);
        if !is_forward {
            self.values.clear();
        }
        self.last_window_id = Some(window_id);
        self.values.push_back(bad);
        while self.values.len() > history_windows.max(1) {
            self.values.pop_front();
        }
        let consecutive_bad = self.values.iter().rev().take_while(|value| **value).count();
        (consecutive_bad, self.values.len())
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn stats(records: &[MetricRecord]) -> Option<(f64, f64)> {
    if records.is_empty() {
        return None;
    }
    let mut values: Vec<f64> = records.iter().map(|r| r.elapsed_ms).collect();
    let med = median(&mut values);
    let mut deviations: Vec<f64> = values.iter().map(|v| (v - med).abs()).collect();
    let mad = median(&mut deviations);
    Some((med, mad))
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

fn analyze_window(
    key: &CohortKey,
    state: WindowState,
    args: &Args,
    histories: &mut HashMap<RankHistoryKey, RankHistory>,
) {
    let records: Vec<MetricRecord> = state.records.into_values().collect();
    let cohort_received = records.len();
    let Some((med, mad)) = stats(&records) else {
        return;
    };
    if med <= 0.0 {
        return;
    }
    let epsilon = (med.abs() * 1e-9).max(1e-9);
    for record in records {
        let ratio = record.elapsed_ms / med;
        let robust_z = (record.elapsed_ms - med) / (1.4826 * mad + epsilon);
        let bad = ratio >= args.ratio_threshold && robust_z >= args.robust_z_threshold;
        let history_key = RankHistoryKey {
            job_id: record.job_id.clone(),
            hostname: record.hostname.clone(),
            global_rank: record.global_rank,
            region: record.region.clone(),
        };
        let history = histories.entry(history_key).or_default();
        let (bad_windows, history_windows) =
            history.observe(key.window_id, bad, args.history_windows);
        if bad && bad_windows >= args.required_bad_windows.max(1) {
            let alert = NodeAlert {
                schema_version: 1,
                job_id: record.job_id.clone(),
                hostname: record.hostname.clone(),
                alert_type: alert_type(&record.region),
                region: record.region.clone(),
                global_rank: record.global_rank,
                local_rank: record.local_rank,
                pp_rank: record.pp_rank,
                ep_rank: record.ep_rank,
                window_id: key.window_id,
                elapsed_ms: record.elapsed_ms,
                cohort_median_ms: med,
                ratio,
                robust_z,
                bad_windows,
                history_windows,
                cohort_received,
                cohort_expected: args.expected_per_cohort,
                iteration_id: record.iteration_id,
                microbatch_id: record.microbatch_id,
                num_microbatches: record.num_microbatches,
                vp_stage: record.vp_stage,
                call_index: record.call_index,
            };
            if let Ok(line) = serde_json::to_string(&alert) {
                println!("{line}");
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let socket = UdpSocket::bind(args.bind)
        .await
        .with_context(|| format!("bind analyzer UDP {}", args.bind))?;
    let mut buffer = vec![0_u8; 65_507];
    let mut windows: HashMap<CohortKey, WindowState> = HashMap::new();
    let mut finalized: HashMap<CohortKey, Instant> = HashMap::new();
    let mut histories: HashMap<RankHistoryKey, RankHistory> = HashMap::new();
    let mut ticker = time::interval(Duration::from_millis(200));
    ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let timeout = Duration::from_millis(args.window_timeout_ms.max(1));
    let finalized_ttl = timeout.saturating_mul(4).max(Duration::from_secs(60));

    eprintln!("straggler-analyzer bind={}", args.bind);

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = ticker.tick() => {
                finalized.retain(|_, finalized_at| finalized_at.elapsed() < finalized_ttl);
                let mut ready: Vec<CohortKey> = windows
                    .iter()
                    .filter(|(_, state)| {
                        state.records.len() >= args.expected_per_cohort
                            || state.first_seen.elapsed() >= timeout
                    })
                    .map(|(key, _)| key.clone())
                    .collect();
                ready.sort_by_key(|key| key.window_id);
                for key in ready {
                    if let Some(state) = windows.remove(&key) {
                        finalized.insert(key.clone(), Instant::now());
                        if state.records.len() >= args.min_samples {
                            analyze_window(&key, state, &args, &mut histories);
                        }
                    }
                }
            }
            received = socket.recv_from(&mut buffer) => {
                let Ok((size, _peer)) = received else {
                    continue;
                };
                let Ok(batch) = serde_json::from_slice::<MetricBatch>(&buffer[..size]) else {
                    continue;
                };
                for record in batch.records.into_iter().filter(MetricRecord::is_valid) {
                    insert_record(&mut windows, &finalized, record);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metric(value: f64) -> MetricRecord {
        MetricRecord {
            schema_version: 1,
            job_id: "job".into(),
            window_id: 1,
            timestamp_ns: 1,
            hostname: "node".into(),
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
        }
    }

    #[test]
    fn robust_stats_reject_single_slow_value() {
        let values = vec![metric(10.0), metric(10.1), metric(9.9), metric(20.0)];
        let (med, mad) = stats(&values).unwrap();
        assert!((med - 10.05).abs() < 1e-9);
        assert!(mad > 0.0);
        let ratio = values[3].elapsed_ms / med;
        let z = (values[3].elapsed_ms - med) / (1.4826 * mad);
        assert!(ratio > 1.1);
        assert!(z > 5.0);
    }

    #[test]
    fn transfer_regions_have_directional_alert_types() {
        assert_eq!(alert_type("optimizer_d2h"), "d2h_slow_node");
        assert_eq!(alert_type("optimizer_h2d"), "h2d_slow_node");
        assert_eq!(alert_type("mlp_compute"), "compute_slow_node");
    }

    #[test]
    fn history_requires_consecutive_observations_and_rejects_reordering() {
        let mut history = RankHistory::default();
        assert_eq!(history.observe(1, true, 5).0, 1);
        assert_eq!(history.observe(2, false, 5).0, 0);
        assert_eq!(history.observe(4, true, 5).0, 1);
        assert_eq!(history.observe(6, true, 5).0, 2);
        assert_eq!(history.observe(5, true, 5).0, 1);
    }

    #[test]
    fn finalized_window_rejects_late_records() {
        let record = metric(10.0);
        let key = CohortKey::from(&record);
        let mut finalized = HashMap::new();
        finalized.insert(key, Instant::now());
        let mut windows = HashMap::new();

        assert!(!insert_record(&mut windows, &finalized, record));
        assert!(windows.is_empty());
    }
}
