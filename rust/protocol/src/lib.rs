use serde::{Deserialize, Serialize};

pub const ITERATION_WALL_TIME_REGION: &str = "iteration_wall_time";

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct RuntimeTopology {
    pub world_size: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp: Option<usize>,
    pub pp: usize,
    pub ep: usize,
}

impl RuntimeTopology {
    pub fn is_valid(&self) -> bool {
        self.tp
            .map(|tp| tp > 0 && self.world_size % tp == 0)
            .unwrap_or(true)
            && self
                .cp
                .map(|cp| cp > 0 && self.world_size % cp == 0)
                .unwrap_or(true)
            && self.world_size > 0
            && self.pp > 0
            && self.ep > 0
            && self.pp <= self.world_size
            && self.ep <= self.world_size
            && self.world_size % self.pp == 0
            && self.world_size % self.ep == 0
            && self
                .pp
                .checked_mul(self.ep)
                .map(|group| self.world_size % group == 0)
                .unwrap_or(false)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MetricRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_topology: Option<RuntimeTopology>,
    pub schema_version: u16,
    pub job_id: String,
    pub window_id: u64,
    pub timestamp_ns: u64,
    pub hostname: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub host_ip: String,
    pub global_rank: i64,
    pub local_rank: i32,
    #[serde(default = "default_negative_one")]
    pub tp_rank: i32,
    pub pp_rank: i32,
    pub ep_rank: i32,
    pub expert_dp_rank: i32,
    pub model_layout_signature: String,
    pub region: String,
    pub elapsed_ms: f64,
    pub work_units: u64,
    pub provider: String,
    #[serde(default = "default_negative_one")]
    pub iteration_id: i64,
    #[serde(default = "default_negative_one")]
    pub microbatch_id: i32,
    #[serde(default)]
    pub num_microbatches: i32,
    #[serde(default = "default_negative_one")]
    pub vp_stage: i32,
    #[serde(default)]
    pub call_index: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_iteration_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_overrun_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_warmup: Option<u64>,
}

fn default_negative_one<T>() -> T
where
    T: From<i8>,
{
    T::from(-1)
}

impl MetricRecord {
    pub fn is_valid(&self) -> bool {
        self.schema_version == 1
            && !self.job_id.is_empty()
            && self.job_id.len() <= 128
            && !self.hostname.is_empty()
            && self.hostname.len() <= 255
            && self.host_ip.len() <= 64
            && !self.region.is_empty()
            && self.region.len() <= 128
            && self.model_layout_signature.len() <= 256
            && self.provider.len() <= 64
            && self.elapsed_ms.is_finite()
            && self.elapsed_ms >= 0.0
            && self
                .expected_iteration_ms
                .map(|value| value.is_finite() && value > 0.0)
                .unwrap_or(true)
            && self
                .iteration_overrun_ratio
                .map(|value| value.is_finite() && value >= 0.0)
                .unwrap_or(true)
            && (self.region != ITERATION_WALL_TIME_REGION
                || (self.iteration_id >= 0
                    && self.expected_iteration_ms.is_some()
                    && self.iteration_overrun_ratio.is_some()))
    }

    pub fn is_iteration_timing(&self) -> bool {
        self.region == ITERATION_WALL_TIME_REGION
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RankPeer {
    pub hostname: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub host_ip: String,
    pub global_rank: i64,
    pub local_rank: i32,
    #[serde(default = "default_negative_one")]
    pub tp_rank: i32,
    pub pp_rank: i32,
    pub ep_rank: i32,
    pub expert_dp_rank: i32,
    pub elapsed_ms: f64,
    pub work_units: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MetricBatch {
    #[serde(default = "default_schema_version")]
    pub schema_version: u16,
    #[serde(default)]
    pub agent_instance_id: String,
    #[serde(default)]
    pub batch_seq: u64,
    pub agent_hostname: String,
    pub sent_at_ns: u64,
    pub records: Vec<MetricRecord>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BatchAck {
    pub schema_version: u16,
    pub agent_instance_id: String,
    pub batch_seq: u64,
}

fn default_schema_version() -> u16 {
    1
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct NodeAlert {
    pub schema_version: u16,
    pub job_id: String,
    pub hostname: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub host_ip: String,
    pub alert_type: String,
    pub region: String,
    pub global_rank: i64,
    pub local_rank: i32,
    #[serde(default = "default_negative_one")]
    pub tp_rank: i32,
    pub pp_rank: i32,
    pub ep_rank: i32,
    #[serde(default)]
    pub expert_dp_rank: i32,
    #[serde(default = "default_attribution_role")]
    pub attribution_role: String,
    #[serde(default = "default_attribution_scope")]
    pub attribution_scope: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_peer: Option<RankPeer>,
    pub window_id: u64,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub work_units: u64,
    #[serde(default = "default_analysis_mode")]
    pub analysis_mode: String,
    #[serde(default = "default_detection_method")]
    pub detection_method: String,
    #[serde(default = "default_true")]
    pub robust_z_applied: bool,
    #[serde(default)]
    pub comparison_baseline: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized_ms_per_work_unit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cohort_median_normalized_ms_per_work_unit: Option<f64>,
    pub cohort_median_ms: f64,
    pub ratio: f64,
    pub robust_z: f64,
    #[serde(default)]
    pub estimated_excess_ms: f64,
    #[serde(default)]
    pub dynamic_excess_threshold_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_self_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_peer_z: Option<f64>,
    #[serde(default)]
    pub temporal_samples: usize,
    pub bad_windows: usize,
    pub history_windows: usize,
    pub cohort_received: usize,
    pub cohort_expected: usize,
    pub iteration_id: i64,
    pub microbatch_id: i32,
    pub num_microbatches: i32,
    pub vp_stage: i32,
    pub call_index: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_iteration_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_overrun_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iteration_warmup: Option<u64>,
}

fn default_analysis_mode() -> String {
    "elapsed_ms".to_string()
}

fn default_detection_method() -> String {
    "median_mad".to_string()
}

fn default_attribution_role() -> String {
    "affected_rank".to_string()
}

fn default_attribution_scope() -> String {
    "region_observation".to_string()
}

fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_runtime_topology_preserves_unknown_tp_and_rejects_invalid_dimensions() {
        let mut topology: RuntimeTopology =
            serde_json::from_str(r#"{"world_size":64,"pp":4,"ep":8}"#).unwrap();
        assert_eq!(topology.tp, None);
        assert_eq!(topology.cp, None);
        assert!(topology.is_valid());
        topology.tp = Some(0);
        assert!(!topology.is_valid());
        topology.tp = Some(3);
        assert!(!topology.is_valid());
        topology.tp = Some(2);
        topology.world_size = 16;
        assert!(!topology.is_valid());
    }

    #[test]
    fn metric_round_trip() {
        let metric = MetricRecord {
            tp_rank: 1,
            runtime_topology: Some(RuntimeTopology {
                world_size: 64,
                tp: Some(2),
                cp: Some(1),
                pp: 4,
                ep: 8,
            }),
            schema_version: 1,
            job_id: "job".into(),
            window_id: 7,
            timestamp_ns: 9,
            hostname: "node".into(),
            host_ip: "10.0.0.2".into(),
            global_rank: 1,
            local_rank: 1,
            pp_rank: 2,
            ep_rank: 3,
            expert_dp_rank: 4,
            model_layout_signature: "layout".into(),
            region: "mlp_compute".into(),
            elapsed_ms: 1.5,
            work_units: 1024,
            provider: "musa".into(),
            iteration_id: 5,
            microbatch_id: 2,
            num_microbatches: 8,
            vp_stage: 0,
            call_index: 3,
            expected_iteration_ms: Some(26_000.0),
            iteration_overrun_ratio: Some(0.8),
            iteration_warmup: Some(5),
        };
        let payload = serde_json::to_vec(&metric).unwrap();
        let decoded: MetricRecord = serde_json::from_slice(&payload).unwrap();
        assert!(decoded.is_valid());
        assert_eq!(decoded.window_id, 7);
        assert_eq!(decoded.tp_rank, 1);
        assert_eq!(decoded.runtime_topology.as_ref().unwrap().tp, Some(2));
        assert_eq!(decoded.runtime_topology.as_ref().unwrap().world_size, 64);
        assert_eq!(decoded.host_ip, "10.0.0.2");
    }

    #[test]
    fn rejects_oversized_identity_fields() {
        let mut metric = MetricRecord {
            tp_rank: -1,
            runtime_topology: None,
            schema_version: 1,
            job_id: "job".into(),
            window_id: 0,
            timestamp_ns: 0,
            hostname: "node".into(),
            host_ip: String::new(),
            global_rank: 0,
            local_rank: 0,
            pp_rank: 0,
            ep_rank: 0,
            expert_dp_rank: 0,
            model_layout_signature: "layout".into(),
            region: "region".into(),
            elapsed_ms: 1.0,
            work_units: 1,
            provider: "provider".into(),
            iteration_id: -1,
            microbatch_id: -1,
            num_microbatches: 0,
            vp_stage: -1,
            call_index: 0,
            expected_iteration_ms: None,
            iteration_overrun_ratio: None,
            iteration_warmup: None,
        };
        metric.job_id = "x".repeat(129);
        assert!(!metric.is_valid());
        metric.job_id = "job".into();
        metric.hostname = "x".repeat(256);
        assert!(!metric.is_valid());
        metric.hostname = "node".into();
        metric.provider = "x".repeat(65);
        assert!(!metric.is_valid());
    }

    #[test]
    fn legacy_alert_defaults_analysis_and_detection_metadata() {
        let payload = br#"{
            "schema_version":1,"job_id":"job","hostname":"node",
            "alert_type":"compute_slow_node","region":"mlp_compute",
            "global_rank":1,"local_rank":1,"pp_rank":0,"ep_rank":0,
            "window_id":7,"elapsed_ms":12.0,"cohort_median_ms":10.0,
            "ratio":1.2,"robust_z":6.0,"bad_windows":3,"history_windows":5,
            "cohort_received":30,"cohort_expected":30,"iteration_id":9,
            "microbatch_id":1,"num_microbatches":4,"vp_stage":0,"call_index":2
        }"#;
        let decoded: NodeAlert = serde_json::from_slice(payload).unwrap();
        assert_eq!(decoded.work_units, 0);
        assert_eq!(decoded.analysis_mode, "elapsed_ms");
        assert_eq!(decoded.detection_method, "median_mad");
        assert!(decoded.robust_z_applied);
        assert_eq!(decoded.comparison_baseline, 0.0);
        assert_eq!(decoded.estimated_excess_ms, 0.0);
        assert_eq!(decoded.dynamic_excess_threshold_ms, 0.0);
        assert_eq!(decoded.temporal_self_z, None);
        assert_eq!(decoded.temporal_peer_z, None);
        assert_eq!(decoded.temporal_samples, 0);
        assert_eq!(decoded.expected_iteration_ms, None);
        assert_eq!(decoded.iteration_overrun_ratio, None);
        assert_eq!(decoded.iteration_warmup, None);
        assert_eq!(decoded.host_ip, "");
        assert_eq!(decoded.expert_dp_rank, 0);
        assert_eq!(decoded.attribution_role, "affected_rank");
        assert_eq!(decoded.attribution_scope, "region_observation");
        assert!(decoded.pair_peer.is_none());
    }

    #[test]
    fn legacy_metric_defaults_execution_metadata() {
        let payload = br#"{
            "schema_version":1,"job_id":"job","window_id":7,"timestamp_ns":9,
            "hostname":"node","global_rank":1,"local_rank":1,"pp_rank":2,
            "ep_rank":3,"expert_dp_rank":4,"model_layout_signature":"layout",
            "region":"mlp_compute","elapsed_ms":1.5,"work_units":1024,
            "provider":"musa"
        }"#;
        let decoded: MetricRecord = serde_json::from_slice(payload).unwrap();
        assert_eq!(decoded.iteration_id, -1);
        assert_eq!(decoded.microbatch_id, -1);
        assert_eq!(decoded.num_microbatches, 0);
        assert_eq!(decoded.vp_stage, -1);
        assert_eq!(decoded.call_index, 0);
        assert_eq!(decoded.host_ip, "");
        assert_eq!(decoded.expected_iteration_ms, None);
        assert_eq!(decoded.iteration_overrun_ratio, None);
        assert_eq!(decoded.iteration_warmup, None);
    }

    #[test]
    fn validates_iteration_timing_configuration() {
        let payload = br#"{
            "schema_version":1,"job_id":"job","window_id":7,"timestamp_ns":9,
            "hostname":"node","global_rank":0,"local_rank":0,"pp_rank":0,
            "ep_rank":0,"expert_dp_rank":0,"model_layout_signature":"layout",
            "region":"iteration_wall_time","elapsed_ms":46800.0,"work_units":0,
            "provider":"host_wall_clock","iteration_id":7,
            "expected_iteration_ms":26000.0,"iteration_overrun_ratio":0.8,
            "iteration_warmup":5
        }"#;
        let decoded: MetricRecord = serde_json::from_slice(payload).unwrap();
        assert!(decoded.is_valid());
        assert!(decoded.is_iteration_timing());
    }
}
