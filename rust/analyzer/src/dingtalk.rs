use std::collections::HashMap;
use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use straggler_protocol::NodeAlert;
use tokio::sync::mpsc;
use tokio::time;

use crate::{IterationCandidate, IterationSlowdownAlert};

pub(crate) const WEBHOOK_ENV: &str = "STRAGGLER_DINGTALK_WEBHOOK";
pub(crate) const COOLDOWN_ENV: &str = "STRAGGLER_DINGTALK_COOLDOWN_SECONDS";
const DEFAULT_COOLDOWN_SECONDS: u64 = 300;
const QUEUE_CAPACITY: usize = 256;
const MAX_COOLDOWN_KEYS: usize = 100_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const RETRY_DELAYS: [Duration; 2] = [Duration::from_millis(500), Duration::from_millis(1_500)];

#[derive(Debug, Default)]
struct DingTalkCounters {
    enqueued: AtomicU64,
    sent: AtomicU64,
    failed: AtomicU64,
    suppressed_cooldown: AtomicU64,
    dropped_queue_full: AtomicU64,
    dropped_queue_closed: AtomicU64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct DingTalkCountersSnapshot {
    enabled: bool,
    enqueued: u64,
    sent: u64,
    failed: u64,
    suppressed_cooldown: u64,
    dropped_queue_full: u64,
    dropped_queue_closed: u64,
}

pub(crate) struct DingTalkNotifier {
    sender: Option<mpsc::Sender<QueuedNotification>>,
    counters: Arc<DingTalkCounters>,
    cooldown: Duration,
    cooldown_state: Arc<Mutex<CooldownState>>,
}

impl DingTalkNotifier {
    pub(crate) fn from_env() -> Result<Self> {
        let webhook = match env::var(WEBHOOK_ENV) {
            Ok(value) if !value.trim().is_empty() => value,
            Ok(_) | Err(env::VarError::NotPresent) => return Ok(Self::disabled()),
            Err(env::VarError::NotUnicode(_)) => bail!("{WEBHOOK_ENV} must be valid UTF-8"),
        };
        let webhook =
            Url::parse(webhook.trim()).map_err(|_| anyhow!("{WEBHOOK_ENV} must be a valid URL"))?;
        if webhook.scheme() != "https" {
            bail!("{WEBHOOK_ENV} must use HTTPS");
        }
        let cooldown = match env::var(COOLDOWN_ENV) {
            Ok(value) => Duration::from_secs(
                value
                    .parse::<u64>()
                    .map_err(|_| anyhow!("{COOLDOWN_ENV} must be a non-negative integer"))?,
            ),
            Err(env::VarError::NotPresent) => Duration::from_secs(DEFAULT_COOLDOWN_SECONDS),
            Err(env::VarError::NotUnicode(_)) => bail!("{COOLDOWN_ENV} must be valid UTF-8"),
        };
        let client = Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .context("build DingTalk HTTP client")?;
        let counters = Arc::new(DingTalkCounters::default());
        let cooldown_state = Arc::new(Mutex::new(CooldownState::new()));
        let (sender, receiver) = mpsc::channel(QUEUE_CAPACITY);
        tokio::spawn(run_worker(
            client,
            webhook,
            receiver,
            Arc::clone(&counters),
            Arc::clone(&cooldown_state),
        ));
        eprintln!(
            "straggler-analyzer dingtalk_enabled=true cooldown_seconds={} queue_capacity={}",
            cooldown.as_secs(),
            QUEUE_CAPACITY
        );
        Ok(Self {
            sender: Some(sender),
            counters,
            cooldown,
            cooldown_state,
        })
    }

    pub(crate) fn disabled() -> Self {
        Self {
            sender: None,
            counters: Arc::new(DingTalkCounters::default()),
            cooldown: Duration::ZERO,
            cooldown_state: Arc::new(Mutex::new(CooldownState::new())),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.sender.is_some()
    }

    pub(crate) fn enqueue(&self, alert: &NodeAlert) {
        self.enqueue_notification(DingTalkNotification::Node(Box::new(alert.clone())));
    }

    pub(crate) fn enqueue_iteration(&self, alert: &IterationSlowdownAlert) {
        self.enqueue_notification(DingTalkNotification::Iteration(Box::new(alert.clone())));
    }

    fn enqueue_notification(&self, notification: DingTalkNotification) {
        let Some(sender) = &self.sender else {
            return;
        };
        let key = AlertKey::from(&notification);
        let mut reserved_at = None;
        if self.cooldown > Duration::ZERO {
            let now = Instant::now();
            if let Ok(mut state) = self.cooldown_state.lock() {
                if now.saturating_duration_since(state.last_cleanup) >= Duration::from_secs(60) {
                    let retention = self
                        .cooldown
                        .saturating_mul(2)
                        .max(Duration::from_secs(600));
                    state.last_enqueued.retain(|_, enqueued_at| {
                        now.saturating_duration_since(*enqueued_at) < retention
                    });
                    state.last_cleanup = now;
                }
                if state.last_enqueued.get(&key).is_some_and(|enqueued_at| {
                    now.saturating_duration_since(*enqueued_at) < self.cooldown
                }) {
                    self.counters
                        .suppressed_cooldown
                        .fetch_add(1, Ordering::Relaxed);
                    return;
                }
                if state.last_enqueued.len() >= MAX_COOLDOWN_KEYS {
                    if let Some(oldest) = state
                        .last_enqueued
                        .iter()
                        .min_by_key(|(_, enqueued_at)| **enqueued_at)
                        .map(|(key, _)| key.clone())
                    {
                        state.last_enqueued.remove(&oldest);
                    }
                }
                state.last_enqueued.insert(key.clone(), now);
                reserved_at = Some(now);
            }
        }
        let queued = QueuedNotification {
            notification,
            cooldown_key: key.clone(),
            cooldown_reserved_at: reserved_at,
        };
        match sender.try_send(queued) {
            Ok(()) => {
                self.counters.enqueued.fetch_add(1, Ordering::Relaxed);
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                release_cooldown_reservation(&self.cooldown_state, &key, reserved_at);
                self.counters
                    .dropped_queue_full
                    .fetch_add(1, Ordering::Relaxed);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                release_cooldown_reservation(&self.cooldown_state, &key, reserved_at);
                self.counters
                    .dropped_queue_closed
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn snapshot(&self) -> DingTalkCountersSnapshot {
        DingTalkCountersSnapshot {
            enabled: self.enabled(),
            enqueued: self.counters.enqueued.load(Ordering::Relaxed),
            sent: self.counters.sent.load(Ordering::Relaxed),
            failed: self.counters.failed.load(Ordering::Relaxed),
            suppressed_cooldown: self.counters.suppressed_cooldown.load(Ordering::Relaxed),
            dropped_queue_full: self.counters.dropped_queue_full.load(Ordering::Relaxed),
            dropped_queue_closed: self.counters.dropped_queue_closed.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Debug)]
enum DingTalkNotification {
    Node(Box<NodeAlert>),
    Iteration(Box<IterationSlowdownAlert>),
}

#[derive(Clone, Debug)]
struct QueuedNotification {
    notification: DingTalkNotification,
    cooldown_key: AlertKey,
    cooldown_reserved_at: Option<Instant>,
}

impl DingTalkNotification {
    fn failure_context(&self) -> String {
        match self {
            Self::Node(alert) => format!(
                "job_id={} hostname={} global_rank={} region={}",
                one_line(&alert.job_id),
                one_line(&alert.hostname),
                alert.global_rank,
                one_line(&alert.region),
            ),
            Self::Iteration(alert) => format!(
                "job_id={} iteration_id={} region=iteration_wall_time",
                one_line(&alert.job_id),
                alert.iteration_id,
            ),
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct AlertKey {
    job_id: String,
    hostname: String,
    global_rank: i64,
    region: String,
    alert_type: String,
}

impl From<&DingTalkNotification> for AlertKey {
    fn from(notification: &DingTalkNotification) -> Self {
        match notification {
            DingTalkNotification::Node(alert) => Self {
                job_id: alert.job_id.clone(),
                hostname: alert.hostname.clone(),
                global_rank: alert.global_rank,
                region: alert.region.clone(),
                alert_type: alert.alert_type.clone(),
            },
            DingTalkNotification::Iteration(alert) => Self {
                job_id: alert.job_id.clone(),
                hostname: String::new(),
                global_rank: -1,
                region: "iteration_wall_time".to_string(),
                alert_type: "iteration_slowdown".to_string(),
            },
        }
    }
}

struct CooldownState {
    last_enqueued: HashMap<AlertKey, Instant>,
    last_cleanup: Instant,
}

impl CooldownState {
    fn new() -> Self {
        Self {
            last_enqueued: HashMap::new(),
            last_cleanup: Instant::now(),
        }
    }
}

fn release_cooldown_reservation(
    cooldown_state: &Mutex<CooldownState>,
    key: &AlertKey,
    reserved_at: Option<Instant>,
) {
    let Some(reserved_at) = reserved_at else {
        return;
    };
    if let Ok(mut state) = cooldown_state.lock() {
        if state.last_enqueued.get(key) == Some(&reserved_at) {
            state.last_enqueued.remove(key);
        }
    }
}

async fn run_worker(
    client: Client,
    webhook: Url,
    mut receiver: mpsc::Receiver<QueuedNotification>,
    counters: Arc<DingTalkCounters>,
    cooldown_state: Arc<Mutex<CooldownState>>,
) {
    while let Some(queued) = receiver.recv().await {
        let payload = build_payload(&queued.notification);
        match send_notification(&client, &webhook, &payload).await {
            Ok(()) => {
                counters.sent.fetch_add(1, Ordering::Relaxed);
            }
            Err(reason) => {
                release_cooldown_reservation(
                    &cooldown_state,
                    &queued.cooldown_key,
                    queued.cooldown_reserved_at,
                );
                counters.failed.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "straggler-analyzer dingtalk_notification_failed {} reason={}",
                    queued.notification.failure_context(),
                    reason
                );
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct DingTalkPayload {
    msgtype: &'static str,
    markdown: DingTalkMarkdown,
}

#[derive(Debug, Serialize)]
struct DingTalkMarkdown {
    title: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct DingTalkResponse {
    errcode: i64,
    #[serde(default)]
    errmsg: String,
}

fn build_payload(notification: &DingTalkNotification) -> DingTalkPayload {
    match notification {
        DingTalkNotification::Node(alert) => build_node_payload(alert),
        DingTalkNotification::Iteration(alert) => build_iteration_payload(alert),
    }
}

fn build_node_payload(alert: &NodeAlert) -> DingTalkPayload {
    let robust_z = if alert.robust_z_applied {
        format!("{:.3}", alert.robust_z)
    } else {
        "未启用（pairwise ratio）".to_string()
    };
    let mut lines = vec![
        "### 发现受影响 rank".to_string(),
        String::new(),
        format!("- JOB_ID: `{}`", markdown_inline(&alert.job_id)),
        format!(
            "- 受影响 rank: 节点=`{}`, IP=`{}`, global=`{}`, local=`{}`, PP=`{}`, EP=`{}`, expert-DP=`{}`",
            markdown_inline(&alert.hostname), display_ip(&alert.host_ip), alert.global_rank,
            alert.local_rank, alert.pp_rank, alert.ep_rank, alert.expert_dp_rank
        ),
        format!("- Pair: {}", node_pair_description(alert)),
        format!(
            "- 异常: `{}` / `{}`",
            markdown_inline(&alert.alert_type),
            markdown_inline(&alert.region)
        ),
        format!("- 归因范围: `{}`", attribution_scope_label(&alert.attribution_scope)),
        format!(
            "- 分析: mode=`{}`, method=`{}`",
            markdown_inline(&alert.analysis_mode),
            markdown_inline(&alert.detection_method)
        ),
        format!(
            "- 耗时: `{:.4} ms`, cohort 中位数=`{:.4} ms`, work_units=`{}`",
            alert.elapsed_ms, alert.cohort_median_ms, alert.work_units
        ),
    ];
    if let Some(value) = alert.normalized_ms_per_work_unit {
        lines.push(format!(
            "- 单位工作量耗时: `{value:.8} ms`, cohort 中位数=`{:.8} ms`",
            alert
                .cohort_median_normalized_ms_per_work_unit
                .unwrap_or_default()
        ));
    }
    lines.extend([
        format!(
            "- 判定: ratio=`{:.3}`, baseline=`{:.8}`, robust_z=`{}`",
            alert.ratio, alert.comparison_baseline, robust_z
        ),
        format!(
            "- 去噪: 估算额外耗时=`{:.4} ms`, 动态门槛=`{:.4} ms`, temporal_self_z=`{}`, temporal_peer_z=`{}`, baseline_samples=`{}`",
            alert.estimated_excess_ms,
            alert.dynamic_excess_threshold_ms,
            optional_score(alert.temporal_self_z),
            optional_score(alert.temporal_peer_z),
            alert.temporal_samples,
        ),
        format!(
            "- 连续异常窗口: `{}/{}`, cohort 覆盖=`{}/{}`",
            alert.bad_windows, alert.history_windows, alert.cohort_received, alert.cohort_expected
        ),
        format!(
            "- 执行位置: window=`{}`, iteration=`{}`, microbatch=`{}/{}`, VP=`{}`, call=`{}`",
            alert.window_id,
            alert.iteration_id,
            alert.microbatch_id,
            alert.num_microbatches,
            alert.vp_stage,
            alert.call_index
        ),
    ]);
    DingTalkPayload {
        msgtype: "markdown",
        markdown: DingTalkMarkdown {
            title: "发现受影响 rank 告警".to_string(),
            text: lines.join("\n\n"),
        },
    }
}

fn build_iteration_payload(alert: &IterationSlowdownAlert) -> DingTalkPayload {
    let mut lines = vec![
        "### 发现训练迭代严重变慢".to_string(),
        String::new(),
        format!("- JOB_ID: `{}`", markdown_inline(&alert.job_id)),
        format!("- Iteration: `{}`", alert.iteration_id),
        format!(
            "- 迭代耗时: 实际=`{:.3} ms`, 理论=`{:.3} ms`",
            alert.actual_iteration_ms, alert.expected_iteration_ms
        ),
        format!(
            "- 超出比例: `{:.1}%`, 告警阈值=`{:.1}%`",
            alert.overrun_ratio * 100.0,
            alert.overrun_threshold * 100.0
        ),
        format!(
            "- 连续慢迭代: `{}/{}`",
            alert.consecutive_slow_iterations, alert.required_slow_iterations
        ),
    ];
    if alert.candidates.is_empty() {
        lines.push(
            "- 影响定位: 未发现可关联的受影响 rank；请继续检查通信、数据加载、传输和 optimizer"
                .to_string(),
        );
    } else if alert.impact_confidence_candidates == 0 {
        lines.push(format!(
            "- 影响定位: 高解释度关联=`0`, 统计信号高置信度=`{}`, 最大解释度=`{:.2}%`；以下受影响 rank 与本次慢迭代关联较弱",
            alert.signal_confidence_candidates,
            alert.max_candidate_explanation_ratio * 100.0,
        ));
        lines.push(format!(
            "- 弱相关受影响 rank: Top `{}`",
            alert.candidates.len()
        ));
        for (index, candidate) in alert.candidates.iter().enumerate() {
            lines.push(iteration_candidate_line(index, candidate));
        }
    } else {
        lines.push(format!(
            "- 影响定位: Top `{}` 受影响 rank，高解释度关联=`{}`, 统计信号高置信度=`{}`, 最大解释度=`{:.2}%`",
            alert.candidates.len(),
            alert.impact_confidence_candidates,
            alert.signal_confidence_candidates,
            alert.max_candidate_explanation_ratio * 100.0,
        ));
        for (index, candidate) in alert.candidates.iter().enumerate() {
            lines.push(iteration_candidate_line(index, candidate));
        }
    }
    DingTalkPayload {
        msgtype: "markdown",
        markdown: DingTalkMarkdown {
            title: "发现训练迭代严重变慢".to_string(),
            text: lines.join("\n\n"),
        },
    }
}

fn iteration_candidate_line(index: usize, candidate: &IterationCandidate) -> String {
    format!(
        "  {}. 受影响 rank: 节点=`{}`, IP=`{}`, global=`{}`, local=`{}`, PP=`{}`, EP=`{}`, expert-DP=`{}`, region=`{}`, scope=`{}`, pair={}, ratio=`{:.3}`, 单次额外=`{:.3} ms`, 投影迭代额外=`{:.3} ms`, 解释度=`{:.2}%`, 连续坏窗口=`{}`, signal_confidence=`{}`, impact_confidence=`{}`",
        index + 1,
        markdown_inline(&candidate.hostname),
        display_ip(&candidate.host_ip),
        candidate.global_rank,
        candidate.local_rank,
        candidate.pp_rank,
        candidate.ep_rank,
        candidate.expert_dp_rank,
        markdown_inline(&candidate.region),
        attribution_scope_label(candidate.attribution_scope),
        candidate_pair_description(candidate),
        candidate.ratio,
        candidate.estimated_excess_ms,
        candidate.projected_iteration_excess_ms,
        candidate.explanation_ratio * 100.0,
        candidate.bad_windows,
        candidate.high_confidence,
        candidate.impact_confidence,
    )
}

fn candidate_pair_description(candidate: &IterationCandidate) -> String {
    candidate.pair_peer.as_ref().map_or_else(
        || "`无固定 pair（median/MAD cohort）`".to_string(),
        |peer| {
            format!(
                "`global {} ({} / {}) ↔ global {} ({} / {})`",
                candidate.global_rank,
                markdown_inline(&candidate.hostname),
                display_ip(&candidate.host_ip),
                peer.global_rank,
                markdown_inline(&peer.hostname),
                display_ip(&peer.host_ip),
            )
        },
    )
}

fn node_pair_description(alert: &NodeAlert) -> String {
    alert.pair_peer.as_ref().map_or_else(
        || "`无固定 pair（median/MAD cohort）`".to_string(),
        |peer| {
            format!(
                "`global {} ({} / {}) ↔ global {} ({} / {})`",
                alert.global_rank,
                markdown_inline(&alert.hostname),
                display_ip(&alert.host_ip),
                peer.global_rank,
                markdown_inline(&peer.hostname),
                display_ip(&peer.host_ip),
            )
        },
    )
}

fn attribution_scope_label(scope: &str) -> &str {
    match scope {
        "synchronization_coupled" => "同步耦合（可能是等待方）",
        "auxiliary_synchronization_possible" => "辅助观测（可能包含同步）",
        "direct_compute_observation" => "直接计算观测",
        "direct_transfer_observation" => "直接传输观测",
        _ => "region 观测",
    }
}

fn display_ip(ip: &str) -> &str {
    if ip.is_empty() {
        "unknown"
    } else {
        ip
    }
}

fn optional_score(value: Option<f64>) -> String {
    value
        .map(|score| format!("{score:.3}"))
        .unwrap_or_else(|| "warming".to_string())
}

fn markdown_inline(value: &str) -> String {
    one_line(value).replace('`', "'")
}

fn one_line(value: &str) -> String {
    value.replace(['\r', '\n'], " ")
}

async fn send_notification(
    client: &Client,
    webhook: &Url,
    payload: &DingTalkPayload,
) -> std::result::Result<(), String> {
    let mut last_error = "request was not attempted".to_string();
    for attempt in 0..=RETRY_DELAYS.len() {
        if attempt > 0 {
            time::sleep(RETRY_DELAYS[attempt - 1]).await;
        }
        let response = match client.post(webhook.clone()).json(payload).send().await {
            Ok(response) => response,
            Err(error) => {
                last_error = if error.is_timeout() {
                    "request timeout".to_string()
                } else if error.is_connect() {
                    "connection failed".to_string()
                } else {
                    "request failed".to_string()
                };
                continue;
            }
        };
        let status = response.status();
        if !status.is_success() {
            last_error = format!("HTTP status {}", status.as_u16());
            continue;
        }
        let result = match response.json::<DingTalkResponse>().await {
            Ok(result) => result,
            Err(_) => {
                last_error = "invalid JSON response".to_string();
                continue;
            }
        };
        if result.errcode == 0 {
            return Ok(());
        }
        last_error = format!(
            "DingTalk errcode={} errmsg={}",
            result.errcode,
            one_line(&result.errmsg)
        );
    }
    Err(last_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alert() -> NodeAlert {
        NodeAlert {
            schema_version: 1,
            job_id: "job-123".into(),
            hostname: "train-02".into(),
            host_ip: "10.0.0.26".into(),
            alert_type: "compute_slow_node".into(),
            region: "local_expert_compute".into(),
            global_rank: 10,
            local_rank: 2,
            pp_rank: 0,
            ep_rank: 1,
            expert_dp_rank: 1,
            attribution_role: "affected_rank".into(),
            attribution_scope: "direct_compute_observation".into(),
            pair_peer: Some(straggler_protocol::RankPeer {
                hostname: "train-01".into(),
                host_ip: "10.0.0.18".into(),
                global_rank: 2,
                local_rank: 2,
                pp_rank: 0,
                ep_rank: 1,
                expert_dp_rank: 0,
                elapsed_ms: 10.1,
                work_units: 1024,
            }),
            window_id: 19,
            elapsed_ms: 12.8,
            work_units: 1024,
            analysis_mode: "elapsed_ms_per_work_unit".into(),
            detection_method: "pairwise_ratio".into(),
            robust_z_applied: false,
            comparison_baseline: 0.01,
            normalized_ms_per_work_unit: Some(0.0125),
            cohort_median_normalized_ms_per_work_unit: Some(0.01),
            cohort_median_ms: 10.1,
            ratio: 1.25,
            robust_z: 8.4,
            estimated_excess_ms: 2.7,
            dynamic_excess_threshold_ms: 0.1,
            temporal_self_z: Some(7.1),
            temporal_peer_z: Some(8.2),
            temporal_samples: 16,
            bad_windows: 3,
            history_windows: 5,
            cohort_received: 2,
            cohort_expected: 2,
            iteration_id: 1901,
            microbatch_id: 3,
            num_microbatches: 8,
            vp_stage: 0,
            call_index: 2,
            expected_iteration_ms: None,
            iteration_overrun_ratio: None,
            iteration_warmup: None,
        }
    }

    fn notifier_with_capacity(
        capacity: usize,
        cooldown: Duration,
    ) -> (DingTalkNotifier, mpsc::Receiver<QueuedNotification>) {
        let (sender, receiver) = mpsc::channel(capacity);
        (
            DingTalkNotifier {
                sender: Some(sender),
                counters: Arc::new(DingTalkCounters::default()),
                cooldown,
                cooldown_state: Arc::new(Mutex::new(CooldownState::new())),
            },
            receiver,
        )
    }

    #[test]
    fn cooldown_suppresses_duplicate_before_it_reaches_queue() {
        let (notifier, mut receiver) = notifier_with_capacity(4, Duration::from_secs(300));
        let alert = alert();
        notifier.enqueue(&alert);
        notifier.enqueue(&alert);

        let counters = notifier.snapshot();
        assert_eq!(counters.enqueued, 1);
        assert_eq!(counters.suppressed_cooldown, 1);
        assert!(receiver.try_recv().is_ok());
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn full_queue_releases_cooldown_reservation_for_retry() {
        let (notifier, mut receiver) = notifier_with_capacity(1, Duration::from_secs(300));
        let first = alert();
        let mut second = alert();
        second.global_rank += 1;
        notifier.enqueue(&first);
        notifier.enqueue(&second);
        assert!(receiver.try_recv().is_ok());
        notifier.enqueue(&second);

        let counters = notifier.snapshot();
        assert_eq!(counters.enqueued, 2);
        assert_eq!(counters.dropped_queue_full, 1);
        assert_eq!(counters.suppressed_cooldown, 0);
        let DingTalkNotification::Node(received) = receiver.try_recv().unwrap().notification else {
            panic!("expected node alert");
        };
        assert_eq!(received.global_rank, second.global_rank);
    }

    #[test]
    fn failed_send_releases_cooldown_reservation_for_next_alert() {
        let (notifier, mut receiver) = notifier_with_capacity(2, Duration::from_secs(300));
        let alert = alert();
        notifier.enqueue(&alert);

        let failed = receiver.try_recv().unwrap();
        release_cooldown_reservation(
            &notifier.cooldown_state,
            &failed.cooldown_key,
            failed.cooldown_reserved_at,
        );
        notifier.enqueue(&alert);

        let counters = notifier.snapshot();
        assert_eq!(counters.enqueued, 2);
        assert_eq!(counters.suppressed_cooldown, 0);
        assert!(receiver.try_recv().is_ok());
    }

    #[test]
    fn markdown_contains_keyword_job_and_analysis() {
        let payload = build_payload(&DingTalkNotification::Node(Box::new(alert())));
        assert_eq!(payload.msgtype, "markdown");
        assert!(payload.markdown.title.contains("发现"));
        assert!(payload.markdown.text.contains("发现受影响 rank"));
        assert!(payload.markdown.text.contains("JOB_ID: `job-123`"));
        assert!(payload.markdown.text.contains("IP=`10.0.0.26`"));
        assert!(payload
            .markdown
            .text
            .contains("global 10 (train-02 / 10.0.0.26) ↔ global 2 (train-01 / 10.0.0.18)"));
        assert!(payload.markdown.text.contains("cohort 覆盖=`2/2`"));
    }

    #[test]
    fn untrusted_identity_fields_cannot_break_inline_markdown() {
        let mut alert = alert();
        alert.job_id = "job\n`injected`".into();
        let payload = build_payload(&DingTalkNotification::Node(Box::new(alert)));
        assert!(payload.markdown.text.contains("JOB_ID: `job 'injected'`"));
        assert!(!payload.markdown.text.contains("job\n`injected`"));
    }

    #[test]
    fn iteration_markdown_contains_impact_and_candidate() {
        let node = alert();
        let candidate = IterationCandidate {
            hostname: node.hostname,
            host_ip: node.host_ip,
            global_rank: node.global_rank,
            local_rank: node.local_rank,
            pp_rank: node.pp_rank,
            ep_rank: node.ep_rank,
            expert_dp_rank: node.expert_dp_rank,
            attribution_role: "affected_rank",
            attribution_scope: "direct_compute_observation",
            pair_peer: node.pair_peer,
            region: node.region,
            window_id: node.window_id,
            elapsed_ms: node.elapsed_ms,
            work_units: node.work_units,
            analysis_mode: node.analysis_mode,
            detection_method: node.detection_method,
            comparison_baseline: node.comparison_baseline,
            ratio: node.ratio,
            robust_z: node.robust_z,
            estimated_excess_ms: 2.7,
            dynamic_excess_threshold_ms: 0.1,
            temporal_self_z: Some(7.0),
            temporal_peer_z: Some(8.0),
            temporal_samples: 16,
            bad_windows: node.bad_windows,
            high_confidence: true,
            episode_start: true,
            projected_iteration_excess_ms: 10_800.0,
            explanation_ratio: 0.49,
            causal_confidence: true,
            impact_confidence: true,
            microbatch_id: node.microbatch_id,
            num_microbatches: node.num_microbatches,
            vp_stage: node.vp_stage,
            call_index: node.call_index,
        };
        let alert = IterationSlowdownAlert {
            schema_version: 1,
            event: "straggler_iteration_slowdown",
            job_id: "job-123".into(),
            iteration_id: 1901,
            actual_iteration_ms: 48_200.0,
            expected_iteration_ms: 26_000.0,
            overrun_ratio: 0.8538,
            overrun_threshold: 0.8,
            consecutive_slow_iterations: 3,
            required_slow_iterations: 3,
            signal_confidence_candidates: 1,
            high_confidence_candidates: 1,
            causal_confidence_candidates: 1,
            impact_confidence_candidates: 1,
            max_candidate_explanation_ratio: 0.49,
            candidates: vec![candidate],
        };
        let payload = build_payload(&DingTalkNotification::Iteration(Box::new(alert)));
        assert!(payload.markdown.title.contains("发现"));
        assert!(payload.markdown.text.contains("实际=`48200.000 ms`"));
        assert!(payload.markdown.text.contains("连续慢迭代: `3/3`"));
        assert!(payload.markdown.text.contains("受影响 rank"));
        assert!(payload.markdown.text.contains("global=`10`"));
        assert!(payload.markdown.text.contains("IP=`10.0.0.26`"));
        assert!(payload
            .markdown
            .text
            .contains("global 10 (train-02 / 10.0.0.26) ↔ global 2 (train-01 / 10.0.0.18)"));
        assert!(payload.markdown.text.contains("signal_confidence=`true`"));
        assert!(payload.markdown.text.contains("impact_confidence=`true`"));
        assert!(payload.markdown.text.contains("解释度=`49.00%`"));
    }

    #[test]
    fn iteration_markdown_marks_low_confidence_candidates_as_unattributed() {
        let node = alert();
        let candidate = IterationCandidate {
            hostname: node.hostname,
            host_ip: node.host_ip,
            global_rank: node.global_rank,
            local_rank: node.local_rank,
            pp_rank: node.pp_rank,
            ep_rank: node.ep_rank,
            expert_dp_rank: node.expert_dp_rank,
            attribution_role: "affected_rank",
            attribution_scope: "direct_compute_observation",
            pair_peer: node.pair_peer,
            region: node.region,
            window_id: node.window_id,
            elapsed_ms: node.elapsed_ms,
            work_units: node.work_units,
            analysis_mode: node.analysis_mode,
            detection_method: node.detection_method,
            comparison_baseline: node.comparison_baseline,
            ratio: 1.1,
            robust_z: 1.0,
            estimated_excess_ms: 0.1,
            dynamic_excess_threshold_ms: 0.1,
            temporal_self_z: Some(1.0),
            temporal_peer_z: Some(1.0),
            temporal_samples: 16,
            bad_windows: 0,
            high_confidence: false,
            episode_start: false,
            projected_iteration_excess_ms: 0.4,
            explanation_ratio: 0.000_004_878,
            causal_confidence: false,
            impact_confidence: false,
            microbatch_id: node.microbatch_id,
            num_microbatches: node.num_microbatches,
            vp_stage: node.vp_stage,
            call_index: node.call_index,
        };
        let alert = IterationSlowdownAlert {
            schema_version: 1,
            event: "straggler_iteration_slowdown",
            job_id: "job-123".into(),
            iteration_id: 13,
            actual_iteration_ms: 212.0,
            expected_iteration_ms: 130.0,
            overrun_ratio: 0.63,
            overrun_threshold: 0.1,
            consecutive_slow_iterations: 3,
            required_slow_iterations: 3,
            signal_confidence_candidates: 0,
            high_confidence_candidates: 0,
            causal_confidence_candidates: 0,
            impact_confidence_candidates: 0,
            max_candidate_explanation_ratio: 0.000_004_878,
            candidates: vec![candidate],
        };
        let payload = build_payload(&DingTalkNotification::Iteration(Box::new(alert)));
        assert!(payload.markdown.text.contains("影响定位: 高解释度关联=`0`"));
        assert!(payload.markdown.text.contains("统计信号高置信度=`0`"));
        assert!(payload.markdown.text.contains("与本次慢迭代关联较弱"));
        assert!(payload.markdown.text.contains("弱相关受影响 rank: Top `1`"));
        assert!(!payload.markdown.text.contains("根因"));
    }
}
