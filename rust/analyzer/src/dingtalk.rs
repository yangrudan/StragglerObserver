use std::collections::{BTreeMap, HashMap, HashSet};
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

use crate::charts::ChartPublisher;
use crate::{IterationCandidate, IterationSlowdownAlert};

pub(crate) const WEBHOOK_ENV: &str = "STRAGGLER_DINGTALK_WEBHOOK";
pub(crate) const COOLDOWN_ENV: &str = "STRAGGLER_DINGTALK_COOLDOWN_SECONDS";
const OUTPUT_DIR_ENV: &str = "OUTPUT_DIR";
const DEFAULT_COOLDOWN_SECONDS: u64 = 300;
const QUEUE_CAPACITY: usize = 256;
const MAX_COOLDOWN_KEYS: usize = 100_000;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const RETRY_DELAYS: [Duration; 2] = [Duration::from_millis(500), Duration::from_millis(1_500)];
const DELIVERY_RETRY_INITIAL_DELAY: Duration = Duration::from_secs(5);
const DELIVERY_RETRY_MAX_DELAY: Duration = Duration::from_secs(60);
#[derive(Clone, Copy)]
struct DeliveryRetryPolicy<'a> {
    request_retry_delays: &'a [Duration],
    initial_delay: Duration,
    max_delay: Duration,
}

#[derive(Debug, Default)]
struct DingTalkCounters {
    enqueued: AtomicU64,
    sent: AtomicU64,
    failed: AtomicU64,
    recovered_after_retry: AtomicU64,
    pending_delivery: AtomicU64,
    suppressed_cooldown: AtomicU64,
    suppressed_pending: AtomicU64,
    dropped_queue_full: AtomicU64,
    dropped_queue_closed: AtomicU64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct DingTalkCountersSnapshot {
    enabled: bool,
    enqueued: u64,
    sent: u64,
    failed: u64,
    recovered_after_retry: u64,
    pending_delivery: u64,
    suppressed_cooldown: u64,
    suppressed_pending: u64,
    dropped_queue_full: u64,
    dropped_queue_closed: u64,
}

pub(crate) struct DingTalkNotifier {
    sender: Option<mpsc::Sender<QueuedNotification>>,
    charts_enabled: bool,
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
        let chart_publisher = ChartPublisher::from_env()?;
        let charts_enabled = chart_publisher.is_some();
        tokio::spawn(run_worker(
            client,
            webhook,
            receiver,
            Arc::clone(&counters),
            Arc::clone(&cooldown_state),
            chart_publisher,
        ));
        eprintln!(
            "straggler-analyzer dingtalk_enabled=true cooldown_seconds={} queue_capacity={} delivery_retry_initial_seconds={} delivery_retry_max_seconds={}",
            cooldown.as_secs(),
            QUEUE_CAPACITY,
            DELIVERY_RETRY_INITIAL_DELAY.as_secs(),
            DELIVERY_RETRY_MAX_DELAY.as_secs(),
        );
        Ok(Self {
            sender: Some(sender),
            charts_enabled,
            counters,
            cooldown,
            cooldown_state,
        })
    }

    pub(crate) fn disabled() -> Self {
        Self {
            sender: None,
            charts_enabled: false,
            counters: Arc::new(DingTalkCounters::default()),
            cooldown: Duration::ZERO,
            cooldown_state: Arc::new(Mutex::new(CooldownState::new())),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.sender.is_some()
    }

    pub(crate) fn charts_enabled(&self) -> bool {
        self.enabled() && self.charts_enabled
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
        let now = Instant::now();
        let mut reserved_at = None;
        let mut pending_reserved = false;
        if let Ok(mut state) = self.cooldown_state.lock() {
            if self.cooldown > Duration::ZERO {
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
            }
            if state.pending.contains(&key) {
                self.counters
                    .suppressed_pending
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            if self.cooldown > Duration::ZERO {
                if state.last_enqueued.len() >= MAX_COOLDOWN_KEYS {
                    if let Some(oldest) = state
                        .last_enqueued
                        .iter()
                        .filter(|(key, _)| !state.pending.contains(*key))
                        .min_by_key(|(_, enqueued_at)| **enqueued_at)
                        .map(|(key, _)| key.clone())
                    {
                        state.last_enqueued.remove(&oldest);
                    }
                }
                state.last_enqueued.insert(key.clone(), now);
                reserved_at = Some(now);
            }
            state.pending.insert(key.clone());
            pending_reserved = true;
        }
        let queued = QueuedNotification {
            notification,
            cooldown_key: key.clone(),
            cooldown_reserved_at: reserved_at,
            pending_reserved,
        };
        self.counters
            .pending_delivery
            .fetch_add(1, Ordering::Relaxed);
        match sender.try_send(queued) {
            Ok(()) => {
                self.counters.enqueued.fetch_add(1, Ordering::Relaxed);
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.counters
                    .pending_delivery
                    .fetch_sub(1, Ordering::Relaxed);
                release_enqueue_reservations(
                    &self.cooldown_state,
                    &key,
                    reserved_at,
                    pending_reserved,
                );
                self.counters
                    .dropped_queue_full
                    .fetch_add(1, Ordering::Relaxed);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                self.counters
                    .pending_delivery
                    .fetch_sub(1, Ordering::Relaxed);
                release_enqueue_reservations(
                    &self.cooldown_state,
                    &key,
                    reserved_at,
                    pending_reserved,
                );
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
            recovered_after_retry: self.counters.recovered_after_retry.load(Ordering::Relaxed),
            pending_delivery: self.counters.pending_delivery.load(Ordering::Relaxed),
            suppressed_cooldown: self.counters.suppressed_cooldown.load(Ordering::Relaxed),
            suppressed_pending: self.counters.suppressed_pending.load(Ordering::Relaxed),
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
    pending_reserved: bool,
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
    pending: HashSet<AlertKey>,
    last_cleanup: Instant,
}

impl CooldownState {
    fn new() -> Self {
        Self {
            last_enqueued: HashMap::new(),
            pending: HashSet::new(),
            last_cleanup: Instant::now(),
        }
    }
}

fn release_enqueue_reservations(
    cooldown_state: &Mutex<CooldownState>,
    key: &AlertKey,
    reserved_at: Option<Instant>,
    pending_reserved: bool,
) {
    if let Ok(mut state) = cooldown_state.lock() {
        if pending_reserved {
            state.pending.remove(key);
        }
        if let Some(reserved_at) = reserved_at {
            if state.last_enqueued.get(key) == Some(&reserved_at) {
                state.last_enqueued.remove(key);
            }
        }
    }
}

fn complete_delivery_reservations(
    cooldown_state: &Mutex<CooldownState>,
    key: &AlertKey,
    reserved_at: Option<Instant>,
    pending_reserved: bool,
) {
    if let Ok(mut state) = cooldown_state.lock() {
        if pending_reserved {
            state.pending.remove(key);
        }
        if reserved_at.is_some() {
            state.last_enqueued.insert(key.clone(), Instant::now());
        }
    }
}

async fn run_worker(
    client: Client,
    webhook: Url,
    receiver: mpsc::Receiver<QueuedNotification>,
    counters: Arc<DingTalkCounters>,
    cooldown_state: Arc<Mutex<CooldownState>>,
    chart_publisher: Option<ChartPublisher>,
) {
    run_worker_with_policy(
        client,
        webhook,
        receiver,
        counters,
        cooldown_state,
        DeliveryRetryPolicy {
            request_retry_delays: &RETRY_DELAYS,
            initial_delay: DELIVERY_RETRY_INITIAL_DELAY,
            max_delay: DELIVERY_RETRY_MAX_DELAY,
        },
        chart_publisher,
    )
    .await;
}

async fn run_worker_with_policy(
    client: Client,
    webhook: Url,
    mut receiver: mpsc::Receiver<QueuedNotification>,
    counters: Arc<DingTalkCounters>,
    cooldown_state: Arc<Mutex<CooldownState>>,
    retry_policy: DeliveryRetryPolicy<'_>,
    chart_publisher: Option<ChartPublisher>,
) {
    while let Some(queued) = receiver.recv().await {
        let mut payload = build_payload(&queued.notification);
        append_chart(&mut payload, &queued.notification, chart_publisher.as_ref()).await;
        let mut failed_rounds = 0_u64;
        let mut retry_delay = retry_policy.initial_delay;
        loop {
            match send_notification(
                &client,
                &webhook,
                &payload,
                retry_policy.request_retry_delays,
            )
            .await
            {
                Ok(()) => {
                    complete_delivery_reservations(
                        &cooldown_state,
                        &queued.cooldown_key,
                        queued.cooldown_reserved_at,
                        queued.pending_reserved,
                    );
                    counters.pending_delivery.fetch_sub(1, Ordering::Relaxed);
                    counters.sent.fetch_add(1, Ordering::Relaxed);
                    if failed_rounds > 0 {
                        counters
                            .recovered_after_retry
                            .fetch_add(1, Ordering::Relaxed);
                        eprintln!(
                            "straggler-analyzer dingtalk_notification_sent_after_retry {} failed_rounds={}",
                            queued.notification.failure_context(),
                            failed_rounds,
                        );
                    }
                    break;
                }
                Err(reason) => {
                    failed_rounds = failed_rounds.saturating_add(1);
                    counters.failed.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "straggler-analyzer dingtalk_notification_retrying {} failed_round={} retry_in_ms={} reason={}",
                        queued.notification.failure_context(),
                        failed_rounds,
                        retry_delay.as_millis(),
                        reason,
                    );
                    time::sleep(retry_delay).await;
                    retry_delay = retry_delay
                        .saturating_mul(2)
                        .min(retry_policy.max_delay.max(retry_policy.initial_delay));
                }
            }
        }
    }
}

async fn append_chart(
    payload: &mut DingTalkPayload,
    notification: &DingTalkNotification,
    publisher: Option<&ChartPublisher>,
) {
    let (Some(publisher), DingTalkNotification::Iteration(alert)) = (publisher, notification)
    else {
        return;
    };
    let Some(snapshot) = alert.chart.clone() else {
        payload
            .markdown
            .text
            .push_str("\n\n- 本轮缺少可用的前向采样，未生成 rank 对比图。");
        return;
    };
    let publisher = publisher.clone();
    let job_id = alert.job_id.clone();
    let iteration_id = alert.iteration_id;
    let result =
        tokio::task::spawn_blocking(move || publisher.publish(&job_id, iteration_id, &snapshot))
            .await;
    match result {
        Ok(Ok(markdown)) => {
            payload.markdown.text.push_str("\n\n");
            payload.markdown.text.push_str(&markdown);
        }
        error => {
            eprintln!(
                "straggler-analyzer dingtalk_chart_failed {} reason={error:?}",
                notification.failure_context()
            );
            payload.markdown.text.push_str(
                "\n\n- rank 对比图生成失败，文字告警正常发送，请检查 Analyzer 图表日志。",
            );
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
    let output_dir = output_dir_from_env();
    build_payload_with_output_dir(notification, output_dir.as_deref())
}

fn build_payload_with_output_dir(
    notification: &DingTalkNotification,
    output_dir: Option<&str>,
) -> DingTalkPayload {
    match notification {
        DingTalkNotification::Node(alert) => build_node_payload(alert, output_dir),
        DingTalkNotification::Iteration(alert) => build_iteration_payload(alert, output_dir),
    }
}

fn output_dir_from_env() -> Option<String> {
    let value = env::var_os(OUTPUT_DIR_ENV)?;
    let value = value.to_string_lossy();
    if value.trim().is_empty() {
        None
    } else {
        Some(value.into_owned())
    }
}

fn append_output_dir(lines: &mut Vec<String>, output_dir: Option<&str>) {
    if let Some(output_dir) = output_dir.filter(|value| !value.trim().is_empty()) {
        lines.push(format!("- OUTPUT_DIR: `{}`", markdown_inline(output_dir)));
    }
}

fn build_node_payload(alert: &NodeAlert, output_dir: Option<&str>) -> DingTalkPayload {
    let robust_z = if alert.robust_z_applied {
        format!("{:.3}", alert.robust_z)
    } else {
        "未启用（pairwise ratio）".to_string()
    };
    let mut lines = vec![
        "### 发现受影响 rank".to_string(),
        String::new(),
        format!("- JOB_ID: `{}`", markdown_inline(&alert.job_id)),
        node_rank_text(alert),
        format!(
            "- 异常: `{}` / `{}`",
            markdown_inline(&alert.alert_type),
            markdown_inline(&alert.region)
        ),
        format!(
            "- 归因范围: `{}`",
            attribution_scope_label(&alert.attribution_scope)
        ),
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
    append_output_dir(&mut lines, output_dir);
    DingTalkPayload {
        msgtype: "markdown",
        markdown: DingTalkMarkdown {
            title: "发现受影响 rank 告警".to_string(),
            text: lines.join("\n\n"),
        },
    }
}

fn build_iteration_payload(
    alert: &IterationSlowdownAlert,
    output_dir: Option<&str>,
) -> DingTalkPayload {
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
    if alert.candidates.is_empty() && alert.topology_residual_candidates.is_empty() {
        lines.push(
            "- 影响定位: 未发现可关联的受影响 rank 或持续拓扑残差；请继续检查通信、数据加载、传输和 optimizer"
                .to_string(),
        );
    } else if alert.impact_confidence_candidates == 0 {
        lines.push(format!(
            "- 影响定位: rank 证据=`{}` 条；高解释度关联=`0`, 统计信号高置信度=`{}`, 最大单项解释度=`{:.2}%`；下方按机器聚合，拓扑偏离及前向/直接计算优先于下游等待，只展示 Top 3",
            alert.candidates.len(),
            alert.signal_confidence_candidates,
            alert.max_candidate_explanation_ratio * 100.0,
        ));
    } else {
        lines.push(format!(
            "- 影响定位: rank 证据=`{}` 条；高解释度关联=`{}`, 统计信号高置信度=`{}`, 最大单项解释度=`{:.2}%`；下方按机器聚合，拓扑偏离及前向/直接计算优先于下游等待，只展示 Top 3",
            alert.candidates.len(),
            alert.impact_confidence_candidates,
            alert.signal_confidence_candidates,
            alert.max_candidate_explanation_ratio * 100.0,
        ));
    }
    let machine_summaries = top_machine_summaries(alert);
    if !machine_summaries.is_empty() {
        lines.push("#### 前 3 名机器级排查候选".to_string());
        lines.push(machine_summaries_text(&machine_summaries));
    }
    lines.push(
        "- 解释度为采样外推估计，可能超过 100%；同步等待与迭代影响不证明故障源。".to_string(),
    );
    append_output_dir(&mut lines, output_dir);
    DingTalkPayload {
        msgtype: "markdown",
        markdown: DingTalkMarkdown {
            title: "发现训练迭代严重变慢".to_string(),
            text: lines.join("\n\n"),
        },
    }
}

struct MachineCandidateSummary<'a> {
    hostname: String,
    host_ip: String,
    rank_candidates: Vec<&'a IterationCandidate>,
    topology: Option<&'a crate::TopologyResidualCandidate>,
}

fn is_primary_machine_evidence(candidate: &IterationCandidate) -> bool {
    matches!(
        candidate.attribution_scope,
        "forward_path_ep_coupled" | "direct_compute_observation" | "direct_transfer_observation"
    )
}

fn machine_evidence_tier(summary: &MachineCandidateSummary<'_>) -> u8 {
    if summary.topology.is_some() {
        return 5;
    }
    if summary
        .rank_candidates
        .iter()
        .any(|candidate| candidate.high_confidence && is_primary_machine_evidence(candidate))
    {
        return 4;
    }
    if summary
        .rank_candidates
        .iter()
        .any(|candidate| candidate.high_confidence)
    {
        return 3;
    }
    if summary
        .rank_candidates
        .iter()
        .any(|candidate| is_primary_machine_evidence(candidate))
    {
        return 2;
    }
    u8::from(!summary.rank_candidates.is_empty())
}

fn top_machine_summaries(alert: &IterationSlowdownAlert) -> Vec<MachineCandidateSummary<'_>> {
    let mut by_host: BTreeMap<String, MachineCandidateSummary<'_>> = BTreeMap::new();
    for candidate in &alert.candidates {
        let entry = by_host
            .entry(candidate.hostname.clone())
            .or_insert_with(|| MachineCandidateSummary {
                hostname: candidate.hostname.clone(),
                host_ip: candidate.host_ip.clone(),
                rank_candidates: Vec::new(),
                topology: None,
            });
        entry.rank_candidates.push(candidate);
    }
    for candidate in &alert.topology_residual_candidates {
        let entry = by_host
            .entry(candidate.hostname.clone())
            .or_insert_with(|| MachineCandidateSummary {
                hostname: candidate.hostname.clone(),
                host_ip: candidate.host_ip.clone(),
                rank_candidates: Vec::new(),
                topology: None,
            });
        if entry
            .topology
            .is_none_or(|existing| candidate.deviation_score > existing.deviation_score)
        {
            entry.topology = Some(candidate);
        }
    }

    let mut summaries: Vec<_> = by_host.into_values().collect();
    summaries.sort_by(|left, right| {
        let rank_impact = |summary: &MachineCandidateSummary<'_>| {
            summary
                .rank_candidates
                .iter()
                .any(|candidate| candidate.impact_confidence)
        };
        let high_confidence_count = |summary: &MachineCandidateSummary<'_>| {
            summary
                .rank_candidates
                .iter()
                .filter(|candidate| candidate.high_confidence)
                .count()
        };
        let max_explanation = |summary: &MachineCandidateSummary<'_>| {
            summary
                .rank_candidates
                .iter()
                .map(|candidate| candidate.explanation_ratio)
                .max_by(f64::total_cmp)
                .unwrap_or(0.0)
        };
        machine_evidence_tier(right)
            .cmp(&machine_evidence_tier(left))
            .then_with(|| rank_impact(right).cmp(&rank_impact(left)))
            .then_with(|| high_confidence_count(right).cmp(&high_confidence_count(left)))
            .then_with(|| {
                right
                    .topology
                    .map_or(0.0, |candidate| candidate.deviation_score)
                    .total_cmp(
                        &left
                            .topology
                            .map_or(0.0, |candidate| candidate.deviation_score),
                    )
            })
            .then_with(|| max_explanation(right).total_cmp(&max_explanation(left)))
            .then_with(|| left.hostname.cmp(&right.hostname))
    });
    summaries.truncate(3);
    summaries
}

fn machine_summaries_text(summaries: &[MachineCandidateSummary<'_>]) -> String {
    summaries
        .iter()
        .enumerate()
        .map(|(index, summary)| {
            let rank_evidence = summary
                .rank_candidates
                .iter()
                .max_by(|left, right| {
                    left.high_confidence
                        .cmp(&right.high_confidence)
                        .then_with(|| left.impact_confidence.cmp(&right.impact_confidence))
                        .then_with(|| left.explanation_ratio.total_cmp(&right.explanation_ratio))
                })
                .map_or_else(
                    || "本轮 rank Top-K 没有该主机候选".to_string(),
                    |candidate| {
                        format!(
                            "rank 证据={}条，高置信度={}条；最强 rank=global{} / {}，signal={}，impact={}，解释度={:.2}%",
                            summary.rank_candidates.len(),
                            summary.rank_candidates.iter().filter(|item| item.high_confidence).count(),
                            candidate.global_rank,
                            markdown_inline(&candidate.region),
                            candidate.high_confidence,
                            candidate.impact_confidence,
                            candidate.explanation_ratio * 100.0,
                        )
                    },
                );
            let topology = summary.topology.map_or_else(String::new, |candidate| {
                let direction = if candidate.signed_residual_ms < 0.0 {
                    "低于"
                } else {
                    "高于"
                };
                format!(
                    "；PP{} callback 变化{}同 PP peer 主机中位数，残差={:+.1} ms（阈值倍数={:.2}x，连续{}轮）",
                    candidate.pp_rank,
                    direction,
                    candidate.signed_residual_ms,
                    candidate.deviation_score,
                    candidate.consecutive_iterations,
                )
            });
            format!(
                "- 机器 #{}：`{}`, IP=`{}`；{}{}。rank 与拓扑证据均不单独证明故障源。",
                index + 1,
                markdown_inline(&summary.hostname),
                markdown_inline(display_ip(&summary.host_ip)),
                rank_evidence,
                topology,
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

struct RankTextEntry<'a> {
    hostname: &'a str,
    host_ip: &'a str,
    global_rank: i64,
    local_rank: i32,
    pp_rank: i32,
    ep_rank: i32,
    expert_dp_rank: i32,
    elapsed_ms: f64,
}

fn node_rank_text(alert: &NodeAlert) -> String {
    let affected = RankTextEntry {
        hostname: &alert.hostname,
        host_ip: &alert.host_ip,
        global_rank: alert.global_rank,
        local_rank: alert.local_rank,
        pp_rank: alert.pp_rank,
        ep_rank: alert.ep_rank,
        expert_dp_rank: alert.expert_dp_rank,
        elapsed_ms: alert.elapsed_ms,
    };
    let mut sections = vec![rank_text_section("受影响 rank", &affected)];
    sections.push(if let Some(peer) = alert.pair_peer.as_ref() {
        rank_text_section(
            "Pair peer",
            &RankTextEntry {
                hostname: &peer.hostname,
                host_ip: &peer.host_ip,
                global_rank: peer.global_rank,
                local_rank: peer.local_rank,
                pp_rank: peer.pp_rank,
                ep_rank: peer.ep_rank,
                expert_dp_rank: peer.expert_dp_rank,
                elapsed_ms: peer.elapsed_ms,
            },
        )
    } else {
        "#### Pair peer\n- 无固定 pair（median/MAD cohort）".to_string()
    });
    sections.join("\n\n")
}

fn rank_text_section(title: &str, entry: &RankTextEntry<'_>) -> String {
    [
        format!("#### {title}"),
        format!(
            "- Rank: global=`{}`, local=`{}`",
            entry.global_rank, entry.local_rank
        ),
        format!(
            "- 节点: `{}`, IP=`{}`",
            markdown_inline(entry.hostname),
            markdown_inline(display_ip(entry.host_ip)),
        ),
        format!(
            "- 拓扑: PP=`{}`, EP=`{}`, expert-DP=`{}`",
            entry.pp_rank, entry.ep_rank, entry.expert_dp_rank,
        ),
        format!("- 耗时: `{:.3} ms`", entry.elapsed_ms),
    ]
    .join("\n")
}

fn attribution_scope_label(scope: &str) -> &str {
    match scope {
        "forward_path_ep_coupled" => "前向路径/EP 耦合（需结合拓扑看传播）",
        "downstream_sync_wait" => "下游同步等待（受影响位置）",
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
    retry_delays: &[Duration],
) -> std::result::Result<(), String> {
    let mut last_error = "request was not attempted".to_string();
    for attempt in 0..=retry_delays.len() {
        if attempt > 0 {
            time::sleep(retry_delays[attempt - 1]).await;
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
    use std::io::{Read, Write};
    use std::net::TcpListener;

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
            tp_rank: 0,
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
                tp_rank: 0,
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
                charts_enabled: false,
                counters: Arc::new(DingTalkCounters::default()),
                cooldown,
                cooldown_state: Arc::new(Mutex::new(CooldownState::new())),
            },
            receiver,
        )
    }

    #[tokio::test]
    async fn iteration_chart_is_appended_and_render_failure_preserves_text_alert() {
        let notification = DingTalkNotification::Iteration(Box::new(IterationSlowdownAlert {
            schema_version: 1,
            event: "straggler_iteration_slowdown",
            job_id: "chart-job".into(),
            iteration_id: 208,
            actual_iteration_ms: 184_216.0,
            expected_iteration_ms: 32_510.0,
            overrun_ratio: 4.66,
            overrun_threshold: 0.2,
            consecutive_slow_iterations: 5,
            required_slow_iterations: 5,
            signal_confidence_candidates: 0,
            high_confidence_candidates: 0,
            impact_confidence_candidates: 0,
            causal_confidence_candidates: 0,
            max_candidate_explanation_ratio: 0.0,
            candidates: Vec::new(),
            topology_residual_candidates: Vec::new(),
            chart: Some(crate::charts::ChartSnapshot {
                points: vec![crate::charts::ChartPoint {
                    rank: 50,
                    hostname: "host".into(),
                    pp: 1,
                    elapsed_ms: 932.3,
                    baseline_ms: Some(85.0),
                }],
                baseline_iterations: vec![200, 201, 202, 203],
                truncated: false,
            }),
        }));
        let directory = std::env::temp_dir().join(format!(
            "straggler-notifier-chart-test-{}",
            std::process::id()
        ));
        let mut publisher = ChartPublisher {
            directory: directory.clone(),
            base_url: Some(Url::parse("https://images.example.test/charts/").unwrap()),
        };
        let mut payload = build_payload_with_output_dir(&notification, Some("/train/output"));
        append_chart(&mut payload, &notification, Some(&publisher)).await;
        assert!(payload
            .markdown
            .text
            .contains("![各 rank 前向耗时对比 1](https://images.example.test/charts/"));
        assert!(
            payload.markdown.text.find("OUTPUT_DIR").unwrap()
                < payload.markdown.text.find("![各 rank").unwrap()
        );

        // A Webhook-only deployment saves a real chart and states the missing mapping.
        publisher.base_url = None;
        let mut local_payload = build_payload_with_output_dir(&notification, None);
        append_chart(&mut local_payload, &notification, Some(&publisher)).await;
        assert!(local_payload
            .markdown
            .text
            .contains("图表文件（Analyzer 所在服务器）"));
        assert!(local_payload
            .markdown
            .text
            .contains(&directory.display().to_string()));
        assert!(!local_payload.markdown.text.contains("!["));

        let blocked = directory.join("not-a-directory");
        std::fs::write(&blocked, "test").unwrap();
        publisher.directory = blocked;
        let mut fallback = build_payload_with_output_dir(&notification, None);
        let original = fallback.markdown.text.clone();
        append_chart(&mut fallback, &notification, Some(&publisher)).await;
        assert!(fallback.markdown.text.starts_with(&original));
        assert!(fallback.markdown.text.contains("文字告警正常发送"));
        std::fs::remove_dir_all(directory).unwrap();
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
    fn pending_delivery_suppresses_duplicate_until_success() {
        let (notifier, mut receiver) = notifier_with_capacity(2, Duration::ZERO);
        let alert = alert();
        notifier.enqueue(&alert);

        let pending = receiver.try_recv().unwrap();
        notifier.enqueue(&alert);
        let counters = notifier.snapshot();
        assert_eq!(counters.enqueued, 1);
        assert_eq!(counters.suppressed_pending, 1);
        assert!(receiver.try_recv().is_err());

        complete_delivery_reservations(
            &notifier.cooldown_state,
            &pending.cooldown_key,
            pending.cooldown_reserved_at,
            pending.pending_reserved,
        );
        notifier
            .counters
            .pending_delivery
            .fetch_sub(1, Ordering::Relaxed);
        notifier.enqueue(&alert);

        let counters = notifier.snapshot();
        assert_eq!(counters.enqueued, 2);
        assert_eq!(counters.suppressed_cooldown, 0);
        assert!(receiver.try_recv().is_ok());
    }

    #[tokio::test]
    async fn worker_keeps_failed_message_and_sends_it_after_recovery() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for request_index in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(1)))
                    .unwrap();
                let mut request = [0_u8; 8192];
                let _ = stream.read(&mut request);
                let (status, body) = if request_index == 0 {
                    ("500 Internal Server Error", "")
                } else {
                    ("200 OK", r#"{"errcode":0,"errmsg":"ok"}"#)
                };
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                stream.flush().unwrap();
            }
        });

        let notification = DingTalkNotification::Node(Box::new(alert()));
        let key = AlertKey::from(&notification);
        let cooldown_state = Arc::new(Mutex::new(CooldownState::new()));
        cooldown_state.lock().unwrap().pending.insert(key.clone());
        let counters = Arc::new(DingTalkCounters::default());
        counters.pending_delivery.store(1, Ordering::Relaxed);
        let (sender, receiver) = mpsc::channel(1);
        sender
            .send(QueuedNotification {
                notification,
                cooldown_key: key.clone(),
                cooldown_reserved_at: None,
                pending_reserved: true,
            })
            .await
            .unwrap();
        drop(sender);

        let client = Client::builder()
            .timeout(Duration::from_secs(1))
            .build()
            .unwrap();
        time::timeout(
            Duration::from_secs(3),
            run_worker_with_policy(
                client,
                Url::parse(&format!("http://{address}")).unwrap(),
                receiver,
                Arc::clone(&counters),
                Arc::clone(&cooldown_state),
                DeliveryRetryPolicy {
                    request_retry_delays: &[],
                    initial_delay: Duration::from_millis(1),
                    max_delay: Duration::from_millis(1),
                },
                None,
            ),
        )
        .await
        .expect("worker should deliver after the server recovers");
        server.join().unwrap();

        assert_eq!(counters.sent.load(Ordering::Relaxed), 1);
        assert_eq!(counters.failed.load(Ordering::Relaxed), 1);
        assert_eq!(counters.recovered_after_retry.load(Ordering::Relaxed), 1);
        assert_eq!(counters.pending_delivery.load(Ordering::Relaxed), 0);
        assert!(!cooldown_state.lock().unwrap().pending.contains(&key));
    }

    #[test]
    fn markdown_contains_keyword_job_and_analysis() {
        let notification = DingTalkNotification::Node(Box::new(alert()));
        let payload = build_payload_with_output_dir(&notification, None);
        assert_eq!(payload.msgtype, "markdown");
        assert!(payload.markdown.title.contains("发现"));
        assert!(payload.markdown.text.contains("发现受影响 rank"));
        assert!(payload.markdown.text.contains("JOB_ID: `job-123`"));
        assert!(payload.markdown.text.contains("#### 受影响 rank"));
        assert!(payload
            .markdown
            .text
            .contains("- Rank: global=`10`, local=`2`"));
        assert!(payload
            .markdown
            .text
            .contains("- 节点: `train-02`, IP=`10.0.0.26`"));
        assert!(payload.markdown.text.contains("#### Pair peer"));
        assert!(payload
            .markdown
            .text
            .contains("- Rank: global=`2`, local=`2`"));
        assert!(payload
            .markdown
            .text
            .contains("- 节点: `train-01`, IP=`10.0.0.18`"));
        assert!(!payload.markdown.text.contains("| ---"));
        assert!(!payload.markdown.text.contains('\u{2194}'));
        assert!(!payload.markdown.text.contains("2194"));
        assert!(payload.markdown.text.contains("cohort 覆盖=`2/2`"));
        assert!(!payload.markdown.text.contains("OUTPUT_DIR"));

        let payload =
            build_payload_with_output_dir(&notification, Some("/mnt/output/job\n`injected`"));
        assert!(payload
            .markdown
            .text
            .ends_with("- OUTPUT_DIR: `/mnt/output/job 'injected'`"));

        let payload = build_payload_with_output_dir(&notification, Some("  \t"));
        assert!(!payload.markdown.text.contains("OUTPUT_DIR"));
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
            attribution_scope: "forward_path_ep_coupled",
            pair_peer: node.pair_peer,
            region: "forward_callback_span".into(),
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
            causal_confidence: false,
            self_baseline_ratio: None,
            source_evidence_regions: Vec::new(),
            impact_confidence: true,
            microbatch_id: node.microbatch_id,
            num_microbatches: node.num_microbatches,
            vp_stage: node.vp_stage,
            call_index: node.call_index,
            self_bad: false,
            self_streak: 0,
            self_high_confidence: false,
            cohort_received: 2,
            role_tags: Vec::new(),
            primary_role: "affected_rank",
        };
        let mut loss_candidate = candidate.clone();
        loss_candidate.hostname = "loss-host".into();
        loss_candidate.host_ip = "10.0.0.27".into();
        loss_candidate.global_rank = 26;
        loss_candidate.region = "loss_callback_span".into();
        loss_candidate.attribution_scope = "downstream_sync_wait";
        loss_candidate.explanation_ratio = 1.0151;
        loss_candidate.projected_iteration_excess_ms = 22_500.0;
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
            signal_confidence_candidates: 2,
            high_confidence_candidates: 2,
            causal_confidence_candidates: 0,
            impact_confidence_candidates: 2,
            max_candidate_explanation_ratio: 1.0151,
            candidates: vec![candidate, loss_candidate],
            topology_residual_candidates: Vec::new(),
            chart: None,
        };
        let notification = DingTalkNotification::Iteration(Box::new(alert));
        let payload = build_payload_with_output_dir(&notification, None);
        assert!(payload.markdown.title.contains("发现"));
        assert!(payload.markdown.text.contains("实际=`48200.000 ms`"));
        assert!(payload.markdown.text.contains("连续慢迭代: `3/3`"));
        assert!(payload.markdown.text.contains("#### 前 3 名机器级排查候选"));
        assert!(payload.markdown.text.contains("机器 #1：`train-02`"));
        assert!(payload.markdown.text.contains("机器 #2：`loss-host`"));
        assert!(payload
            .markdown
            .text
            .contains("rank 证据=1条，高置信度=1条"));
        assert!(payload
            .markdown
            .text
            .contains("global10 / forward_callback_span"));
        assert!(payload
            .markdown
            .text
            .contains("signal=true，impact=true，解释度=49.00%"));
        assert!(!payload.markdown.text.contains("#### 候选 #2"));
        assert!(!payload.markdown.text.contains("| ---"));
        assert!(!payload.markdown.text.contains('\u{2194}'));
        assert!(!payload.markdown.text.contains("2194"));

        let payload = build_payload_with_output_dir(&notification, Some("/output/job-123"));
        assert!(payload
            .markdown
            .text
            .ends_with("- OUTPUT_DIR: `/output/job-123`"));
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
            self_baseline_ratio: None,
            source_evidence_regions: Vec::new(),
            impact_confidence: false,
            microbatch_id: node.microbatch_id,
            num_microbatches: node.num_microbatches,
            vp_stage: node.vp_stage,
            call_index: node.call_index,
            self_bad: false,
            self_streak: 0,
            self_high_confidence: false,
            cohort_received: 2,
            role_tags: Vec::new(),
            primary_role: "affected_rank",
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
            chart: None,
            topology_residual_candidates: vec![crate::TopologyResidualCandidate {
                hostname: "host-2".into(),
                host_ip: "10.0.2.1".into(),
                pp_rank: 1,
                direction: "lower_change_than_peer_hosts",
                host_median_change_ms: 145.0,
                peer_median_change_ms: 260.0,
                signed_residual_ms: -115.0,
                deviation_score: 4.6,
                rank_samples: 8,
                ep_ranks: (0..8).collect(),
                consecutive_iterations: 3,
            }],
        };
        let payload = build_payload(&DingTalkNotification::Iteration(Box::new(alert)));
        assert!(payload.markdown.text.contains("高解释度关联=`0`"));
        assert!(payload.markdown.text.contains("统计信号高置信度=`0`"));
        assert!(payload.markdown.text.contains("rank 证据=`1` 条"));
        assert!(payload.markdown.text.contains("前 3 名机器级排查候选"));
        assert!(payload.markdown.text.contains("host-2"));
        assert!(payload.markdown.text.contains("机器 #1"));
        assert!(payload.markdown.text.contains("连续3轮"));
        assert!(!payload.markdown.text.contains("根因"));
    }
}
