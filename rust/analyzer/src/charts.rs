//! Bounded, candidate-independent samples for the chart attached to iteration alerts.
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use reqwest::Url;
use straggler_protocol::MetricRecord;

const HEALTHY_ITERATIONS: usize = 4;
const MAX_JOBS: usize = 4;
const MAX_PENDING_ITERATIONS: usize = 4;
const MAX_RANKS: usize = 4096;
const MAX_SAMPLES: usize = 4;
const ROWS_PER_PANEL: usize = 32;
const MAX_PANELS: usize = 16;
const MAX_FILES: usize = 128;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct RankIdentity {
    rank: i64,
    hostname: String,
    layout: String,
    pp: i32,
    ep: i32,
    dp: i32,
}

#[derive(Debug)]
struct RankSamples {
    identity: RankIdentity,
    // A retransmission of the same sampled call must not skew its median.
    values: BTreeMap<(u64, i32, i32, i32), f64>,
}

type IterationSamples = BTreeMap<i64, RankSamples>;

struct HealthyIteration {
    iteration_id: i64,
    values: BTreeMap<RankIdentity, f64>,
}

struct JobSamples {
    last_seen: Instant,
    last_finalized: i64,
    pending: BTreeMap<i64, IterationSamples>,
    healthy: VecDeque<HealthyIteration>,
}

#[derive(Default)]
pub(crate) struct ChartStore {
    jobs: HashMap<String, JobSamples>,
}

#[derive(Clone, Debug)]
pub(crate) struct ChartPoint {
    pub(crate) rank: i64,
    pub(crate) hostname: String,
    pub(crate) pp: i32,
    pub(crate) elapsed_ms: f64,
    pub(crate) baseline_ms: Option<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct ChartSnapshot {
    pub(crate) points: Vec<ChartPoint>,
    pub(crate) baseline_iterations: Vec<i64>,
    pub(crate) truncated: bool,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        values[mid - 1] / 2.0 + values[mid] / 2.0
    } else {
        values[mid]
    }
}

impl ChartStore {
    pub(crate) fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    pub(crate) fn observe(&mut self, record: &MetricRecord, now: Instant) {
        if record.region != "forward_callback_span"
            || record.iteration_id < 0
            || record.iteration_id < record.iteration_warmup.unwrap_or(0) as i64
            || !record.elapsed_ms.is_finite()
            || record.elapsed_ms < 0.0
        {
            return;
        }
        if !self.jobs.contains_key(&record.job_id) && self.jobs.len() >= MAX_JOBS {
            if let Some(oldest) = self
                .jobs
                .iter()
                .min_by_key(|(_, job)| job.last_seen)
                .map(|(id, _)| id.clone())
            {
                self.jobs.remove(&oldest);
            }
        }
        let job = self
            .jobs
            .entry(record.job_id.clone())
            .or_insert_with(|| JobSamples {
                last_seen: now,
                last_finalized: -1,
                pending: BTreeMap::new(),
                healthy: VecDeque::new(),
            });
        job.last_seen = now;
        if record.iteration_id <= job.last_finalized {
            return;
        }
        let iteration = job.pending.entry(record.iteration_id).or_default();
        if iteration.len() < MAX_RANKS || iteration.contains_key(&record.global_rank) {
            let rank = iteration
                .entry(record.global_rank)
                .or_insert_with(|| RankSamples {
                    identity: RankIdentity {
                        rank: record.global_rank,
                        hostname: record.hostname.clone(),
                        layout: record.model_layout_signature.clone(),
                        pp: record.pp_rank,
                        ep: record.ep_rank,
                        dp: record.expert_dp_rank,
                    },
                    values: BTreeMap::new(),
                });
            let call = (
                record.window_id,
                record.microbatch_id,
                record.vp_stage,
                record.call_index,
            );
            if rank.values.len() < MAX_SAMPLES || rank.values.contains_key(&call) {
                rank.values.insert(call, record.elapsed_ms);
            }
        }
        while job.pending.len() > MAX_PENDING_ITERATIONS {
            job.pending.pop_first();
        }
    }

    /// Called in iteration order after the normal correlation wait, for *all* timings.
    pub(crate) fn finish(
        &mut self,
        job_id: &str,
        iteration_id: i64,
        slow: bool,
    ) -> Option<ChartSnapshot> {
        let job = self.jobs.get_mut(job_id)?;
        if iteration_id <= job.last_finalized {
            return None;
        }
        job.last_finalized = iteration_id;
        let samples = job.pending.remove(&iteration_id)?;
        if !slow {
            let values = samples
                .into_values()
                .map(|sample| {
                    let value = median(&mut sample.values.into_values().collect::<Vec<_>>());
                    (sample.identity, value)
                })
                .collect();
            job.healthy.push_back(HealthyIteration {
                iteration_id,
                values,
            });
            while job.healthy.len() > HEALTHY_ITERATIONS {
                job.healthy.pop_front();
            }
            return None;
        }
        let truncated = samples.len() >= MAX_RANKS;
        let mut used_iterations = HashSet::new();
        let points = samples
            .into_values()
            .map(|sample| {
                let mut history = Vec::new();
                for healthy in &job.healthy {
                    if healthy.iteration_id < iteration_id {
                        if let Some(value) = healthy.values.get(&sample.identity) {
                            history.push(*value);
                            used_iterations.insert(healthy.iteration_id);
                        }
                    }
                }
                ChartPoint {
                    rank: sample.identity.rank,
                    hostname: sample.identity.hostname,
                    pp: sample.identity.pp,
                    elapsed_ms: median(&mut sample.values.into_values().collect::<Vec<_>>()),
                    baseline_ms: (!history.is_empty()).then(|| median(&mut history)),
                }
            })
            .collect();
        let mut baseline_iterations: Vec<_> = used_iterations.into_iter().collect();
        baseline_iterations.sort_unstable();
        Some(ChartSnapshot {
            points,
            baseline_iterations,
            truncated,
        })
    }

    pub(crate) fn gc(&mut self, now: Instant, ttl: Duration) {
        self.jobs
            .retain(|_, job| now.saturating_duration_since(job.last_seen) < ttl);
    }

    pub(crate) fn remove_jobs(&mut self, jobs: &HashSet<String>) {
        self.jobs.retain(|id, _| !jobs.contains(id));
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ChartPublisher {
    pub(crate) directory: PathBuf,
    pub(crate) base_url: Option<Url>,
}

impl ChartPublisher {
    pub(crate) fn from_env() -> Result<Option<Self>> {
        if let Ok(value) = std::env::var("STRAGGLER_DINGTALK_CHART_ENABLED") {
            match value.trim() {
                "0" | "false" => return Ok(None),
                "1" | "true" => {}
                _ => bail!("STRAGGLER_DINGTALK_CHART_ENABLED must be true/false or 1/0"),
            }
        }
        let directory = std::env::var_os("STRAGGLER_DINGTALK_CHART_DIR")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                analyzer_log_directory().unwrap_or_else(|| {
                    std::env::var_os("OUTPUT_DIR")
                        .filter(|path| !path.is_empty())
                        .map(PathBuf::from)
                        .unwrap_or_else(|| PathBuf::from("."))
                        .join("straggler-charts")
                })
            });
        let base_url = match std::env::var("STRAGGLER_DINGTALK_CHART_BASE_URL") {
            Ok(value) if !value.trim().is_empty() => {
                let mut url = Url::parse(value.trim()).context(
                    "STRAGGLER_DINGTALK_CHART_BASE_URL must be an HTTP(S) directory URL",
                )?;
                if !matches!(url.scheme(), "http" | "https")
                    || url.host_str().is_none()
                    || url.query().is_some()
                    || url.fragment().is_some()
                    || !url.username().is_empty()
                    || url.password().is_some()
                {
                    bail!("STRAGGLER_DINGTALK_CHART_BASE_URL must be an HTTP(S) directory URL without credentials, query or fragment");
                }
                if !url.path().ends_with('/') {
                    url.set_path(&format!("{}/", url.path()));
                }
                Some(url)
            }
            Ok(_) | Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error.into()),
        };
        Ok(Some(Self {
            directory,
            base_url,
        }))
    }

    /// CPU rendering and file I/O run on the notification worker's blocking pool.
    pub(crate) fn publish(
        &self,
        job_id: &str,
        iteration: i64,
        chart: &ChartSnapshot,
    ) -> Result<String> {
        let panels = selected_panels(chart);
        if panels.is_empty() {
            return Ok(String::new());
        }
        std::fs::create_dir_all(&self.directory).context("create chart output directory")?;
        let directory = std::fs::canonicalize(&self.directory)
            .context("resolve absolute chart output directory")?;
        let hash = job_id.bytes().fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        });
        let prefix = format!("straggler-chart-{hash:016x}-iteration-{iteration}");
        let mut markdown = vec!["#### 各 rank 前向耗时对比".to_string(),
            "灰色为此前正常迭代的自身历史中位数，蓝色为告警迭代；展示有明显变化的 PP 全组及组内正常对照，不受机器 Top 3 截断。柱值为采样回调耗时，不是整轮总耗时；图表变化不单独证明故障源。".to_string()];
        if chart.baseline_iterations.is_empty() {
            markdown.push("缺少此前正常迭代历史，仅显示本轮实际耗时。".to_string());
        }
        let mut paths = Vec::new();
        let mut font_options = resvg::usvg::Options::default();
        font_options
            .fontdb_mut()
            .load_font_data(include_bytes!("../assets/chart-font.ttf").to_vec());
        font_options.font_family = "Straggler Chart".to_string();
        for (index, page) in panels.chunks(2).enumerate() {
            let svg = render_svg(job_id, iteration, chart, page);
            let tree =
                resvg::usvg::Tree::from_str(&svg, &font_options).context("parse rank chart SVG")?;
            let size = tree.size().to_int_size();
            let mut pixmap = resvg::tiny_skia::Pixmap::new(size.width(), size.height())
                .context("allocate rank chart image")?;
            resvg::render(
                &tree,
                resvg::tiny_skia::Transform::identity(),
                &mut pixmap.as_mut(),
            );
            let filename = format!("{prefix}-{}.png", index + 1);
            let path = directory.join(&filename);
            let temporary = path.with_extension("png.tmp");
            pixmap
                .save_png(&temporary)
                .context("write rank chart PNG")?;
            std::fs::rename(&temporary, &path).context("publish rank chart PNG")?;
            if let Some(base) = &self.base_url {
                let url = base.join(&filename)?;
                markdown.push(format!(
                    "![各 rank 前向耗时对比 {}]({})",
                    index + 1,
                    url.as_str()
                ));
            }
            paths.push(path);
        }
        markdown.push("图表文件（Analyzer 所在服务器）：".to_string());
        for (index, path) in paths.iter().enumerate() {
            markdown.push(format!("- 图片 {}：`{}`", index + 1, path.display()));
        }
        if let Err(error) = cleanup(&directory, &paths) {
            eprintln!("straggler-analyzer chart_cleanup_failed reason={error}");
        }
        Ok(markdown.join("\n\n"))
    }
}

fn analyzer_log_directory() -> Option<PathBuf> {
    // Covers direct shell redirection even when the release launcher is not used.
    // Pipes (e.g. tee/journald), terminals and /dev/null are not regular log files.
    file_output_directory(
        ["/proc/self/fd/1", "/proc/self/fd/2"]
            .into_iter()
            .filter_map(|fd| std::fs::read_link(fd).ok()),
    )
}

fn file_output_directory(paths: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    paths.into_iter().find_map(|path| {
        (path.is_absolute() && path.is_file())
            .then(|| path.parent().map(Path::to_path_buf))
            .flatten()
    })
}

struct Panel<'a> {
    pp: i32,
    points: Vec<&'a ChartPoint>,
}

fn changed(point: &ChartPoint) -> bool {
    point
        .baseline_ms
        .is_some_and(|baseline| (point.elapsed_ms - baseline).abs() >= 25.0_f64.max(baseline * 0.2))
}

fn selected_panels(chart: &ChartSnapshot) -> Vec<Panel<'_>> {
    let mut groups: BTreeMap<i32, Vec<_>> = BTreeMap::new();
    for point in &chart.points {
        groups.entry(point.pp).or_default().push(point);
    }
    let has_changes = chart.points.iter().any(changed);
    let mut groups: Vec<_> = groups
        .into_iter()
        .filter(|(_, points)| !has_changes || points.iter().any(|point| changed(point)))
        .collect();
    // On large jobs retain the most affected stages before splitting into 32-row panels.
    groups.sort_by(|(left_pp, left), (right_pp, right)| {
        let score = |points: &[&ChartPoint]| {
            points
                .iter()
                .map(|point| (point.elapsed_ms - point.baseline_ms.unwrap_or(0.0)).abs())
                .fold(0.0_f64, f64::max)
        };
        score(right)
            .total_cmp(&score(left))
            .then_with(|| left_pp.cmp(right_pp))
    });
    let mut panels = Vec::new();
    for (pp, mut points) in groups {
        points.sort_by_key(|point| point.rank);
        for chunk in points.chunks(ROWS_PER_PANEL) {
            panels.push(Panel {
                pp,
                points: chunk.to_vec(),
            });
            if panels.len() == MAX_PANELS {
                return panels;
            }
        }
    }
    panels
}

fn xml(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn text(svg: &mut String, x: f64, y: f64, size: u32, color: &str, value: &str) {
    let _ = write!(
        svg,
        "<text x='{x}' y='{y}' font-size='{size}' fill='{color}'>{}</text>",
        xml(value)
    );
}

fn rect(svg: &mut String, x: f64, y: f64, w: f64, h: f64, color: &str) {
    let _ = write!(
        svg,
        "<rect x='{x}' y='{y}' width='{w}' height='{h}' fill='{color}'/>"
    );
}

fn render_svg(job: &str, iteration: i64, chart: &ChartSnapshot, panels: &[Panel<'_>]) -> String {
    let rows = panels
        .iter()
        .map(|panel| panel.points.len())
        .max()
        .unwrap_or(1);
    let width = if panels.len() == 1 { 1000 } else { 1800 };
    let height = 310 + rows * 30;
    let mut svg = format!("<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' font-family='Straggler Chart'>");
    rect(&mut svg, 0.0, 0.0, width as f64, height as f64, "#faf8f2");
    text(
        &mut svg,
        45.0,
        48.0,
        28,
        "#243f4a",
        &format!("各 rank 前向耗时对比 · 告警迭代 {iteration}"),
    );
    text(
        &mut svg,
        45.0,
        78.0,
        15,
        "#62747a",
        &format!("JOB_ID: {}", job.chars().take(100).collect::<String>()),
    );
    let history = if chart.baseline_iterations.is_empty() {
        "无正常历史".into()
    } else {
        chart
            .baseline_iterations
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    text(
        &mut svg,
        45.0,
        106.0,
        15,
        "#62747a",
        &format!("正常对照迭代：{history}；同一迭代重复采样先取中位数"),
    );
    rect(&mut svg, 45.0, 125.0, 28.0, 12.0, "#d9dedc");
    text(&mut svg, 83.0, 137.0, 16, "#435b65", "正常历史");
    rect(&mut svg, 210.0, 125.0, 28.0, 12.0, "#527c8b");
    text(&mut svg, 248.0, 137.0, 16, "#435b65", "告警迭代");
    let max_value = panels
        .iter()
        .flat_map(|panel| &panel.points)
        .map(|point| point.elapsed_ms.max(point.baseline_ms.unwrap_or(0.0)))
        .fold(1.0_f64, f64::max);
    let axis_max = (max_value * 1.15).max(1.0);
    let panel_width = width as f64 / panels.len() as f64;
    for (index, panel) in panels.iter().enumerate() {
        let left = panel_width * index as f64 + 85.0;
        let bar_width = panel_width - 180.0;
        text(
            &mut svg,
            left - 40.0,
            178.0,
            22,
            "#243f4a",
            &format!("PP={} · {} 个 rank", panel.pp, panel.points.len()),
        );
        text(
            &mut svg,
            left - 40.0,
            203.0,
            14,
            "#62747a",
            "global rank                 forward_callback_span (ms)",
        );
        for tick in 0..=4 {
            let x = left + bar_width * tick as f64 / 4.0;
            rect(&mut svg, x, 220.0, 1.0, rows as f64 * 30.0, "#e3e6e3");
            text(
                &mut svg,
                x - 8.0,
                242.0 + rows as f64 * 30.0,
                13,
                "#62747a",
                &format!("{:.0}", axis_max * tick as f64 / 4.0),
            );
        }
        for (row, point) in panel.points.iter().enumerate() {
            let y = 220.0 + row as f64 * 30.0;
            if row > 0 && point.hostname != panel.points[row - 1].hostname {
                rect(
                    &mut svg,
                    left - 40.0,
                    y - 2.0,
                    bar_width + 110.0,
                    1.0,
                    "#cdd5d4",
                );
            }
            text(
                &mut svg,
                left - 42.0,
                y + 19.0,
                16,
                "#435b65",
                &point.rank.to_string(),
            );
            if let Some(baseline) = point.baseline_ms {
                rect(
                    &mut svg,
                    left,
                    y + 2.0,
                    baseline / axis_max * bar_width,
                    24.0,
                    "#d9dedc",
                );
            }
            rect(
                &mut svg,
                left,
                y + 7.0,
                point.elapsed_ms / axis_max * bar_width,
                14.0,
                "#527c8b",
            );
            text(
                &mut svg,
                left + point.elapsed_ms.max(point.baseline_ms.unwrap_or(0.0)) / axis_max
                    * bar_width
                    + 8.0,
                y + 19.0,
                14,
                "#435b65",
                &format!("{:.1}", point.elapsed_ms),
            );
        }
    }
    let shown = selected_panels(chart)
        .iter()
        .map(|panel| panel.points.len())
        .sum::<usize>();
    let note = format!(
        "显示 {shown}/{} 个采样 rank；按 PP 动态选择，横线分隔不同机器{}",
        chart.points.len(),
        if chart.truncated {
            "；采样达到容量上限"
        } else {
            ""
        }
    );
    text(&mut svg, 45.0, height as f64 - 39.0, 14, "#62747a", &note);
    text(&mut svg, 45.0, height as f64 - 14.0, 14, "#62747a", "柱值是采样回调耗时，不是整轮前向总耗时；缺少正常历史的 rank 仅画本轮值。耗时变化不单独证明故障源。");
    svg.push_str("</svg>");
    svg
}

fn cleanup(directory: &Path, keep: &[PathBuf]) -> Result<()> {
    let mut files = std::fs::read_dir(directory)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_str()?;
            if !name.starts_with("straggler-chart-") || !name.ends_with(".png") {
                return None;
            }
            let metadata = entry.metadata().ok()?;
            if !metadata.is_file() {
                return None;
            }
            Some((entry.path(), metadata.modified().ok()?))
        })
        .collect::<Vec<_>>();
    files.sort_by_key(|(_, modified)| *modified);
    let remove_count = files.len().saturating_sub(MAX_FILES);
    for (path, _) in files
        .into_iter()
        .filter(|(path, _)| !keep.contains(path))
        .take(remove_count)
    {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;

    fn record(iteration: i64, rank: i64, elapsed_ms: f64) -> MetricRecord {
        serde_json::from_value(serde_json::json!({
            "schema_version": 1, "job_id": "job", "window_id": iteration,
            "timestamp_ns": 1, "hostname": format!("host-{}", rank / 8),
            "global_rank": rank, "local_rank": rank % 8,
            "pp_rank": rank / 32, "ep_rank": rank % 8, "expert_dp_rank": (rank % 32) / 8,
            "model_layout_signature": "test-layout", "region": "forward_callback_span",
            "elapsed_ms": elapsed_ms, "work_units": 0, "provider": "musa",
            "iteration_id": iteration, "iteration_warmup": 0
        }))
        .unwrap()
    }

    #[test]
    fn healthy_baseline_is_frozen_through_fault_and_deduplicates_calls() {
        let mut store = ChartStore::default();
        let now = Instant::now();
        for iteration in 0..4 {
            store.observe(&record(iteration, 50, 80.0 + iteration as f64 * 2.0), now);
            store.finish("job", iteration, false);
        }
        for iteration in 4..10 {
            let sample = record(iteration, 50, 930.0);
            store.observe(&sample, now);
            store.observe(&sample, now);
            let chart = store.finish("job", iteration, true).unwrap();
            assert_eq!(chart.points[0].elapsed_ms, 930.0);
            assert_eq!(chart.points[0].baseline_ms, Some(83.0));
            assert_eq!(chart.baseline_iterations, vec![0, 1, 2, 3]);
        }
        // A late record cannot rewrite a finalized iteration's healthy baseline.
        store.observe(&record(3, 50, 9000.0), now);
        assert!(store.jobs["job"].pending.is_empty());
    }

    #[test]
    fn baseline_requires_same_rank_host_and_layout_and_missing_history_is_explicit() {
        let mut store = ChartStore::default();
        let now = Instant::now();
        store.observe(&record(1, 50, 80.0), now);
        store.finish("job", 1, false);
        let mut moved = record(2, 50, 900.0);
        moved.hostname = "replacement-host".into();
        store.observe(&moved, now);
        let chart = store.finish("job", 2, true).unwrap();
        assert_eq!(chart.points[0].baseline_ms, None);
        assert!(chart.baseline_iterations.is_empty());
    }

    #[test]
    fn affected_stages_include_normal_peers_and_paginate_all_ranks() {
        let points = (0..128)
            .map(|rank| ChartPoint {
                rank,
                hostname: format!("host-{}", rank / 8),
                pp: (rank / 32) as i32,
                elapsed_ms: if (32..64).contains(&rank) {
                    1500.0
                } else if (64..96).contains(&rank) && rank != 82 {
                    560.0
                } else {
                    85.0
                },
                baseline_ms: Some(85.0),
            })
            .collect();
        let chart = ChartSnapshot {
            points,
            baseline_iterations: vec![200, 201, 202, 203],
            truncated: false,
        };
        let panels = selected_panels(&chart);
        assert_eq!(
            panels.iter().map(|panel| panel.pp).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(
            panels.iter().map(|panel| panel.points.len()).sum::<usize>(),
            64
        );
        assert!(panels
            .iter()
            .flat_map(|panel| &panel.points)
            .any(|point| point.rank == 82));
        let svg = render_svg("job<&", 208, &chart, &panels);
        assert!(svg.contains("job&lt;&amp;"));
        assert!(svg.contains("显示 64/128"));
    }

    #[test]
    fn pending_history_and_job_counts_remain_bounded() {
        let mut store = ChartStore::default();
        let now = Instant::now();
        for job in 0..MAX_JOBS + 3 {
            for iteration in 0..MAX_PENDING_ITERATIONS + 3 {
                let mut sample = record(iteration as i64, 50, 80.0);
                sample.job_id = job.to_string();
                store.observe(&sample, now + Duration::from_secs(job as u64));
            }
        }
        assert_eq!(store.jobs.len(), MAX_JOBS);
        assert!(store
            .jobs
            .values()
            .all(|job| job.pending.len() == MAX_PENDING_ITERATIONS));
        store.gc(now + Duration::from_secs(600), Duration::from_secs(60));
        assert!(store.jobs.is_empty());
    }

    #[test]
    fn embedded_font_produces_png_and_usable_markdown_without_system_fonts() {
        let directory =
            std::env::temp_dir().join(format!("straggler-chart-test-{}", std::process::id()));
        let publisher = ChartPublisher {
            directory: directory.clone(),
            base_url: Some(Url::parse("https://images.example.test/charts/").unwrap()),
        };
        let chart = ChartSnapshot {
            points: vec![ChartPoint {
                rank: 50,
                hostname: "host".into(),
                pp: 1,
                elapsed_ms: 932.3,
                baseline_ms: None,
            }],
            baseline_iterations: vec![],
            truncated: false,
        };
        let markdown = publisher.publish("../job<&", 208, &chart).unwrap();
        assert!(markdown.contains(
            "![各 rank 前向耗时对比 1](https://images.example.test/charts/straggler-chart-"
        ));
        assert!(markdown.contains("缺少此前正常迭代历史"));
        let files = std::fs::read_dir(&directory)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(files.len(), 1);
        let png = std::fs::read(files[0].path()).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(
            png.len() > 5000,
            "chart must contain text and bars, not an empty image"
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn log_directory_ignores_pipes_and_devices_and_finds_regular_log() {
        let directory =
            std::env::temp_dir().join(format!("straggler-chart-log-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let log = directory.join("analyzer.log");
        std::fs::write(&log, "log").unwrap();
        assert_eq!(
            file_output_directory([PathBuf::from("pipe:[123]"), PathBuf::from("/dev/null"), log,]),
            Some(directory.clone())
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn every_page_has_absolute_path_and_retention_preserves_neighboring_logs() {
        let directory =
            std::env::temp_dir().join(format!("straggler-chart-pages-test-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("analyzer.log"), "log").unwrap();
        std::fs::write(directory.join("user-chart.png"), "unrelated").unwrap();
        for index in 0..MAX_FILES {
            std::fs::write(
                directory.join(format!("straggler-chart-old-{index}.png")),
                "old",
            )
            .unwrap();
        }
        let publisher = ChartPublisher {
            directory: directory.clone(),
            base_url: None,
        };
        let chart = ChartSnapshot {
            points: (32..97)
                .map(|rank| ChartPoint {
                    rank,
                    hostname: "host".into(),
                    pp: 1,
                    elapsed_ms: 900.0,
                    baseline_ms: Some(85.0),
                })
                .collect(),
            baseline_iterations: vec![1],
            truncated: false,
        };
        let markdown = publisher.publish("page-test", 208, &chart).unwrap();
        let paths: Vec<_> = markdown
            .lines()
            .filter(|line| line.starts_with("- 图片 "))
            .collect();
        assert_eq!(paths.len(), 2);
        for line in paths {
            let path = PathBuf::from(line.split('`').nth(1).unwrap());
            assert!(path.is_absolute());
            assert!(path.is_file());
            assert_eq!(
                path.parent().unwrap(),
                std::fs::canonicalize(&directory).unwrap()
            );
        }
        assert_eq!(
            std::fs::read_to_string(directory.join("analyzer.log")).unwrap(),
            "log"
        );
        assert!(directory.join("user-chart.png").exists());
        assert_eq!(
            std::fs::read_dir(&directory).unwrap().count(),
            MAX_FILES + 2
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    /// Explicit local log replay, never contacts DingTalk or any external host.
    #[test]
    #[ignore = "set STRAGGLER_CHART_REPLAY_LOG and STRAGGLER_CHART_REPLAY_DIR for local replay"]
    fn replay_user_log_to_dynamic_chart() {
        let input = std::env::var("STRAGGLER_CHART_REPLAY_LOG").unwrap();
        let directory = PathBuf::from(std::env::var("STRAGGLER_CHART_REPLAY_DIR").unwrap());
        let mut records: BTreeMap<i64, Vec<MetricRecord>> = BTreeMap::new();
        let mut timings = BTreeMap::new();
        for line in std::io::BufReader::new(std::fs::File::open(input).unwrap()).lines() {
            let Ok(event) = serde_json::from_str::<serde_json::Value>(&line.unwrap()) else {
                continue;
            };
            if event["event"] == "straggler_raw_metric" {
                let record: MetricRecord = serde_json::from_value(event["record"].clone()).unwrap();
                if record.region == "forward_callback_span"
                    && (200..=208).contains(&record.iteration_id)
                {
                    records.entry(record.iteration_id).or_default().push(record);
                }
            } else if event["event"] == "straggler_iteration_timing" {
                let iteration = event["iteration_id"].as_i64().unwrap();
                timings.insert(iteration, event["slow"].as_bool().unwrap());
            }
        }
        let mut store = ChartStore::default();
        for (iteration, samples) in records {
            let job_id = samples[0].job_id.clone();
            for record in samples {
                store.observe(&record, Instant::now());
            }
            let snapshot = store.finish(&job_id, iteration, timings[&iteration]);
            if iteration == 208 {
                let chart = snapshot.unwrap();
                assert_eq!(chart.points.len(), 128);
                let panels = selected_panels(&chart);
                assert_eq!(
                    panels.iter().map(|panel| panel.pp).collect::<Vec<_>>(),
                    vec![1, 2]
                );
                let target = chart.points.iter().find(|point| point.rank == 50).unwrap();
                assert!((target.elapsed_ms - 932.3).abs() < 0.1);
                assert_eq!(chart.baseline_iterations, vec![200, 201, 202, 203]);
                let publisher = ChartPublisher {
                    directory: directory.clone(),
                    base_url: Some(Url::parse("https://images.example.test/straggler/").unwrap()),
                };
                let markdown = publisher.publish(&job_id, iteration, &chart).unwrap();
                std::fs::write(directory.join("message-chart.md"), markdown).unwrap();
                std::fs::write(
                    directory.join("preview.svg"),
                    render_svg(&job_id, iteration, &chart, &panels),
                )
                .unwrap();
            }
        }
    }
}
