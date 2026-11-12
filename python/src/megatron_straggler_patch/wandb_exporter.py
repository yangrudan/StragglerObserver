"""Export straggler-analyzer JSON lines to an independent W&B run.

This module deliberately does not import ``wandb`` at import time.  The core
observer continues to support Python 3.8+, while this optional exporter is
only started with Python 3.10+ and an explicitly installed W&B SDK.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Set

_CHART_RE = re.compile(r"^straggler-chart-[0-9a-f]+-iteration-(-?\d+)-\d+\.png$")
_METRIC_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")
EVENT_COLUMNS = [
    "observed_at_unix",
    "event",
    "job_id",
    "iteration_id",
    "hostname",
    "host_ip",
    "global_rank",
    "region",
    "alert_type",
    "ratio",
    "elapsed_ms",
    "details_json",
]

AFFECTED_RANK_COLUMNS = [
    "iteration",
    "global_rank",
    "hostname",
    "host_ip",
    "region",
    "elapsed_ms",
    "self_baseline_ratio",
    "ratio",
    "pp_rank",
    "ep_rank",
    "cohort_received",
    "self_high_confidence",
    "analysis_mode",
    "attribution_role",
    "event",
    "attribution_scope",
]

DIRECT_COMPUTE_REGIONS = {"mlp_compute", "local_expert_compute", "attention_core_compute"}
MAX_RANK_SERIES = 256


def _json_report(event: str, **fields: Any) -> None:
    print(json.dumps({"schema_version": 1, "event": event, **fields}, sort_keys=True), file=sys.stderr, flush=True)


def metric_component(value: Any) -> str:
    text = _METRIC_COMPONENT_RE.sub("_", str(value).strip()).strip("_.-")
    return text or "unknown"


def parse_json_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse one mixed analyzer log line, tolerating non-JSON prefixes."""

    start = line.find("{")
    if start < 0:
        return None
    try:
        value = json.loads(line[start:])
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def event_kind(payload: Mapping[str, Any]) -> Optional[str]:
    event = payload.get("event")
    if isinstance(event, str) and event:
        return event
    # NodeAlert predates the event discriminator and is still emitted without it.
    if all(name in payload for name in ("job_id", "alert_type", "region", "ratio", "global_rank")):
        return "straggler_node_alert"
    return None


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    if not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _integer(value: Any, default: int = -1) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return default


def _flatten_numeric(prefix: str, value: Any, output: Dict[str, float]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            component = metric_component(key)
            _flatten_numeric(f"{prefix}/{component}" if prefix else component, child, output)
        return
    number = _finite_number(value)
    if number is not None:
        output[prefix] = number


class ExportState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.device: Optional[int] = None
        self.inode: Optional[int] = None
        self.offset = 0
        self.uploaded_charts: Set[str] = set()
        self.run_id: Optional[str] = None

    def save(self) -> None:
        value = {
            "schema_version": 1,
            "run_id": self.run_id,
            "device": self.device,
            "inode": self.inode,
            "offset": self.offset,
            "uploaded_charts": sorted(self.uploaded_charts),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
            os.replace(str(temporary), str(self.path))
        except OSError as error:
            _json_report("straggler_wandb_state_write_failed", path=str(self.path), reason=type(error).__name__)


class WandbExporter:
    """Tail one analyzer log and map its stable JSON events into W&B."""

    def __init__(
        self,
        wandb: Any,
        analyzer_log: Path,
        job_id: str,
        chart_dir: Path,
        suppressed_log: Optional[Path] = None,
        state_file: Optional[Path] = None,
        analyzer_pid: Optional[int] = None,
        poll_interval: float = 1.0,
        table_flush_seconds: float = 10.0,
        max_table_rows: int = 1000,
    ) -> None:
        self.wandb = wandb
        self.analyzer_log = analyzer_log
        self.job_id = job_id
        self.run_id = "so-" + uuid.uuid4().hex
        self.chart_dir = chart_dir
        self.suppressed_log = suppressed_log
        self.state = ExportState(state_file or analyzer_log.parent / ".wandb-exporter-state.json")
        # Each exporter invocation owns a new W&B run. Never carry an old
        # run's read offset or uploaded-image set into the new run.
        self.state.run_id = self.run_id
        self.analyzer_pid = analyzer_pid
        self.poll_interval = max(0.05, poll_interval)
        self.table_flush_seconds = max(0.1, table_flush_seconds)
        self.event_rows: Deque[List[Any]] = deque(maxlen=max(1, max_table_rows))
        self.affected_rank_rows: Deque[List[Any]] = deque(maxlen=max(1, max_table_rows))
        self.stop_requested = False
        self.last_table_flush = 0.0
        self.table_dirty = False
        self.lines_seen = 0
        self.json_events_seen = 0
        self.events_exported = 0
        self.events_skipped_other_job = 0
        self.log_failures = 0
        self._rank_series: Set[str] = set()
        self.run = self._init_run()
        self._define_metrics()

    def _init_run(self) -> Any:
        project = os.environ.get("WANDB_PROJECT") or "straggler-observer"
        entity = os.environ.get("WANDB_ENTITY") or None
        run_name = os.environ.get("STRAGGLER_WANDB_RUN_NAME") or f"straggler-{self.job_id}"
        run_name = f"{run_name}-{self.run_id[-8:]}"
        group = os.environ.get("STRAGGLER_WANDB_GROUP") or self.job_id
        tags = [item.strip() for item in os.environ.get("STRAGGLER_WANDB_TAGS", "").split(",") if item.strip()]
        kwargs: Dict[str, Any] = {
            "project": project,
            "id": self.run_id,
            "name": run_name,
            "group": group,
            "job_type": "straggler-observer",
            "resume": "never",
            "tags": tags,
            "dir": str(self.analyzer_log.parent),
            "config": {
                "observer_job_id": self.job_id,
                "analyzer_log": str(self.analyzer_log),
                "exporter_schema_version": 1,
            },
        }
        if entity:
            kwargs["entity"] = entity
        return self.wandb.init(**kwargs)

    def _define_metrics(self) -> None:
        try:
            self.run.define_metric("observer/iteration_id", hidden=True)
            self.run.define_metric("analyzer/*", hidden=True)
            self.run.define_metric("debug/*", hidden=True)
            # Per-rank curves are selected by the curated workspace's regex
            # panels; do not create hundreds of individual automatic panels.
            self.run.define_metric("affected_ranks/*", hidden=True)
            for pattern in (
                "iteration/*",
                "alerts/*",
                "slowdown/*",
                "device/*",
                "propagation/*",
                "debug/*",
                "charts/*",
                "diagnosis/*",
            ):
                self.run.define_metric(pattern, step_metric="observer/iteration_id")
            self.run.define_metric("affected_ranks/*", step_metric="observer/iteration_id", hidden=True)
        except Exception as error:  # W&B failures must never affect the analyzer.
            self.log_failures += 1
            _json_report("straggler_wandb_define_metric_failed", reason=type(error).__name__)

    def request_stop(self, *_args: Any) -> None:
        self.stop_requested = True

    def _log(self, metrics: Mapping[str, Any], iteration_id: Optional[int] = None) -> bool:
        values = {
            key: value
            for key, value in metrics.items()
            if value is not None and not (isinstance(value, float) and not math.isfinite(value))
        }
        if iteration_id is not None and iteration_id >= 0:
            values["observer/iteration_id"] = iteration_id
        if not values:
            return True
        try:
            self.run.log(values)
            self.events_exported += 1
            return True
        except Exception as error:
            self.log_failures += 1
            _json_report("straggler_wandb_log_failed", reason=type(error).__name__)
            return False

    def _append_event_row(self, kind: str, payload: Mapping[str, Any], *, details: Any = None) -> None:
        row = [
            time.time(),
            kind,
            str(payload.get("job_id", self.job_id)),
            _integer(payload.get("iteration_id")),
            str(payload.get("hostname", "")),
            str(payload.get("host_ip", "")),
            _integer(payload.get("global_rank")),
            str(payload.get("region", "")),
            str(payload.get("alert_type", "")),
            _finite_number(payload.get("ratio")),
            _finite_number(payload.get("elapsed_ms")),
            json.dumps(payload if details is None else details, sort_keys=True, ensure_ascii=False, default=str),
        ]
        self.event_rows.append(row)
        self.table_dirty = True

    def flush_table(self, force: bool = False) -> None:
        now = time.monotonic()
        if not self.table_dirty or (not force and now - self.last_table_flush < self.table_flush_seconds):
            return
        try:
            table = self.wandb.Table(columns=EVENT_COLUMNS, data=list(self.event_rows))
            ranks = self.wandb.Table(columns=AFFECTED_RANK_COLUMNS, data=list(self.affected_rank_rows))
            self.run.log({"events/recent": table, "affected_ranks/recent": ranks})
            self.table_dirty = False
            self.last_table_flush = now
        except Exception as error:
            self.log_failures += 1
            _json_report("straggler_wandb_table_failed", reason=type(error).__name__)

    def _append_affected_rank(self, kind: str, payload: Mapping[str, Any]) -> None:
        rank = _integer(payload.get("global_rank"))
        if rank < 0:
            return
        self.affected_rank_rows.append(
            [
                _integer(payload.get("iteration_id")),
                rank,
                str(payload.get("hostname", "")),
                str(payload.get("host_ip", "")),
                str(payload.get("region", "")),
                _finite_number(payload.get("elapsed_ms")),
                _finite_number(payload.get("self_baseline_ratio")),
                _finite_number(payload.get("ratio")),
                _integer(payload.get("pp_rank")),
                _integer(payload.get("ep_rank")),
                _finite_number(payload.get("cohort_received")),
                payload.get("self_high_confidence"),
                str(payload.get("analysis_mode", "")),
                str(payload.get("attribution_role", payload.get("primary_role", "affected_rank"))),
                kind,
                str(payload.get("attribution_scope", "")),
            ]
        )
        self.table_dirty = True

    def _candidate_metrics(self, candidates: List[Mapping[str, Any]]) -> Dict[str, Any]:
        """Expose self-history evidence separately from singleton peer ratios.

        These are selected diagnostic candidates, not all ranks or proven
        fault sources. Missing iterations remain gaps, never synthetic zeros.
        """
        metrics: Dict[str, Any] = {
            "diagnosis/candidate_rank_count": len(
                {_integer(item.get("global_rank")) for item in candidates if _integer(item.get("global_rank")) >= 0}
            ),
            "diagnosis/candidate_host_count": len({item["hostname"] for item in candidates if item.get("hostname")}),
            "diagnosis/self_history_confirmed_rank_count": len(
                {
                    _integer(item.get("global_rank"))
                    for item in candidates
                    if item.get("self_high_confidence") and _integer(item.get("global_rank")) >= 0
                }
            ),
        }
        for candidate in candidates:
            rank = _integer(candidate.get("global_rank"))
            region = candidate.get("region")
            if rank < 0 or region not in DIRECT_COMPUTE_REGIONS | {"forward_callback_span"}:
                continue
            prefix = f"affected_ranks/rank_{rank}/{region}"
            if prefix not in self._rank_series and len(self._rank_series) >= MAX_RANK_SERIES:
                metrics["diagnosis/rank_series_limit_reached"] = 1
                continue
            self._rank_series.add(prefix)
            for field in ("self_baseline_ratio", "elapsed_ms"):
                number = _finite_number(candidate.get(field))
                if number is not None:
                    key = f"{prefix}/{field}"
                    metrics[key] = max(metrics.get(key, number), number)
        return metrics

    def _update_config(self, payload: Mapping[str, Any]) -> None:
        values = {
            "runtime_topology": payload.get("runtime_topology"),
            "model_layout_signature": payload.get("model_layout_signature"),
            "cohort_mode": payload.get("cohort_mode"),
            "expected_per_cohort": payload.get("expected_per_cohort"),
            "min_samples": payload.get("min_samples"),
        }
        try:
            self.run.config.update(
                {key: value for key, value in values.items() if value is not None}, allow_val_change=True
            )
        except Exception as error:
            self.log_failures += 1
            _json_report("straggler_wandb_config_failed", reason=type(error).__name__)

    def process_payload(self, payload: Mapping[str, Any]) -> None:
        kind = event_kind(payload)
        if kind is None:
            return
        self.json_events_seen += 1
        payload_job = payload.get("job_id")
        if isinstance(payload_job, str) and payload_job and payload_job != self.job_id:
            self.events_skipped_other_job += 1
            return
        if kind == "straggler_raw_metric":
            return

        iteration_id = _integer(payload.get("iteration_id"))
        if kind == "straggler_iteration_timing":
            overrun = _finite_number(payload.get("overrun_ratio"))
            threshold = _finite_number(payload.get("overrun_threshold"))
            self._log(
                {
                    "iteration/actual_ms": _finite_number(payload.get("actual_iteration_ms")),
                    "iteration/expected_ms": _finite_number(payload.get("expected_iteration_ms")),
                    "iteration/overrun_ratio": _finite_number(payload.get("overrun_ratio")),
                    "iteration/overrun_threshold": _finite_number(payload.get("overrun_threshold")),
                    "iteration/slow": float(bool(payload.get("slow"))),
                    "iteration/consecutive_slow": _finite_number(payload.get("consecutive_slow_iterations")),
                    "iteration/slowdown_pct": None if overrun is None else overrun * 100.0,
                    "iteration/threshold_pct": None if threshold is None else threshold * 100.0,
                },
                iteration_id,
            )
            return

        if kind == "straggler_analyzer_stats":
            metrics: Dict[str, float] = {}
            for section in ("state", "resource_counters", "iteration_gate", "device_gate", "transport", "dingtalk"):
                _flatten_numeric(f"analyzer/{section}", payload.get(section, {}), metrics)
            _flatten_numeric("analyzer/regions", payload.get("regions", {}), metrics)
            self._log(metrics)
            return

        if kind == "straggler_topology":
            self._update_config(payload)
            self._append_event_row(kind, payload)
            return

        if kind == "straggler_node_alert":
            region = metric_component(payload.get("region", "unknown"))
            metrics = {
                f"alerts/{region}/count": 1.0,
                f"alerts/{region}/ratio": _finite_number(payload.get("ratio")),
                f"alerts/{region}/elapsed_ms": _finite_number(payload.get("elapsed_ms")),
                f"alerts/{region}/robust_z": _finite_number(payload.get("robust_z")),
                f"alerts/{region}/estimated_excess_ms": _finite_number(payload.get("estimated_excess_ms")),
            }
            self._log({key: value for key, value in metrics.items() if value is not None}, iteration_id)
            self._append_event_row(kind, payload)
            self._append_affected_rank(kind, payload)
            return

        if kind in {"straggler_iteration_slowdown", "straggler_iteration_diagnostic"}:
            candidates = (
                [item for item in payload.get("candidates", []) if isinstance(item, Mapping)]
                if isinstance(payload.get("candidates"), list)
                else []
            )
            prefix = "slowdown/confirmed" if kind.endswith("slowdown") else "slowdown/diagnostic"
            metrics = {
                f"{prefix}/count": 1.0,
                f"{prefix}/actual_ms": _finite_number(payload.get("actual_iteration_ms")),
                f"{prefix}/expected_ms": _finite_number(payload.get("expected_iteration_ms")),
                f"{prefix}/overrun_ratio": _finite_number(payload.get("overrun_ratio")),
                f"{prefix}/high_confidence_candidates": _finite_number(payload.get("high_confidence_candidates")),
                f"{prefix}/impact_confidence_candidates": _finite_number(payload.get("impact_confidence_candidates")),
                f"{prefix}/max_explanation_ratio": _finite_number(payload.get("max_candidate_explanation_ratio")),
            }
            metrics.update(self._candidate_metrics(candidates))
            self._log({key: value for key, value in metrics.items() if value is not None}, iteration_id)
            self._append_event_row(kind, payload)
            for candidate in candidates:
                if isinstance(candidate, Mapping):
                    combined = dict(candidate)
                    combined.setdefault("job_id", self.job_id)
                    combined.setdefault("iteration_id", iteration_id)
                    self._append_event_row(kind + "/candidate", combined)
                    self._append_affected_rank(kind, combined)
            return

        if kind == "straggler_device_compute_degradation":
            self._log(
                {
                    "device/degradation/count": 1.0,
                    "device/degradation/strongest_ratio": _finite_number(payload.get("strongest_ratio")),
                    "device/degradation/corroborating_ratio": _finite_number(payload.get("corroborating_ratio")),
                    "device/degradation/global_rank": _finite_number(payload.get("global_rank")),
                },
                iteration_id,
            )
            self._append_event_row(kind, payload)
            evidence = payload.get("evidence")
            if isinstance(evidence, list) and evidence:
                for item in evidence:
                    if isinstance(item, Mapping):
                        combined = dict(payload)
                        combined.update(item)
                        self._append_affected_rank(kind, combined)
            else:
                self._append_affected_rank(kind, payload)
            return

        if kind == "straggler_rank_propagation":
            nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
            edges = payload.get("edges") if isinstance(payload.get("edges"), list) else []
            ratios = [
                value
                for edge in edges
                if isinstance(edge, Mapping)
                for value in [_finite_number(edge.get("propagation_ratio"))]
                if value is not None
            ]
            self._log(
                {
                    "propagation/nodes": float(len(nodes)),
                    "propagation/edges": float(len(edges)),
                    "propagation/max_ratio": max(ratios, default=0.0),
                },
                iteration_id,
            )
            self._append_event_row(kind, payload)
            return

        if kind.startswith("straggler_auto_debug_"):
            metrics: Dict[str, float] = {f"debug/{metric_component(kind)}/count": 1.0}
            for key in (
                "buffered_records_emitted",
                "buffered_bytes_emitted",
                "buffer_records_dropped_total",
                "buffer_bytes_dropped_total",
                "active_jobs",
            ):
                number = _finite_number(payload.get(key))
                if number is not None:
                    metrics[f"debug/{metric_component(key)}"] = number
            self._log(metrics, iteration_id)
            self._append_event_row(kind, payload)
            if kind == "straggler_auto_debug_stopped":
                self.log_artifact("auto-debug-stopped")
            return

        self._append_event_row(kind, payload)

    def _process_new_lines(self) -> int:
        try:
            stat = self.analyzer_log.stat()
        except OSError:
            return 0
        identity = (stat.st_dev, stat.st_ino)
        if (self.state.device, self.state.inode) != identity or stat.st_size < self.state.offset:
            self.state.device, self.state.inode = identity
            self.state.offset = 0
        processed = 0
        try:
            with self.analyzer_log.open("rb") as stream:
                stream.seek(self.state.offset)
                while True:
                    position = stream.tell()
                    raw = stream.readline()
                    if not raw:
                        break
                    if not raw.endswith(b"\n"):
                        stream.seek(position)
                        break
                    self.state.offset = stream.tell()
                    processed += 1
                    self.lines_seen += 1
                    payload = parse_json_line(raw.decode("utf-8", "replace"))
                    if payload is not None:
                        self.process_payload(payload)
        except OSError as error:
            _json_report("straggler_wandb_log_read_failed", path=str(self.analyzer_log), reason=type(error).__name__)
        if processed:
            self.state.save()
        return processed

    def _scan_charts(self) -> int:
        try:
            paths = sorted(self.chart_dir.glob("straggler-chart-*-iteration-*-*.png"))
        except OSError:
            return 0
        current_paths = {str(path.resolve()) for path in paths if path.is_file()}
        state_changed = not self.state.uploaded_charts.issubset(current_paths)
        self.state.uploaded_charts.intersection_update(current_paths)
        uploaded = 0
        for path in paths:
            match = _CHART_RE.match(path.name)
            key = str(path.resolve())
            if match is None or key in self.state.uploaded_charts or not path.is_file():
                continue
            iteration_id = int(match.group(1))
            try:
                image = self.wandb.Image(str(path))
            except Exception as error:
                self.log_failures += 1
                _json_report("straggler_wandb_image_failed", path=str(path), reason=type(error).__name__)
                continue
            if not self._log({"charts/forward_timing": image}, iteration_id):
                continue
            self.state.uploaded_charts.add(key)
            uploaded += 1
        if uploaded or state_changed:
            self.state.save()
        return uploaded

    def log_artifact(self, reason: str) -> None:
        try:
            artifact = self.wandb.Artifact(
                name=f"straggler-observer-{self.run_id}",
                type="straggler-observer-log",
                metadata={"job_id": self.job_id, "reason": reason},
            )
            if self.analyzer_log.is_file():
                artifact.add_file(str(self.analyzer_log), name="analyzer.log")
            if self.suppressed_log is not None and self.suppressed_log.is_file():
                artifact.add_file(str(self.suppressed_log), name=self.suppressed_log.name)
            for path in sorted(self.chart_dir.glob("straggler-chart-*-iteration-*-*.png")):
                if path.is_file():
                    artifact.add_file(str(path), name=f"charts/{path.name}")
            self.run.log_artifact(artifact, aliases=["latest", metric_component(reason)])
        except Exception as error:
            self.log_failures += 1
            _json_report("straggler_wandb_artifact_failed", reason=type(error).__name__)

    def _analyzer_alive(self) -> bool:
        if self.analyzer_pid is None:
            return True
        try:
            os.kill(self.analyzer_pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def run_forever(self, once: bool = False) -> None:
        try:
            while not self.stop_requested:
                self._process_new_lines()
                self._scan_charts()
                self.flush_table()
                if once or not self._analyzer_alive():
                    self._process_new_lines()
                    break
                time.sleep(self.poll_interval)
        finally:
            self.flush_table(force=True)
            self.log_artifact("final")
            self.state.save()
            try:
                self.run.finish()
            except Exception as error:
                self.log_failures += 1
                _json_report("straggler_wandb_finish_failed", reason=type(error).__name__)
            _json_report(
                "straggler_wandb_exporter_stopped",
                job_id=self.job_id,
                lines_seen=self.lines_seen,
                json_events_seen=self.json_events_seen,
                events_exported=self.events_exported,
                events_skipped_other_job=self.events_skipped_other_job,
                log_failures=self.log_failures,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export straggler-analyzer JSON output to W&B")
    parser.add_argument("--analyzer-log", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--chart-dir", type=Path)
    parser.add_argument("--suppressed-log", type=Path)
    parser.add_argument("--state-file", type=Path, help="Diagnostic cursor file; never reused across exporter starts")
    parser.add_argument("--analyzer-pid", type=int)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--table-flush-seconds", type=float, default=10.0)
    parser.add_argument("--max-table-rows", type=int, default=1000)
    parser.add_argument("--once", action="store_true", help="Import an existing log into a new run, then exit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.once and not args.analyzer_log.is_file():
        parser.error("--once requires an existing --analyzer-log file")
    if sys.version_info < (3, 10):
        _json_report(
            "straggler_wandb_unavailable",
            reason="python_too_old",
            required="3.10",
            actual=f"{sys.version_info.major}.{sys.version_info.minor}",
        )
        return 2
    try:
        import wandb
    except Exception as error:
        _json_report("straggler_wandb_unavailable", reason="wandb_import_failed", error_type=type(error).__name__)
        return 2
    try:
        exporter = WandbExporter(
            wandb=wandb,
            analyzer_log=args.analyzer_log,
            job_id=args.job_id,
            chart_dir=args.chart_dir or args.analyzer_log.parent,
            suppressed_log=args.suppressed_log,
            state_file=args.state_file,
            analyzer_pid=args.analyzer_pid,
            poll_interval=args.poll_interval,
            table_flush_seconds=args.table_flush_seconds,
            max_table_rows=args.max_table_rows,
        )
    except Exception as error:
        _json_report("straggler_wandb_init_failed", reason=type(error).__name__)
        return 2
    signal.signal(signal.SIGTERM, exporter.request_stop)
    signal.signal(signal.SIGINT, exporter.request_stop)
    _json_report(
        "straggler_wandb_exporter_started",
        job_id=args.job_id,
        analyzer_log=str(args.analyzer_log),
        run_id=exporter.run_id,
        mode=os.environ.get("WANDB_MODE", "online"),
    )
    exporter.run_forever(once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
