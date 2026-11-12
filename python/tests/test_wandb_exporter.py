import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import namedtuple
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from megatron_straggler_patch.wandb_exporter import (
    AFFECTED_RANK_COLUMNS,
    EVENT_COLUMNS,
    WandbExporter,
    event_kind,
    main,
    parse_json_line,
)


class FakeConfig(dict):
    def update(self, values, allow_val_change=False):
        self.allow_val_change = allow_val_change
        super().update(values)


class FakeRun:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.config = FakeConfig(kwargs.get("config", {}))
        self.metric_definitions = []
        self.logs = []
        self.artifacts = []
        self.finished = False

    def define_metric(self, *args, **kwargs):
        self.metric_definitions.append((args, kwargs))

    def log(self, values):
        self.logs.append(values)

    def log_artifact(self, artifact, aliases):
        self.artifacts.append((artifact, aliases))

    def finish(self):
        self.finished = True


class FakeTable:
    def __init__(self, columns, data):
        self.columns = columns
        self.data = data


class FakeArtifact:
    def __init__(self, name, type, metadata):
        self.name = name
        self.type = type
        self.metadata = metadata
        self.files = []

    def add_file(self, path, name):
        self.files.append((path, name))


class FakeWandb:
    Table = FakeTable
    Artifact = FakeArtifact

    def __init__(self):
        self.init_kwargs = None
        self.run = None

    def init(self, **kwargs):
        self.init_kwargs = kwargs
        self.run = FakeRun(kwargs)
        return self.run

    @staticmethod
    def Image(path):
        return ("image", path)


class WandbExporterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.log = self.root / "analyzer.log"
        self.log.write_text("", encoding="utf-8")
        self.wandb = FakeWandb()
        with patch.dict(os.environ, {"WANDB_PROJECT": "observer-test", "WANDB_RUN_ID": "training-run"}, clear=False):
            self.exporter = WandbExporter(
                self.wandb,
                self.log,
                "job/42",
                self.root,
                state_file=self.root / "state.json",
                table_flush_seconds=0.1,
                max_table_rows=3,
            )

    def test_run_is_independent_and_never_resumes(self):
        self.assertEqual(self.wandb.init_kwargs["project"], "observer-test")
        self.assertEqual(self.wandb.init_kwargs["id"], self.exporter.run_id)
        self.assertNotEqual(self.wandb.init_kwargs["id"], "training-run")
        self.assertEqual(self.wandb.init_kwargs["resume"], "never")
        self.assertEqual(self.wandb.init_kwargs["job_type"], "straggler-observer")
        self.assertTrue(any(args == ("iteration/*",) for args, _ in self.exporter.run.metric_definitions))

    def test_same_job_and_log_restart_gets_new_run_and_replays_log(self):
        self.log.write_text(
            json.dumps(
                {
                    "event": "straggler_iteration_timing",
                    "job_id": "job/42",
                    "iteration_id": 5,
                    "actual_iteration_ms": 12,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.exporter._process_new_lines()
        self.assertGreater(self.exporter.state.offset, 0)
        other_sdk = FakeWandb()
        restarted = WandbExporter(other_sdk, self.log, "job/42", self.root, state_file=self.root / "state.json")
        self.assertNotEqual(self.exporter.run_id, restarted.run_id)
        self.assertNotEqual(self.exporter.run.kwargs["name"], restarted.run.kwargs["name"])
        self.assertEqual(restarted.state.offset, 0)
        self.assertEqual(restarted.state.uploaded_charts, set())
        self.assertEqual(restarted._process_new_lines(), 1)
        self.assertEqual(restarted.run.logs[-1]["observer/iteration_id"], 5)
        self.exporter.log_artifact("test")
        restarted.log_artifact("test")
        self.assertNotEqual(self.exporter.run.artifacts[-1][0].name, restarted.run.artifacts[-1][0].name)

    def test_mixed_log_parser_and_legacy_node_alert_detection(self):
        self.assertEqual(parse_json_line('prefix {"event":"ok"}\n'), {"event": "ok"})
        self.assertIsNone(parse_json_line("not json"))
        self.assertEqual(
            event_kind({"job_id": "j", "alert_type": "compute", "region": "mlp", "ratio": 2, "global_rank": 1}),
            "straggler_node_alert",
        )

    def test_event_mapping_skips_raw_and_other_jobs(self):
        self.exporter.process_payload(
            {
                "event": "straggler_iteration_timing",
                "job_id": "job/42",
                "iteration_id": 7,
                "actual_iteration_ms": 180,
                "expected_iteration_ms": 100,
                "overrun_ratio": 0.8,
                "overrun_threshold": 0.2,
                "slow": True,
                "consecutive_slow_iterations": 2,
            }
        )
        self.exporter.process_payload(
            {"event": "straggler_raw_metric", "record": {"elapsed_ms": 99}, "job_id": "job/42"}
        )
        self.exporter.process_payload(
            {"event": "straggler_iteration_timing", "job_id": "different", "iteration_id": 8}
        )
        timing = self.exporter.run.logs[-1]
        self.assertEqual(timing["observer/iteration_id"], 7)
        self.assertEqual(timing["iteration/actual_ms"], 180.0)
        self.assertEqual(timing["iteration/slow"], 1.0)
        self.assertEqual(timing["iteration/slowdown_pct"], 80.0)
        self.assertEqual(timing["iteration/threshold_pct"], 20.0)
        self.assertEqual(len(self.exporter.run.logs), 1)
        self.assertEqual(self.exporter.events_skipped_other_job, 1)

    def test_wandb_log_failure_is_contained(self):
        with patch.object(self.exporter.run, "log", side_effect=RuntimeError("offline")):
            self.exporter.process_payload(
                {
                    "event": "straggler_iteration_timing",
                    "job_id": "job/42",
                    "iteration_id": 9,
                    "actual_iteration_ms": 20,
                    "expected_iteration_ms": 10,
                }
            )
        self.assertEqual(self.exporter.log_failures, 1)

    def test_alert_stats_topology_and_bounded_table(self):
        self.exporter.process_payload(
            {
                "job_id": "job/42",
                "alert_type": "compute_slow_node",
                "region": "mlp_compute",
                "ratio": 2.5,
                "robust_z": 9.0,
                "global_rank": 2,
                "iteration_id": 10,
                "elapsed_ms": 40.0,
            }
        )
        self.exporter.process_payload(
            {
                "event": "straggler_analyzer_stats",
                "state": {"rss_kib": 123, "pending_cohorts": 2},
                "transport": {"records_processed": 9},
                "regions": {"mlp_compute": {"alerts_emitted": 1}},
            }
        )
        self.exporter.process_payload(
            {
                "event": "straggler_topology",
                "job_id": "job/42",
                "runtime_topology": {"world_size": 32, "pp": 4, "ep": 8},
                "model_layout_signature": "layout",
            }
        )
        for iteration in range(3):
            self.exporter.process_payload(
                {
                    "event": "straggler_device_compute_degradation",
                    "job_id": "job/42",
                    "iteration_id": iteration,
                    "global_rank": iteration,
                    "strongest_ratio": 1.5,
                    "corroborating_ratio": 1.2,
                }
            )
        self.assertEqual(self.exporter.run.config["runtime_topology"]["world_size"], 32)
        self.assertTrue(any("alerts/mlp_compute/ratio" in item for item in self.exporter.run.logs))
        self.assertTrue(any("analyzer/state/rss_kib" in item for item in self.exporter.run.logs))
        self.assertEqual(len(self.exporter.event_rows), 3)
        self.exporter.flush_table(force=True)
        table = self.exporter.run.logs[-1]["events/recent"]
        self.assertEqual(table.columns, EVENT_COLUMNS)
        self.assertEqual(len(table.data), 3)
        self.assertTrue(all(len(row) == len(EVENT_COLUMNS) for row in table.data))

    def test_affected_rank_table_excludes_topology_and_preserves_identity(self):
        self.exporter.process_payload({"event": "straggler_topology", "job_id": "job/42", "global_rank": 0})
        self.exporter.process_payload(
            {
                "event": "straggler_iteration_diagnostic",
                "job_id": "job/42",
                "iteration_id": 7,
                "candidates": [
                    {
                        "global_rank": 2,
                        "hostname": "node-a",
                        "host_ip": "10.0.0.2",
                        "region": "forward_callback_span",
                        "elapsed_ms": 80,
                        "ratio": 4,
                        "attribution_scope": "forward_path_ep_coupled",
                    }
                ],
            }
        )
        self.exporter.flush_table(force=True)
        table = self.exporter.run.logs[-1]["affected_ranks/recent"]
        self.assertEqual(table.columns, AFFECTED_RANK_COLUMNS)
        self.assertEqual(len(table.data), 1)
        row = dict(zip(table.columns, table.data[0]))
        self.assertEqual(row["global_rank"], 2)
        self.assertEqual(row["iteration"], 7)
        self.assertEqual(row["hostname"], "node-a")
        self.assertEqual(row["region"], "forward_callback_span")
        definitions = dict((args[0], kwargs) for args, kwargs in self.exporter.run.metric_definitions)
        self.assertTrue(definitions["analyzer/*"]["hidden"])

    def test_slowdown_candidates_and_propagation(self):
        self.exporter.process_payload(
            {
                "event": "straggler_iteration_slowdown",
                "job_id": "job/42",
                "iteration_id": 20,
                "actual_iteration_ms": 200,
                "expected_iteration_ms": 100,
                "overrun_ratio": 1.0,
                "high_confidence_candidates": 1,
                "candidates": [{"global_rank": 2, "region": "forward_callback_span", "ratio": 3.0}],
            }
        )
        self.exporter.process_payload(
            {
                "event": "straggler_rank_propagation",
                "job_id": "job/42",
                "iteration_id": 20,
                "nodes": [{"global_rank": 2}, {"global_rank": 10}],
                "edges": [{"propagation_ratio": 0.75}],
            }
        )
        self.assertTrue(any("slowdown/confirmed/count" in item for item in self.exporter.run.logs))
        propagation = next(item for item in self.exporter.run.logs if "propagation/edges" in item)
        self.assertEqual(propagation["propagation/nodes"], 2.0)
        self.assertEqual(propagation["propagation/max_ratio"], 0.75)
        self.assertTrue(any(row[1].endswith("/candidate") for row in self.exporter.event_rows))

    def test_singleton_peer_ratio_does_not_hide_self_history_evidence(self):
        self.exporter.process_payload(
            {
                "event": "straggler_iteration_slowdown",
                "job_id": "job/42",
                "iteration_id": 91,
                "candidates": [
                    {
                        "global_rank": 28,
                        "pp_rank": 3,
                        "hostname": "node-pp3",
                        "region": "forward_callback_span",
                        "ratio": 1.0,
                        "self_baseline_ratio": 9.719,
                        "elapsed_ms": 767.972,
                        "self_high_confidence": True,
                        "cohort_received": 1,
                        "analysis_mode": "elapsed_ms",
                        "attribution_role": "forward_path_affected",
                    },
                    {
                        "global_rank": 26,
                        "pp_rank": 3,
                        "hostname": "node-pp3",
                        "region": "local_expert_compute",
                        "ratio": 1.0,
                        "self_baseline_ratio": 8.221,
                        "elapsed_ms": 93.151,
                        "self_high_confidence": True,
                        "cohort_received": 1,
                        "analysis_mode": "elapsed_ms_per_work_unit",
                        "attribution_role": "forward_path_affected",
                    },
                ],
            }
        )
        metrics = self.exporter.run.logs[-1]
        self.assertEqual(metrics["affected_ranks/rank_28/forward_callback_span/self_baseline_ratio"], 9.719)
        self.assertEqual(metrics["affected_ranks/rank_26/local_expert_compute/self_baseline_ratio"], 8.221)
        self.assertEqual(metrics["diagnosis/candidate_rank_count"], 2)
        self.assertEqual(metrics["diagnosis/self_history_confirmed_rank_count"], 2)
        self.assertEqual(metrics["diagnosis/candidate_host_count"], 1)
        self.assertEqual(metrics["observer/iteration_id"], 91)
        self.exporter.flush_table(force=True)
        table = self.exporter.run.logs[-1]["affected_ranks/recent"]
        row = dict(zip(table.columns, table.data[-1]))
        self.assertEqual(row["ratio"], 1)
        self.assertEqual(row["self_baseline_ratio"], 8.221)
        self.assertEqual(row["pp_rank"], 3)
        self.assertEqual(row["analysis_mode"], "elapsed_ms_per_work_unit")

    @unittest.skipIf(sys.version_info < (3, 10), "W&B CLI requires Python >=3.10")
    def test_once_replays_existing_log_and_exits_without_analyzer_pid(self):
        self.log.write_text(
            json.dumps(
                {
                    "event": "straggler_iteration_diagnostic",
                    "job_id": "job/42",
                    "iteration_id": 87,
                    "candidates": [
                        {"global_rank": 28, "region": "forward_callback_span", "self_baseline_ratio": 10.2}
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        fake = FakeWandb()
        with patch.dict(sys.modules, {"wandb": fake}), patch(
            "megatron_straggler_patch.wandb_exporter.time.sleep", side_effect=AssertionError("must exit")
        ), patch("megatron_straggler_patch.wandb_exporter.signal.signal"):
            self.assertEqual(main(["--analyzer-log", str(self.log), "--job-id", "job/42", "--once"]), 0)
        self.assertTrue(fake.run.finished)
        self.assertEqual(fake.run.logs[0]["observer/iteration_id"], 87)
        self.assertEqual(fake.run.logs[0]["affected_ranks/rank_28/forward_callback_span/self_baseline_ratio"], 10.2)

    def test_tail_state_handles_partial_lines_and_replacement(self):
        first = {
            "event": "straggler_iteration_timing",
            "job_id": "job/42",
            "iteration_id": 1,
            "actual_iteration_ms": 10,
            "expected_iteration_ms": 10,
        }
        self.log.write_text("startup\n" + json.dumps(first) + "\n" + '{"event":', encoding="utf-8")
        self.assertEqual(self.exporter._process_new_lines(), 2)
        logs_after_first_read = len(self.exporter.run.logs)
        self.assertEqual(self.exporter._process_new_lines(), 0)
        self.assertEqual(len(self.exporter.run.logs), logs_after_first_read)

        replacement = self.root / "replacement.log"
        second = dict(first, iteration_id=2)
        replacement.write_text(json.dumps(second) + "\n", encoding="utf-8")
        os.replace(replacement, self.log)
        self.assertEqual(self.exporter._process_new_lines(), 1)
        self.assertEqual(self.exporter.run.logs[-1]["observer/iteration_id"], 2)
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        self.assertGreater(state["offset"], 0)

    def test_chart_dedup_and_artifact_contents(self):
        chart = self.root / "straggler-chart-deadbeef-iteration-20-1.png"
        chart.write_bytes(b"png")
        suppressed = self.root / "suppressed.jsonl"
        suppressed.write_text("{}\n", encoding="utf-8")
        self.exporter.suppressed_log = suppressed
        self.assertEqual(self.exporter._scan_charts(), 1)
        self.assertEqual(self.exporter._scan_charts(), 0)
        image_log = next(item for item in self.exporter.run.logs if "charts/forward_timing" in item)
        self.assertEqual(image_log["observer/iteration_id"], 20)
        self.exporter.log_artifact("test")
        artifact, aliases = self.exporter.run.artifacts[-1]
        names = {name for _, name in artifact.files}
        self.assertIn("analyzer.log", names)
        self.assertIn("suppressed.jsonl", names)
        self.assertIn("charts/" + chart.name, names)
        self.assertEqual(aliases, ["latest", "test"])

    def test_shell_helper_is_fail_open_when_python_check_fails(self):
        helper = Path(__file__).parents[2] / "scripts/lib/wandb_exporter.sh"
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; straggler_start_wandb_exporter "$2" "$3" job 1 "$4"; echo ok',
                "bash",
                str(helper),
                str(Path(__file__).parents[2]),
                str(self.log),
                str(self.root),
            ],
            env={**os.environ, "STRAGGLER_WANDB_ENABLED": "1", "STRAGGLER_WANDB_PYTHON": "/bin/false"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip(), "ok")
        self.assertIn("requires Python >=3.10", result.stderr)

    def test_cli_rejects_unsupported_python_before_initializing_wandb(self):
        version_info = namedtuple("VersionInfo", "major minor micro releaselevel serial")
        for minor in (8, 9):
            with self.subTest(python="3.%d" % minor):
                fake = FakeWandb()
                stderr = StringIO()
                with patch.dict(sys.modules, {"wandb": fake}), patch(
                    "megatron_straggler_patch.wandb_exporter.sys.version_info",
                    version_info(3, minor, 0, "final", 0),
                ), patch("sys.stderr", stderr):
                    result = main(["--analyzer-log", str(self.log), "--job-id", "job/42"])
                self.assertEqual(result, 2)
                self.assertIsNone(fake.init_kwargs)
                report = json.loads(stderr.getvalue())
                self.assertEqual(report["reason"], "python_too_old")
                self.assertEqual(report["actual"], "3.%d" % minor)

    @unittest.skipIf(sys.version_info < (3, 10), "W&B CLI requires Python >=3.10")
    def test_cli_main_finishes_offline_run_when_analyzer_is_gone(self):
        event = {
            "event": "straggler_iteration_timing",
            "job_id": "job/42",
            "iteration_id": 4,
            "actual_iteration_ms": 12,
            "expected_iteration_ms": 10,
            "slow": True,
        }
        self.log.write_text(json.dumps(event) + "\n", encoding="utf-8")
        fake = FakeWandb()
        with patch.dict(sys.modules, {"wandb": fake}), patch.dict(
            os.environ, {"WANDB_MODE": "offline"}, clear=False
        ), patch("megatron_straggler_patch.wandb_exporter.os.kill", side_effect=ProcessLookupError):
            result = main(
                [
                    "--analyzer-log",
                    str(self.log),
                    "--job-id",
                    "job/42",
                    "--chart-dir",
                    str(self.root),
                    "--analyzer-pid",
                    "999999",
                ]
            )
        self.assertEqual(result, 0)
        self.assertTrue(fake.run.finished)
        self.assertTrue(any("iteration/actual_ms" in values for values in fake.run.logs))
        self.assertTrue(fake.run.artifacts)


if __name__ == "__main__":
    unittest.main()
