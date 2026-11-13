"""Real optional SDK compatibility checks; enabled in the dedicated CI matrix."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from megatron_straggler_patch.wandb_exporter import WandbExporter
from megatron_straggler_patch.wandb_workspace import build_workspace


@unittest.skipUnless(
    sys.version_info >= (3, 10) and os.getenv("STRAGGLER_TEST_WANDB_SDK") == "1",
    "requires Python >=3.10 and STRAGGLER_TEST_WANDB_SDK=1 with optional SDKs installed",
)
class RealWandbSdkTests(unittest.TestCase):
    def test_offline_exporter_with_real_sdk(self):
        import wandb

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "analyzer.log"
            log.write_text(
                json.dumps(
                    {
                        "event": "straggler_iteration_timing",
                        "job_id": "sdk-test",
                        "iteration_id": 7,
                        "actual_iteration_ms": 150,
                        "expected_iteration_ms": 100,
                        "overrun_ratio": 0.5,
                        "overrun_threshold": 0.8,
                        "slow": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            # Do not let a developer's login or existing training run configure this test.
            environment = {key: value for key, value in os.environ.items() if not key.startswith("WANDB_")}
            environment.update(WANDB_MODE="offline", WANDB_PROJECT="observer-sdk-test", WANDB_CONSOLE="off")
            with patch.dict(os.environ, environment, clear=True):
                exporter = WandbExporter(wandb, log, "sdk-test", root)
                try:
                    exporter._process_new_lines()
                    exporter.process_payload(
                        {
                            "job_id": "sdk-test",
                            "iteration_id": 7,
                            "alert_type": "compute_slow_node",
                            "global_rank": 2,
                            "hostname": "node-a",
                            "region": "mlp_compute",
                            "ratio": 2,
                            "elapsed_ms": 80,
                        }
                    )
                finally:
                    exporter.request_stop()
                    exporter.run_forever()
                self.assertEqual(exporter.log_failures, 0)
                self.assertTrue(list(root.glob("wandb/offline-run-*/*.wandb")))

    def test_workspace_construction_with_real_sdk(self):
        import wandb_workspaces.reports.v2 as wr
        import wandb_workspaces.workspaces as ws

        workspace = build_workspace(ws, wr, "test-team", "straggler-observer")
        self.assertFalse(workspace.auto_generate_panels)
        self.assertEqual(len(workspace.sections), 3)
        self.assertFalse(workspace.sections[-1].is_open)
        # Validate the SDK's actual panel serialization without saving or networking.
        for section in workspace.sections:
            section._to_model()

    def test_workspace_graphql_transport_for_installed_sdk(self):
        from wandb_workspaces._graphql import execute_graphql

        # Exercise the real compatibility helper without authenticating or
        # modifying a remote workspace. 0.31 removed the legacy wandb_gql module.
        query = "query { viewer { id } }"
        expected = {"viewer": {"id": "test"}}
        service = SimpleNamespace(execute_graphql=Mock(return_value=expected))
        api = SimpleNamespace(_service_api=service)
        self.assertEqual(execute_graphql(api, query), expected)
        service.execute_graphql.assert_called_once_with(query, variables={})

        try:
            import wandb_gql
        except ImportError:
            return  # The 0.31 matrix job has no legacy transport.
        client = SimpleNamespace(execute=Mock(return_value=expected))
        self.assertEqual(execute_graphql(SimpleNamespace(client=client), query), expected)
        self.assertEqual(client.execute.call_args.kwargs, {"variable_values": {}})


if __name__ == "__main__":
    unittest.main()
