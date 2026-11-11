import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

from megatron_straggler_patch.wandb_workspace import build_workspace, main


class WorkspaceTests(unittest.TestCase):
    def test_curated_workspace_order_axes_and_diagnostic_visibility(self):
        factory = lambda **kwargs: SimpleNamespace(**kwargs)
        ws = SimpleNamespace(Workspace=factory, Section=factory)
        wr = SimpleNamespace(LinePlot=factory, Layout=factory, WeavePanelSummaryTable=factory, MediaBrowser=factory)
        workspace = build_workspace(ws, wr, "cookieyang1112-zhlab", "straggler-observer")
        self.assertFalse(workspace.auto_generate_panels)
        self.assertEqual(len(workspace.sections), 3)
        overview, ranks, diagnostics = workspace.sections
        self.assertTrue(overview.pinned)
        self.assertTrue(overview.is_open)
        self.assertTrue(ranks.is_open)
        self.assertFalse(diagnostics.is_open)
        self.assertEqual(overview.panels[0].y, ["iteration/actual_ms", "iteration/expected_ms"])
        self.assertTrue(all(panel.x == "observer/iteration_id" for panel in overview.panels))
        self.assertEqual(ranks.panels[0].table_name, "affected_ranks/recent")
        self.assertEqual(ranks.panels[1].media_keys, ["charts/forward_timing"])

    def test_dry_run_needs_no_sdk_or_credentials(self):
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--dry-run"]), 0)
        spec = json.loads(output.getvalue())
        self.assertFalse(spec["auto_generate_panels"])
        self.assertEqual(len(spec["sections"]), 3)


if __name__ == "__main__":
    unittest.main()
