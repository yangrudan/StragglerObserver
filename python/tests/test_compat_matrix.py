import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TOOL_PATH = Path(__file__).parents[1] / "tools" / "compat_matrix.py"
SPEC = importlib.util.spec_from_file_location("compat_matrix_tool", TOOL_PATH)
compat_matrix = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(compat_matrix)


class TestCompatibilityMatrix(unittest.TestCase):
    def test_static_probe_resolves_pending_hooks_without_importing_entrypoints(self):
        key = "megatron.core.transformer.moe.experts:SequentialMLP.forward"
        results = {key: "pending:module-not-imported", "pretrain_gpt:stimer": "pending:module-not-imported"}
        case = dict(compat_matrix.load_cases()["cuda-dense-tp1-pp1-dp4"])
        case["required_regions"] = ["local_expert_compute"]

        def load(module_name):
            self.assertEqual(module_name, key.split(":")[0])
            results[key] = "installed"

        with patch("megatron_straggler_patch.patch.install", return_value=results), patch(
            "megatron_straggler_patch.device.TorchEventProvider.detect", return_value=None
        ), patch.object(compat_matrix.importlib, "import_module", side_effect=load) as importer, patch.object(
            compat_matrix, "revision", return_value="test-revision"
        ), patch.object(sys, "path", list(sys.path)):
            report = compat_matrix.static_probe(case, Path("/fixture"), require_provider=False)
        importer.assert_called_once()
        self.assertTrue(report["passed"], report["failures"])
        self.assertEqual(report["region_status"]["local_expert_compute"], "installed")

    def test_matrix_covers_accelerators_models_and_parallel_axes(self):
        cases = compat_matrix.load_cases().values()
        self.assertEqual({case["accelerator"] for case in cases}, {"cuda", "musa"})
        self.assertEqual({case["model"] for case in cases}, {"dense", "moe"})
        self.assertTrue(any(case["tp"] > 1 for case in cases))
        self.assertTrue(any(case["pp"] > 1 for case in cases))
        self.assertTrue(any(case["ep"] > 1 for case in cases))
        for case in cases:
            self.assertEqual(case["dp"] % case["ep"], 0)
            self.assertGreaterEqual(case["dp"] // case["ep"], 4)

    def test_matrix_covers_kimi_deepep_transfer_regions(self):
        case = compat_matrix.load_cases()["musa-kimi-deepep-tp1-pp2-ep8-dp32"]
        self.assertEqual(
            set(case["required_regions"]),
            {
                "local_expert_compute",
                "attention_core_compute",
                "optimizer_update_compute",
                "batch_h2d",
                "deepep_metadata_d2h",
                "expert_metadata_d2h",
            },
        )

    def test_hardware_log_verifier_requires_export_receive_and_complete_cohort(self):
        case = compat_matrix.load_cases()["cuda-dense-tp1-pp1-dp4"]
        capability = {
            "event": "straggler_capabilities",
            "provider": "cuda",
            "adapter": "generic",
            "megatron": {"revision": "abc"},
        }
        rank_stats = {
            "event": "straggler_rank_stats",
            "regions": {region: {"samples_exported": 7} for region in case["required_regions"]},
        }
        analyzer_stats = {
            "event": "straggler_analyzer_stats",
            "regions": {
                region: {"records_received": 28, "cohorts_complete": 7} for region in case["required_regions"]
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            training = Path(directory) / "training.log"
            analyzer = Path(directory) / "analyzer.log"
            training.write_text("\n".join(json.dumps(row) for row in (capability, rank_stats)), encoding="utf-8")
            analyzer.write_text(json.dumps(analyzer_stats), encoding="utf-8")
            result = compat_matrix.verify_logs(case, training, analyzer)

        self.assertTrue(result["passed"])
        self.assertEqual(result["megatron_revisions"], ["abc"])

    def test_hardware_log_verifier_rejects_installed_but_unexecuted_hook(self):
        case = compat_matrix.load_cases()["cuda-dense-tp1-pp1-dp4"]
        with tempfile.TemporaryDirectory() as directory:
            training = Path(directory) / "training.log"
            analyzer = Path(directory) / "analyzer.log"
            training.write_text(
                json.dumps(
                    {
                        "event": "straggler_capabilities",
                        "provider": "cuda",
                        "adapter": "generic",
                    }
                ),
                encoding="utf-8",
            )
            analyzer.write_text("", encoding="utf-8")
            result = compat_matrix.verify_logs(case, training, analyzer)

        self.assertFalse(result["passed"])
        self.assertIn("mlp_compute: no exported rank samples", result["failures"])


if __name__ == "__main__":
    unittest.main()
