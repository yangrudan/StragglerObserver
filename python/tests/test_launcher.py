import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from megatron_straggler_patch import launcher, metax_launcher, x1w_launcher


class TestLaunchers(unittest.TestCase):
    def test_local_analyzer_launchers_share_debug_record_mapping(self):
        root = Path(__file__).resolve().parents[2]
        launchers = (
            "run_a100_2machines.sh",
            "run_a100_4gpu.sh",
            "run_a100_4gpu_moe.sh",
            "run_a100_tp1_pp2.sh",
            "run_musa_4gpu.sh",
        )
        for name in launchers:
            with self.subTest(script=name):
                script = (root / "scripts" / name).read_text(encoding="utf-8")
                self.assertIn('source "$SCRIPT_DIR/lib/analyzer_debug_args.sh"', script)
                self.assertIn('"${ANALYZER_DEBUG_ARGS[@]}"', script)

        helper = root / "scripts" / "lib" / "analyzer_debug_args.sh"
        command = (
            f'source "{helper}"; '
            "straggler_configure_analyzer_debug_args || exit $?; "
            "printf '%s\\n' \"${ANALYZER_DEBUG_ARGS[@]}\""
        )
        cases = {
            "0": None,
            "1": "--debug-records",
            "auto": "--auto-debug-records",
        }
        for mode, expected_flag in cases.items():
            with self.subTest(mode=mode):
                env = os.environ.copy()
                env["STRAGGLER_DEBUG_RECORDS"] = mode
                result = subprocess.run(
                    ["bash", "-c", command],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                args = result.stdout.splitlines()
                self.assertIn("--auto-debug-buffer-bytes", args)
                self.assertIn("--auto-debug-recovery-iterations", args)
                self.assertIn("--auto-debug-post-alert-iterations", args)
                if expected_flag is None:
                    self.assertNotIn("--debug-records", args)
                    self.assertNotIn("--auto-debug-records", args)
                else:
                    self.assertIn(expected_flag, args)

        env = os.environ.copy()
        env["STRAGGLER_DEBUG_RECORDS"] = "invalid"
        result = subprocess.run(
            ["bash", "-c", command],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("must be 0, 1, or auto", result.stderr)

    def test_metax_launcher_disables_legacy_fused_kernel_loader(self):
        megatron = types.ModuleType("megatron")
        megatron.__path__ = []
        legacy = types.ModuleType("megatron.legacy")
        legacy.__path__ = []
        fused_kernels = types.ModuleType("megatron.legacy.fused_kernels")
        original_load = object()
        fused_kernels.load = original_load
        legacy.fused_kernels = fused_kernels
        modules = {
            "megatron": megatron,
            "megatron.legacy": legacy,
            "megatron.legacy.fused_kernels": fused_kernels,
        }
        with patch.dict(sys.modules, modules):
            result = metax_launcher._install_metax_megatron_compatibility()
        self.assertIsNot(fused_kernels.load, original_load)
        self.assertEqual(
            result["megatron.legacy.fused_kernels:load"],
            "disabled:metax-compatibility",
        )

    def test_script_directory_is_importable_before_install(self):
        for module in (launcher, metax_launcher, x1w_launcher):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                script = root / "entry.py"
                (root / "sibling_module.py").write_text("VALUE = 7\n", encoding="utf-8")
                script.write_text("import sibling_module\nRESULT = sibling_module.VALUE\n", encoding="utf-8")
                original_argv = sys.argv[:]
                original_path = sys.path[:]
                sys.modules.pop("sibling_module", None)
                try:
                    sys.argv = [module.__name__, str(script), "--flag"]

                    def assert_importable_during_install():
                        __import__("sibling_module")
                        return {"sibling_module:VALUE": "installed"}

                    with patch.object(
                        module, "_install_metax_megatron_compatibility", return_value={}, create=True
                    ), patch.object(module, "install", side_effect=assert_importable_during_install), patch.object(
                        module, "emit_capability_report"
                    ) as emit:
                        module.main()

                    self.assertEqual(sys.argv, [str(script.resolve()), "--flag"])
                    emit.assert_called_once()
                finally:
                    sys.argv = original_argv
                    sys.path[:] = original_path
                    sys.modules.pop("sibling_module", None)

    def test_capability_report_contains_provider_status_and_signature(self):
        from megatron_straggler_patch.diagnostics import emit_capability_report

        stderr = StringIO()
        with patch("megatron_straggler_patch.diagnostics.TorchEventProvider.detect") as detect, patch(
            "megatron_straggler_patch.diagnostics.megatron_revision",
            return_value={"root": "/checkout", "revision": "abc123"},
        ), patch("sys.stderr", stderr):
            detect.return_value = type("Provider", (), {"name": "cuda"})()
            report = emit_capability_report(
                {"megatron_straggler_patch.diagnostics:capability_report": "installed"},
                adapter="generic",
            )

        emitted = json.loads(stderr.getvalue())
        self.assertEqual(emitted, report)
        self.assertEqual(report["provider"], "cuda")
        self.assertEqual(report["adapter"], "generic")
        self.assertEqual(report["megatron"]["revision"], "abc123")
        self.assertEqual(report["hooks"][0]["status"], "installed")
        self.assertIn("hook_results", report["hooks"][0]["signature"])


if __name__ == "__main__":
    unittest.main()
