import importlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from megatron_straggler_patch.import_hook import ImportHooks


class TestImportHooks(unittest.TestCase):
    def setUp(self):
        self.hooks = ImportHooks()
        self.addCleanup(self.hooks.uninstall)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.path_patch = patch.object(sys, "path", [str(self.root), *sys.path])
        self.path_patch.start()
        self.addCleanup(self.path_patch.stop)

    def fixture(self, source, name="_observer_import_fixture"):
        (self.root / f"{name}.py").write_text(source, encoding="utf-8")
        self.addCleanup(sys.modules.pop, name, None)
        importlib.invalidate_caches()
        return name

    def test_deferred_callbacks_patch_before_from_import_and_repeat_on_reload(self):
        name = self.fixture("def value(): return 3\n")
        calls = []

        def install(module):
            calls.append(module.value())
            original = module.value
            module.value = lambda: original() + 1
            return True

        self.hooks.register(name, "value", install)
        self.hooks.register(name, "value", install)
        self.assertNotIn(name, sys.modules)
        self.assertEqual(self.hooks.results["value"], "pending:module-not-imported")
        namespace = {}
        exec(f"from {name} import value", namespace)
        self.assertEqual(namespace["value"](), 4)
        module = importlib.import_module(name)
        self.assertEqual(calls, [3])
        importlib.reload(module)
        self.assertEqual(module.value(), 4)
        self.assertEqual(calls, [3, 3])
        self.assertEqual(self.hooks.results["value"], "installed")

    def test_loaded_module_receives_same_callback_argument(self):
        name = self.fixture("READY = True\n")
        module = importlib.import_module(name)
        callback = Mock(return_value=True)
        self.hooks.register(name, "ready", callback)
        self.hooks.register(name, "ready", callback)
        callback.assert_called_once_with(module)

    def test_callback_failure_does_not_block_import_or_other_callbacks(self):
        name = self.fixture("READY = True\n")
        callback = Mock(return_value=True)
        self.hooks.register(name, "bad", Mock(side_effect=ValueError("observation failed")))
        self.hooks.register(name, "good", callback)
        self.assertTrue(importlib.import_module(name).READY)
        callback.assert_called_once()
        self.assertEqual(self.hooks.results, {"bad": "skipped:ValueError", "good": "installed"})

    def test_failed_module_import_is_not_swallowed_and_can_be_retried(self):
        name = self.fixture(
            "import os\nif os.getenv('_OBSERVER_TEST_IMPORT_FAIL'): raise RuntimeError('training import')\n"
        )
        callback = Mock(return_value=True)
        self.hooks.register(name, "ready", callback)
        with patch.dict(os.environ, {"_OBSERVER_TEST_IMPORT_FAIL": "1"}):
            with self.assertRaisesRegex(RuntimeError, "training import"):
                importlib.import_module(name)
        callback.assert_not_called()
        importlib.import_module(name)
        callback.assert_called_once()

    def test_partial_module_is_not_patched_before_execution_finishes(self):
        name = "_observer_import_fixture"
        self.fixture(
            "import sys\nfrom _observer_import_control import hooks, callback\n"
            f"hooks.register({name!r}, 'second', callback)\n"
            "assert not callback.called\nREADY = True\n"
        )
        callback = Mock(side_effect=lambda module: module.READY)
        control = types.ModuleType("_observer_import_control")
        control.hooks, control.callback = self.hooks, callback
        self.hooks.register(name, "first", lambda module: module.READY)
        with patch.dict(sys.modules, {control.__name__: control}):
            module = importlib.import_module(name)
        callback.assert_called_once_with(module)

    def test_current_finders_and_loader_interfaces_are_preserved(self):
        name = "_observer_custom_loader_fixture"
        self.addCleanup(sys.modules.pop, name, None)

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return None

            def exec_module(self, module):
                module.READY = True

            def get_resource_reader(self, fullname):
                return "resource-reader"

        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == name:
                    return importlib.util.spec_from_loader(fullname, Loader())

        self.hooks.register(name, "ready", lambda module: module.READY)
        finder = Finder()
        sys.meta_path.append(finder)
        self.addCleanup(sys.meta_path.remove, finder)
        chain = list(sys.meta_path)
        chain_object = sys.meta_path
        module = importlib.import_module(name)
        self.assertIs(sys.meta_path, chain_object)
        self.assertEqual(sys.meta_path, chain)
        self.assertEqual(module.__loader__.get_resource_reader(name), "resource-reader")
        self.assertEqual(self.hooks.results["ready"], "installed")

    def test_nested_imports_and_independent_registries_both_receive_callbacks(self):
        second = ImportHooks()
        self.addCleanup(second.uninstall)
        inner = self.fixture("READY = True\n", "_observer_inner_fixture")
        outer = self.fixture(f"import {inner}\nREADY = {inner}.READY\n")
        calls = []
        self.hooks.register(inner, "inner", lambda module: calls.append("inner") or module.READY)
        self.hooks.register(outer, "outer", lambda module: calls.append("outer") or module.READY)
        second.register(outer, "second", lambda module: calls.append("second") or module.READY)
        importlib.import_module(outer)
        self.assertEqual(calls, ["inner", "outer", "second"])

    def test_import_failure_preserves_finder_chain(self):
        name = self.fixture("raise ImportError('original error')\n")
        self.hooks.register(name, "ready", Mock())
        chain = list(sys.meta_path)
        with self.assertRaisesRegex(ImportError, "original error"):
            importlib.import_module(name)
        self.assertEqual(sys.meta_path, chain)


class TestAutomaticPatch(unittest.TestCase):
    def test_musa_bootstrap_remains_first_and_optional_hooks_are_deferred(self):
        from megatron_straggler_patch.import_hook import HookResults
        from megatron_straggler_patch.platforms import x1w_musa

        order = []
        results = HookResults()

        def import_platform(name):
            self.assertEqual(name, "musa_patch")
            order.append("musa")

        def install_generic():
            order.append("generic")
            return results

        with patch.object(x1w_musa, "_installed", False), patch.object(
            x1w_musa, "_import_hooks", None
        ), patch.object(x1w_musa.importlib, "import_module", side_effect=import_platform), patch.object(
            x1w_musa, "install_generic", side_effect=install_generic
        ), patch.object(x1w_musa, "get_detector", return_value=Mock()), patch.dict(
            os.environ, {"MCORE_STRAGGLER_EXPECTED_ITERATION_MS": "100"}
        ):
            try:
                installed = x1w_musa.install()
                self.assertEqual(order, ["musa", "generic"])
                self.assertIs(installed, results)
                self.assertIs(x1w_musa.install(), results)
                for key in (x1w_musa.MUSA_ITERATION_HOOK_PATH, *(
                    path + ".preload_tensors" for path in x1w_musa.X1W_CHECKPOINT_CLASSES
                )):
                    self.assertEqual(results[key], "pending:module-not-imported")
            finally:
                if x1w_musa._import_hooks is not None:
                    x1w_musa._import_hooks.uninstall()

    def test_launcher_installs_hooks_lazily_and_publishes_resolved_statuses(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {
                "megatron/__init__.py": "",
                "megatron/core/__init__.py": "",
                "megatron/core/utils.py": "class StragglerDetector: pass\n__straggler__ = StragglerDetector()\n",
                "megatron/core/pipeline_parallel/__init__.py": "",
                "megatron/core/pipeline_parallel/schedules.py": "def forward_step(): return 7\n",
                "megatron/core/transformer/__init__.py": "",
                "megatron/core/transformer/moe/__init__.py": "",
                "megatron/core/transformer/moe/experts.py": (
                    "class SequentialMLP:\n    def forward(self, value): return value + 1\n"
                ),
                "megatron/training/__init__.py": "",
                "megatron/training/training.py": (
                    "from megatron.core.utils import StragglerDetector\n"
                    "stimer = StragglerDetector()\ndef train_step(): return 8\n"
                ),
                "custom_layer.py": "def forward(value): return value + 2\n",
            }
            for path, source in sources.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source, encoding="utf-8")
            script = root / "train.py"
            script.write_text(
                "import sys\n"
                "assert 'megatron' not in sys.modules and 'torch' not in sys.modules\n"
                "from megatron.core.utils import StragglerDetector\n"
                "from megatron_straggler_patch import StragglerDetector as Expected, install\n"
                "assert StragglerDetector is Expected\n"
                "from megatron.core.pipeline_parallel.schedules import forward_step\n"
                "assert forward_step.__low_overhead_straggler_execution_hook__\n"
                "from megatron.core.transformer.moe.experts import SequentialMLP\n"
                "assert SequentialMLP.forward.__low_overhead_straggler_hook__\n"
                "assert SequentialMLP().forward(4) == 5\n"
                "from megatron.training.training import train_step, stimer\n"
                "assert train_step.__low_overhead_straggler_iteration_hook__\n"
                "assert isinstance(stimer, Expected)\n"
                "from custom_layer import forward\n"
                "assert forward.__low_overhead_straggler_hook__\n"
                "assert forward(4) == 6\n"
                "assert install() is install()\n"
                "assert 'torch' not in sys.modules\n",
                encoding="utf-8",
            )
            env = dict(os.environ)
            env.update(
                PYTHONPATH=str(Path(__file__).parents[1] / "src"),
                MCORE_STRAGGLER_EXPECTED_ITERATION_MS="100",
                MCORE_STRAGGLER_EXTRA_HOOKS=json.dumps(
                    [{"path": "custom_layer:forward", "region": "custom", "work_units": "zero"}]
                ),
            )
            result = subprocess.run(
                [sys.executable, "-S", "-m", "megatron_straggler_patch.launcher", str(script)],
                capture_output=True, text=True, env=env, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            reports = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
            key = "megatron.core.transformer.moe.experts:SequentialMLP.forward"
            initial = {entry["path"]: entry["status"] for entry in reports[0]["hooks"]}
            final = {entry["path"]: entry["status"] for entry in reports[-1]["hooks"]}
            self.assertEqual(initial[key], "pending:module-not-imported")
            self.assertEqual(final[key], "installed")
            self.assertEqual(final["megatron.core.transformer.moe.experts:TEGroupedMLP.forward"], "skipped:AttributeError")
            self.assertIsNone(reports[0]["megatron"]["root"])
            self.assertIsNotNone(reports[-1]["megatron"]["root"])

    def test_already_loaded_detector_and_training_globals_are_repaired(self):
        from megatron_straggler_patch import StragglerDetector, patch as patch_module

        utils = types.ModuleType("megatron.core.utils")
        utils.StragglerDetector = object()
        training = types.ModuleType("megatron.training.training")
        training.stimer = object()
        with patch.dict(sys.modules, {utils.__name__: utils, training.__name__: training}), patch.object(
            patch_module, "_installed", False
        ), patch.object(patch_module, "_import_hooks", None):
            try:
                results = patch_module.install()
                self.assertIs(utils.StragglerDetector, StragglerDetector)
                self.assertIs(training.stimer, utils.__straggler__)
                self.assertIs(patch_module.install(), results)
            finally:
                if patch_module._import_hooks is not None:
                    patch_module._import_hooks.uninstall()


if __name__ == "__main__":
    unittest.main()
