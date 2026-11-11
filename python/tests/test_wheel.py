"""Exercise the installed wheel in fresh interpreters, without a launcher."""

import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
import zipfile


class TestInstalledWheel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.root = Path(cls.directory.name)
        source = cls.root / "source"
        shutil.copytree(
            Path(__file__).parents[1], source,
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", "dist", ".pytest_cache"),
        )
        cls.env = {
            key: value for key, value in os.environ.items()
            if not key.startswith("MCORE_STRAGGLER_") and key not in {"PYTHONPATH", "PYTHONHOME"}
        }
        cls.env["MCORE_STRAGGLER_AUTO_INSTALL"] = "1"
        cls.env["MCORE_STRAGGLER_EXPECTED_ITERATION_MS"] = "100"
        build = subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--no-index",
             str(source), "--wheel-dir", str(cls.root / "wheels")],
            capture_output=True, text=True, env=cls.env, timeout=120,
        )
        if build.returncode:
            raise RuntimeError(build.stdout + build.stderr)
        cls.wheel = next((cls.root / "wheels").glob("*.whl"))
        cls.venv = cls.root / "venv"
        # Relocatable CPython builds need the original binary's library path.
        venv.EnvBuilder(with_pip=True, symlinks=os.name != "nt").create(cls.venv)
        cls.python = cls.venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        cls.install_wheel()

    @classmethod
    def install_wheel(cls):
        result = subprocess.run(
            [str(cls.python), "-m", "pip", "install", "--no-index", "--no-deps", str(cls.wheel)],
            capture_output=True, text=True, env=cls.env, timeout=60,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def run_python(self, *args, cwd=None, env=None):
        result = subprocess.run(
            [str(self.python), *args], cwd=cwd or self.root,
            capture_output=True, text=True, env={**self.env, **(env or {})}, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def fixture(self, root, *, musa=False):
        sources = {
            "megatron/__init__.py": "",
            "megatron/core/__init__.py": "",
            "megatron/core/utils.py": "class StragglerDetector: pass\n__straggler__ = StragglerDetector()\n",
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
        }
        if musa:
            sources.update({
                "torch.py": "class Tensor: pass\nmusa = object()\n",
                "musa_patch/training.py": "def train_step(): return 9\n",
                "musa_patch/__init__.py": (
                    "import torch\nfrom megatron.core.transformer.moe.experts import SequentialMLP\n"
                    "assert not hasattr(SequentialMLP.forward, '__low_overhead_straggler_hook__')\n"
                    "SequentialMLP.forward = lambda self, value: value + 10\n"
                    "from . import training\nREADY = True\n"
                ),
            })
        for path, source in sources.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source, encoding="utf-8")

    def test_wheel_owns_startup_files_at_site_packages_root(self):
        with zipfile.ZipFile(self.wheel) as wheel:
            files = wheel.namelist()
            record = next(path for path in files if path.endswith(".dist-info/RECORD"))
            records = {row[0] for row in csv.reader(io.StringIO(wheel.read(record).decode()))}
            for name in ("megatron_straggler_patch.pth", "megatron_straggler_patch.start",
                         "_megatron_straggler_bootstrap.py"):
                self.assertIn(name, files)
                self.assertIn(name, records)
            entry_points = next(path for path in files if path.endswith(".dist-info/entry_points.txt"))
            self.assertIn(
                "megatron-straggler-wandb-export = megatron_straggler_patch.wandb_exporter:main",
                wheel.read(entry_points).decode(),
            )
            metadata = next(path for path in files if path.endswith(".dist-info/METADATA"))
            metadata_text = wheel.read(metadata).decode()
            self.assertIn("Provides-Extra: wandb", metadata_text)
            self.assertIn("wandb<0.32,>=0.25", metadata_text)
            self.assertIn("wandb-workspaces<0.4.1,>=0.4.0", metadata_text)

    def test_startup_is_lazy_and_idempotent(self):
        result = self.run_python("-c", """
import sys
import _megatron_straggler_bootstrap as bootstrap
bootstrap.install()
bootstrap.install()
assert sys.meta_path.count(bootstrap._finder) == 1
assert 'megatron_straggler_patch' not in sys.modules
assert 'megatron' not in sys.modules and 'torch' not in sys.modules
""")
        self.assertEqual(result.stderr, "")

    def test_plain_script_and_spawned_worker_are_automatically_instrumented(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            self.fixture(root)
            script = root / "train.py"
            script.write_text("""
import multiprocessing
import sys
from megatron.core.transformer.moe.experts import SequentialMLP
from megatron.core.utils import StragglerDetector
from megatron.training.training import train_step, stimer
assert SequentialMLP.forward.__low_overhead_straggler_hook__
assert SequentialMLP().forward(4) == 5
assert train_step.__low_overhead_straggler_iteration_hook__
assert StragglerDetector.__module__ == 'megatron_straggler_patch.compat'
assert isinstance(stimer, StragglerDetector)

def child():
    assert SequentialMLP.forward.__low_overhead_straggler_hook__

if __name__ == '__main__':
    assert sys.argv[1:] == ['--original-argument']
    process = multiprocessing.get_context('spawn').Process(target=child)
    process.start()
    process.join(15)
    assert process.exitcode == 0
""", encoding="utf-8")
            result = self.run_python(str(script), "--original-argument")
            reports = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
            self.assertTrue(reports)
            self.assertTrue(all(report["adapter"] == "generic" for report in reports))

    def test_module_entrypoint_and_disable_switch(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            self.fixture(root)
            (root / "train.py").write_text("""
import os
from megatron.core.transformer.moe.experts import SequentialMLP
enabled = os.getenv('MCORE_STRAGGLER_AUTO_INSTALL') != '0'
assert bool(getattr(SequentialMLP.forward, '__low_overhead_straggler_hook__', False)) == enabled
""", encoding="utf-8")
            self.run_python("-m", "train", cwd=root)
            result = self.run_python("-m", "train", cwd=root, env={"MCORE_STRAGGLER_AUTO_INSTALL": "0"})
            self.assertEqual(result.stderr, "")
        self.run_python("-S", "-c", "import sys; assert '_megatron_straggler_bootstrap' not in sys.modules")

    def test_musa_finishes_platform_patching_before_observer_installs(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            self.fixture(root, musa=True)
            (root / "train.py").write_text("""
import musa_patch
assert musa_patch.READY
from megatron.core.transformer.moe.experts import SequentialMLP
from musa_patch.training import train_step, stimer
assert SequentialMLP.forward.__low_overhead_straggler_hook__
assert SequentialMLP().forward(4) == 14
assert train_step.__low_overhead_straggler_musa_iteration_hook__
assert stimer.__class__.__module__ == 'megatron_straggler_patch.compat'
""", encoding="utf-8")
            for command in (("-m", "train"),
                            ("-m", "megatron_straggler_patch.x1w_launcher", str(root / "train.py"))):
                with self.subTest(command=command):
                    result = self.run_python(*command, cwd=root)
                    reports = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
                    self.assertTrue(reports)
                    self.assertTrue(all(report["adapter"] == "x1w_musa" for report in reports))

    def test_observer_import_failure_does_not_break_training(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            self.fixture(root)
            self.run_python("-c", """
import builtins
original = builtins.__import__
def fail_observer(name, *args, **kwargs):
    if name.startswith('megatron_straggler_patch'):
        raise RuntimeError('broken observer')
    return original(name, *args, **kwargs)
builtins.__import__ = fail_observer
from megatron.core.transformer.moe.experts import SequentialMLP
assert SequentialMLP().forward(4) == 5
""", cwd=root)

    def test_platform_import_error_is_preserved_and_does_not_poison_later_imports(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            self.fixture(root)
            (root / "musa_patch.py").write_text("raise RuntimeError('original platform error')\n", encoding="utf-8")
            self.run_python("-c", """
try:
    import musa_patch
except RuntimeError as error:
    assert str(error) == 'original platform error'
else:
    raise AssertionError('platform failure was swallowed')
from megatron.core.transformer.moe.experts import SequentialMLP
assert SequentialMLP.forward.__low_overhead_straggler_hook__
""", cwd=root)

    def test_uninstall_removes_automatic_startup(self):
        try:
            self.run_python("-m", "pip", "uninstall", "-y", "megatron-straggler-patch")
            self.run_python("-c", """
import pathlib
import site
import sys
assert '_megatron_straggler_bootstrap' not in sys.modules
for path in site.getsitepackages():
    for name in ('megatron_straggler_patch.pth', 'megatron_straggler_patch.start'):
        assert not (pathlib.Path(path) / name).exists()
""")
        finally:
            self.install_wheel()


if __name__ == "__main__":
    unittest.main()
