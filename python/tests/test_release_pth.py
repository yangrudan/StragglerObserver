"""Verify release injection in fresh Python environments without a launcher."""

import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

from megatron_straggler_patch import install_startup


class TestReleasePth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="straggler-pth-test-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.repo = Path(__file__).resolve().parents[2]
        cls.release = cls.root / "release"
        (cls.release / "python").mkdir(parents=True)
        (cls.release / "python/src").symlink_to(cls.repo / "python/src", target_is_directory=True)
        shutil.copytree(cls.repo / "scripts/release/kimi_k2", cls.release / "scripts",
                        ignore=shutil.ignore_patterns("bin"))
        (cls.release / "scripts/lib").mkdir()
        shutil.copy2(cls.repo / "scripts/lib/wandb_exporter.sh", cls.release / "scripts/lib/wandb_exporter.sh")
        cls.environment = cls.root / "venv"
        venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(cls.environment)
        cls.python = cls.environment / "bin/python"
        cls.env = {key: value for key, value in os.environ.items()
                   if not key.startswith(("MCORE_STRAGGLER_", "STRAGGLER_"))
                   and key not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHON_BIN"}}
        cls.env.update(STRAGGLER_OBSERVER_ROOT=str(cls.release), MCORE_STRAGGLER_AUTO_INSTALL="1")
        cls.installer = cls.repo / "python/src/megatron_straggler_patch/install_startup.py"
        cls.install()

    @classmethod
    def install(cls):
        result = subprocess.run([str(cls.python), str(cls.installer)], env=cls.env,
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return json.loads(result.stdout)

    def run_python(self, code, *, env=None, cwd=None):
        result = subprocess.run([str(self.python), "-c", code], env={**self.env, **(env or {})},
                                cwd=cwd or self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_real_site_startup_is_lazy_and_installation_is_idempotent(self):
        self.assertEqual(self.install()["changed_files"], [])
        result = self.run_python("""
import json, os, sys
import _megatron_straggler_bootstrap as bootstrap
assert bootstrap._finder in sys.meta_path
assert os.environ['MCORE_STRAGGLER_INJECTION_MODE'] == 'pth'
assert 'torch' not in sys.modules and 'megatron' not in sys.modules
assert not any(name.startswith('megatron_straggler_patch') for name in sys.modules)
print(json.dumps({'args': sys.argv, 'source': bootstrap.__file__}))
""")
        self.assertEqual(json.loads(result.stdout)["args"], ["-c"])
        self.assertEqual(result.stderr, "")

    def test_startup_is_inert_outside_a_sourced_job_and_supports_opt_out(self):
        for env in ({"STRAGGLER_OBSERVER_ROOT": ""}, {"MCORE_STRAGGLER_AUTO_INSTALL": "0"}):
            with self.subTest(env=env):
                self.run_python("import sys; assert '_megatron_straggler_bootstrap' not in sys.modules", env=env)

    def test_plain_script_and_spawned_child_get_pth_hooks_without_argument_changes(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            for name, content in {
                "megatron/__init__.py": "",
                "megatron/core/__init__.py": "",
                "megatron/core/utils.py": "class StragglerDetector: pass\n",
                "megatron/core/transformer/__init__.py": "",
                "megatron/core/transformer/moe/__init__.py": "",
                "megatron/core/transformer/moe/experts.py": "class SequentialMLP:\n    def forward(self, x): return x + 1\n",
            }.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
            script = root / "train.py"
            script.write_text("""
import multiprocessing, sys
from megatron.core.transformer.moe.experts import SequentialMLP
assert SequentialMLP.forward.__low_overhead_straggler_hook__
assert SequentialMLP().forward(3) == 4
assert not any('launcher' in name for name in sys.modules if name.startswith('megatron_straggler_patch'))
def child():
    assert SequentialMLP.forward.__low_overhead_straggler_hook__
if __name__ == '__main__':
    assert sys.argv[1:] == ['--untouched', 'two words']
    p = multiprocessing.get_context('spawn').Process(target=child)
    p.start()
    p.join(10)
    assert p.exitcode == 0
""")
            result = subprocess.run([str(self.python), str(script), "--untouched", "two words"],
                                    env=self.env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            reports = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
            self.assertTrue(reports)
            self.assertTrue(all(report["injection"] == "pth" for report in reports))

    def test_source_keeps_original_torchrun_path_and_arguments(self):
        binaries = self.release / "rust"
        binaries.mkdir(exist_ok=True)
        (binaries / "straggler-analyzer").write_text("#!/bin/sh\nexit 0\n")
        (binaries / "straggler-node-agent").write_text(
            f"#!{self.python}\nimport socket, sys, time\n"
            "s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)\n"
            "s.bind(sys.argv[sys.argv.index('--socket-path') + 1])\ntime.sleep(30)\n"
        )
        real_bin = self.root / "real-bin"
        real_bin.mkdir(exist_ok=True)
        torchrun = real_bin / "torchrun"
        torchrun.write_text(f"#!{self.python}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        torchrun.chmod(0o755)
        job_id = self.root.name + "-source"
        pid_file = Path("/tmp") / ("straggler-agent-" + job_id + ".pid")
        environment = {
            **self.env, "PYTHON_BIN": str(self.python), "RANK": "1", "WORLD_SIZE": "1",
            "MASTER_ADDR": "127.0.0.1", "JOB_NAME": job_id,
            "PATH": str(real_bin) + os.pathsep + self.env["PATH"],
            "MCORE_STRAGGLER_AGENT_SOCKET": str(self.root / "agent.sock"),
            "STRAGGLER_LOCAL_ROOT": str(self.root / "local-bin"),
            "STRAGGLER_LOG_DIR": str(self.root / "logs"),
        }
        try:
            result = subprocess.run(
                ["bash", "-c", '''
original_path=$PATH
source "$STRAGGLER_OBSERVER_ROOT/scripts/install-straggler-observer.sh" || exit $?
[[ "$PATH" == "$original_path" ]] || exit 11
[[ -z ${MCORE_STRAGGLER_LAUNCHER_MODULE+x} ]] || exit 12
[[ -z ${PYTHONPATH+x} ]] || exit 13
torchrun --nnodes 1 train.py --untouched "two words"
'''], env=environment, capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = result.stdout.splitlines()
            self.assertEqual(json.loads(lines[-1]), ["--nnodes", "1", "train.py", "--untouched", "two words"])
            self.assertTrue(any(json.loads(line).get("event") == "straggler_pth_ready" for line in lines[:-1]))
        finally:
            if pid_file.exists():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), signal.SIGTERM)
                pid_file.unlink()

    def test_install_passes_kimi_collection_defaults_and_environment_overrides(self):
        cases = [
            ({}, ("60000", "65000", "50000", "10", "auto")),
            ({"STRAGGLER_DEBUG_RECORDS": "0"}, ("60000", "65000", "50000", "10", "0")),
            ({"STRAGGLER_WINDOW_TIMEOUT_MS": "12000",
              "STRAGGLER_ITERATION_CORRELATION_WAIT_MS": "15000",
              "STRAGGLER_MAX_ITERATION_STATES": "75000",
              "MCORE_STRAGGLER_STATS_EVERY_WINDOWS": "3",
              "STRAGGLER_DEBUG_RECORDS": "auto"},
             ("12000", "15000", "75000", "3", "auto")),
        ]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory(dir=self.root) as directory:
                root = Path(directory)
                release = root / "release"
                release.mkdir()
                (release / "python").symlink_to(self.release / "python", target_is_directory=True)
                shutil.copytree(self.repo / "scripts/release/kimi_k2", release / "scripts",
                                ignore=shutil.ignore_patterns("bin"))
                (release / "scripts/lib").mkdir()
                shutil.copy2(self.repo / "scripts/lib/wandb_exporter.sh", release / "scripts/lib")
                (release / "rust").mkdir()
                for role in ("analyzer", "node-agent"):
                    (release / "rust" / ("straggler-" + role)).write_text(
                        f"#!{self.python}\n"
                        "import json, os, socket, sys, time\nfrom pathlib import Path\n"
                        f"role = {role!r}\n"
                        "Path(os.environ['CAPTURE_DIR'], role + '.json').write_text(json.dumps({"
                        "'args': sys.argv[1:], 'stats': os.environ['MCORE_STRAGGLER_STATS_EVERY_WINDOWS'],"
                        "'debug': os.environ['STRAGGLER_DEBUG_RECORDS']}))\n"
                        "if role == 'node-agent':\n"
                        "    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)\n"
                        "    sock.bind(sys.argv[sys.argv.index('--socket-path') + 1])\n"
                        "time.sleep(30)\n"
                    )
                job_id = root.name + "-options"
                env = {
                    **self.env, "STRAGGLER_OBSERVER_ROOT": str(release),
                    "PYTHON_BIN": str(self.python), "RANK": "0", "NNODES": "4",
                    "GPUS_PER_NODE": "8", "MASTER_ADDR": "127.0.0.1", "JOB_NAME": job_id,
                    "MCORE_STRAGGLER_AGENT_SOCKET": str(root / "agent.sock"),
                    "STRAGGLER_LOCAL_ROOT": str(root / "local"),
                    "STRAGGLER_LOG_DIR": str(root / "logs"), "CAPTURE_DIR": str(root),
                    "STRAGGLER_WANDB_ENABLED": "0", **overrides,
                }
                for name in ("SLURM_JOB_ID", "VC_MASTER_HOSTS"):
                    env.pop(name, None)
                try:
                    result = subprocess.run(
                        ["bash", "-c", 'source "$STRAGGLER_OBSERVER_ROOT/scripts/install-straggler-observer.sh"'],
                        env=env, capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    analyzer = json.loads((root / "analyzer.json").read_text())
                    agent = json.loads((root / "node-agent.json").read_text())
                    args = analyzer["args"]
                    for flag, value in zip(
                        ("--window-timeout-ms", "--iteration-correlation-wait-ms", "--max-iteration-states"),
                        expected[:3],
                    ):
                        self.assertEqual(args.count(flag), 1)
                        self.assertEqual(args[args.index(flag) + 1], value)
                    self.assertEqual((analyzer["stats"], agent["stats"]), (expected[3], expected[3]))
                    self.assertEqual(analyzer["debug"], expected[4])
                    self.assertEqual("--auto-debug-records" in args, expected[4] == "auto")
                    self.assertNotIn("--debug-records", args)
                    for flag, value in (("--batch-size", "64"), ("--flush-ms", "250"),
                                        ("--max-frame-bytes", "65536"), ("--send-queue-capacity", "256"),
                                        ("--priority-queue-capacity", "64")):
                        self.assertEqual(agent["args"][agent["args"].index(flag) + 1], value)
                finally:
                    for role in ("agent", "analyzer"):
                        pid_file = Path("/tmp") / ("straggler-" + role + "-" + job_id + ".pid")
                        if pid_file.exists():
                            with contextlib.suppress(ProcessLookupError):
                                os.kill(int(pid_file.read_text()), signal.SIGTERM)
                            pid_file.unlink()
                    (Path("/tmp") / ("straggler-analyzer-" + job_id + ".log-path")).unlink(missing_ok=True)

    def test_installer_falls_back_only_to_enabled_user_site_and_reports_failure(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            blocked, user = root / "blocked", root / "user"
            blocked.write_text("not a directory")
            with patch.object(install_startup, "candidate_directories", return_value=[blocked, user]):
                report = install_startup.install_startup()
                self.assertEqual(report["site_packages"], str(user))
            with patch.object(install_startup, "candidate_directories", return_value=[blocked]):
                with self.assertRaisesRegex(RuntimeError, "PYTHON_BIN"):
                    install_startup.install_startup()
        with patch.object(install_startup.site, "ENABLE_USER_SITE", False):
            self.assertEqual(len(install_startup.candidate_directories()), 1)

    def test_musa_plain_entrypoint_auto_configures_and_advances_without_log_flag(self):
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            root = Path(directory)
            files = {
                "torch.py": '''
import sys, types
class Tensor: pass
class Event:
    def __init__(self, **kwargs): pass
    def record(self): pass
    def query(self): return True
    def elapsed_time(self, other): return 1.0
musa = types.SimpleNamespace(is_available=lambda: True, Event=Event)
distributed = types.ModuleType('torch.distributed')
distributed.ready = False
distributed.is_initialized = lambda: distributed.ready
distributed.get_world_size = lambda: 4
distributed.get_rank = lambda: 0
sys.modules['torch.distributed'] = distributed
''',
                "megatron/__init__.py": "",
                "megatron/core/__init__.py": "",
                "megatron/core/utils.py": "class StragglerDetector: pass\n",
                "megatron/core/parallel_state.py": '''
import torch
model_parallel_is_initialized = lambda: torch.distributed.ready
get_pipeline_model_parallel_rank = lambda: 0
get_expert_model_parallel_rank = lambda: 0
get_expert_data_parallel_rank = lambda: 0
get_tensor_model_parallel_rank = lambda: 0
get_pipeline_model_parallel_world_size = lambda: 1
get_expert_model_parallel_world_size = lambda: 1
get_tensor_model_parallel_world_size = lambda: 2
get_context_parallel_world_size = lambda: 1
''',
                "megatron/training/__init__.py": "",
                "megatron/training/global_vars.py": "from types import SimpleNamespace\nget_args = lambda: SimpleNamespace(curr_iteration=0)\n",
                "musa_patch/__init__.py": "import torch\nfrom . import training\nREADY = True\n",
                "musa_patch/training.py": "def train_step(): return 9\n",
            }
            for name, content in files.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
            script = root / "train.py"
            script.write_text('''
import sys
import musa_patch
import torch
from megatron.core import parallel_state
from musa_patch.training import stimer, train_step
assert musa_patch.READY
assert not stimer.configured
assert train_step.__low_overhead_straggler_musa_iteration_hook__
torch.distributed.ready = True
assert sys.argv[1:] == ['--original']
assert train_step() == 9
assert stimer.configured and stimer.enabled
assert stimer.world_size == 4
assert stimer._sampler.window_id == 1
assert stimer._sampler.topology.runtime_topology['tp'] == 2
assert not any('launcher' in name for name in sys.modules if name.startswith('megatron_straggler_patch'))
stimer.close()
''')
            result = subprocess.run(
                [str(self.python), str(script), "--original"], capture_output=True, text=True, timeout=30,
                env={**self.env, "MCORE_STRAGGLER_AUTO_ENABLE": "1", "MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO": "0.80"},
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            reports = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
            self.assertTrue(any(r.get("adapter") == "x1w_musa" and r["injection"] == "pth" for r in reports))
            self.assertTrue(any(r.get("event") == "straggler_topology" and r["status"] == "resolved" for r in reports))
