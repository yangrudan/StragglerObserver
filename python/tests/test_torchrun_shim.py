"""Exercise release shim argument forwarding without a GPU or torch install."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SHIM = Path(__file__).resolve().parents[2] / 'scripts/release/kimi_k2/bin/torchrun'
MODULE = 'megatron_straggler_patch.x1w_launcher'


class TestTorchrunShim(unittest.TestCase):
    def run_shim(self, args, updates=None, execute=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = root / 'torchrun'
            real.write_text(
                '#!' + sys.executable + '\n'
                'import json, os, sys\n'
                'args = sys.argv[1:]\n'
                + ('os.execv(args[1], args[1:])\n' if execute else
                   'print(json.dumps(args))\n')
            )
            real.chmod(0o755)
            wrapper = root / 'numa.sh'
            wrapper.write_text('#!/bin/bash\nexec "$@"\n')
            wrapper.chmod(0o755)
            (root / 'probe.py').write_text(
                'import json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(17)\n'
            )
            env = os.environ.copy()
            env.update(MCORE_STRAGGLER_REAL_TORCHRUN=str(real),
                       MCORE_STRAGGLER_AUTO_ENABLE='1',
                       MCORE_STRAGGLER_LAUNCHER_MODULE=MODULE,
                       PYTHONPATH=str(root))
            env.update(updates or {})
            args = [str(wrapper) if a == '<wrapper>' else a for a in args]
            return subprocess.run(['bash', str(SHIM), *args], env=env,
                                  capture_output=True, text=True)

    def forwarded(self, args, updates=None):
        result = self.run_shim(args, updates)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_ordinary_launch_is_unchanged(self):
        prefix = ['--nproc_per_node', '8', '--nnodes=160']
        tail = ['/path with spaces/pretrain.py', '--name', 'two words']
        self.assertEqual(self.forwarded(prefix + tail),
                         prefix + ['--module', MODULE] + tail + ['--log-straggler'])

    def test_numa_launch_uses_python_module_flag(self):
        for flag in ('--no-python', '--no_python'):
            for python in ('python', 'python3', '/usr/bin/python3.10'):
                with self.subTest(flag=flag, python=python):
                    prefix = ['--nproc_per_node=8', flag, '/path with spaces/numa.sh', python]
                    tail = ['pretrain.py', '--batch-size', '32']
                    self.assertEqual(self.forwarded(prefix + tail),
                                     prefix + ['-m', MODULE] + tail + ['--log-straggler'])

    def test_direct_no_python_interpreter(self):
        self.assertEqual(self.forwarded(['--no-python', 'python', 'train.py']),
                         ['--no-python', 'python', '-m', MODULE, 'train.py', '--log-straggler'])

    def test_observer_options_in_both_launch_modes(self):
        for prefix, option in (([], '--module'), (['--no-python', 'numa.sh', 'python'], '-m')):
            with self.subTest(prefix=prefix):
                self.assertEqual(self.forwarded(prefix + ['train.py', '--log-straggler']),
                                 prefix + [option, MODULE, 'train.py', '--log-straggler'])
                self.assertEqual(self.forwarded(prefix + ['train.py'], {
                    'MCORE_STRAGGLER_AUTO_ENABLE': '0',
                    'MCORE_STRAGGLER_LAUNCHER_MODULE': 'custom.launcher',
                }), prefix + [option, 'custom.launcher', 'train.py'])

    def test_unknown_executables_and_no_script_pass_through(self):
        for args in (['--no-python', 'custom.sh', 'train.py'],
                     ['--no-python', 'train.py'], ['--help']):
            self.assertEqual(self.forwarded(args), args)

    def test_numa_wrapper_executes_module_and_propagates_failure(self):
        result = self.run_shim(
            ['--no-python', '<wrapper>', sys.executable, 'train.py', 'two words'],
            {'MCORE_STRAGGLER_LAUNCHER_MODULE': 'probe'}, execute=True,
        )
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual(json.loads(result.stdout), ['train.py', 'two words', '--log-straggler'])


if __name__ == '__main__':
    unittest.main()
