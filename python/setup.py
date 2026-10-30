"""Place interpreter startup files in the wheel's site-packages root."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

STARTUP_FILES = ("megatron_straggler_patch.pth", "megatron_straggler_patch.start")


class BuildPy(build_py):
    def run(self):
        super().run()
        # Editable development installs retain explicit launcher/auto imports.
        # A distributable wheel owns these files, including their RECORD entries.
        if not self.editable_mode:
            for name in STARTUP_FILES:
                self.copy_file(name, str(Path(self.build_lib) / name))

    def get_outputs(self, include_bytecode=True):
        outputs = super().get_outputs(include_bytecode)
        if not self.editable_mode:
            outputs.extend(str(Path(self.build_lib) / name) for name in STARTUP_FILES)
        return outputs


setup(cmdclass={"build_py": BuildPy})
