import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from megatron_straggler_patch import launcher, x1w_launcher


class TestLaunchers(unittest.TestCase):
    def test_script_directory_is_importable_before_install(self):
        for module in (launcher, x1w_launcher):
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

                    with patch.object(module, "install", side_effect=assert_importable_during_install):
                        module.main()

                    self.assertEqual(sys.argv, [str(script.resolve()), "--flag"])
                finally:
                    sys.argv = original_argv
                    sys.path[:] = original_path
                    sys.modules.pop("sibling_module", None)


if __name__ == "__main__":
    unittest.main()
