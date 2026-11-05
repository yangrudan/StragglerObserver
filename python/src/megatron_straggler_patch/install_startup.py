"""Install release-selecting site startup files without pip or network access."""

from __future__ import annotations

import json
import os
from pathlib import Path
import site
import sys
import sysconfig
import tempfile

STARTUP_FILES = {
    "00_megatron_straggler_release.pth": (
        "import _megatron_straggler_release_startup; _megatron_straggler_release_startup.install()\n"
    ),
    "00_megatron_straggler_release.start": "_megatron_straggler_release_startup:install\n",
}


def candidate_directories() -> list[Path]:
    paths = [Path(sysconfig.get_path("purelib"))]
    if site.ENABLE_USER_SITE:
        user = Path(site.getusersitepackages())
        if user not in paths:
            paths.append(user)
    return paths


def _write_if_changed(path: Path, content: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    descriptor, temporary = tempfile.mkstemp(prefix=".straggler-startup-", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return True


def install_startup() -> dict[str, object]:
    loader = Path(__file__).resolve().parents[1] / "_megatron_straggler_release_startup.py"
    # Publish the loader first, then the startup entrypoints; repeated and concurrent
    # sources write identical files. The release path comes from each job's env.
    files = {loader.name: loader.read_text(encoding="utf-8"), **STARTUP_FILES}
    failures = []
    for directory in candidate_directories():
        try:
            directory.mkdir(parents=True, exist_ok=True)
            changed = [name for name, content in files.items() if _write_if_changed(directory / name, content)]
        except OSError as error:
            failures.append(f"{directory}: {error}")
            continue
        return {
            "schema_version": 1,
            "event": "straggler_pth_install",
            "python": sys.executable,
            "site_packages": str(directory),
            "changed_files": changed,
            "injection": "pth",
        }
    raise RuntimeError(
        "cannot install .pth for " + sys.executable + "; use a writable training Python environment "
        "and select it with PYTHON_BIN. " + "; ".join(failures)
    )


if __name__ == "__main__":
    try:
        print(json.dumps(install_startup(), separators=(",", ":"), sort_keys=True))
    except Exception as error:
        print(f"[straggler] .pth installation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
