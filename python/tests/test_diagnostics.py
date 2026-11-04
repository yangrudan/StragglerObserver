from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from megatron_straggler_patch.diagnostics import (
    _git_probe_enabled,
    _megatron_revision,
    megatron_revision,
)

_RANK_VARS = ("RANK", "SLURM_PROCID", "PMI_RANK")


def _clean_env() -> dict[str, str]:
    """Return the current environment without git-probe-related variables."""
    env = dict(os.environ)
    env.pop("MCORE_STRAGGLER_SKIP_GIT_PROBE", None)
    for var in _RANK_VARS:
        env.pop(var, None)
    return env


class GitProbeGateTest(unittest.TestCase):
    def setUp(self):
        _megatron_revision.cache_clear()

    def tearDown(self):
        _megatron_revision.cache_clear()

    def test_skip_env_disables_probe(self):
        with patch.dict(os.environ, {**_clean_env(), "MCORE_STRAGGLER_SKIP_GIT_PROBE": "1"}, clear=True):
            self.assertFalse(_git_probe_enabled())

    def test_skip_env_accepts_common_truthy_values(self):
        for value in ("1", "true", "yes", "on"):
            with self.subTest(value=value), patch.dict(
                os.environ,
                {**_clean_env(), "MCORE_STRAGGLER_SKIP_GIT_PROBE": value},
                clear=True,
            ):
                self.assertFalse(_git_probe_enabled())

    def test_coordinator_rank_probes_others_skip(self):
        with patch.dict(os.environ, {**_clean_env(), "RANK": "0"}, clear=True):
            self.assertTrue(_git_probe_enabled())
        with patch.dict(os.environ, {**_clean_env(), "RANK": "42"}, clear=True):
            self.assertFalse(_git_probe_enabled())

    def test_slurm_procid_gating(self):
        with patch.dict(os.environ, {**_clean_env(), "SLURM_PROCID": "1"}, clear=True):
            self.assertFalse(_git_probe_enabled())

    def test_probe_defaults_to_enabled_without_rank_vars(self):
        with patch.dict(os.environ, _clean_env(), clear=True):
            self.assertTrue(_git_probe_enabled())

    def test_megatron_revision_is_memoized(self):
        first = megatron_revision()
        second = megatron_revision()
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
