from contextlib import redirect_stderr
from io import StringIO
import json
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from megatron_straggler_patch.diagnostics import emit_topology_report
from megatron_straggler_patch.protocol import MetricRecord, Topology
from megatron_straggler_patch.sampler import AsyncEventSampler


class TestRuntimeTopology(unittest.TestCase):
    def test_reads_initialized_parallel_state_independent_of_shell_names(self):
        ps = types.SimpleNamespace(**{
            'get_pipeline_model_parallel_rank': lambda: 2,
            'get_expert_model_parallel_rank': lambda: 3,
            'get_expert_data_parallel_rank': lambda: 0,
            'get_pipeline_model_parallel_world_size': lambda: 4,
            'get_expert_model_parallel_world_size': lambda: 8,
            'get_tensor_model_parallel_world_size': lambda: 2,
            'get_tensor_model_parallel_rank': lambda: 1,
            'get_context_parallel_world_size': lambda: 1,
        })
        dist = types.ModuleType('torch.distributed')
        dist.get_world_size = lambda: 32
        torch = types.ModuleType('torch')
        torch.distributed = dist
        core = types.ModuleType('megatron.core')
        core.parallel_state = ps
        megatron = types.ModuleType('megatron')
        megatron.core = core
        with patch.dict(sys.modules, {'megatron': megatron, 'megatron.core': core,
                                     'torch': torch, 'torch.distributed': dist}), patch.dict('os.environ', {}, clear=True):
            topology = Topology.resolve(19)
        self.assertEqual(topology.runtime_topology, {'world_size': 32, 'pp': 4, 'ep': 8, 'tp': 2, 'cp': 1})
        self.assertEqual(topology.model_layout_signature, 'tp2-pp4-ep8-cp1')
        record = MetricRecord.create(topology, 0, 'mlp_compute', 1.0, 1, 'cuda')
        self.assertEqual(json.loads(record.to_bytes())['runtime_topology'], topology.runtime_topology)
        self.assertEqual(json.loads(record.to_bytes())['tp_rank'], 1)
        with patch.dict(sys.modules, {'megatron': megatron, 'megatron.core': core,
                                     'torch': torch, 'torch.distributed': dist}), patch.dict('os.environ',
                                      {'MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE': 'custom-layout'}, clear=True):
            explicit = Topology.resolve(19)
        self.assertEqual(explicit.model_layout_signature, 'custom-layout')
        self.assertEqual(explicit.runtime_topology['tp'], 2)

    def test_uninitialized_state_remains_unknown(self):
        with patch.dict(sys.modules, {'megatron.core': None}), patch.dict('os.environ', {}, clear=True):
            topology = Topology.resolve(0)
        self.assertIsNone(topology.runtime_topology)
        self.assertEqual(topology.model_layout_signature, 'unknown')
        self.assertIn("ModuleNotFoundError", topology.resolution_error)

    def test_sampler_retries_until_initialized_and_then_caches_topology(self):
        unknown = Topology("job", "node", 0, 0, 0, 0, 0, "unknown")
        initialized = Topology("job", "node", 0, 0, 1, 2, 0, "runtime", {"world_size": 32, "pp": 4, "ep": 8})
        sampler = AsyncEventSampler(MagicMock(), MagicMock(), unknown)
        try:
            with patch.object(Topology, "resolve", side_effect=[unknown, initialized]) as resolve:
                sampler.claim("mlp_compute")
                self.assertIsNone(sampler.topology.runtime_topology)
                sampler._topology_retry_at = 0.0
                sampler.claim("mlp_compute")
                self.assertIs(sampler.topology, initialized)
                sampler.claim("mlp_compute")
                self.assertEqual(resolve.call_count, 2)
        finally:
            sampler.close()

    def test_diagnostics_are_structured_and_do_not_depend_on_logging_level(self):
        topology = Topology("job", "node", 1, 1, 0, 0, 0, "unknown", resolution_error="AssertionError: groups not initialized")
        output = StringIO()
        with redirect_stderr(output):
            report = emit_topology_report(topology)
        self.assertEqual(json.loads(output.getvalue()), report)
        self.assertEqual(report["status"], "pending")
        self.assertEqual(report["retry_seconds"], 1)
        self.assertIn("not initialized", report["reason"])
        with patch("sys.stderr.write", side_effect=OSError("closed")):
            emit_topology_report(topology)  # Diagnostics must not affect training.

    def test_pending_warnings_are_rate_limited_and_resolution_is_logged_once(self):
        unknown = Topology("job", "node", 0, 0, 0, 0, 0, "unknown")
        ready = Topology("job", "node", 0, 0, 0, 0, 0, "tp2", {"world_size": 4, "tp": 2, "cp": 1, "pp": 1, "ep": 1}, tp_rank=1)
        output = StringIO()
        with redirect_stderr(output):
            sampler = AsyncEventSampler(MagicMock(), MagicMock(), unknown)
            try:
                with patch.object(Topology, "resolve", side_effect=[unknown, unknown, ready]):
                    sampler._refresh_topology()
                    sampler._topology_retry_at = 0.0
                    sampler._topology_warning_at = 0.0
                    sampler._refresh_topology()
                    sampler._topology_retry_at = 0.0
                    sampler._refresh_topology()
                    sampler._refresh_topology()
            finally:
                sampler.close()
        reports = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r["status"] for r in reports], ["pending", "pending", "resolved"])
        self.assertEqual(reports[-1]["runtime_topology"]["tp"], 2)
        self.assertEqual(reports[-1]["tp_rank"], 1)
