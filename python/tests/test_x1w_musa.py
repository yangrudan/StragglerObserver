import contextlib
import types
import unittest
from unittest.mock import MagicMock, patch

from megatron_straggler_patch.iteration import IterationTimingConfig
from megatron_straggler_patch.platforms.x1w_musa import (
    LEGACY_X1W_CHECKPOINT_CLASS,
    MEGATRON_CHECKPOINT_CLASS,
    X1W_CHECKPOINT_CLASSES,
    _checkpoint_bytes,
    _optimizer_bytes,
    _wrap_checkpoint_preload,
    _wrap_musa_iteration_timing,
    _wrap_optimizer_h2d_registration,
)


class FakeTensor:
    def __init__(self, elements, element_size):
        self.elements = elements
        self.bytes_per_element = element_size

    def numel(self):
        return self.elements

    def element_size(self):
        return self.bytes_per_element


class FakeOptimizer:
    def __init__(self):
        self.param_groups = [{"params": [FakeTensor(8, 4), FakeTensor(3, 2)]}]
        self.hooks = []

    def register_step_post_hook(self, hook):
        self.hooks.append(hook)


class FakeStream:
    def __init__(self, calls):
        self.calls = calls

    def wait_stream(self, stream):
        self.calls.append(("wait", stream))


class FakeCuda:
    def __init__(self, calls):
        self.calls = calls

    def current_stream(self):
        return "default"

    @contextlib.contextmanager
    def stream(self, stream):
        self.calls.append(("enter", stream))
        try:
            yield
        finally:
            self.calls.append(("exit", stream))


class FakeDetector:
    def __init__(self, calls, accelerator=None):
        self.calls = calls
        self.accelerator = accelerator

    def claim_region(self, region, require_execution_context=False):
        self.calls.append(("claim", region, require_execution_context))
        return "ticket"

    def start_claimed(self, ticket):
        self.calls.append(("start", ticket))
        return "active"

    def finish_claimed(self, active, work_units):
        self.calls.append(("finish", active, work_units))


class TestX1WMusaAdapter(unittest.TestCase):
    def test_musa_iteration_finishes_without_post_step_sync(self):
        owner = types.SimpleNamespace(train_step=lambda value: value + 1)

        class SyncOwner:
            def __init__(self):
                self.calls = 0

            def synchronize(self):
                self.calls += 1

        synchronize_owner = SyncOwner()
        detector = MagicMock(enabled=True, my_rank=0)
        with patch("megatron_straggler_patch.platforms.x1w_musa.get_detector", return_value=detector,), patch(
            "megatron_straggler_patch.platforms.x1w_musa._current_iteration",
            return_value=8,
        ), patch(
            "megatron_straggler_patch.platforms.x1w_musa.time.perf_counter_ns",
            side_effect=[2_000_000_000, 2_250_000_000],
        ):
            self.assertTrue(
                _wrap_musa_iteration_timing(
                    owner,
                    synchronize_owner,
                    IterationTimingConfig(7_000.0, 0.8, 5),
                )
            )
            self.assertEqual(owner.train_step(3), 4)
            detector.advance_iteration.assert_called_once()
            detector.report_iteration.assert_called_once()
            synchronize_owner.synchronize()

        self.assertEqual(synchronize_owner.calls, 1)
        detector.set_iteration_hook_active.assert_called_once_with(True)
        detector.start_iteration_device_span.assert_called_once_with(8)
        detector.finish_iteration_device_span.assert_called_once_with(
            detector.start_iteration_device_span.return_value
        )
        detector.report_iteration.assert_called_once_with(8, 250.0)
        detector.advance_iteration.assert_called_once_with(8)

    def test_musa_iteration_measures_automatic_warmup(self):
        owner = types.SimpleNamespace(train_step=lambda: "ok")

        class SyncOwner:
            def synchronize(self):
                return None

        synchronize_owner = SyncOwner()
        detector = MagicMock(enabled=True, my_rank=0)
        with patch("megatron_straggler_patch.platforms.x1w_musa.get_detector", return_value=detector,), patch(
            "megatron_straggler_patch.platforms.x1w_musa._current_iteration",
            return_value=0,
        ), patch(
            "megatron_straggler_patch.platforms.x1w_musa.time.perf_counter_ns",
            side_effect=[2_000_000_000, 2_100_000_000],
        ):
            self.assertTrue(
                _wrap_musa_iteration_timing(
                    owner,
                    synchronize_owner,
                    IterationTimingConfig(None, 0.3, 5),
                )
            )
            self.assertEqual(owner.train_step(), "ok")
            detector.report_iteration.assert_called_once()

        detector.set_iteration_hook_active.assert_called_once_with(True)
        detector.report_iteration.assert_called_once_with(0, 100.0)
        detector.advance_iteration.assert_called_once_with(0)

    def test_nonzero_rank_advances_multiple_steps_without_sync(self):
        owner = types.SimpleNamespace(train_step=lambda: "ok")
        sync_owner = types.SimpleNamespace(synchronize=MagicMock())
        detector = MagicMock(enabled=True, my_rank=1)
        with patch("megatron_straggler_patch.platforms.x1w_musa.get_detector", return_value=detector), patch(
            "megatron_straggler_patch.platforms.x1w_musa._current_iteration", side_effect=[8, 9, 10]
        ):
            _wrap_musa_iteration_timing(owner, sync_owner, IterationTimingConfig())
            for _ in range(3):
                self.assertEqual(owner.train_step(), "ok")
        self.assertEqual([c.args[0] for c in detector.advance_iteration.call_args_list], [8, 9, 10])
        detector.report_iteration.assert_not_called()
        sync_owner.synchronize.assert_not_called()

    def test_checkpoint_targets_cover_current_megatron_and_legacy_x1w(self):
        self.assertEqual(
            X1W_CHECKPOINT_CLASSES,
            (MEGATRON_CHECKPOINT_CLASS, LEGACY_X1W_CHECKPOINT_CLASS),
        )
        self.assertIn(
            "megatron.core.dist_checkpointing.strategies.filesystem_async",
            MEGATRON_CHECKPOINT_CLASS,
        )

    def test_checkpoint_bytes_ignores_malformed_entries(self):
        buckets = [
            ("file", "key", ([], [(None, FakeTensor(8, 4)), (None, FakeTensor(3, 2))])),
            ("malformed",),
        ]
        self.assertEqual(_checkpoint_bytes(buckets), 38)

    def test_optimizer_bytes_ignores_malformed_params(self):
        optimizer = FakeOptimizer()
        optimizer.param_groups[0]["params"].append(object())
        self.assertEqual(_optimizer_bytes(optimizer), 38)

    def test_optimizer_h2d_events_bracket_existing_copy_hook(self):
        calls = []
        optimizer = FakeOptimizer()

        class HybridOptimizer:
            def _register_param_copy_back_gpu_hook(self):
                for sub_optimizer in self.cpu_optimizers:
                    sub_optimizer.register_step_post_hook(lambda _optimizer, _args, _kwargs: calls.append(("copy",)))

        owner = HybridOptimizer()
        owner.cpu_optimizers = [optimizer]
        owner._h2d_stream = FakeStream(calls)
        detector = FakeDetector(calls, accelerator=FakeCuda(calls))

        with patch(
            "megatron_straggler_patch.transfer_hooks.get_detector",
            return_value=detector,
        ):
            self.assertTrue(_wrap_optimizer_h2d_registration(HybridOptimizer))
            owner._register_param_copy_back_gpu_hook()
            self.assertEqual(len(optimizer.hooks), 3)
            for hook in optimizer.hooks:
                hook(optimizer, (), {})

        self.assertEqual(
            [call[0] for call in calls],
            [
                "claim",
                "enter",
                "start",
                "exit",
                "copy",
                "enter",
                "finish",
                "exit",
            ],
        )
        self.assertEqual(calls[-2], ("finish", "active", 38))

    def test_optimizer_h2d_uses_detector_accelerator_not_hardcoded_cuda(self):
        # The hook must follow the detector's resolved accelerator module so
        # the X1W MUSA path (torch.musa) works instead of silently no-oping.
        calls = []
        optimizer = FakeOptimizer()

        class HybridOptimizer:
            def _register_param_copy_back_gpu_hook(self):
                for sub_optimizer in self.cpu_optimizers:
                    sub_optimizer.register_step_post_hook(lambda _optimizer, _args, _kwargs: calls.append(("copy",)))

        owner = HybridOptimizer()
        owner.cpu_optimizers = [optimizer]
        owner._h2d_stream = FakeStream(calls)
        # FakeCuda stands in for whichever module the provider resolved (musa/cuda).
        detector = FakeDetector(calls, accelerator=FakeCuda(calls))

        with patch(
            "megatron_straggler_patch.transfer_hooks.get_detector",
            return_value=detector,
        ):
            self.assertTrue(_wrap_optimizer_h2d_registration(HybridOptimizer))
            owner._register_param_copy_back_gpu_hook()
            for hook in optimizer.hooks:
                hook(optimizer, (), {})

        self.assertIn(("start", "ticket"), calls)
        self.assertIn(("finish", "active", 38), calls)

    def test_optimizer_h2d_skips_when_accelerator_unavailable(self):
        calls = []
        optimizer = FakeOptimizer()

        class HybridOptimizer:
            def _register_param_copy_back_gpu_hook(self):
                for sub_optimizer in self.cpu_optimizers:
                    sub_optimizer.register_step_post_hook(lambda _optimizer, _args, _kwargs: calls.append(("copy",)))

        owner = HybridOptimizer()
        owner.cpu_optimizers = [optimizer]
        owner._h2d_stream = FakeStream(calls)
        detector = FakeDetector(calls, accelerator=None)

        with patch(
            "megatron_straggler_patch.transfer_hooks.get_detector",
            return_value=detector,
        ):
            self.assertTrue(_wrap_optimizer_h2d_registration(HybridOptimizer))
            owner._register_param_copy_back_gpu_hook()
            for hook in optimizer.hooks:
                hook(optimizer, (), {})

        self.assertNotIn(("claim", "optimizer_h2d", False), calls)
        self.assertNotIn(("start", "ticket"), calls)
        self.assertNotIn(("finish", "active", 38), calls)

    def test_checkpoint_wrapper_preserves_staticmethod(self):
        class Writer:
            @staticmethod
            def preload_tensors(write_buckets, non_blocking=True):
                return write_buckets, non_blocking

        self.assertTrue(_wrap_checkpoint_preload(Writer))
        self.assertIsInstance(vars(Writer)["preload_tensors"], staticmethod)
        buckets = [("file", "key", ([], []))]
        self.assertEqual(Writer.preload_tensors(buckets, False), (buckets, False))
        self.assertFalse(_wrap_checkpoint_preload(Writer))


if __name__ == "__main__":
    unittest.main()
