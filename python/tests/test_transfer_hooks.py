import contextlib
import sys
import types
import unittest
from unittest.mock import patch

from megatron_straggler_patch.transfer_hooks import (
    SCOPED_TRANSFER_HOOKS,
    ScopedTransferHook,
    wrap_scoped_transfer_target,
    wrap_tensor_transfer_primitive,
)


class FakeTensor:
    def __init__(self, *, accelerator=False, elements=8, element_size=4, reported_is_cuda=None):
        self.device = types.SimpleNamespace(type="musa" if accelerator else "cpu")
        self.is_musa = accelerator
        self.is_cuda = accelerator if reported_is_cuda is None else reported_is_cuda
        self.elements = elements
        self.bytes_per_element = element_size

    def numel(self):
        return self.elements

    def element_size(self):
        return self.bytes_per_element

    def cuda(self, non_blocking=False):
        return (
            FakeTensor(
                accelerator=True,
                elements=self.elements,
                element_size=self.bytes_per_element,
            ),
            non_blocking,
        )

    def item(self):
        return 7

    def tolist(self):
        return [7]


class FakeDetector:
    def __init__(self):
        self.calls = []

    def claim_region(self, region, require_execution_context=False):
        self.calls.append(("claim", region, require_execution_context))
        return "ticket"

    @contextlib.contextmanager
    def measure_claimed(self, ticket, work_units):
        self.calls.append(("start", ticket, work_units))
        try:
            yield
        finally:
            self.calls.append(("finish", ticket, work_units))


class TestScopedTransferHooks(unittest.TestCase):
    def test_batch_scope_covers_current_and_legacy_megatron_paths(self):
        paths = {
            spec.path
            for spec in SCOPED_TRANSFER_HOOKS
            if spec.region == "batch_h2d"
        }
        self.assertEqual(
            paths,
            {
                "megatron.core.utils:get_batch_on_this_tp_rank",
                "megatron.training.utils:get_batch_on_this_tp_rank",
            },
        )

    def test_batch_scope_measures_cpu_tensor_cuda_only_inside_target(self):
        module = types.ModuleType("_straggler_batch_transfer_fixture")
        module.get_batch = lambda tensor: tensor.cuda(non_blocking=True)
        sys.modules[module.__name__] = module
        detector = FakeDetector()
        spec = ScopedTransferHook(
            f"{module.__name__}:get_batch",
            "batch_h2d",
            ("cuda",),
            False,
        )
        try:
            with patch(
                "megatron_straggler_patch.transfer_hooks.get_detector",
                return_value=detector,
            ):
                self.assertTrue(wrap_scoped_transfer_target(spec))
                self.assertTrue(wrap_tensor_transfer_primitive(FakeTensor, "cuda"))
                # X1W Transformer Engine reports is_cuda=True even for this CPU
                # source tensor; device.type must take precedence.
                result, non_blocking = module.get_batch(FakeTensor(reported_is_cuda=True))
                self.assertTrue(result.is_musa)
                self.assertTrue(non_blocking)

                # The same primitive outside the selected target is a pass-through.
                FakeTensor().cuda(non_blocking=True)
        finally:
            sys.modules.pop(module.__name__, None)

        self.assertEqual(
            detector.calls,
            [
                ("claim", "batch_h2d", False),
                ("start", "ticket", 32),
                ("finish", "ticket", 32),
            ],
        )

    def test_metadata_scope_measures_accelerator_item_but_not_cpu_item(self):
        module = types.ModuleType("_straggler_metadata_transfer_fixture")
        module.read_metadata = lambda tensor: tensor.item()
        sys.modules[module.__name__] = module
        detector = FakeDetector()
        spec = ScopedTransferHook(
            f"{module.__name__}:read_metadata",
            "deepep_metadata_d2h",
            ("item",),
        )
        try:
            with patch(
                "megatron_straggler_patch.transfer_hooks.get_detector",
                return_value=detector,
            ):
                self.assertTrue(wrap_scoped_transfer_target(spec))
                self.assertTrue(wrap_tensor_transfer_primitive(FakeTensor, "item"))
                self.assertEqual(module.read_metadata(FakeTensor(accelerator=True)), 7)
                self.assertEqual(module.read_metadata(FakeTensor(accelerator=False)), 7)
        finally:
            sys.modules.pop(module.__name__, None)

        self.assertEqual(
            detector.calls,
            [
                ("claim", "deepep_metadata_d2h", True),
                ("start", "ticket", 32),
                ("finish", "ticket", 32),
            ],
        )

    def test_scope_is_restored_when_target_raises(self):
        module = types.ModuleType("_straggler_transfer_exception_fixture")

        def fail():
            raise RuntimeError("boom")

        module.fail = fail
        sys.modules[module.__name__] = module
        spec = ScopedTransferHook(f"{module.__name__}:fail", "batch_h2d", ("cuda",), False)
        detector = FakeDetector()
        try:
            self.assertTrue(wrap_scoped_transfer_target(spec))
            with self.assertRaisesRegex(RuntimeError, "boom"):
                module.fail()
            with patch(
                "megatron_straggler_patch.transfer_hooks.get_detector",
                return_value=detector,
            ):
                FakeTensor().cuda()
        finally:
            sys.modules.pop(module.__name__, None)

        self.assertEqual(detector.calls, [])


if __name__ == "__main__":
    unittest.main()
