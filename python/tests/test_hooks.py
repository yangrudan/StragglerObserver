import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

from megatron_straggler_patch.execution import current_execution
from megatron_straggler_patch.hooks import (
    ATTENTION_CORE_HOOKS,
    DEFAULT_HOOKS,
    HookSpec,
    _work_units,
    install_default_hooks,
    install_attention_core_hook,
    install_hook,
    install_iteration_timing_hook,
)
from megatron_straggler_patch.iteration import IterationTimingConfig
from megatron_straggler_patch.import_hook import ImportHooks


class TestHooks(unittest.TestCase):
    def test_method_is_wrapped_once(self):
        module = types.ModuleType("_straggler_hook_fixture")

        class Target:
            def forward(self, value):
                return value + 1

        module.Target = Target
        sys.modules[module.__name__] = module
        try:
            spec = HookSpec(f"{module.__name__}:Target.forward", "compute", "zero")
            self.assertTrue(install_hook(spec))
            self.assertFalse(install_hook(spec))
            self.assertEqual(Target().forward(2), 3)
        finally:
            sys.modules.pop(module.__name__, None)

    def test_invalid_extra_hooks_fail_open(self):
        import_hooks = ImportHooks()
        self.addCleanup(import_hooks.uninstall)
        with patch.dict("os.environ", {"MCORE_STRAGGLER_EXTRA_HOOKS": "not-json"}):
            results = install_default_hooks(import_hooks)

        self.assertEqual(results["MCORE_STRAGGLER_EXTRA_HOOKS"], "skipped:JSONDecodeError")

    def test_default_hooks_cover_activation_h2d_reload(self):
        matches = [spec for spec in DEFAULT_HOOKS if spec.region == "activation_h2d"]
        self.assertEqual(len(matches), 1)
        self.assertTrue(matches[0].path.endswith("ChunkOffloadHandler.reload"))
        self.assertEqual(matches[0].work_units, "state_nbytes")

    def test_invalid_extra_hook_path_does_not_disable_default_import_hooks(self):
        import_hooks = ImportHooks()
        self.addCleanup(import_hooks.uninstall)
        with patch.dict("os.environ", {"MCORE_STRAGGLER_EXTRA_HOOKS": '[{"path":"bad-path","region":"compute"}]'}):
            results = install_default_hooks(import_hooks)
        self.assertEqual(results["MCORE_STRAGGLER_EXTRA_HOOKS"], "skipped:ValueError")
        self.assertIn(DEFAULT_HOOKS[0].path, results)

    def test_default_hooks_cover_optimizer_update_compute(self):
        matches = [spec for spec in DEFAULT_HOOKS if spec.region == "optimizer_update_compute"]
        self.assertEqual(len(matches), 2)
        self.assertTrue(all(not spec.require_execution_context for spec in matches))
        self.assertTrue(all(spec.work_units == "zero" for spec in matches))
        self.assertTrue(all(spec.wrap_iteration_context for spec in matches))

    def test_wrap_iteration_context_publishes_iteration_id_for_optimizer_style_hooks(self):
        # optimizer_update_compute/optimizer_d2h run outside forward_step's
        # execution_scope, so without wrap_iteration_context sampler.claim()
        # stamps their records with iteration_id=-1 and the analyzer's
        # iteration-level candidate gate silently drops them regardless of
        # how severe the slowdown is. Verify the synthetic scope now
        # publishes the real current iteration.
        module = types.ModuleType("_straggler_optimizer_fixture")

        class Optimizer:
            def step_with_ready_grads(self):
                return "stepped"

        module.Optimizer = Optimizer
        sys.modules[module.__name__] = module

        captured = {}

        class FakeDetector:
            def claim_region(self, region, *, require_execution_context):
                context = current_execution()
                captured["region"] = region
                captured["require_execution_context"] = require_execution_context
                captured["iteration_id"] = context.iteration_id if context is not None else None
                return None

        try:
            spec = HookSpec(
                f"{module.__name__}:Optimizer.step_with_ready_grads",
                "optimizer_update_compute",
                "zero",
                require_execution_context=False,
                wrap_iteration_context=True,
            )
            with patch("megatron_straggler_patch.hooks.get_detector", return_value=FakeDetector()), patch(
                "megatron_straggler_patch.hooks._current_iteration", return_value=7
            ):
                self.assertTrue(install_hook(spec))
                self.assertEqual(Optimizer().step_with_ready_grads(), "stepped")
        finally:
            sys.modules.pop(module.__name__, None)

        self.assertEqual(captured["region"], "optimizer_update_compute")
        self.assertFalse(captured["require_execution_context"])
        self.assertEqual(captured["iteration_id"], 7)
        self.assertIsNone(current_execution())

    def test_attention_hook_measures_nested_implementations_once(self):
        import megatron_straggler_patch.hooks as hooks

        module = types.ModuleType("_straggler_attention_fixture")

        class Inner:
            config = types.SimpleNamespace(tensor_model_parallel_size=1, context_parallel_size=1)

            def forward(self, value):
                return value + 1

        class Outer:
            config = types.SimpleNamespace(tensor_model_parallel_size=1, context_parallel_size=1)

            def __init__(self):
                self.inner = Inner()

            def forward(self, value):
                return self.inner.forward(value) * 2

        module.Inner = Inner
        module.Outer = Outer
        sys.modules[module.__name__] = module
        detector = MagicMock()
        detector.claim_region.return_value = object()
        detector.measure_claimed.return_value = nullcontext()
        try:
            with patch.object(hooks, "get_detector", return_value=detector):
                self.assertTrue(install_attention_core_hook(f"{module.__name__}:Inner.forward"))
                self.assertTrue(install_attention_core_hook(f"{module.__name__}:Outer.forward"))
                self.assertEqual(Outer().forward(2), 6)

            detector.claim_region.assert_called_once_with("attention_core_compute", require_execution_context=True)
            detector.measure_claimed.assert_called_once()
        finally:
            sys.modules.pop(module.__name__, None)

    def test_attention_hook_skips_unsupported_parallel_topology(self):
        import megatron_straggler_patch.hooks as hooks

        module = types.ModuleType("_straggler_attention_tp_fixture")

        class Target:
            config = types.SimpleNamespace(tensor_model_parallel_size=2, context_parallel_size=1)

            def forward(self):
                return "ok"

        module.Target = Target
        sys.modules[module.__name__] = module
        detector = MagicMock()
        try:
            with patch.object(hooks, "get_detector", return_value=detector):
                self.assertTrue(install_attention_core_hook(f"{module.__name__}:Target.forward"))
                self.assertEqual(Target().forward(), "ok")
            detector.claim_region.assert_not_called()
        finally:
            sys.modules.pop(module.__name__, None)

    def test_attention_hook_contract_lists_outer_and_fallback_paths(self):
        self.assertTrue(any("Attention._run_core_attention" in path for path in ATTENTION_CORE_HOOKS))
        self.assertTrue(any("DotProductAttention.forward" in path for path in ATTENTION_CORE_HOOKS))

    def test_activation_h2d_uses_cpu_tensor_bytes_from_reload_state(self):
        class Tensor:
            def numel(self):
                return 8

            def element_size(self):
                return 4

        state = ("cuda:0", Tensor(), True)
        self.assertEqual(_work_units("state_nbytes", (object(), state), {}), 32)

    def test_execution_context_uses_parameter_names_across_signatures(self):
        import megatron_straggler_patch.hooks as hooks

        module = types.ModuleType("_straggler_schedule_fixture")

        def forward_step(model, vp_stage, current_microbatch, num_microbatches):
            return model

        module.forward_step = forward_step
        sys.modules[module.__name__] = module
        try:
            detector = MagicMock()
            detector.claim_region.return_value = object()
            detector.measure_claimed.return_value = nullcontext()
            with patch.object(hooks, "EXECUTION_HOOK_PATH", f"{module.__name__}:forward_step"), patch.object(
                hooks, "execution_scope"
            ) as scope, patch.object(hooks, "get_detector", return_value=detector):
                self.assertTrue(hooks.install_execution_context_hook())
                module.forward_step("model", 7, 3, 12)

            scope.assert_called_once_with(
                iteration_id=-1,
                microbatch_id=3,
                num_microbatches=12,
                vp_stage=7,
            )
            detector.claim_region.assert_called_once_with(
                "forward_device_span", require_execution_context=True
            )
            detector.measure_claimed.assert_called_once_with(
                detector.claim_region.return_value, 0
            )
        finally:
            sys.modules.pop(module.__name__, None)

    def test_iteration_hook_times_only_successful_rank_zero_train_step(self):
        import megatron_straggler_patch.hooks as hooks

        module = types.ModuleType("_straggler_train_step_fixture")
        module.train_step = lambda value: value + 1
        detector = MagicMock(enabled=True, my_rank=0)
        sys.modules[module.__name__] = module
        try:
            with patch.object(hooks, "ITERATION_HOOK_PATH", f"{module.__name__}:train_step"), patch.object(
                hooks, "get_detector", return_value=detector
            ), patch.object(hooks, "_current_iteration", return_value=7), patch.object(
                hooks.time, "perf_counter_ns", side_effect=[1_000_000_000, 1_125_000_000]
            ):
                self.assertTrue(install_iteration_timing_hook(IterationTimingConfig(26_000.0, 0.8, 5)))
                self.assertEqual(module.train_step(2), 3)

            detector.set_iteration_hook_active.assert_called_once_with(True)
            detector.start_iteration_device_span.assert_called_once_with(7)
            detector.finish_iteration_device_span.assert_called_once_with(
                detector.start_iteration_device_span.return_value
            )
            detector.report_iteration.assert_called_once_with(7, 125.0)
            detector.advance_iteration.assert_called_once_with(7)
        finally:
            sys.modules.pop(module.__name__, None)

    def test_iteration_hook_skips_nonzero_rank_and_warmup(self):
        import megatron_straggler_patch.hooks as hooks

        module = types.ModuleType("_straggler_train_step_skip_fixture")
        module.train_step = lambda: "ok"
        detector = MagicMock(enabled=True, my_rank=1)
        sys.modules[module.__name__] = module
        try:
            with patch.object(hooks, "ITERATION_HOOK_PATH", f"{module.__name__}:train_step"), patch.object(
                hooks, "get_detector", return_value=detector
            ), patch.object(hooks, "_current_iteration", return_value=2):
                self.assertTrue(install_iteration_timing_hook(IterationTimingConfig(26_000.0, 0.8, 5)))
                self.assertEqual(module.train_step(), "ok")

            detector.start_iteration_device_span.assert_called_once_with(2)
            detector.finish_iteration_device_span.assert_called_once_with(
                detector.start_iteration_device_span.return_value
            )
            detector.report_iteration.assert_not_called()
            detector.advance_iteration.assert_called_once_with(2)
        finally:
            sys.modules.pop(module.__name__, None)

    def test_iteration_hook_measures_warmup_in_automatic_mode(self):
        import megatron_straggler_patch.hooks as hooks

        module = types.ModuleType("_straggler_train_step_auto_fixture")
        module.train_step = lambda: "ok"
        detector = MagicMock(enabled=True, my_rank=0)
        sys.modules[module.__name__] = module
        try:
            with patch.object(hooks, "ITERATION_HOOK_PATH", f"{module.__name__}:train_step"), patch.object(
                hooks, "get_detector", return_value=detector
            ), patch.object(hooks, "_current_iteration", return_value=0), patch.object(
                hooks.time, "perf_counter_ns", side_effect=[1_000_000_000, 1_100_000_000]
            ):
                self.assertTrue(install_iteration_timing_hook(IterationTimingConfig(None, 0.3, 5)))
                self.assertEqual(module.train_step(), "ok")

            detector.set_iteration_hook_active.assert_called_once_with(True)
            detector.report_iteration.assert_called_once_with(0, 100.0)
            detector.advance_iteration.assert_called_once_with(0)
        finally:
            sys.modules.pop(module.__name__, None)


if __name__ == "__main__":
    unittest.main()
