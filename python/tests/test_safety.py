"""Fault injection must never change a training call's result or exception."""

import contextlib
import copy
import importlib.util
import sys
import types
import unittest
from unittest.mock import Mock, patch

from megatron_straggler_patch import hooks, transfer_hooks
from megatron_straggler_patch.compat import StragglerDetector
from megatron_straggler_patch.execution import current_execution
from megatron_straggler_patch.iteration import IterationTimingConfig
from megatron_straggler_patch.platforms import x1w_musa
from megatron_straggler_patch.safety import ObservationGuard, observation_context


class FaultContext:
    def __init__(self, phase, *, suppress=False):
        self.phase = phase
        self.suppress = suppress

    def __enter__(self):
        if self.phase == "enter":
            raise RuntimeError("observer enter failed")

    def __exit__(self, *args):
        if self.phase == "exit":
            raise RuntimeError("observer exit failed")
        return self.suppress


class FaultDetector:
    enabled = True
    my_rank = 0

    def __init__(self, phase, region=None):
        self.phase = phase
        self.region = region
        self.claims = 0

    def set_iteration_hook_active(self, active):
        pass

    def fail(self, phase):
        if self.phase == phase:
            raise RuntimeError("observer " + phase)

    def claim_region(self, region, **kwargs):
        self.claims += 1
        if self.region is None or self.region == region:
            self.fail("claim")
        return region

    def measure_claimed(self, ticket, units):
        if self.region is not None and self.region != ticket:
            return contextlib.nullcontext()
        self.fail("factory")
        return FaultContext(self.phase)

    def start_iteration_device_span(self, iteration):
        self.fail("start")
        return object()

    def finish_iteration_device_span(self, span):
        self.fail("finish")

    def report_iteration(self, *args):
        self.fail("report")

    def advance_iteration(self, iteration):
        self.fail("advance")


class TestObservationSafety(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU numerical check requires PyTorch")
    def test_cpu_training_losses_gradients_and_weights_match_without_hook(self):
        import torch

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Linear(8, 16)
                self.second = torch.nn.Linear(16, 4)

            def forward(self, inputs):
                return self.second(torch.relu(self.first(inputs)))

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(123)
                initial = Block()
                inputs, targets = torch.randn(12, 8), torch.randn(12, 4)

                def train(model):
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
                    losses = []
                    for _ in range(4):
                        optimizer.zero_grad()
                        loss = (model(inputs) - targets).square().mean()
                        losses.append(loss.detach().clone())
                        loss.backward()
                        optimizer.step()
                    return (
                        losses,
                        [p.detach().clone() for p in model.parameters()],
                        [p.grad.clone() for p in model.parameters()],
                    )

                baseline = train(copy.deepcopy(initial))
                for phase in ("claim", "factory", "enter", "exit"):
                    original = Block.forward
                    try:
                        with self.subTest(phase=phase), patch.object(
                            hooks, "_resolve_owner", return_value=(Block, "forward")
                        ), patch.object(hooks, "get_detector", return_value=FaultDetector(phase)):
                            hooks.install_hook(
                                hooks.HookSpec(
                                    "fixture:Block.forward", "mlp_compute", "zero", require_execution_context=False
                                )
                            )
                            actual = train(copy.deepcopy(initial))
                            for expected_group, actual_group in zip(baseline, actual):
                                for expected, observed in zip(expected_group, actual_group):
                                    self.assertTrue(torch.equal(expected, observed))
                    finally:
                        Block.forward = original
        finally:
            torch.set_num_threads(threads)

    def test_observer_context_never_suppresses_or_replaces_training_exception(self):
        for error in (RuntimeError("training"), KeyboardInterrupt(), SystemExit(5)):
            for phase in ("enter", "exit", "ok"):
                with self.subTest(error=type(error).__name__, phase=phase):
                    guard = ObservationGuard("test")
                    calls = []
                    with self.assertRaises(BaseException) as caught:
                        with observation_context(guard, lambda: FaultContext(phase, suppress=True)):
                            calls.append(1)
                            raise error
                    self.assertIs(caught.exception, error)
                    self.assertEqual(calls, [1])

    def test_context_exit_attribute_failure_cannot_replace_training_exception(self):
        class Context:
            def __enter__(self):
                pass

            @property
            def __exit__(self):
                raise RuntimeError("broken observer descriptor")

        error = RuntimeError("training")
        with self.assertRaises(RuntimeError) as caught:
            with observation_context(ObservationGuard("test"), Context):
                raise error
        self.assertIs(caught.exception, error)

    def test_failed_observer_and_failed_logger_are_disabled_without_retrying_body(self):
        guard = ObservationGuard("test")
        factory = Mock(side_effect=RuntimeError("observer"))
        calls = []
        with patch("megatron_straggler_patch.safety.logging.getLogger") as logger:
            logger.return_value.warning.side_effect = OSError("stderr failed")
            for _ in range(3):
                with observation_context(guard, factory):
                    calls.append(1)
        self.assertEqual(calls, [1, 1, 1])
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(logger.return_value.warning.call_count, 1)

    def test_compute_attention_checkpoint_and_transfer_survive_all_measurement_failures(self):
        for kind in ("compute", "attention", "checkpoint", "transfer"):
            for phase in ("detector", "claim", "factory", "enter", "exit"):
                for training_error in (False, True):
                    with self.subTest(kind=kind, phase=phase, training_error=training_error):
                        self.check_region_hook(kind, phase, training_error)

    def check_region_hook(self, kind, phase, training_error):
        result = object()
        error = ValueError("real training error")
        original = Mock(side_effect=error if training_error else None, return_value=result)
        detector = FaultDetector(phase)
        target = types.SimpleNamespace(method=original)
        module = hooks
        scope_token = None
        if kind == "compute":
            with patch.object(hooks, "_resolve_owner", return_value=(target, "method")):
                hooks.install_hook(hooks.HookSpec("fixture:method", "compute", "zero"))
            wrapped = lambda: target.method(object())
        elif kind == "attention":
            with patch.object(hooks, "_resolve_owner", return_value=(target, "method")):
                hooks.install_attention_core_hook("fixture:method")
            layer = types.SimpleNamespace(
                config=types.SimpleNamespace(tensor_model_parallel_size=1, context_parallel_size=1)
            )
            wrapped = lambda: target.method(layer)
        elif kind == "checkpoint":

            class Checkpoint:
                preload_tensors = staticmethod(original)

            x1w_musa._wrap_checkpoint_preload(Checkpoint)
            module = x1w_musa
            wrapped = lambda: Checkpoint.preload_tensors([])
        else:

            class Tensor:
                cuda = original
                device = "cpu"

                def numel(self):
                    return 8

                def element_size(self):
                    return 4

            transfer_hooks.wrap_tensor_transfer_primitive(Tensor, "cuda")
            scope_token = transfer_hooks._ACTIVE_TRANSFER_SCOPE.set(transfer_hooks.SCOPED_TRANSFER_HOOKS[0])
            module = transfer_hooks
            wrapped = lambda: Tensor().cuda()
        try:
            with patch.object(
                module,
                "get_detector",
                side_effect=RuntimeError("observer lookup") if phase == "detector" else None,
                return_value=detector,
            ):
                for _ in range(2):
                    if training_error:
                        with self.assertRaises(ValueError) as caught:
                            wrapped()
                        self.assertIs(caught.exception, error)
                    else:
                        self.assertIs(wrapped(), result)
            self.assertEqual(original.call_count, 2)
            self.assertIsNone(current_execution())
            self.assertFalse(hooks._ACTIVE_ATTENTION_CORE.get())
        finally:
            if scope_token is not None:
                transfer_hooks._ACTIVE_TRANSFER_SCOPE.reset(scope_token)

    def test_forward_and_loss_callbacks_survive_claim_factory_entry_and_exit_failures(self):
        for region in ("forward_device_span", "forward_callback_span", "loss_callback_span"):
            for phase in ("claim", "factory", "enter", "exit"):
                for training_error in (False, True):
                    with self.subTest(region=region, phase=phase, training_error=training_error):
                        result = object()
                        error = ValueError("training")
                        loss = Mock(side_effect=error if training_error else None, return_value=result)
                        pair = (result, loss)
                        forward = Mock(return_value=pair)
                        scheduler_calls = []

                        def scheduler(
                            forward_step_func, data_iterator, model, num_microbatches, current_microbatch=0, vp_stage=0
                        ):
                            scheduler_calls.append(1)
                            output, callback = forward_step_func(data_iterator, model)
                            return callback(output)

                        target = types.SimpleNamespace(forward_step=scheduler)
                        detector = FaultDetector(phase, region)
                        with patch.object(
                            hooks, "_resolve_owner", return_value=(target, "forward_step")
                        ), patch.object(hooks, "get_detector", return_value=detector):
                            hooks.install_execution_context_hook()
                            if training_error:
                                with self.assertRaises(ValueError) as caught:
                                    target.forward_step(forward, None, None, 1)
                                self.assertIs(caught.exception, error)
                            else:
                                self.assertIs(target.forward_step(forward, None, None, 1), result)
                        self.assertEqual(scheduler_calls, [1])
                        self.assertEqual(forward.call_count, 1)
                        self.assertEqual(loss.call_count, 1)
                        self.assertIsNone(current_execution())

    def test_bad_forward_metadata_passes_original_arguments_without_retry(self):
        class BadMetadata:
            def __int__(self):
                raise TypeError("observer cannot interpret this signature")

        metadata = BadMetadata()
        result = object()
        original = Mock(return_value=result)
        target = types.SimpleNamespace(method=original)
        with patch.object(hooks, "_resolve_owner", return_value=(target, "method")):
            hooks.install_execution_context_hook()
        self.assertIs(target.method(None, None, None, metadata), result)
        original.assert_called_once_with(None, None, None, metadata)

    def test_generic_and_musa_iteration_failures_never_change_successful_calls(self):
        for musa in (False, True):
            for phase in ("detector", "start", "finish", "report", "advance", "clock_start", "clock_finish"):
                with self.subTest(musa=musa, phase=phase):
                    result, sync_result = object(), object()
                    original, sync = Mock(return_value=result), Mock(return_value=sync_result)
                    owner, sync_owner = types.SimpleNamespace(train_step=original), types.SimpleNamespace(
                        synchronize=sync
                    )
                    detector = FaultDetector(phase)
                    module = x1w_musa if musa else hooks
                    clock_calls = []

                    def clock():
                        clock_calls.append(1)
                        if (phase == "clock_start" and len(clock_calls) == 1) or (
                            phase == "clock_finish" and len(clock_calls) == 2
                        ):
                            raise RuntimeError("observer clock")
                        return len(clock_calls) * 100_000_000

                    with patch.object(
                        module,
                        "get_detector",
                        side_effect=RuntimeError("observer lookup") if phase == "detector" else None,
                        return_value=detector,
                    ) as lookup, patch.object(module, "_current_iteration", return_value=10), patch.object(
                        module.time, "perf_counter_ns", side_effect=clock
                    ), patch.object(
                        hooks, "_resolve_owner", return_value=(owner, "train_step")
                    ):
                        # Installation has its own failure tests; inject only at runtime.
                        lookup.side_effect = None
                        config = IterationTimingConfig(expected_ms=100.0)
                        if musa:
                            x1w_musa._wrap_musa_iteration_timing(owner, sync_owner, config)
                        else:
                            hooks.install_iteration_timing_hook(config)
                        if phase == "detector":
                            lookup.side_effect = RuntimeError("observer lookup")
                        for _ in range(2):
                            self.assertIs(owner.train_step(), result)
                            if musa:
                                self.assertIs(sync_owner.synchronize(), sync_result)
                    self.assertEqual(original.call_count, 2)
                    self.assertEqual(sync.call_count, 2 if musa else 0)

    def test_iteration_training_and_existing_sync_exceptions_remain_identical(self):
        for musa in (False, True):
            for failure in ("training", "sync"):
                with self.subTest(musa=musa, failure=failure):
                    error = RuntimeError("original failure")
                    original = Mock(side_effect=error if failure == "training" else None)
                    sync = Mock(side_effect=error if failure == "sync" else None)
                    owner, sync_owner = types.SimpleNamespace(train_step=original), types.SimpleNamespace(
                        synchronize=sync
                    )
                    detector = FaultDetector("exit")
                    module = x1w_musa if musa else hooks
                    with patch.object(module, "get_detector", return_value=detector), patch.object(
                        module, "_current_iteration", return_value=10
                    ), patch.object(hooks, "_resolve_owner", return_value=(owner, "train_step")):
                        if musa:
                            x1w_musa._wrap_musa_iteration_timing(owner, sync_owner, IterationTimingConfig(100.0))
                        else:
                            hooks.install_iteration_timing_hook(IterationTimingConfig(100.0))
                        if failure == "training":
                            with self.assertRaises(RuntimeError) as caught:
                                owner.train_step()
                        else:
                            owner.train_step()
                            with self.assertRaises(RuntimeError) as caught:
                                sync_owner.synchronize()
                        self.assertIs(caught.exception, error)
                        self.assertEqual(original.call_count, 1)

    def test_facade_initialization_report_and_close_failures_are_contained(self):
        with patch.object(StragglerDetector, "_instance", None):
            detector = StragglerDetector()
            with patch(
                "megatron_straggler_patch.compat.TorchEventProvider.detect", side_effect=RuntimeError("provider")
            ):
                detector.configure(128, 50, enabled=True)
            self.assertFalse(detector.enabled)
            self.assertIsNone(detector.claim_region("compute"))
        for phase in ("advance_window", "stats_snapshot", "close"):
            with patch.object(StragglerDetector, "_instance", None):
                detector = StragglerDetector()
                detector._enabled = True
                detector._sampler = Mock(window_id=100)
                getattr(detector._sampler, phase).side_effect = RuntimeError(phase)
                detector.report()
                detector.close()

    def test_checkpoint_generator_is_not_consumed_by_byte_accounting(self):
        bucket = ("file", "key", (None, []))
        original = Mock(side_effect=lambda values: list(values))

        class Checkpoint:
            preload_tensors = staticmethod(original)

        x1w_musa._wrap_checkpoint_preload(Checkpoint)
        with patch.object(x1w_musa, "get_detector", return_value=FaultDetector("ok")):
            self.assertEqual(Checkpoint.preload_tensors(iter([bucket])), [bucket])
        self.assertEqual(original.call_count, 1)

    def test_launcher_runs_training_once_when_installation_or_diagnostics_fail(self):
        from megatron_straggler_patch import launcher

        for phase in ("install", "report"):
            with self.subTest(phase=phase), patch.object(sys, "argv", ["launcher", "train.py"]), patch.object(
                launcher,
                "install",
                side_effect=RuntimeError("observer") if phase == "install" else None,
                return_value={},
            ), patch.object(
                launcher,
                "emit_capability_report",
                side_effect=RuntimeError("diagnostics") if phase == "report" else None,
            ), patch.object(
                launcher.runpy, "run_path"
            ) as run:
                launcher.main()
                self.assertEqual(run.call_count, 1)

    def test_failed_patch_install_restores_detector_and_stimer_globals(self):
        from megatron_straggler_patch import patch as patch_module

        utils = types.ModuleType("megatron.core.utils")
        core = types.ModuleType("megatron.core")
        core.utils = utils
        training = types.ModuleType("megatron.training.training")
        old_detector, old_stimer = object(), object()
        utils.StragglerDetector = old_detector
        training.stimer = old_stimer
        with patch.dict(
            sys.modules, {"megatron.core": core, "megatron.core.utils": utils, "megatron.training.training": training}
        ), patch.object(patch_module, "_installed", False), patch.object(
            patch_module, "install_default_hooks", side_effect=RuntimeError("install")
        ):
            self.assertEqual(patch_module.install(), {"observer": "disabled:RuntimeError"})
        self.assertIs(utils.StragglerDetector, old_detector)
        self.assertIs(training.stimer, old_stimer)
        self.assertFalse(hasattr(utils, "__straggler__"))

    def test_musa_partial_install_restores_both_original_entrypoints(self):
        for phase in ("attribute", "flag"):
            with self.subTest(phase=phase):
                train, sync = Mock(), Mock()

                class Owner:
                    def __setattr__(self, name, value):
                        if name == "train_step" and phase == "attribute" and value is not train:
                            raise RuntimeError("observer patch assignment")
                        object.__setattr__(self, name, value)

                owner = Owner()
                owner.train_step = train
                sync_owner = types.SimpleNamespace(synchronize=sync)
                detector = Mock()
                if phase == "flag":
                    detector.set_iteration_hook_active.side_effect = RuntimeError("observer flag")
                with patch.object(x1w_musa, "get_detector", return_value=detector):
                    with self.assertRaises(RuntimeError):
                        x1w_musa._wrap_musa_iteration_timing(owner, sync_owner, IterationTimingConfig(100.0))
                self.assertIs(owner.train_step, train)
                self.assertIs(sync_owner.synchronize, sync)

    def test_background_exporter_disables_itself_on_unexpected_error(self):
        from test_sampler import FakeProvider, MemorySink
        from megatron_straggler_patch.protocol import Topology
        from megatron_straggler_patch.sampler import AsyncEventSampler

        sampler = AsyncEventSampler(FakeProvider(), MemorySink(), Topology("job", "host", 0, 0, 0, 0, 0, "layout"))
        try:
            with patch.object(sampler, "_query_previous_windows", side_effect=RuntimeError("observer worker")):
                sampler.advance_window()
                sampler._worker.join(timeout=1.0)
                self.assertFalse(sampler._worker.is_alive())
                self.assertFalse(sampler.enabled)
                self.assertEqual(sampler.query_failures, 1)
        finally:
            sampler.close()


class TestOptimizerH2DSafety(unittest.TestCase):
    def test_optimizer_byte_accounting_does_not_consume_parameter_iterators(self):
        parameter = object()
        group = {"params": [parameter]}
        groups = iter([group])
        self.assertEqual(transfer_hooks.optimizer_bytes(types.SimpleNamespace(param_groups=groups)), 0)
        self.assertIs(next(groups), group)
        parameters = iter([parameter])
        optimizer = types.SimpleNamespace(param_groups=[{"params": parameters}])
        self.assertEqual(transfer_hooks.optimizer_bytes(optimizer), 0)
        self.assertIs(next(parameters), parameter)

    def test_partial_registration_and_failed_removal_leave_original_copies_usable(self):
        for phase in ("second_start", "second_stop", "removal", "after_append"):
            with self.subTest(phase=phase):
                copies, originals = [], []

                class Handle:
                    def __init__(self, optimizer, callback):
                        self.optimizer, self.callback = optimizer, callback

                    def remove(self):
                        if phase == "removal":
                            raise RuntimeError("observer remove failed")
                        self.optimizer.callbacks.remove(self.callback)

                class Optimizer:
                    def __init__(self, index):
                        self.index, self.callbacks = index, []

                    def register_step_post_hook(self, callback):
                        name = callback.__name__
                        if self.index == 1 and (
                            (phase == "second_start" and name == "start_h2d_sample")
                            or (phase in ("second_stop", "removal") and name == "stop_h2d_sample")
                        ):
                            raise RuntimeError("observer partial registration")
                        self.callbacks.append(callback)
                        if phase == "after_append" and name == "start_h2d_sample":
                            raise RuntimeError("observer registration mutated before failing")
                        return Handle(self, callback)

                class Hybrid:
                    cpu_optimizers = [Optimizer(0), Optimizer(1)]

                    def _register_param_copy_back_gpu_hook(self):
                        originals.append(1)
                        for optimizer in self.cpu_optimizers:
                            optimizer.register_step_post_hook(
                                lambda *args, index=optimizer.index: copies.append(index)
                            )
                        return "ok"

                transfer_hooks.wrap_optimizer_h2d_registration(Hybrid)
                detector = Mock()
                with patch.object(transfer_hooks, "get_detector", return_value=detector):
                    hybrid = Hybrid()
                    self.assertEqual(hybrid._register_param_copy_back_gpu_hook(), "ok")
                    for optimizer in hybrid.cpu_optimizers:
                        for callback in list(optimizer.callbacks):
                            callback(optimizer, (), {})
                self.assertEqual(originals, [1])
                self.assertEqual(copies, [0, 1])
                detector.claim_region.assert_not_called()

    def test_registration_and_callback_failures_preserve_original_copy_and_add_no_waits(self):
        for phase in (
            "start_registration",
            "stop_registration",
            "detector",
            "claim",
            "start",
            "finish",
            "stream_enter",
            "stream_exit",
            "bytes",
            "ok",
        ):
            with self.subTest(phase=phase):
                calls, handles = [], []

                class Handle:
                    def __init__(self, optimizer, callback):
                        self.optimizer, self.callback = optimizer, callback

                    def remove(self):
                        self.optimizer.callbacks.remove(self.callback)

                class Optimizer:
                    def __init__(self):
                        self.callbacks = []

                    def register_step_post_hook(self, callback):
                        name = callback.__name__
                        if (phase == "start_registration" and name == "start_h2d_sample") or (
                            phase == "stop_registration" and name == "stop_h2d_sample"
                        ):
                            raise RuntimeError("observer registration")
                        self.callbacks.append(callback)
                        handle = Handle(self, callback)
                        handles.append(handle)
                        return handle

                class Hybrid:
                    def _register_param_copy_back_gpu_hook(self):
                        calls.append("original_registration")
                        for optimizer in self.cpu_optimizers:
                            optimizer.register_step_post_hook(lambda *args: calls.append("copy"))
                        return "registered"

                optimizer = Optimizer()
                if phase == "bytes":

                    class BrokenGroups:
                        def __iter__(self):
                            raise RuntimeError("observer byte accounting")

                    optimizer.param_groups = BrokenGroups()
                hybrid = Hybrid()
                hybrid.cpu_optimizers = [optimizer]
                hybrid._h2d_stream = Mock()
                detector = FaultDetector(phase)
                detector.accelerator = Mock()
                detector.accelerator.stream.side_effect = lambda stream: (
                    FaultContext(phase.removeprefix("stream_"))
                    if phase.startswith("stream_")
                    else contextlib.nullcontext()
                )
                detector.start_claimed = Mock(
                    side_effect=RuntimeError("observer start") if phase == "start" else None, return_value=object()
                )
                detector.finish_claimed = Mock(
                    side_effect=RuntimeError("observer finish") if phase == "finish" else None
                )
                transfer_hooks.wrap_optimizer_h2d_registration(Hybrid)
                with patch.object(
                    transfer_hooks,
                    "get_detector",
                    return_value=detector,
                    side_effect=RuntimeError("observer lookup") if phase == "detector" else None,
                ):
                    self.assertEqual(hybrid._register_param_copy_back_gpu_hook(), "registered")
                    for callback in list(optimizer.callbacks):
                        callback(optimizer, (), {})
                self.assertEqual(calls, ["original_registration", "copy"])
                hybrid._h2d_stream.wait_stream.assert_not_called()
                detector.accelerator.synchronize.assert_not_called()
                if "registration" in phase:
                    self.assertEqual(len(optimizer.callbacks), 1, "only original copy hook should remain")

    def test_original_registration_exception_is_not_swallowed_and_observers_are_removed(self):
        error = ValueError("original registration")
        callbacks = []

        class Handle:
            def __init__(self, callback):
                self.callback = callback

            def remove(self):
                callbacks.remove(self.callback)

        class Optimizer:
            def register_step_post_hook(self, callback):
                callbacks.append(callback)
                return Handle(callback)

        class Hybrid:
            cpu_optimizers = [Optimizer()]

            def _register_param_copy_back_gpu_hook(self):
                raise error

        transfer_hooks.wrap_optimizer_h2d_registration(Hybrid)
        with self.assertRaises(ValueError) as caught:
            Hybrid()._register_param_copy_back_gpu_hook()
        self.assertIs(caught.exception, error)
        self.assertEqual(callbacks, [])
