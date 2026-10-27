"""Callback timing boundaries without requiring an accelerator runtime."""

import functools
import json
import sys
import threading
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from megatron_straggler_patch import hooks, transfer_hooks
from megatron_straggler_patch.diagnostics import capability_report
from megatron_straggler_patch.execution import current_execution
from megatron_straggler_patch.protocol import Topology
from megatron_straggler_patch.sampler import AsyncEventSampler


class TraceDetector:
    def __init__(self, skipped=()):
        self.skipped = skipped
        self.events = []
        self.contexts = []

    def claim_region(self, region, *, require_execution_context):
        assert require_execution_context
        context = current_execution()
        assert context is not None
        self.contexts.append((region, context.iteration_id, context.microbatch_id, context.vp_stage))
        return None if region in self.skipped else region

    @contextmanager
    def measure_claimed(self, ticket, units):
        self.events.append(("start", ticket))
        try:
            yield
        finally:
            self.events.append(("stop", ticket))


def scheduler(
    forward_step_func,
    data_iterator=None,
    model=None,
    num_microbatches=4,
    current_microbatch=0,
    vp_stage=2,
    checkpoint_activations_microbatch=None,
    is_last_stage=True,
    collect_non_loss_data=False,
):
    if checkpoint_activations_microbatch is None:
        output, loss = forward_step_func(data_iterator, model)
    else:
        output, loss = forward_step_func(data_iterator, model, checkpoint_activations_microbatch)
    if not is_last_stage or loss is None:
        return output
    if collect_non_loss_data:
        return loss(output, non_loss_data=True)
    return loss(output)


class TestCallbackHooks(unittest.TestCase):
    @contextmanager
    def installed(self, original=scheduler, skipped=(), transfer_order=None):
        module = types.ModuleType("_callback_schedule_fixture")
        module.forward_step = original
        detector = TraceDetector(skipped)
        path = f"{module.__name__}:forward_step"
        spec = transfer_hooks.ScopedTransferHook(path, "batch_h2d", ("cuda", "musa"))
        with patch.dict(sys.modules, {module.__name__: module}), patch.object(
            hooks, "EXECUTION_HOOK_PATH", path
        ), patch.object(hooks, "get_detector", return_value=detector), patch.object(
            hooks, "_current_iteration", return_value=17
        ):
            if transfer_order == "before":
                transfer_hooks.wrap_scoped_transfer_target(spec)
            self.assertTrue(hooks.install_execution_context_hook())
            if transfer_order == "after":
                transfer_hooks.wrap_scoped_transfer_target(spec)
            self.assertFalse(hooks.install_execution_context_hook())
            yield module.forward_step, detector
        self.assertIsNone(current_execution())

    def test_dynamic_callbacks_and_loss_results_preserve_boundaries(self):
        for keyword in (False, True):
            for arity in (2, 3):
                with self.subTest(keyword=keyword, arity=arity), self.installed() as (run, detector):
                    for kind in ("function", "partial", "callable"):
                        detector.events.clear()
                        output = object()
                        loss_result = tuple(object() for _ in range(arity))

                        def loss(value):
                            self.assertIs(value, output)
                            detector.events.append(("call", "loss"))
                            return loss_result

                        def forward(data, model, checkpoint, *, extra=None):
                            self.assertEqual((data, model, checkpoint), ("data", "model", True))
                            detector.events.append(("call", "forward"))
                            return output, loss

                        class Callable:
                            def __call__(self, *args, **kwargs):
                                return forward(*args, **kwargs)

                        callback = {
                            "function": forward,
                            "partial": functools.partial(forward, extra=1),
                            "callable": Callable(),
                        }[kind]
                        options = dict(data_iterator="data", model="model", checkpoint_activations_microbatch=True)
                        actual = run(forward_step_func=callback, **options) if keyword else run(callback, **options)
                        self.assertIs(actual, loss_result)
                        self.assertEqual(
                            detector.events,
                            [
                                ("start", "forward_device_span"),
                                ("start", "forward_callback_span"),
                                ("call", "forward"),
                                ("stop", "forward_callback_span"),
                                ("start", "loss_callback_span"),
                                ("call", "loss"),
                                ("stop", "loss_callback_span"),
                                ("stop", "forward_device_span"),
                            ],
                        )
                    self.assertTrue(all(context[1:] == (17, 0, 2) for context in detector.contexts))

    def test_region_sampling_is_independent(self):
        for skipped in (("forward_device_span",), ("forward_callback_span",), ("loss_callback_span",)):
            with self.subTest(skipped=skipped), self.installed(skipped=skipped) as (run, detector):
                self.assertEqual(run(lambda *_: (3, lambda value: value + 1)), 4)
                self.assertEqual(len(detector.contexts), 3)
                for region, *_ in detector.contexts:
                    self.assertEqual(("start", region) in detector.events, region not in skipped)

    def test_opaque_scheduler_supports_positional_callbacks_and_reports_binding(self):
        # Match the generic signature observed in the X1W startup logs. The
        # original scheduler still receives the standard positional arguments.
        def opaque(*args, **kwargs):
            return scheduler(*args, **kwargs)

        for order in ("before", "after"):
            for keyword in (False, True):
                with self.subTest(order=order, keyword=keyword), self.installed(
                    original=opaque, transfer_order=order
                ) as (run, detector):
                    callback = lambda *_: (42, lambda value: value)
                    options = dict(num_microbatches=4, current_microbatch=1, vp_stage=2)
                    result = run(forward_step_func=callback, **options) if keyword else run(callback, **options)
                    self.assertEqual(result, 42)
                    self.assertEqual(
                        [item[0] for item in detector.contexts],
                        ["forward_device_span", "forward_callback_span", "loss_callback_span"],
                    )
                    self.assertTrue(all(context[1:] == (17, 1, 2) for context in detector.contexts))
                    with patch("megatron_straggler_patch.diagnostics._resolve_target", return_value=run), patch(
                        "megatron_straggler_patch.diagnostics.TorchEventProvider.detect", return_value=None
                    ):
                        report = capability_report({hooks.EXECUTION_HOOK_PATH: "installed"}, adapter="test")
                    self.assertEqual(
                        report["hooks"][0]["callback_binding"],
                        {
                            "parameter": "forward_step_func",
                            "positional_index": 0,
                            "mode": "positional_fallback",
                        },
                    )

    def test_fixed_prefix_with_variadic_tail_does_not_guess_callback(self):
        def unrelated(model, *args, **kwargs):
            return model

        callback = lambda: self.fail("model is not a forward callback")
        with self.installed(original=unrelated) as (run, detector):
            self.assertIs(run(callback), callback)
            self.assertEqual([item[0] for item in detector.contexts], ["forward_device_span"])

    def test_opaque_scheduler_uses_standard_positional_metadata(self):
        def standard(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size,
            collect_non_loss_data=False,
            checkpoint_activations_microbatch=None,
            is_first_microbatch=False,
            current_microbatch=None,
            vp_stage=None,
        ):
            output, loss = forward_step_func(data_iterator, model)
            return loss(output, non_loss_data=True) if collect_non_loss_data else loss(output)

        def opaque(*args, **kwargs):
            return standard(*args, **kwargs)

        for collect in (False, True):
            with self.subTest(collect=collect), self.installed(original=opaque) as (run, detector):
                result = run(
                    lambda *_: (42, lambda value, **kw: value),
                    None,
                    None,
                    4,
                    None,
                    [],
                    None,
                    1,
                    collect,
                    None,
                    False,
                    1,
                    2,
                )
                self.assertEqual(result, 42)
                expected = ["forward_device_span", "forward_callback_span"]
                if not collect:
                    expected.append("loss_callback_span")
                self.assertEqual([item[0] for item in detector.contexts], expected)
                self.assertTrue(all(context[1:] == (17, 1, 2) for context in detector.contexts))

    def test_missing_and_unused_loss_produce_no_loss_sample(self):
        for has_loss, last_stage in ((False, True), (True, False)):
            with self.subTest(has_loss=has_loss), self.installed() as (run, detector):

                def unused_loss(*args):
                    self.fail("scheduler must not call this loss")

                output = object()
                self.assertIs(
                    run(lambda *_: (output, unused_loss if has_loss else None), is_last_stage=last_stage), output
                )
                self.assertNotIn("loss_callback_span", [item[0] for item in detector.contexts])

    def test_non_loss_data_is_forwarded_without_loss_sampling(self):
        with self.installed() as (run, detector):
            result = object()

            def collect(output, *, non_loss_data):
                self.assertTrue(non_loss_data)
                return result

            self.assertIs(run(lambda *_: (object(), collect), collect_non_loss_data=True), result)
            self.assertNotIn("loss_callback_span", [item[0] for item in detector.contexts])

    def test_loss_keyword_non_loss_data_is_skipped_even_without_scheduler_flag(self):
        def custom(forward_step_func, num_microbatches=1, current_microbatch=0):
            output, loss = forward_step_func()
            return loss(output, non_loss_data=True)

        with self.installed(custom) as (run, detector):
            self.assertEqual(run(lambda: (3, lambda output, **kwargs: (output, kwargs))), (3, {"non_loss_data": True}))
            self.assertNotIn("loss_callback_span", [item[0] for item in detector.contexts])

    def test_callback_parameter_can_move_or_be_keyword_only(self):
        def moved(model, forward_step_func, num_microbatches=1, current_microbatch=0):
            output, loss = forward_step_func(model)
            return loss(output)

        def keyword_only(model, *, forward_step_func, num_microbatches=1, current_microbatch=0):
            return moved(model, forward_step_func)

        for original in (moved, keyword_only):
            with self.subTest(original=original), self.installed(original) as (run, detector):
                callback = lambda model: (model, lambda value: value + 2)
                result = run(3, callback) if original is moved else run(3, forward_step_func=callback)
                self.assertEqual(result, 5)
                self.assertIn(("start", "loss_callback_span"), detector.events)

    def test_exceptions_are_propagated_without_reexecuting_callbacks(self):
        for failing in ("forward", "loss"):
            with self.subTest(failing=failing), self.installed() as (run, detector):
                calls = []
                error = RuntimeError("training failed")

                def loss(output):
                    calls.append("loss")
                    raise error

                def forward(*args):
                    calls.append("forward")
                    if failing == "forward":
                        raise error
                    return object(), loss

                with self.assertRaises(RuntimeError) as caught:
                    run(forward)
                self.assertIs(caught.exception, error)
                self.assertEqual(calls, ["forward"] if failing == "forward" else ["forward", "loss"])
                self.assertIsNone(current_execution())

    def test_unsupported_results_are_preserved_and_warn_once(self):
        def custom(forward_step_func, num_microbatches=1, current_microbatch=0):
            return forward_step_func()

        with self.installed(custom) as (run, detector):
            result = iter((object(), lambda value: value))
            with self.assertLogs(hooks.__name__, level="WARNING") as logs:
                self.assertIs(run(lambda: result), result)
                self.assertIs(run(lambda: result), result)
            self.assertEqual(len(logs.output), 1)
            self.assertEqual(len(list(result)), 2)

    def test_list_pair_and_none_loss_are_preserved(self):
        def custom(forward_step_func, num_microbatches=1, current_microbatch=0):
            return forward_step_func()

        with self.installed(custom) as (run, detector):
            output = object()
            pair = [output, None]
            self.assertIs(run(lambda: pair), pair)
            result = run(lambda: [output, lambda value: value])
            self.assertIs(type(result), list)
            self.assertIs(result[0], output)

    def test_transfer_scope_and_primitive_compose_in_both_install_orders(self):
        for order in ("before", "after"):
            with self.subTest(order=order), self.installed(transfer_order=order) as (run, detector):

                class Tensor:
                    device = types.SimpleNamespace(type="cpu")

                    def numel(self):
                        return 4

                    def element_size(self):
                        return 4

                    def cuda(self):
                        return self

                with patch.object(transfer_hooks, "get_detector", return_value=detector):
                    transfer_hooks.wrap_tensor_transfer_primitive(Tensor, "cuda")
                    tensor = Tensor()
                    self.assertIs(run(lambda *_: (tensor.cuda(), lambda value: value)), tensor)
                regions = [item[0] for item in detector.contexts]
                self.assertEqual(
                    regions, ["forward_device_span", "forward_callback_span", "batch_h2d", "loss_callback_span"]
                )
                self.assertIsNone(transfer_hooks._ACTIVE_TRANSFER_SCOPE.get())

    def test_sampler_separates_injected_forward_and_loss_delays(self):
        class Provider:
            name = "fake"
            clock = 0
            records = 0

            def create_event(self):
                return types.SimpleNamespace(timestamp=None)

            def record(self, event):
                event.timestamp = self.clock
                self.records += 1

            def query(self, event):
                return True

            def elapsed_time(self, start, stop):
                return stop.timestamp - start.timestamp

        class Sink:
            def __init__(self):
                self.records = []
                self.ready = threading.Event()

            def send(self, payload):
                self.records.append(json.loads(payload))
                if len(self.records) == 3:
                    self.ready.set()
                return True

            def close(self):
                pass

        for forward_ms, loss_ms in ((20, 2), (60, 2), (20, 82)):
            with self.subTest(forward_ms=forward_ms, loss_ms=loss_ms), self.installed() as (run, _):
                provider, sink = Provider(), Sink()
                sampler = AsyncEventSampler(provider, sink, Topology("job", "node", 0, 0, 1, 0, 0, "layout"))
                detector = types.SimpleNamespace(claim_region=sampler.claim, measure_claimed=sampler.measure)

                def loss(output):
                    provider.clock += loss_ms
                    return output

                def forward(*args):
                    provider.clock += forward_ms
                    return 42, loss

                try:
                    with patch.object(hooks, "get_detector", return_value=detector):
                        # A second call in the same window must not add Event pairs.
                        self.assertEqual(run(forward, num_microbatches=1, current_microbatch=0, vp_stage=0), 42)
                        self.assertEqual(run(forward, num_microbatches=1, current_microbatch=0, vp_stage=0), 42)
                    self.assertEqual(provider.records, 6)
                    self.assertEqual(sink.records, [])
                    sampler.advance_window()
                    self.assertTrue(sink.ready.wait(timeout=2))
                    elapsed = {record["region"]: record["elapsed_ms"] for record in sink.records}
                    self.assertEqual(
                        elapsed,
                        {
                            "forward_device_span": forward_ms + loss_ms,
                            "forward_callback_span": forward_ms,
                            "loss_callback_span": loss_ms,
                        },
                    )
                    for record in sink.records:
                        self.assertEqual(
                            (record["iteration_id"], record["microbatch_id"], record["vp_stage"]), (17, 0, 0)
                        )
                finally:
                    sampler.close()
