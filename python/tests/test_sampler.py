import json
import time
import unittest

from megatron_straggler_patch.execution import execution_scope
from megatron_straggler_patch.iteration import IterationTimingConfig
from megatron_straggler_patch.protocol import Topology
from megatron_straggler_patch.sampler import AsyncEventSampler


class FakeEvent:
    def __init__(self):
        self.timestamp = None

    def elapsed_time(self, other):
        return other.timestamp - self.timestamp


class FakeProvider:
    name = "fake"

    def __init__(self):
        self.clock = 0.0
        self.ready = True
        self.query_count = 0

    def create_event(self):
        return FakeEvent()

    def record(self, event):
        event.timestamp = self.clock
        self.clock += 2.5

    def query(self, event):
        del event
        self.query_count += 1
        return self.ready

    def elapsed_time(self, start, stop):
        return start.elapsed_time(stop)


class MemorySink:
    def __init__(self):
        self.payloads = []

    def send(self, payload):
        self.payloads.append(payload)
        return True

    def close(self):
        pass


def wait_for_payloads(sink, count):
    deadline = time.time() + 1
    while len(sink.payloads) < count and time.time() < deadline:
        time.sleep(0.01)


class TestAsyncEventSampler(unittest.TestCase):
    def make_sampler(self):
        sink = MemorySink()
        provider = FakeProvider()
        topology = Topology("job", "node", 1, 1, 2, 3, 4, "layout")
        return AsyncEventSampler(provider, sink, topology), provider, sink

    def make_strided_sampler(self, sample_every_windows):
        sink = MemorySink()
        provider = FakeProvider()
        topology = Topology("job", "node", 1, 1, 2, 3, 4, "layout")
        return (
            AsyncEventSampler(
                provider,
                sink,
                topology,
                sample_every_windows=sample_every_windows,
            ),
            sink,
        )

    def test_query_is_delayed_until_next_window(self):
        sampler, provider, sink = self.make_sampler()
        try:
            ticket = sampler.claim("optimizer_d2h")
            self.assertIsNotNone(ticket)
            with sampler.measure(ticket, 10):
                pass

            time.sleep(0.02)
            self.assertEqual(provider.query_count, 0)
            self.assertEqual(sink.payloads, [])

            sampler.advance_window()
            wait_for_payloads(sink, 1)
            self.assertEqual(provider.query_count, 1)
            self.assertEqual(json.loads(sink.payloads[0])["window_id"], 0)
            self.assertNotIn("expected_iteration_ms", json.loads(sink.payloads[0]))
            stats = sampler.stats_snapshot()["optimizer_d2h"]
            self.assertEqual(stats["hook_calls"], 1)
            self.assertEqual(stats["tickets_claimed"], 1)
            self.assertEqual(stats["events_started"], 1)
            self.assertEqual(stats["samples_enqueued"], 1)
            self.assertEqual(stats["samples_exported"], 1)
        finally:
            sampler.close()

    def test_split_start_finish_supports_separate_stream_callbacks(self):
        sampler, provider, sink = self.make_sampler()
        try:
            ticket = sampler.claim("optimizer_h2d")
            self.assertIsNotNone(ticket)
            active = sampler.start(ticket)
            self.assertIsNotNone(active)
            provider.clock += 7.5
            sampler.finish(active, 4096)

            sampler.advance_window()
            wait_for_payloads(sink, 1)
            record = json.loads(sink.payloads[0])
            self.assertEqual(record["region"], "optimizer_h2d")
            self.assertEqual(record["elapsed_ms"], 10.0)
            self.assertEqual(record["work_units"], 4096)
        finally:
            sampler.close()

    def test_not_ready_event_is_retried_only_on_later_window(self):
        sampler, provider, sink = self.make_sampler()
        try:
            provider.ready = False
            ticket = sampler.claim("optimizer_d2h")
            with sampler.measure(ticket):
                pass

            sampler.advance_window()
            time.sleep(0.02)
            self.assertEqual(provider.query_count, 1)
            self.assertEqual(sink.payloads, [])

            time.sleep(0.02)
            self.assertEqual(provider.query_count, 1)
            provider.ready = True
            sampler.advance_window()
            wait_for_payloads(sink, 1)
            self.assertEqual(provider.query_count, 2)
        finally:
            sampler.close()

    def test_rotates_microbatch_then_call_site(self):
        sampler, _provider, sink = self.make_sampler()
        try:
            for window_id in range(4):
                for microbatch_id in range(3):
                    with execution_scope(
                        iteration_id=100 + window_id,
                        microbatch_id=microbatch_id,
                        num_microbatches=3,
                        vp_stage=0,
                    ):
                        for _ in range(2):
                            ticket = sampler.claim("mlp_compute", require_execution_context=True)
                            if ticket is not None:
                                with sampler.measure(ticket, 64):
                                    pass
                sampler.advance_window()
                wait_for_payloads(sink, window_id + 1)

            records = [json.loads(payload) for payload in sink.payloads]
            self.assertEqual([record["microbatch_id"] for record in records], [0, 1, 2, 0])
            self.assertEqual([record["call_index"] for record in records], [0, 0, 0, 1])
            self.assertEqual([record["num_microbatches"] for record in records], [3] * 4)
            self.assertEqual([record["iteration_id"] for record in records], [100, 101, 102, 103])
        finally:
            sampler.close()

    def test_compute_region_requires_forward_context(self):
        sampler, _provider, _sink = self.make_sampler()
        try:
            self.assertIsNone(sampler.claim("mlp_compute", require_execution_context=True))
        finally:
            sampler.close()

    def test_iteration_wall_time_is_sent_immediately_with_gate_configuration(self):
        sink = MemorySink()
        provider = FakeProvider()
        topology = Topology("job", "node", 0, 0, 0, 0, 0, "layout")
        sampler = AsyncEventSampler(
            provider,
            sink,
            topology,
            iteration_timing=IterationTimingConfig(26_000.0, 0.8, 5),
        )
        try:
            self.assertFalse(sampler.report_iteration(4, 50_000.0))
            self.assertTrue(sampler.report_iteration(5, 48_000.0))
            record = json.loads(sink.payloads[0])
            self.assertEqual(record["region"], "iteration_wall_time")
            self.assertEqual(record["iteration_id"], 5)
            self.assertEqual(record["expected_iteration_ms"], 26_000.0)
            self.assertEqual(record["iteration_overrun_ratio"], 0.8)
            self.assertEqual(record["iteration_warmup"], 5)
            self.assertEqual(provider.query_count, 0)
        finally:
            sampler.close()

    def test_iteration_wall_time_learns_median_baseline_after_warmup(self):
        sink = MemorySink()
        provider = FakeProvider()
        topology = Topology("job", "node", 0, 0, 0, 0, 0, "layout")
        sampler = AsyncEventSampler(
            provider,
            sink,
            topology,
            iteration_timing=IterationTimingConfig(None, 0.3, 4),
        )
        try:
            self.assertFalse(sampler.report_iteration(100, 5_000.0))
            self.assertFalse(sampler.report_iteration(101, 100.0))
            self.assertFalse(sampler.report_iteration(102, 900.0))
            self.assertFalse(sampler.report_iteration(103, 110.0))
            self.assertEqual(sampler.expected_iteration_ms, 110.0)
            self.assertEqual(sink.payloads, [])

            self.assertTrue(sampler.report_iteration(104, 150.0))
            record = json.loads(sink.payloads[0])
            self.assertEqual(record["iteration_id"], 104)
            self.assertEqual(record["expected_iteration_ms"], 110.0)
            self.assertEqual(record["iteration_overrun_ratio"], 0.3)
            self.assertEqual(record["iteration_warmup"], 4)
            stats = sampler.stats_snapshot()["iteration_wall_time"]
            self.assertEqual(stats["baseline_samples"], 3)
            self.assertEqual(stats["baseline_samples_skipped"], 1)
            self.assertEqual(stats["baseline_learned"], 1)
        finally:
            sampler.close()

    def test_automatic_warmup_marks_non_timing_records_for_iteration_gate(self):
        sink = MemorySink()
        provider = FakeProvider()
        topology = Topology("job", "node", 1, 1, 0, 0, 0, "layout")
        sampler = AsyncEventSampler(
            provider,
            sink,
            topology,
            iteration_timing=IterationTimingConfig(None, 0.3, 5),
        )
        try:
            ticket = sampler.claim("optimizer_d2h")
            self.assertIsNotNone(ticket)
            with sampler.measure(ticket, 10):
                pass
            sampler.advance_window()
            wait_for_payloads(sink, 1)

            record = json.loads(sink.payloads[0])
            self.assertNotIn("expected_iteration_ms", record)
            self.assertEqual(record["iteration_overrun_ratio"], 0.3)
            self.assertEqual(record["iteration_warmup"], 5)
        finally:
            sampler.close()

    def test_sampling_stride_does_not_skip_microbatch_targets(self):
        sampler, sink = self.make_strided_sampler(sample_every_windows=2)
        try:
            for window_id in range(6):
                for microbatch_id in range(3):
                    with execution_scope(window_id, microbatch_id, 3, 0):
                        ticket = sampler.claim("mlp_compute", require_execution_context=True)
                        if ticket is not None:
                            with sampler.measure(ticket):
                                pass
                sampler.advance_window()
            wait_for_payloads(sink, 3)
            records = [json.loads(payload) for payload in sink.payloads]
            self.assertEqual([record["window_id"] for record in records], [0, 2, 4])
            self.assertEqual([record["microbatch_id"] for record in records], [0, 1, 2])
        finally:
            sampler.close()


if __name__ == "__main__":
    unittest.main()
