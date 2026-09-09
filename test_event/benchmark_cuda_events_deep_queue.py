#!/usr/bin/env python3
"""Measure CUDA Event overhead while a blocking kernel keeps the GPU queue deep."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class Result:
    case: str
    event_pairs: int
    cuda_events: int
    submit_ms: float
    blocker_gpu_ms: float
    post_block_gpu_ms: float
    total_gpu_ms: float
    wall_ms: float
    query_ms: float
    cleanup_ms: float


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whether CUDA Event launch cost is hidden by a deep GPU queue.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--global-batch-size", type=positive_int, default=15360)
    parser.add_argument("--data-parallel-size", type=positive_int, default=32)
    parser.add_argument("--micro-batch-size", type=positive_int, default=1)
    parser.add_argument("--event-multiplier", type=positive_int, default=500)
    parser.add_argument("--block-ms", type=positive_float, default=100.0)
    parser.add_argument("--matrix-size", type=positive_int, default=1024)
    parser.add_argument("--warmup-iterations", type=positive_int, default=2)
    parser.add_argument("--repeats", type=positive_int, default=7)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--device", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def distribute(pair_count: int, microbatch_count: int) -> list[int]:
    quotient, remainder = divmod(pair_count, microbatch_count)
    return [quotient + (index < remainder) for index in range(microbatch_count)]


def measure_sleep(torch: Any, cycles: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(cycles)
    stop.record()
    stop.synchronize()
    return float(start.elapsed_time(stop))


def calibrate_sleep(torch: Any, target_ms: float) -> tuple[int, float]:
    if not hasattr(torch.cuda, "_sleep"):
        raise RuntimeError("this PyTorch build does not provide torch.cuda._sleep")
    cycles = 10_000_000
    for _ in range(4):
        measured_ms = measure_sleep(torch, cycles)
        if measured_ms <= 0.0:
            raise RuntimeError("torch.cuda._sleep calibration returned a non-positive duration")
        cycles = max(1, round(cycles * target_ms / measured_ms))
    return cycles, measure_sleep(torch, cycles)


def run_once(
    torch: Any,
    a: Any,
    b: Any,
    *,
    case: str,
    pairs: int,
    microbatches: int,
    sleep_cycles: int,
    rotation: int,
) -> Result:
    distribution = distribute(pairs, microbatches)
    pending: list[tuple[Any, Any]] = []
    boundary_start = torch.cuda.Event(enable_timing=True)
    blocker_stop = torch.cuda.Event(enable_timing=True)
    boundary_stop = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    boundary_start.record()
    submit_start = time.perf_counter()
    torch.cuda._sleep(sleep_cycles)
    blocker_stop.record()

    for microbatch in range(microbatches):
        pair_count = distribution[(microbatch + rotation) % microbatches]
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(pair_count)]
        stops = [torch.cuda.Event(enable_timing=True) for _ in range(pair_count)]
        for event in starts:
            event.record()
        torch.mm(a, b)
        for event in stops:
            event.record()
        pending.extend(zip(starts, stops))

    boundary_stop.record()
    submit_ms = (time.perf_counter() - submit_start) * 1000.0
    boundary_stop.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    blocker_gpu_ms = float(boundary_start.elapsed_time(blocker_stop))
    post_block_gpu_ms = float(blocker_stop.elapsed_time(boundary_stop))
    total_gpu_ms = float(boundary_start.elapsed_time(boundary_stop))

    query_start = time.perf_counter()
    for start_event, stop_event in pending:
        if not stop_event.query():
            raise RuntimeError("Event remained incomplete after boundary_stop.synchronize()")
        start_event.elapsed_time(stop_event)
    query_ms = (time.perf_counter() - query_start) * 1000.0

    cleanup_start = time.perf_counter()
    pending.clear()
    gc.collect()
    cleanup_ms = (time.perf_counter() - cleanup_start) * 1000.0
    return Result(case, pairs, 2 * pairs, submit_ms, blocker_gpu_ms, post_block_gpu_ms,
                  total_gpu_ms, wall_ms, query_ms, cleanup_ms)


def median(results: list[Result], field: str) -> float:
    return statistics.median(getattr(result, field) for result in results)


def main() -> int:
    args = parse_args()
    denominator = args.data_parallel_size * args.micro_batch_size
    if args.global_batch_size % denominator:
        print("global batch size must be divisible by DP * micro batch size", file=sys.stderr)
        return 2
    microbatches = args.global_batch_size // denominator
    if args.device < 0:
        print("device must be non-negative", file=sys.stderr)
        return 2

    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda is unavailable")
        torch.cuda.set_device(args.device)
        dtype = getattr(torch, args.dtype)
        device = torch.device("cuda", args.device)
        torch.manual_seed(1234)
        a = torch.randn((args.matrix_size, args.matrix_size), device=device, dtype=dtype)
        b = torch.randn((args.matrix_size, args.matrix_size), device=device, dtype=dtype)
        for _ in range(args.warmup_iterations):
            for _ in range(microbatches):
                torch.mm(a, b)
        torch.cuda.synchronize()

        sleep_cycles, calibrated_ms = calibrate_sleep(torch, args.block_ms)
        print(f"device       : {torch.cuda.get_device_name(args.device)}")
        print(f"microbatches : {microbatches}")
        print(f"block kernel : target={args.block_ms:.3f} ms, calibrated={calibrated_ms:.3f} ms, cycles={sleep_cycles}")

        specs = (("no_events", 0), ("rotating_1x", 1), ("amplified_500x", args.event_multiplier))
        grouped: dict[str, list[Result]] = {name: [] for name, _ in specs}
        for repeat in range(args.repeats):
            ordered = specs if repeat % 2 == 0 else tuple(reversed(specs))
            for name, pairs in ordered:
                result = run_once(
                    torch, a, b, case=name, pairs=pairs, microbatches=microbatches,
                    sleep_cycles=sleep_cycles, rotation=repeat % microbatches,
                )
                grouped[name].append(result)
                print(
                    f"repeat {repeat + 1}/{args.repeats} {name:<15} "
                    f"submit={result.submit_ms:.3f} ms, block={result.blocker_gpu_ms:.3f} ms, "
                    f"headroom={result.blocker_gpu_ms - result.submit_ms:.3f} ms, "
                    f"post-block={result.post_block_gpu_ms:.3f} ms, wall={result.wall_ms:.3f} ms"
                )

        baseline = grouped["rotating_1x"]
        baseline_submit = median(baseline, "submit_ms")
        baseline_tail = median(baseline, "post_block_gpu_ms")
        baseline_wall = median(baseline, "wall_ms")
        summary: dict[str, dict[str, float]] = {}
        print("\nMedian deep-queue results")
        print("case             submit ms  block ms  headroom ms  post-block ms  wall ms  tail delta vs 1x  wall delta vs 1x")
        for name, pairs in specs:
            results = grouped[name]
            submit = median(results, "submit_ms")
            block = median(results, "blocker_gpu_ms")
            tail = median(results, "post_block_gpu_ms")
            wall = median(results, "wall_ms")
            summary[name] = {
                "event_pairs": pairs,
                "submit_ms": submit,
                "blocker_gpu_ms": block,
                "submission_headroom_ms": block - submit,
                "post_block_gpu_ms": tail,
                "wall_ms": wall,
                "post_block_delta_vs_rotating_ms": tail - baseline_tail,
                "wall_delta_vs_rotating_ms": wall - baseline_wall,
                "submit_delta_vs_rotating_ms": submit - baseline_submit,
            }
            print(
                f"{name:<16} {submit:>9.3f} {block:>9.3f} {block - submit:>12.3f} "
                f"{tail:>14.3f} {wall:>8.3f} {tail - baseline_tail:>17.3f} "
                f"{wall - baseline_wall:>17.3f}"
            )

        if args.output_json:
            payload = {
                "config": vars(args) | {
                    "output_json": str(args.output_json),
                    "microbatches_per_iteration": microbatches,
                    "block_sleep_cycles": sleep_cycles,
                    "block_calibrated_ms": calibrated_ms,
                },
                "environment": {
                    "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                    "device_name": torch.cuda.get_device_name(args.device),
                },
                "results": {name: [asdict(result) for result in results] for name, results in grouped.items()},
                "summary": summary,
            }
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"\nJSON written to {args.output_json}")
        return 0
    except (ImportError, RuntimeError) as exc:
        print(f"[runtime error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
