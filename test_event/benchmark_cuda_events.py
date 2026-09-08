#!/usr/bin/env python3
"""Measure the cost of amplifying Python-created CUDA Event pairs by 500x.

The benchmark compares three cases on one training rank:

* no_events: no observer events;
* rotating_1x: one timing event pair per synthetic iteration;
* amplified_500x: 500 timing event pairs per synthetic iteration.

Measurement-only boundary events are used in all cases and are not included in
the instrumentation event count. No device synchronization occurs inside the
synthetic iteration; one synchronization is done at the end of each repeat.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Config:
    global_batch_size: int
    data_parallel_size: int
    micro_batch_size: int
    microbatches_per_iteration: int
    event_multiplier: int
    matrix_size: int
    warmup_iterations: int
    iterations: int
    repeats: int
    dtype: str
    device: int


@dataclass
class RepeatResult:
    enqueue_ms_per_iteration: float
    gpu_ms_per_iteration: float
    wall_ms_per_iteration: float
    query_calls: int
    query_ready: int
    query_ms_total: float
    cleanup_ms_total: float


@dataclass
class CaseResult:
    name: str
    event_pairs_per_iteration: int
    cuda_events_per_iteration: int
    repeats: list[RepeatResult]


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark 1x versus 500x Python CUDA Event instrumentation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--global-batch-size", type=positive_int, default=15360)
    parser.add_argument("--data-parallel-size", type=positive_int, default=32)
    parser.add_argument("--micro-batch-size", type=positive_int, default=1)
    parser.add_argument("--event-multiplier", type=positive_int, default=500)
    parser.add_argument("--matrix-size", type=positive_int, default=1024)
    parser.add_argument("--warmup-iterations", type=positive_int, default=3)
    parser.add_argument("--iterations", type=positive_int, default=10)
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument(
        "--device",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", "0")),
        help="CUDA device index; under torchrun this defaults to LOCAL_RANK",
    )
    parser.add_argument("--output-json", type=Path, help="optional result path")
    parser.add_argument(
        "--max-slowdown-percent",
        type=float,
        help="exit 2 if median amplified GPU slowdown versus rotating_1x exceeds this value",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configuration and print the planned event counts without requiring a GPU",
    )
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> Config:
    denominator = args.data_parallel_size * args.micro_batch_size
    if args.global_batch_size % denominator != 0:
        raise ValueError(
            "global batch size must be divisible by data_parallel_size * micro_batch_size; "
            f"got {args.global_batch_size} % {denominator}"
        )
    if args.device < 0:
        raise ValueError("device must be non-negative")
    return Config(
        global_batch_size=args.global_batch_size,
        data_parallel_size=args.data_parallel_size,
        micro_batch_size=args.micro_batch_size,
        microbatches_per_iteration=args.global_batch_size // denominator,
        event_multiplier=args.event_multiplier,
        matrix_size=args.matrix_size,
        warmup_iterations=args.warmup_iterations,
        iterations=args.iterations,
        repeats=args.repeats,
        dtype=args.dtype,
        device=args.device,
    )


def event_pairs_by_microbatch(pair_count: int, microbatch_count: int) -> list[int]:
    """Distribute exactly pair_count samples across the local microbatches."""
    quotient, remainder = divmod(pair_count, microbatch_count)
    return [quotient + (index < remainder) for index in range(microbatch_count)]


def print_plan(config: Config) -> None:
    local_batch = config.global_batch_size // config.data_parallel_size
    print("Configuration")
    print(f"  global batch size       : {config.global_batch_size}")
    print(f"  data parallel size      : {config.data_parallel_size}")
    print(f"  local batch per rank    : {local_batch}")
    print(f"  micro batch size        : {config.micro_batch_size}")
    print(f"  microbatches / iteration: {config.microbatches_per_iteration}")
    print("  cases                   : no_events=0 pairs, rotating_1x=1 pair, "
          f"amplified_500x={config.event_multiplier} pairs")
    print("  CUDA Event objects / iter: 0, 2, "
          f"{2 * config.event_multiplier} (measurement boundary events excluded)")


def get_torch(config: Config) -> tuple[Any, Any, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is not installed") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda is not available; run this benchmark on a CUDA GPU node")
    if config.device >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device {config.device} does not exist; visible device count={torch.cuda.device_count()}"
        )
    torch.cuda.set_device(config.device)
    dtype = getattr(torch, config.dtype)
    device = torch.device("cuda", config.device)
    return torch, dtype, device


def run_warmup(torch: Any, a: Any, b: Any, config: Config) -> None:
    for _ in range(config.warmup_iterations):
        for _ in range(config.microbatches_per_iteration):
            torch.mm(a, b)
    torch.cuda.synchronize(config.device)


def query_pending(pending: list[tuple[Any, Any]]) -> tuple[list[tuple[Any, Any]], int, int, float]:
    """One nonblocking delayed-query pass, matching the observer's behavior."""
    retry: list[tuple[Any, Any]] = []
    calls = 0
    ready = 0
    started = time.perf_counter()
    for start_event, stop_event in pending:
        calls += 1
        if stop_event.query():
            start_event.elapsed_time(stop_event)
            ready += 1
        else:
            retry.append((start_event, stop_event))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return retry, calls, ready, elapsed_ms


def run_repeat(torch: Any, a: Any, b: Any, config: Config, pairs_per_iteration: int) -> RepeatResult:
    distribution = event_pairs_by_microbatch(pairs_per_iteration, config.microbatches_per_iteration)
    pending: list[tuple[Any, Any]] = []
    enqueue_seconds = 0.0
    query_calls = 0
    query_ready = 0
    query_ms = 0.0

    boundary_start = torch.cuda.Event(enable_timing=True)
    boundary_stop = torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    boundary_start.record()

    for iteration in range(config.iterations):
        iteration_enqueue_start = time.perf_counter()

        # The real observer queries events from a previous window without a
        # synchronize. Keep unfinished events for a later pass.
        if pending:
            pending, calls, ready, elapsed_ms = query_pending(pending)
            query_calls += calls
            query_ready += ready
            query_ms += elapsed_ms

        # Rotate the distribution so the extra 20 pairs in the default 500 / 480
        # case do not always land on the same microbatches.
        rotation = iteration % config.microbatches_per_iteration
        for microbatch in range(config.microbatches_per_iteration):
            pair_count = distribution[(microbatch + rotation) % config.microbatches_per_iteration]
            starts = [torch.cuda.Event(enable_timing=True) for _ in range(pair_count)]
            stops = [torch.cuda.Event(enable_timing=True) for _ in range(pair_count)]
            for event in starts:
                event.record()
            torch.mm(a, b)
            for event in stops:
                event.record()
            pending.extend(zip(starts, stops))

        enqueue_seconds += time.perf_counter() - iteration_enqueue_start

    boundary_stop.record()
    boundary_stop.synchronize()
    gpu_ms = boundary_start.elapsed_time(boundary_stop)

    # All events are now ready. Query and calculate elapsed time once, then
    # release references so cudaEventDestroy/Python GC cost is visible.
    pending, calls, ready, elapsed_ms = query_pending(pending)
    query_calls += calls
    query_ready += ready
    query_ms += elapsed_ms
    if pending:
        raise RuntimeError(f"{len(pending)} CUDA events remained incomplete after boundary synchronization")

    cleanup_start = time.perf_counter()
    gc.collect()
    cleanup_ms = (time.perf_counter() - cleanup_start) * 1000.0
    wall_ms = (time.perf_counter() - wall_start) * 1000.0

    return RepeatResult(
        enqueue_ms_per_iteration=enqueue_seconds * 1000.0 / config.iterations,
        gpu_ms_per_iteration=gpu_ms / config.iterations,
        wall_ms_per_iteration=wall_ms / config.iterations,
        query_calls=query_calls,
        query_ready=query_ready,
        query_ms_total=query_ms,
        cleanup_ms_total=cleanup_ms,
    )


def run_case(torch: Any, a: Any, b: Any, config: Config, name: str, pairs: int) -> CaseResult:
    repeats = []
    for repeat in range(config.repeats):
        result = run_repeat(torch, a, b, config, pairs)
        repeats.append(result)
        print(
            f"  {name:<15} repeat {repeat + 1}/{config.repeats}: "
            f"enqueue={result.enqueue_ms_per_iteration:.3f} ms/iter, "
            f"gpu={result.gpu_ms_per_iteration:.3f} ms/iter, "
            f"wall={result.wall_ms_per_iteration:.3f} ms/iter"
        )
    return CaseResult(name, pairs, 2 * pairs, repeats)


def median_metric(case: CaseResult, field: str) -> float:
    return statistics.median(getattr(repeat, field) for repeat in case.repeats)


def percent_change(value: float, baseline: float) -> float:
    if baseline == 0.0:
        return math.inf
    return (value / baseline - 1.0) * 100.0


def summarize(cases: list[CaseResult]) -> dict[str, Any]:
    rotating = next(case for case in cases if case.name == "rotating_1x")
    fields = ("enqueue_ms_per_iteration", "gpu_ms_per_iteration", "wall_ms_per_iteration")
    summary: dict[str, Any] = {}
    print("\nMedian results")
    print("case             pairs/iter  events/iter   enqueue ms    GPU ms     wall ms   GPU vs 1x")
    for case in cases:
        medians = {field: median_metric(case, field) for field in fields}
        slowdown = percent_change(medians["gpu_ms_per_iteration"], median_metric(rotating, "gpu_ms_per_iteration"))
        summary[case.name] = {**medians, "gpu_slowdown_vs_rotating_percent": slowdown}
        print(
            f"{case.name:<16} {case.event_pairs_per_iteration:>10} {case.cuda_events_per_iteration:>12} "
            f"{medians['enqueue_ms_per_iteration']:>12.3f} {medians['gpu_ms_per_iteration']:>10.3f} "
            f"{medians['wall_ms_per_iteration']:>11.3f} {slowdown:>10.2f}%"
        )
    return summary


def write_json(path: Path, config: Config, cases: list[CaseResult], summary: dict[str, Any], torch: Any) -> None:
    payload = {
        "config": asdict(config),
        "environment": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(config.device),
            "device_capability": list(torch.cuda.get_device_capability(config.device)),
        },
        "cases": [
            {
                "name": case.name,
                "event_pairs_per_iteration": case.event_pairs_per_iteration,
                "cuda_events_per_iteration": case.cuda_events_per_iteration,
                "repeats": [asdict(repeat) for repeat in case.repeats],
            }
            for case in cases
        ],
        "summary": summary,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nJSON written to {path}")


def main() -> int:
    args = parse_args()
    try:
        config = make_config(args)
    except ValueError as exc:
        print(f"[configuration error] {exc}", file=sys.stderr)
        return 2

    print_plan(config)
    if args.dry_run:
        return 0

    try:
        torch, dtype, device = get_torch(config)
        print(f"  device                   : {torch.cuda.get_device_name(config.device)}")
        print(f"  workload                 : {config.matrix_size}x{config.matrix_size} torch.mm ({config.dtype})")
        torch.manual_seed(1234)
        a = torch.randn((config.matrix_size, config.matrix_size), device=device, dtype=dtype)
        b = torch.randn((config.matrix_size, config.matrix_size), device=device, dtype=dtype)
        run_warmup(torch, a, b, config)

        cases = [
            run_case(torch, a, b, config, "no_events", 0),
            run_case(torch, a, b, config, "rotating_1x", 1),
            run_case(torch, a, b, config, "amplified_500x", config.event_multiplier),
        ]
        summary = summarize(cases)
        if args.output_json:
            write_json(args.output_json, config, cases, summary, torch)

        slowdown = summary["amplified_500x"]["gpu_slowdown_vs_rotating_percent"]
        if args.max_slowdown_percent is not None and slowdown > args.max_slowdown_percent:
            print(
                f"\n[FAIL] amplified slowdown {slowdown:.2f}% exceeds "
                f"{args.max_slowdown_percent:.2f}%",
                file=sys.stderr,
            )
            return 2
        return 0
    except RuntimeError as exc:
        print(f"[runtime error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
