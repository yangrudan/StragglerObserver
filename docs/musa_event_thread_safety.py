"""MUSA Event.query() 后台线程安全性验证实验。

背景
----
AsyncEventSampler 的核心不变量：
  - Event 在训练线程（主线程）上 record()
  - 在后续 window 由后台 Python 线程调用 query() 和 elapsed_time()
  - query() 不得触发设备/stream 同步

如果以上任意一点在 MUSA 上不成立，整个延迟查询架构就会失效（可能
导致后台线程阻塞进而影响训练调度，或产生崩溃）。

本脚本包含四个独立实验，可单独运行也可全部运行。

运行方式
--------
# 全部实验（推荐）：
python docs/musa_event_thread_safety.py

# 只跑某一个实验：
python docs/musa_event_thread_safety.py --test 2

# 调整耗时 kernel 强度（实验 2/4 用，默认 20 轮矩阵乘）：
python docs/musa_event_thread_safety.py --matmul-iters 30

通过标准
--------
实验 1  无异常，elapsed_ms > 0
实验 2  query() 调用耗时 < 5ms  ← 最关键
实验 3  8 线程并发无 crash，elapsed_ms 各线程偏差 < 1ms
实验 4  100 step 中成功采样 > 80 条，无异常

如果实验 2 失败（wall_ms >= 5ms），说明 MUSA Event.query() 存在隐式
同步，AsyncEventSampler 的后台线程会阻塞训练调度，需要重新评估方案。
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from typing import Any


# ---------------------------------------------------------------------------
# 设备初始化
# ---------------------------------------------------------------------------

def _get_musa() -> Any:
    """返回 torch.musa 模块，未找到时退出。"""
    try:
        import torch
    except ImportError:
        sys.exit("[FATAL] torch 未安装")

    if not hasattr(torch, "musa"):
        try:
            import torch_musa  # noqa: F401
        except ImportError:
            pass

    musa = getattr(torch, "musa", None)
    if musa is None or not musa.is_available():
        sys.exit("[FATAL] torch.musa 不可用，请在 X1W 节点上运行本脚本")
    return musa


def _make_event(musa: Any, *, enable_timing: bool = True) -> Any:
    return musa.Event(enable_timing=enable_timing)


# ---------------------------------------------------------------------------
# 实验 1：基础跨线程调用不崩溃
# ---------------------------------------------------------------------------

def test_basic_cross_thread_query(musa: Any) -> None:
    """Event 在主线程 record，后台线程 query + elapsed_time，应正常完成。

    验证点：
    - 跨线程调用 query() 不抛异常、不崩溃
    - query() 最终返回 True
    - elapsed_time() 在后台线程调用返回正值
    """
    import torch

    e_start = _make_event(musa)
    e_stop  = _make_event(musa)

    e_start.record()
    # 小规模矩阵乘，确保 event 已入队
    _ = torch.ones(1024, 1024, device="musa") @ torch.ones(1024, 1024, device="musa")
    e_stop.record()

    result: dict[str, Any] = {}
    error:  dict[str, str] = {}

    def _bg() -> None:
        try:
            for i in range(2000):
                if e_stop.query():
                    result["done_at_iter"] = i
                    result["elapsed_ms"]   = e_start.elapsed_time(e_stop)
                    return
                time.sleep(0.005)
            error["msg"] = "query() 在 10s 内从未返回 True"
        except Exception as exc:
            error["msg"] = repr(exc)

    t = threading.Thread(target=_bg, name="straggler-test-1")
    t.start()
    t.join(timeout=15)

    if t.is_alive():
        _fail("实验 1", "后台线程超时（15s），可能死锁")
    if "msg" in error:
        _fail("实验 1", error["msg"])
    if not result:
        _fail("实验 1", "后台线程未写入结果")

    elapsed_ms = result["elapsed_ms"]
    if elapsed_ms <= 0:
        _fail("实验 1", f"elapsed_ms={elapsed_ms:.4f} 不为正数")

    _pass("实验 1",
          f"done_at_iter={result['done_at_iter']}, elapsed_ms={elapsed_ms:.3f}ms")


# ---------------------------------------------------------------------------
# 实验 2：query() 非阻塞性验证（最重要）
# ---------------------------------------------------------------------------

def test_query_is_nonblocking(musa: Any, matmul_iters: int) -> None:
    """在 GPU 排队耗时操作后，立刻从后台线程调用 query()。

    query() 必须在 5ms 内返回，而不是等待 GPU 完成。

    如果 query() 花费接近 GPU 实际计算时间（数百 ms 至数秒），
    说明存在隐式同步，整个延迟查询设计无效。
    """
    import torch

    e = _make_event(musa, enable_timing=False)

    # 排队耗时操作：大矩阵连续乘
    # 不调用 synchronize()，GPU 异步执行
    SIZE = 8192
    a = torch.ones(SIZE, SIZE, device="musa")
    b = torch.ones(SIZE, SIZE, device="musa")
    t_enqueue_start = time.perf_counter()
    for _ in range(matmul_iters):
        a = a @ b
    e.record()  # 记录在耗时操作之后，GPU 此时很可能还未完成
    t_enqueue_end = time.perf_counter()

    enqueue_wall_ms = (t_enqueue_end - t_enqueue_start) * 1000
    print(f"  入队耗时（CPU 侧）: {enqueue_wall_ms:.1f}ms，"
          f"matmul_iters={matmul_iters}，SIZE={SIZE}x{SIZE}")
    print(f"  （如果 GPU 计算时间 < 1s，请增大 --matmul-iters）")

    query_result: dict[str, Any] = {}
    error:        dict[str, str] = {}

    def _bg() -> None:
        try:
            t0 = time.perf_counter()
            done = e.query()
            t1 = time.perf_counter()
            query_result["done"]    = done
            query_result["wall_ms"] = (t1 - t0) * 1000
        except Exception as exc:
            error["msg"] = repr(exc)

    t = threading.Thread(target=_bg, name="straggler-test-2")
    t.start()
    t.join(timeout=10)

    if t.is_alive():
        _fail("实验 2", "后台线程超时（10s），query() 可能死锁")
    if "msg" in error:
        _fail("实验 2", f"query() 抛出异常: {error['msg']}")

    wall_ms = query_result.get("wall_ms", 99999)
    done    = query_result.get("done", None)

    # 核心判断
    if wall_ms >= 5.0:
        _fail("实验 2",
              f"query() 耗时 {wall_ms:.1f}ms >= 5ms 阈值\n"
              f"  *** 存在隐式同步！后台线程会阻塞训练调度。***\n"
              f"  query() 返回值: {done}\n"
              f"  AsyncEventSampler 的延迟查询设计在 MUSA 上不可用，需重新评估。")

    _pass("实验 2",
          f"query()={done}, wall_ms={wall_ms:.3f}ms (< 5ms 阈值，无隐式同步)")


# ---------------------------------------------------------------------------
# 实验 3：多线程并发 query 无数据竞争
# ---------------------------------------------------------------------------

def test_concurrent_query_no_race(musa: Any) -> None:
    """8 个后台线程并发对同一 Event 调用 query() + elapsed_time()。

    验证点：
    - 不 crash、不抛异常
    - 所有线程得到的 elapsed_ms 一致（偏差 < 1ms）
    """
    import torch

    e_start = _make_event(musa)
    e_stop  = _make_event(musa)

    e_start.record()
    _ = torch.ones(2048, 2048, device="musa") @ torch.ones(2048, 2048, device="musa")
    e_stop.record()

    # 先用 synchronize 等 GPU 完成，排除"GPU 未完成"对结果的干扰
    # （本实验只测并发安全性，不测非阻塞性）
    musa.synchronize()

    results: list[float] = []
    errors:  list[str]   = []
    lock = threading.Lock()

    def _worker(idx: int) -> None:
        try:
            for _ in range(200):
                if e_stop.query():
                    ms = e_start.elapsed_time(e_stop)
                    with lock:
                        results.append(ms)
                    return
                time.sleep(0.001)
            with lock:
                errors.append(f"线程 {idx}: query() 超时")
        except Exception as exc:
            with lock:
                errors.append(f"线程 {idx}: {exc!r}")

    threads = [threading.Thread(target=_worker, args=(i,), name=f"straggler-test-3-{i}")
               for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    if errors:
        _fail("实验 3", "并发 query() 出现错误:\n  " + "\n  ".join(errors))
    if len(results) != 8:
        _fail("实验 3", f"只有 {len(results)}/8 个线程成功获取结果")

    spread = max(results) - min(results)
    mean   = sum(results) / len(results)
    if spread >= 1.0:
        _fail("实验 3",
              f"各线程 elapsed_ms 偏差过大: spread={spread:.3f}ms\n"
              f"  values={[f'{v:.3f}' for v in results]}")

    _pass("实验 3",
          f"8 线程并发，mean={mean:.3f}ms，spread={spread:.4f}ms (< 1ms 阈值)")


# ---------------------------------------------------------------------------
# 实验 4：复现 AsyncEventSampler 真实使用模式
# ---------------------------------------------------------------------------

def test_realistic_sampler_pattern(musa: Any, matmul_iters: int) -> None:
    """模拟 100 个训练 step 的完整采样流程。

    - 主线程：每 step 记录 (start, stop) event pair，做一些 GPU 工作
    - 后台线程：延迟一个 step 才 query 上一个 step 的 stop event
    这是 AsyncEventSampler._query_previous_windows() 的精确使用模式。

    验证点：
    - 100 step 中成功采样 > 80 条（允许少量 fail-open 丢弃）
    - 无异常，elapsed_ms 均为正值
    """
    import torch

    SIZE = 512
    pending: queue.Queue[tuple[Any, Any, int] | None] = queue.Queue(maxsize=32)
    elapsed_times: list[float] = []
    errors: list[str] = []

    def _training() -> None:
        for step in range(100):
            e_start = _make_event(musa)
            e_stop  = _make_event(musa)
            e_start.record()
            _ = (torch.ones(SIZE, SIZE, device="musa") @
                 torch.ones(SIZE, SIZE, device="musa"))
            e_stop.record()
            try:
                pending.put_nowait((e_start, e_stop, step))
            except queue.Full:
                pass  # fail-open：队满丢弃，与生产行为一致
            time.sleep(0.002)  # 模拟 ~2ms step 间隔
        pending.put(None)  # sentinel

    def _exporter() -> None:
        retry: list[tuple[Any, Any, int]] = []
        while True:
            # 处理 retry 队列
            still_pending: list[tuple[Any, Any, int]] = []
            for (e_start, e_stop, step) in retry:
                try:
                    if e_stop.query():
                        ms = e_start.elapsed_time(e_stop)
                        elapsed_times.append(ms)
                    else:
                        still_pending.append((e_start, e_stop, step))
                except Exception as exc:
                    errors.append(f"step={step} retry: {exc!r}")
            retry = still_pending

            # 从训练线程取新 pending
            try:
                item = pending.get(timeout=1.0)
            except queue.Empty:
                continue

            if item is None:
                # 训练结束，清空剩余 retry（最多等 5s）
                deadline = time.monotonic() + 5.0
                for (e_start, e_stop, step) in retry:
                    for _ in range(100):
                        if time.monotonic() > deadline:
                            break
                        try:
                            if e_stop.query():
                                elapsed_times.append(e_start.elapsed_time(e_stop))
                                break
                        except Exception as exc:
                            errors.append(f"step={step} final: {exc!r}")
                            break
                        time.sleep(0.01)
                return

            retry.append(item)

    t_train = threading.Thread(target=_training,  name="straggler-test-4-train")
    t_exp   = threading.Thread(target=_exporter,  name="straggler-test-4-export")
    t_exp.start()
    t_train.start()
    t_train.join(timeout=30)
    t_exp.join(timeout=15)

    if errors:
        _fail("实验 4", f"采样过程出现异常 (前 5 条):\n  " + "\n  ".join(errors[:5]))

    count = len(elapsed_times)
    if count < 80:
        _fail("实验 4", f"成功采样 {count}/100 条，低于 80 条阈值")
    if any(ms <= 0 for ms in elapsed_times):
        bad = [ms for ms in elapsed_times if ms <= 0]
        _fail("实验 4", f"有 {len(bad)} 条 elapsed_ms <= 0: {bad[:5]}")

    mean = sum(elapsed_times) / count
    _pass("实验 4",
          f"{count}/100 条成功，mean={mean:.3f}ms，无异常")


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

_PASSED: list[str] = []
_FAILED: list[str] = []


def _pass(name: str, detail: str) -> None:
    msg = f"[PASS] {name}: {detail}"
    print(msg)
    _PASSED.append(name)


def _fail(name: str, detail: str) -> None:
    msg = f"[FAIL] {name}:\n  {detail}"
    print(msg, file=sys.stderr)
    _FAILED.append(name)
    # 不 raise，让后续实验继续运行；最后统一汇报


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="MUSA Event.query() 后台线程安全性验证")
    parser.add_argument("--test", type=int, choices=[1, 2, 3, 4],
                        help="只运行指定编号的实验（默认全部运行）")
    parser.add_argument("--matmul-iters", type=int, default=20,
                        help="实验 2/4 中大矩阵乘的循环次数，"
                             "调大可增加 GPU 耗时（默认 20）")
    args = parser.parse_args()

    musa = _get_musa()
    device_name = musa.get_device_name(0) if hasattr(musa, "get_device_name") else "unknown"
    device_count = musa.device_count() if hasattr(musa, "device_count") else 0
    print(f"设备: {device_name}  device_count={device_count}")
    print("-" * 60)

    run_all = args.test is None
    iters   = args.matmul_iters

    if run_all or args.test == 1:
        print("\n=== 实验 1：基础跨线程调用不崩溃 ===")
        test_basic_cross_thread_query(musa)

    if run_all or args.test == 2:
        print("\n=== 实验 2：query() 非阻塞性验证（最重要）===")
        test_query_is_nonblocking(musa, iters)

    if run_all or args.test == 3:
        print("\n=== 实验 3：多线程并发 query 无数据竞争 ===")
        test_concurrent_query_no_race(musa)

    if run_all or args.test == 4:
        print("\n=== 实验 4：复现 AsyncEventSampler 真实使用模式 ===")
        test_realistic_sampler_pattern(musa, iters)

    # 汇总
    print("\n" + "=" * 60)
    print(f"结果: {len(_PASSED)} 通过 / {len(_FAILED)} 失败")
    if _FAILED:
        print(f"失败项: {', '.join(_FAILED)}")
        if "实验 2" in _FAILED:
            print("\n>>> 实验 2 失败意味着 MUSA Event.query() 存在隐式同步。")
            print(">>> AsyncEventSampler 的后台线程架构在 MUSA 上不可用，")
            print(">>> 需要重新评估方案（例如改为 polling thread 仅在 stream idle 时采样）。")
        sys.exit(1)
    else:
        print("所有实验通过，AsyncEventSampler 的后台线程架构在 MUSA 上可用。")


if __name__ == "__main__":
    main()
