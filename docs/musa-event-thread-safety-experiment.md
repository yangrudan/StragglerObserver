# MUSA `Event.query()` 后台线程安全性验证实验

## 背景

`AsyncEventSampler` 的核心假设是：

> `Event` 在训练线程（主线程）上 `record()`，在后续 window 由后台
> Python 线程调用 `query()` 和 `elapsed_time()`，且 **`query()` 不
> 触发设备/stream 同步**。

CUDA 的 `cudaEventQuery` 文档明确保证非阻塞。MUSA 目前没有对应的
文档保证，需要在真实 X1W 设备上验证。

## 运行方式

```bash
# 在 X1W 节点上，只需要 torch_musa 可用，无需安装 Megatron
python docs/musa_event_thread_safety.py

# 只运行某一个实验
python docs/musa_event_thread_safety.py --test 2

# 如果实验 2 报告 GPU 过快完成，增大矩阵乘强度
python docs/musa_event_thread_safety.py --matmul-iters 40
```

## 四个实验

### 实验 1：基础跨线程调用不崩溃

- 主线程 `record()` 两个 Event，后台线程 `query()` + `elapsed_time()`
- **通过条件**：无异常，`elapsed_ms > 0`
- **失败含义**：MUSA 不允许跨线程调用 Event API，整个系统无法使用

### 实验 2：`query()` 非阻塞性验证 ← **最关键**

- 在 GPU 上排队一个耗时 ~N 秒的大矩阵乘操作，GPU 还没完成时立刻从
  后台线程调用 `query()`
- **通过条件**：`query()` 调用耗时 `< 5ms`（GPU 工作还没完成，所以
  `query()` 应立刻返回 `False`）
- **失败含义**：`query()` 内部有隐式同步，后台线程会等 GPU 完成才
  返回。在万卡训练中，后台线程会周期性地阻塞，干扰 Python GIL 调度，
  进而影响训练主线程。**此实验失败意味着需要重新设计延迟查询方案。**

### 实验 3：多线程并发 `query()` 无数据竞争

- GPU 完成后，8 个线程同时对同一个 Event 调用 `query()` + `elapsed_time()`
- **通过条件**：无 crash，各线程得到的 `elapsed_ms` 偏差 `< 1ms`
- **失败含义**：MUSA Event 对象有线程不安全的内部状态

### 实验 4：复现 `AsyncEventSampler` 真实使用模式

- 100 个模拟训练 step：主线程持续 `record()`，后台线程延迟一个 window
  再 `query()`，fail-open 丢弃队满的样本
- **通过条件**：成功采样 `> 80/100` 条，无异常，`elapsed_ms` 均为正值
- **失败含义**：真实使用模式下存在未知问题

## 通过/失败汇总表

| 实验 | 通过条件 | 失败含义 |
|------|----------|----------|
| 实验 1 | 无异常，`elapsed_ms > 0` | Event 跨线程基础调用不可用 |
| **实验 2** | **`wall_ms < 5ms`** | **隐式同步，整个设计无效** |
| 实验 3 | 8 线程无 crash，spread `< 1ms` | Event 对象有线程不安全状态 |
| 实验 4 | `> 80/100` 成功，无异常 | 真实模式下存在未知问题 |

## 如果实验 2 失败

说明 MUSA `Event.query()` 不是真正的非阻塞查询。可选的替代方案：

1. **降级到 wall-clock 计时**：在 Python 层用 `time.perf_counter()` 代替
   GPU Event，精度略低但无同步风险（需要对通信时间做额外过滤）

2. **用 stream callback**：在 stop Event 对应的 stream 上注册一个
   completion callback，callback 把结果写入共享队列，后台线程只消费
   队列，永远不调用 `query()`

3. **改用 CUPTI / MUSA 自带的 profiling 接口**：代价是更重的基础设施

## 预期在 A100 上的参考结果

（供对比，不代表 MUSA 行为）

```
实验 1: [PASS] done_at_iter=3, elapsed_ms=0.312ms
实验 2: [PASS] query()=False, wall_ms=0.021ms (< 5ms 阈值，无隐式同步)
实验 3: [PASS] 8 线程并发，mean=0.312ms，spread=0.0003ms
实验 4: [PASS] 100/100 条成功，mean=0.301ms，无异常
```
