# 搜集端配置验证（2026-11-12）

2026-11-13 补充：[结合生产 analyzer (25).log 的结论](collector-production-log25-20261113.md)。实测每 rank 每轮只有 7–9 个 Event region，因此当前负载保留 queue=32，不需要按合成 32-region 场景扩大到 64；生产日志实际暴露的是迭代证据跨轮到达，需单独评估分析等待时间。

结论：在本次 25s/iteration、每 rank 每轮约 16 个 region 的模拟条件下，搜集端默认配置够用。`flush=250ms`、`batch=64`、`frame=65536`、agent 队列 `256/64` 无需因万卡规模直接调大。它们分别作用于单 rank/单节点，不能当成整个万卡 job 共用的小队列。

队列满、Event 长时间不就绪或本地 socket 积压时仍可能丢观测数据。测试中进程继续正常运行，没有因 flush 或队列溢出崩溃；这不是对任意资源耗尽、真实 GPU 故障的绝对保证。

## 测试范围

- 继续在 Herdr `w1:pM` 对应的 `NH-DC-NM129-I06-12U-GPU-246` 上运行，不跑模型。
- 已确认 shell、隔离安装启动的 Analyzer/agent 均继承 **soft/hard nofile=65535**。
- 执行实际安装脚本的隔离副本，提取真实 agent 命令行；关闭测试副本的外部通知和 W&B。搜集参数全部保留默认值，仅将 agent stats 间隔从 5000ms 改为 100ms 便于测量。
- 使用真实 Rust node-agent、真实 Python `UnixDatagramSink`、真实 JSON 编解码和 ACK。下游为可控的带去重 ACK 接收器，以直接测 flush 延迟和背压；不用于证明 Analyzer 的检测或窗口超时行为。
- Event 队列测试调用实际 `AsyncEventSampler` 的 claim/finish/query 逻辑，使用 CPU 假 Event 和虚拟 25 秒窗口，在窗口边界查询，不额外轮询。没有测真实 GPU Event 的内存、延迟或训练性能。
- 本次 agent 压力针对一个八 rank 节点；中心端 1,280 TCP 连接/万 rank 承载结果见 [万卡模拟报告](scale-simulation-20261112.md)。没有在同一台机器启动 1,280 个真实 agent 并宣称其等同物理集群。

## 真实搜集链路结果

正式结果采用 `collector-probe-v3-20261112`，所有预期行为检查通过。

| 场景 | 输入与操作 | 结果 |
|---|---|---|
| 小批量 flush | 10 条，每 300ms 一条，不满 64 | 全部收到；最大约 **241ms**，每批 1 条，没有一直等待 batch 满 |
| 八 rank 并发突发 | 8 个独立 Python 进程，每轮每 rank 32 region，20 轮、0.2s/轮，含 rank-0 timing | **5140/5140** 收到，sink/agent 零丢样；最长约 199ms，agent 峰值 **5.25 MiB** |
| frame 边界 | 128 条带接近协议允许上限长度字符串的记录 | 全部收到；64 条超过 64KiB 时自动拆为 32 条/批，最大 frame **43171 bytes**，oversize 丢弃为 0 |
| ACK 超时和恢复 | 接收器停回 ACK **6.2s**，输入 387 条 | 超过 5s ACK timeout 后重连/重试 1 次，最终 **387/387** 收到；普通队列最高 5、priority 最高 3 |
| agent 队列溢出 | 同样停 ACK，压入 **51600** 条 | 普通/priority 队列到 **256/64** 上限；收到 **16384**，明确丢弃 **35216**；恢复后排空，正常退出，agent 峰值 **13.14 MiB** |
| agent 暂停、一轮积压 | 暂停 agent，8 个独立 rank socket 发送 32 region/rank + timing，即 257 条 | **257/257** 保留，恢复后全部到达下游 |
| UDS 内核队列溢出 | 暂停 agent，8 个 rank socket 连发三轮，共 771 条 | 成功入队 **513**，sink 非阻塞丢弃 **258**；恢复后 513 条全部收到，没有阻塞等待接收进程 |

ACK 停顿/agent 队列测试用阻塞 UDS 输入，确保输入进入 agent，以便隔离测试 agent 自身的 batch 队列；这不是生产 sender 设置。并发突发和接收进程暂停测试均用实际非阻塞 sink。

本机 `net.unix.max_dgram_qlen=512`，每个 sender 的 SO_SNDBUF=212992 bytes。部署到其他节点时也应核对本地 datagram 队列配置。FD=65535 并不会增加 UDS 的队列容量；agent 的 `send_queue_capacity=256` 也只能保护已经被 agent 收到的数据。

## Python Event 队列边界

该队列存待查询的 Event sample，每个 sample 含 start/stop Event。采样逻辑每个 region 每窗口最多 claim 一次，因此不是“所有层 × 所有 microbatch”的 Event 总数，也不是万 rank 共用 32 个槽位。

以下每项均运行 10 个虚拟 25s 窗口，最后给仍排队的 Event 留出完成时间；输出总数和丢弃计数全部对账。

| region/rank/window | capacity | Event 就绪延迟 | timeout | exported / attempted | 队列满丢弃 | Event 超时丢弃 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 0s | 30s | 160/160 | 0 | 0 |
| 32 | 32 | 0s | 30s | 320/320 | 0 | 0 |
| 40 | 32 | 0s | 30s | 320/400 | 80 | 0 |
| 16 | 32 | 35s | 30s | 160/160 | 0 | 0 |
| 32 | 32 | 35s | 30s | 160/320 | 160 | 0 |
| 32 | 64 | 35s | 30s | 320/320 | 0 | 0 |
| 16 | 32 | 60s | 30s | 32/160 | 0 | 128 |
| 16 | 64 | 60s | 90s | 160/160 | 0 | 0 |

timeout 仅在窗口边界查询时 Event 仍未 ready 才判断，所以 35s 就绪的 Event 可能在第 50s 查询成功，而不是无条件在第 30s 删除。60s 延迟例子会在第 50s 仍未 ready 时触发 30s timeout。单独把 capacity 加大不能解决这种 timeout。

## 配置判断

| 配置 | 当前值 | 判断 |
|---|---:|---|
| `MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS` | 1 | 保留；每轮采样 |
| `MCORE_STRAGGLER_QUEUE_CAPACITY` | 32 / rank | 16 region 时能容纳两轮 pending，正常足够；若准备覆盖 32 region 且 Event 跨轮未 ready，可改 64 留一轮余量 |
| `MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS` | 30 | 正常就绪场景保留；若实际出现长时间 Event 延迟，应结合 timeout 计数评估，不能只加 queue |
| `STRAGGLER_BATCH_SIZE` | 64 | 保留；满批和 partial flush 均验证正常 |
| `STRAGGLER_FLUSH_MS` | 250 | 保留；不满批也会定期发出，通常会增加 0–250ms 搜集延迟，受进程调度影响 |
| `STRAGGLER_MAX_FRAME_BYTES` | 65536 | 保留；会自动拆批，无需为 64 条长记录直接调大 |
| `STRAGGLER_SEND_QUEUE_CAPACITY` | 256 batch / node | 正常节点流量有余量；不能保证任意长断连不丢样 |
| `STRAGGLER_PRIORITY_QUEUE_CAPACITY` | 64 batch / node | 普通队列与 iteration timing 分开，保留；两者都满时仍会丢样 |
| `STRAGGLER_ACK_TIMEOUT_MS` | 5000 | 本次超时重连、同序列重试和恢复正常 |

不需要整体放大搜集参数。若希望为“32 个 region + 一轮 Event 延迟”保留空间，可在 source 前设置：

```bash
export MCORE_STRAGGLER_QUEUE_CAPACITY=64
```

安装脚本默认 `MCORE_STRAGGLER_STATS_EVERY_WINDOWS=0`，训练 rank 的搜集丢样计数不会周期打印。短期验证可启用例如：

```bash
export MCORE_STRAGGLER_STATS_EVERY_WINDOWS=10
```

25s/iteration 时约每 250s 输出一次各 rank 的统计，检查 per-region `dropped_queue_full`、`dropped_event_timeout`、`dropped_sink`。agent 的 5s stats 则检查 `records_dropped_queue_full`、`records_dropped_oversize`、队列深度和重试计数。只看 Analyzer/agent 计数无法发现从未成功进入 UDS 的样本；需要同时看 sender 的 `dropped_sink`。

本次没有修改生产参数或代码。保留默认搜集参数时，结论是“正常负载够用、短暂背压可恢复、极端溢出主动丢样”，不是无损日志系统。

## 复跑与证据

```bash
python3 scripts/benchmark/collector_probe.py --output logs/collector-probe-new
```

- [正式完整结果](../logs/collector-probe-v3-20261112/report.json)
- [实际生效参数及 FD limits](../logs/collector-probe-v3-20261112/effective-config.json)
- 各子目录有 agent stats 日志和 case report，可核对队列上限、ACK 和丢弃计数。
- [模拟器](../scripts/benchmark/collector_probe.py)

另外运行现有 sampler/sink 单元测试，9+2 项全部通过。早期 `v2` 的暂停测试用一个 sender socket 代替八个 rank socket，先碰到单 sender 发送缓冲上限；正式 `v3` 已按八个独立 socket 校正，未将那个结果作为生产风险结论。
