# 万卡 CPU 模拟验证（2026-11-12）

当前安装配置的接收、ACK、队列和 cohort 容量可以承载本次模拟负载，但不能直接按远端默认环境上线：必须先提高文件描述符限制；建议常规运行关闭 raw debug。候选池在正常微小波动下也发生大量截断，需要与真正的采样丢失区分。

本次仅新增模拟器和本报告，没有修改生产安装脚本或 Rust/Python 观测逻辑。

## 环境与方法

- 通过 Herdr `w1:pM`，在 `NH-DC-NM129-I06-12U-GPU-246` 上运行；远端目录 `/home/yang/data2/a100-megatron/straggler-observer`，对应本机挂载的项目。
- 主机可见 128 个 CPU，Python 3.10.16；本次测试没有施加专用 CPU/内存配额。不能据此保证任意受限容器的性能。
- 当前仓库 revision `b4c9fc7`；复用 `rust/target/release` 的二进制，各次 `effective-config.json` 保存二进制及安装脚本 SHA-256、实际命令行。二进制构建时间晚于本次使用的 Rust 源文件修改时间。
- 10,240 个逻辑 rank，8 rank/节点，1,280 条独立 TCP 连接；TP=1、PP=32、EP=8、CP=1，每个 `(PP, EP)` 比较组 40 rank。若实际使用 PP=31，需另选可整除的 world size，例如 9,920；本报告没有测试 PP=31。
- 每 rank 每 iteration 每 region 发送一条合法协议记录，模拟一次采样；使用 128 个 microbatch 的投影参数和固定采样上下文。16 region 用现有 hook 名称（包括条件启用的传输 hook），32 region 再加 16 个容量占位 region，属于保守压力场景，不代表模型实际总会启用所有 hook。
- 采用真实 JSON 帧、64 条 batch、65536 字节 frame 上限、agent instance/sequence、逐 batch ACK 和失败重连。全部连接完成 ACK 握手后才开始计量。握手中的 schema-0 记录被分析器过滤，不计入 metric 总数。
- 真正 source 安装脚本的隔离副本，使用独立 venv、JOB_ID、socket、端口、PID 文件和日志目录。仅在测试副本关闭钉钉，关闭 W&B，避免向真实服务发送模拟告警。PP/EP 启动 seed 保持默认 1，由 metric 中的运行时拓扑自动扩容到 32/8。
- 万卡 TCP 测试用协议发生器替代 1,280 个 Rust agent 进程。另用 8 个独立 Python 进程、实际 `UnixDatagramSink` 和实际 Rust node-agent 验证单节点链路。

## 实测结果

下表三组 TCP 测试均为所有预期记录收到 ACK 且与 Analyzer 的 `records_processed` 完全一致，无无效帧、序列缺口、迟到记录、cohort 样本不足或 history/pending 容量淘汰。

| 场景 | 每 rank region / 发送间隔 | 记录数 | Analyzer 峰值 RSS | CPU 峰值（1 秒采样） | 每 batch ACK p99 / 最大 | 一轮上报完成最慢 | Analyzer 日志 |
|---|---|---:|---:|---:|---:|---:|---:|
| 正常节拍、默认 auto | 16 / 25s，3 轮 | 491,523 | 最终 stats 614.4 MiB | 1.47 核 | 0.542s / 0.543s | 0.879s | 0.179 MiB |
| 加速压力、默认 auto | 32 / 5s，20 轮 | 6,553,620 | 2,423.8 MiB | 2.35 核 | 1.878s / 2.149s | 4.080s | 1,995.4 MiB |
| 同负载、debug=0 | 32 / 5s，20 轮 | 6,553,620 | 2,154.3 MiB | 2.25 核 | 0.950s / 1.119s | 2.076s | 0.583 MiB |

加速场景为正常场景平均记录速率的 10 倍：65,536.2 条/s，序列化业务帧约 40 MB/s，不含 TCP/IP 开销。所有节点在每轮边界集中发送，仍能在下一轮开始前完成。ACK 仅表示接收/插入状态完成；cohort 统计和迭代相关分析还会经过 ticker/correlation wait，表中耗时不是完整告警延迟。

正常场景资源采样在最后一轮 ACK 后结束，因此以最终 Analyzer stats 的 614.4 MiB 补充采样峰值；两组加速场景均包含发送结束后 7 秒资源采样。CPU 均值受启动和等待间隔影响，评估容器配置应参考峰值并留余量。

单节点 8 个真实 sink 进程同步发送：2,580/2,580 条到达 Analyzer，sink、agent 队列均零丢样；agent 峰值 5.20 MiB，sink 发送耗时 p50=11.76 μs、p99=60.92 μs。此数值只包括非阻塞 socket 发送，不包括 JSON 生成、GPU Event、hook 和模型训练开销。

## 默认环境的 FD 限制会阻止万卡连接

远端 shell 的 `RLIMIT_NOFILE` 为 soft=1024、hard=524288。上述成功容量测试将发生器及服务的 soft limit 提高到 8192；这是通过测试的必要前提之一，安装脚本本身没有处理这个条件。

单独把服务限制恢复为 1024 后，Analyzer FD 数达到 1024，只能维持 **1,013 条有效握手连接**，1,280 个节点无法全部就绪，20 秒启动期限后测试失败。此时应用层 `connections_rejected=0`：没有达到配置的 4096 连接 semaphore，而是先耗尽操作系统 FD。

部署前在启动 Analyzer 的 shell 中设置并核对：

```bash
ulimit -n 8192
ulimit -n
```

K8S 还需确保容器 hard limit 允许该值。仅增加 `STRAGGLER_MAX_TCP_CONNECTIONS` 无法解决 FD 不足。

## 默认 auto 的成本与检测结果

加速场景前 10 轮正常，iteration 10–15 模拟持续变慢，16–19 恢复。仅向逻辑 global rank 2 的四个 compute/forward region 注入 6 倍耗时；rank 0 wall time 从 25,000ms 改为 50,000ms。发送节拍加速到 5 秒，metric 内的预期 iteration 仍为 25 秒，不能把加速测试的时间直接视为生产告警时延。

- iteration 12 出现 rank 2 的 `straggler_device_compute_degradation`；iteration 14、15 输出 `straggler_iteration_slowdown`，rank 2 为高置信候选。符合连续 5 个慢 iteration 才打开通知门控的配置。
- debug=auto 与 debug=0 均输出 4 条 iteration diagnostic、2 条 iteration slowdown 和 1 条 device compute degradation；关闭 raw debug 没有关闭检测。
- auto 在 iteration 10 启动，iteration 18 连续恢复 3 次后停止，输出 2,700,247 条 raw metric。持续变慢时不会仅按 deprecated `post-alert-iterations=3` 自动停写；这个测试的日志已经达到约 1.95 GiB，生产长时间变慢可能持续增长。
- 默认 64 MiB pre-trigger ring 只重放 78,799 条记录，约为本场景一轮 327,681 条的 24%。ring eviction 是预触发原始记录留存不足，不代表 Analyzer 没有分析那些记录；本次所有 metric 都已处理。
- 两组加速测试的严格容量检查均标记为未通过，唯一问题是 `iteration_candidates_evicted_capacity`：auto=1,965,976，off=1,910,552。接收完整性检查通过，不能把这些计数解释为 transport 丢样。

检查 `IterationGate::observe_candidate` 可以看到，它排除的是 `ratio <= 1.0 && !self_bad`，不是所有低于 1.30 或未达到 robust-z 阈值的记录。略高于 cohort 中位数的正常波动也进入 256 容量的候选池；32 region 压力场景中的容量占位 region 也会贡献这类弱候选。确认信号优先排序，本次 rank 2 保留下来，但这不能保证大面积故障的全部证据都能留下。直接调大候选池会增加内存/排序工作，不应仅凭截断计数就盲目增加。

## 参数判断与建议

| 项目 | 当前实际值 | 本次判断 |
|---|---|---|
| 最大连接 / ingest queue | 4096 / 4096 | 在 FD 足够时，1,280 节点有余量；加速 auto 的 5 秒 stats 采样最大 queue depth 为 1280，最终为 0 |
| batch / frame | 64 / 65536 bytes | 本次最长 frame 没有超限，所有 batch 均 ACK |
| agent 普通 / priority queue | 256 / 64 batch | 单节点测试零队列丢样；未测试真实网络长时间断连 |
| window / ACK timeout | 5000 / 5000ms | 本地通过；auto 的一轮全量上报已到 4.08s，仍需在真实网络上检查 jitter 和迟到计数 |
| runtime cohort | expected=min=40 | 正确从运行时 TP/PP/EP/CP 推导，未误用启动 seed 的 10240 |
| pending / tombstone / rank history 上限 | 131072 / 983040 / 327680 | 本次未淘汰；32 region、单 context 已用满 327680 条 history，不代表多 VP/call/transfer-size context 还有同等余量 |
| iteration overrun | **实际 0.80** | 前置 `source_kimi_k2_straggler.sh` 先赋值 0.80，安装脚本后面的默认 0.2 不生效；25s baseline 的门槛实际是 45s |
| required slow iterations | 5 | 测试符合；若要对 20% slowdown 门控，需 source 前显式设置 ratio=0.2 |
| raw debug | 默认 auto | 常规万卡建议设 0；临时采证再开启，并规划磁盘留存 |
| candidate capacity | 256 | 有大量正常弱候选截断，需改进过滤/统计语义或补充大范围异常测试后再定 |

建议首先采用以下启动前配置；保留已有其他检测和队列参数：

```bash
ulimit -n 8192
export STRAGGLER_DEBUG_RECORDS=0
# 只有确实希望 25s -> 30s 就算慢时才设置；否则保留现有 0.80：
# export MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO=0.2
source scripts/release/kimi_k2/install-straggler-observer.sh
```

最后一行适用于已经有 `rust/straggler-analyzer` 等文件的 release 布局；源码树需先打包/准备 release，不能直接拿源码树根目录替代 release 的二进制布局。

以本次短时间、同机模拟的峰值为依据，建议给 Analyzer 起步预留 **4 vCPU、8 GiB 内存**，并确保 FD≥8192。这个资源建议包含余量，尚未在该配额下实测，不是长时间多 context 内存上限的证明。跨节点网络、断连重放、真实 GPU hook/Event、钉钉绘图/HTTP 和真实 PP/EP 等待传播准确性均不在本次通过范围内。

## 复跑与证据

模拟器：`scripts/benchmark/scale_observer.py`。它会运行隔离安装副本并保留证据目录，只清理自己启动的服务；临时 release/venv 路径也写在 `config.json`，不会修改训练 Python 环境。默认将 soft FD limit 提高到至少 8192，`--service-nofile 1024` 可以复现原环境限制。

```bash
# 正常节拍
python3 scripts/benchmark/scale_observer.py \
  --interval 25 --warmup 3 --slow 0 --recovery 0

# 容量、异常、恢复，默认保留安装脚本的 auto
python3 scripts/benchmark/scale_observer.py --regions 32 --interval 5

# 同负载关闭 raw debug
python3 scripts/benchmark/scale_observer.py --regions 32 --interval 5 --debug-records 0

# 8 个真实进程向实际 node-agent 发送
python3 scripts/benchmark/scale_observer.py --transport uds --world-size 8 \
  --pp 1 --ep 1 --interval 1 --warmup 20 --slow 0 --recovery 0

# 复现 FD 不足（预期失败）
python3 scripts/benchmark/scale_observer.py --service-nofile 1024 \
  --startup-timeout 20 --warmup 1 --slow 0 --recovery 0
```

本次正式结果：

- [正常节拍 report](../logs/scale-10k-nominal-v3-20261112/report.json)
- [auto 加速 report](../logs/scale-10k-stress-auto-20261112/report.json)、[捕获生命周期及确认告警](../logs/scale-10k-stress-auto-20261112/extra-evidence.json)
- [debug=0 加速 report](../logs/scale-10k-stress-off-20261112/report.json)
- [8 进程 UDS report](../logs/scale-uds-8senders-20261112/report.json)
- [FD=1024 启动失败](../logs/scale-10k-nofile1024-20261112/failure.json)
- [主机信息](../logs/scale-host-20261112.json)

每个目录还包含安装日志、实际参数、资源时间序列、Analyzer/agent 日志及发生器统计。早期不含 ACK 预握手/完整重连的发生器启动调试（nominal、nominal-v2）没有计入正式成功结果。加速场景因候选截断主动以非零状态退出，完整指标仍保存在 report 中。
