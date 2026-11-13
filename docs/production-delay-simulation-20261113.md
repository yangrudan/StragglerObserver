# 生产 region 与跨轮到达的实际模拟测试

2026-11-13 已在 Herdr `w1:pM`、主机 `NH-DC-NM129-I06-12U-GPU-246` 完成真实 Rust Analyzer 对照测试。

结论：**搜集侧 queue=32、batch=64、flush=250ms、frame=65536、agent queue=256/64 可以保留；单纯拉大搜集缓存解决不了跨轮记录错过分析窗口的问题。** 当前 32-rank 场景将 correlation wait 从 5s 调到 15s 有效；万 rank 的 35s/40s 仅覆盖本次 25s 延迟，50s 延迟需要本次验证通过的 60s/65s 组合。

本次没有修改生产安装脚本或训练代码，没有启动模型、GPU 压力或向外部服务发送通知。

## 测试方式与范围

- 从 `analyzer (25).log` 的正常 window 20 提取 32 rank 的 240 条 Event 原型，去掉原 job/hostname/IP/timestamp 后保存 fixture。保留实际 region、elapsed、work_units、provider、VP/call 等字段，以固定上下文构造模拟。
- region 分布采用生产实测的 PP0/中间 PP 每 rank 7 条、最后 PP 每 rank 9 条，另有全局 rank 0 的 wall time。TP=CP=1、EP=8。
- 对照组运行独立真实 Analyzer，各组接收相同的记录和发送时序；使用独立 JOB_ID、端口、socket、PID、日志、venv。由真实安装脚本的隔离副本启动，实际命令和二进制 SHA-256 保存在 `effective-config.json`。
- 所有组关闭 raw debug、钉钉和 W&B，保留传播分析。这里的“默认组”是等待参数默认值，不表示开启了生产默认的 auto raw debug。
- 每个模拟节点建立一条真实 TCP 连接，采用真实 JSON frame、64 条 batch、64KiB 上限、sequence、ACK 和重连。所有连接完成 ACK 握手后开始计量。握手 schema-0 记录不计入 metric 数量。
- 发生器把 Event 发送统一延后 250ms，保守模拟 partial flush。此测试没有启动 1,280 个真实 node-agent 或模拟真实 GPU Event；真实 sink/agent 的 flush、拆批和队列边界已在[搜集端测试](collector-configuration-20261112.md)单独验证。
- 延迟记录为辅助的 `iteration_device_span`；同一批记录耗时设为自身基线的 3 倍，让它产生可观察的候选。它们是模拟受影响证据，不能认定为故障源。

## 32 rank：实际复现候选迟到

TP1/PP4/EP8，4 个节点。10 轮短预热后，模拟 6 个慢 iteration；PP3 的 rank 24、25、27–31 的 span 晚 12s 导出，rank 26 即刻导出，贴近生产日志观测到的 7/8 rank 时序。慢阶段每轮间隔 12s。

| 参数组：cohort timeout / correlation wait | metric 处理并 ACK | 候选迟到 | 缺样 cohort | 慢步诊断中的辅助候选 |
|---|---:|---:|---:|---|
| 5s / 5s | 3856/3856 | **42** | 0 | 6 步均未包含这些候选 |
| 5s / 15s | 3856/3856 | **0** | 0 | 6 步均包含辅助候选 |

这验证了生产日志中“记录最终收到，但诊断早已结束”的问题。cohort expected=1，因此不缺同组 peer；失败发生在 iteration 候选关联阶段。

## 万 rank：真实 25 秒节拍

world_size=10240、TP1/PP32/EP8，**1280 条节点连接/Analyzer**。8 轮正常预热、6 轮慢阶段，**全部保持 25s/轮**，单任务，每轮 72,320 条 Event + 1 条 wall time，总计 **1,012,494 条/组**。

最后 PP stage 的首个模拟节点中，rank 9920、9921、9923–9927 的 7 个辅助 span 分别交替延迟 25s 和 50s；每种延迟测试 3 轮。每个受影响 cohort 还有 39 个及时到达的 DP peer，因此可验证“部分 rank 先到、一个 rank 晚到”的真实 cohort 等待边界。

慢步 wall-time 报告字段设为 55s，发送节拍仍为 25s。这是保持较高上报速率的压力模拟，25/50s 是显式注入的记录导出延迟，不是模型计算耗时实测。

| cohort timeout / correlation wait | metric 处理并 ACK | 迟到记录被拒绝 | span cohort 缺样超时 | span cohort 完整数 | 设备状态容量淘汰 |
|---|---:|---:|---:|---:|---:|
| **5s / 5s** | 1,012,494/1,012,494 | **42** | **42** | 3542/3584 | 0 |
| **35s / 40s** | 1,012,494/1,012,494 | **21** | **21** | 3563/3584 | 0 |
| **60s / 65s** | 1,012,494/1,012,494 | **0** | **0** | **3584/3584** | 0 |

三组均无重连重试、无效/超大 frame、序列缺口、连接拒绝或 ACK 写失败。它们都收到并 ACK 了所有 metric，前两组仍丢失了完整分析证据，因此不能仅凭 `records_processed` 或 ACK 就判定数据可用于诊断。

- 5/5s：6 个慢步的诊断都没有辅助候选。
- 35/40s：只有 25s 延迟的 3 步包含辅助候选；50s 延迟的 3 步为空。
- 60/65s：6 个慢步都包含辅助候选，`candidate_observations_late=0`，所有容量淘汰计数为 0。
- 一个 cohort 有 40 rank；42/21 组缺样分别导致 1680/840 条 span 观测未进入完整 cohort 分析。这不同于 wire 层只拒绝 42/21 条晚到记录。

资源实测（单个 Analyzer）：

| 参数组 | ACK p99 / 最大 | 峰值 RSS | 1s 采样 CPU 峰值 | 5s stats 采样的设备窗口峰值 |
|---|---:|---:|---:|---:|
| 5/5s | 239 / 285ms | 215.9 MiB | 0.87 核 | 10,240 |
| 35/40s | 240 / 299ms | 293.5 MiB | 1.11 核 | 20,480 |
| 60/65s | 241 / 284ms | 250.8 MiB | 0.87 核 | 30,720 |

发送完成相对计划时刻的最大额外延迟约 658ms。资源数据来自同机、固定上下文、14 轮短测试，不是长时多 VP/call/size context、auto raw debug 或受限容器的资源上限；不应据此降低此前建议的资源余量。

## 为什么还保留了一个失败测试

正式测试之前，曾把预热压成 1s/轮，并让同一 Analyzer 同时处理两个模拟任务。该负载下延长 correlation wait，会让设备证据状态超过默认 `max_iteration_states=50000`；代码在满容量时逐项扫描淘汰，发生大量 CPU 工作、ACK 重试和记录迟到。

该轮完整保留为过载证据，**没有将它当成单任务 25s 节拍的通过结果**。其中 60/65s 组产生 276,400 次 `device_windows_evicted_capacity`，仍有 192 条迟到拒绝。

设备证据状态也使用 `max_iteration_states` 上限，而 correlation wait 同时影响它们的保留时间。估算应考虑：

```text
rank 数 × 同时活跃任务数 × 等待期间重叠的 iteration 数 + 余量
```

单任务 10240 rank、25s 节拍、65s 等待，按 4 个窗口留余量约 40,960，低于 50,000；本次 stats 采样峰值为 30,720。多个任务共用一个 Analyzer 或大幅提高上报频率时，不能照搬该结论，也不能无限延长等待。

## Python Event queue=32 验证

另外调用真实 `AsyncEventSampler`，使用 CPU 假 Event、虚拟 25s 窗口和实际 query 方法验证队列。7/9 region 正常场景均全部导出；9 region 全部延迟 26s 或 50s 就绪时仍全部导出，pending 峰值 18；更长保留场景峰值 27，均未填满 32。

同时复现了独立的 timeout 边界：9 region 的 Event 延迟 51s 才 ready、timeout=30s 时会超时丢样；增大 queue 并不能解决。使用 timeout=90s 的同一虚拟场景可全部导出。这是故意构造的 Event 未就绪情形，并不证明生产里的辅助 span 迟到就是 Event 实际未就绪了 51s。

因此 queue 保留 32；生产仍应启用 `MCORE_STRAGGLER_STATS_EVERY_WINDOWS=10` 核对 sender 的 `dropped_queue_full`、`dropped_event_timeout`、`dropped_sink`。延长 Analyzer 等待无法救回发送前已经被丢弃的样本。

## 参数结论与应用条件

- 当前这份 32-rank 日志形状：5s/15s 已验证，没必要统一改成 65s 让小规模诊断也多等一分钟。
- 万 rank、25s 节拍，若只需覆盖最多约 25s 的记录延迟：35s/40s 在本次对应步骤通过。
- 若还要覆盖最多约 50s 的记录延迟：**60s cohort timeout + 65s correlation wait** 在本次全部通过。超过这个延迟预算仍可能失败；增加了候选等待和诊断时延。
- 搜集端 queue=32、batch=64、flush=250ms、frame=65536、agent queue=256/64 保留。

测试通过 CLI 给隔离副本传入等待参数，生产安装脚本尚未暴露 correlation wait 环境变量。如果要采用该配置，需要先给实际 Analyzer 参数数组增加：

```bash
--iteration-correlation-wait-ms "${STRAGGLER_ITERATION_CORRELATION_WAIT_MS:-5000}"
```

随后才可以在 source 前设置，例如覆盖 50s 延迟预算的测试组合：

```bash
export STRAGGLER_WINDOW_TIMEOUT_MS=60000
export STRAGGLER_ITERATION_CORRELATION_WAIT_MS=65000
```

本次没有写入生产脚本，也没有重启现有生产服务。安装器会复用已有 PID，修改启动变量本身不会改变已经运行的 Analyzer 参数。

## 复跑和原始证据

```bash
# 从本地生产日志生成去标识 fixture（仓库已保存本次 fixture）
python3 scripts/benchmark/production_delay_probe.py \
  --make-fixture '/home/yang/Downloads/analyzer (25).log'

# 32-rank 候选迟到对照
python3 scripts/benchmark/production_delay_probe.py --case production32 --output logs/new-delay-test

# 单任务、真实 25s 节拍的万 rank 对照，约需 7 分钟
python3 scripts/benchmark/production_delay_probe.py --case scale10240 --output logs/new-delay-test
```

- [32-rank 正式报告](../logs/production-delay-20261113/production32/report.json)
- [万 rank、真实 25s 节拍正式报告](../logs/production-delay-cadence25-20261113/scale10240/report.json)
- [高频双任务过载失败报告](../logs/production-delay-20261113/scale10240/report.json)
- [发生器](../scripts/benchmark/production_delay_probe.py)
- [去标识 region/record fixture](../scripts/benchmark/fixtures/production25.json)

正式报告的通过条件包含完整 ACK/处理计数、协议完整性、最佳参数组零迟到/零缺样，以及所有容量淘汰计数为 0。额外对照断言核对了三组拒绝/缺样数精确为 42、21、0，以及每轮实际 72,320 条 Event、每 cohort 40 rank、恰好 7 个延迟 rank。
