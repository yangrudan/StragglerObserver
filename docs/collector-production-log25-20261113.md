# 根据生产 analyzer (25).log 调整搜集配置

后续已完成[实际模拟测试](production-delay-simulation-20261113.md)：32 rank 的 15s 相关等待有效；万 rank 的 35s/40s 仅覆盖 25s 延迟，50s 延迟需要本次通过的 60s/65s 组合。以下是测试前的日志分析和建议推导，最终参数适用范围以模拟结果为准。

分析文件：`/home/yang/Downloads/analyzer (25).log`，约 16 MiB。结论是：**实际 region 数只有此前合成压力测试的一小部分，搜集队列 32 已够用，不需要为这份负载扩大到 64；需要重点调整的是跨轮 Event 证据的分析等待时间。** 本次仅分析和记录建议，没有修改安装脚本或重启服务。

## 实际拓扑、region 和完整性

运行时拓扑为 world_size=32、TP=1、PP=4、EP=8、CP=1，4 条 agent 连接。不是已经在万卡上采集的日志。正常 iteration 中位数约 4.49s，学习基线约 4.97s；20 个慢 iteration 约 10.53–11.24s。此前用户计划的万卡 25s/iteration 是另外的容量目标，需分开评估。

Event region 共 **9 类**：

`attention_core_compute`、`mlp_compute`、`local_expert_compute`、`forward_callback_span`、`forward_device_span`、`optimizer_update_compute`、`iteration_device_span`、`batch_h2d`、`loss_callback_span`。

`iteration_wall_time` 是第 10 类 wire region，但由 rank 0 使用 CPU wall clock 上报，不占 Python pending Event 队列。

| PP stage | global rank | 每 rank 每窗口的 Event region 数 | 单节点 8 rank 的 Event 记录数 |
|---|---|---:|---:|
| PP0 | 0–7 | 7 | 56 |
| PP1 | 8–15 | 7 | 56 |
| PP2 | 16–23 | 7 | 56 |
| PP3 | 24–31 | 9 | 72 |

其中 `batch_h2d` 出现在 PP0/PP3，`local_expert_compute` 出现在 PP1/PP2/PP3，`loss_callback_span` 仅出现在 PP3。

- auto raw 捕获的 window 0–83 是 **84 个完整窗口**，每个都正好有 **240 条 Event 记录**。每个 rank/window 都吻合上述 7/9 个 region，没有观察到这组既有 region 的采样缺口。
- raw 共 20,240 条，其中 Event 为 20,160 条，另有 80 条 wall time。停止捕获时还保留了 iteration 84 的 wall time，但其 Event 记录已在 raw 捕获范围之外，不能把这个边界误判为丢样。
- 最终累计 22,408 条记录，精确等于 `93 × 240 + 88`。六个全 rank region 各 2,976 条，local expert 2,232 条、batch_h2d 1,488 条、loss callback 744 条，加上 88 条 wall time；与 93 轮稳定 region 分布相符。
- 625 个 batch 均被处理且 ACK；序列缺口、重复 batch、invalid/oversized frame、ACK 写失败均为 0。
- 所有 stats 的 ingest queue depth 为 0；pending 峰值 168，RSS 峰值约 35.0 MiB；没有 pending/history 容量淘汰、cohort 样本不足或 `late_records_rejected`。
- batch_h2d 有 1,232 条因小于 16 MiB 被分析过滤；它们已经被采集和传输，仍要计入搜集负载，不能视为搜集丢失。

Analyzer 看不到 sender 的 `dropped_sink`、Event timeout 和 pending queue-full 计数。以上对账支持“这组已出现的 region 没有可见缺口”，不能证明其他 hook 全覆盖，也不能替代训练端搜集统计。

## flush 和容量判断

用同一节点的 `batch_sent_at_ns - record.timestamp_ns` 估算记录生成到 agent 入批延迟：中位约 **93.85ms**，p95 **238.05ms**，p99 **249.04ms**，最大 **250.72ms**。符合当前 250ms flush 的行为，没有长期等 batch 满的迹象。

这个差值包含本地 UDS/排队及 flush，结束于 batch 创建时，不是 TCP ACK 或完整分析延迟，也不包含 Event 在 sender 中等待 ready 的时间。

raw record JSON 重编码体量为 588–651 bytes，64 条约 42 KiB，低于 64 KiB frame 上限；实际 wire frame 长度不在本日志中，不能把该估算当作抓包测量。此前真实 agent 边界测试也验证了超长记录自动拆批。

按每 rank 每轮至多 9 条 Event 保守外推 10,240 rank、25s/iteration：

- Event 上报不超过 92,160 条/轮，另有 1 条全局 rank-0 wall time，平均约 **3,686 条/s**。
- 一个八 rank 节点至多约 72 条 Event/轮，加少量 timing；相当于约 2.88 条/s，普通 batch 通常 1–2 个，碎片化和各 rank 时序会改变实际 batch 数。
- 这低于先前 32 region、5s 节拍的 65,536 条/s 压力测试约 17.8 倍。但前提是未来模型仍只启用当前这些 region；新启用 offload/checkpoint 等路径时要重新统计。

| 参数 | 建议 | 理由 |
|---|---|---|
| `MCORE_STRAGGLER_QUEUE_CAPACITY` | **保留 32** | 当前每轮最多 9 条；即使三轮全部保留也只有 27 条。日志中仅一个辅助 span 出现明显跨轮到达，并非每轮全部 region 都积压；实际 pending 峰值仍需训练端 stats 验证 |
| `MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS` | **保留 30** | 没有证据支持因 region 数调大；也不能仅凭正常 iteration 耗时反推 Event timeout |
| `STRAGGLER_BATCH_SIZE` | **保留 64** | 56–72 条/节点/轮适配，partial flush 正常 |
| `STRAGGLER_FLUSH_MS` | **保留 250** | 实测按时入批，降至 100ms 解决不了后述约 11.8s 的 Event 导出延迟 |
| `STRAGGLER_MAX_FRAME_BYTES` | **保留 65536** | 当前记录体量足够，长记录会拆批 |
| `STRAGGLER_SEND_QUEUE_CAPACITY` / `STRAGGLER_PRIORITY_QUEUE_CAPACITY` | **保留 256 / 64** | 正常节点流量很低，没有容量不足证据；不能据此保证任意长断连不丢样 |
| `STRAGGLER_INGEST_QUEUE_CAPACITY` | **保留 4096** | 当前没有积压；先前 1280 连接压力测试也未达上限 |
| `STRAGGLER_CAPACITY_REGION_SLOTS` | **保留 32** | 不需要因为当前 9 个 region 就缩到 9；还要为 VP/call/size context 变化留余量。本次 history 为 268，已经多于基础的 240 个 rank×region 组合 |
| `MCORE_STRAGGLER_STATS_EVERY_WINDOWS` | **建议启用 10** | 现值 0 隐藏训练端的 queue-full、timeout、sink 丢样统计；25s 节拍下每约 250s 输出一次 |

## 真正需要关注：140 个跨轮候选已经错过诊断

最终 `candidate_observations_late=140`，但 `late_records_rejected=0`。前者是候选进入迭代诊断时已过截止期，后者才是 cohort 已关闭导致记录拒绝，两者不能混淆。

逐行核对 raw metric 与对应 iteration diagnostic/slowdown 的先后顺序：

- 恰好 **140 条** Event raw metric 在同一 iteration 的诊断行之后到达。
- 全部属于 **PP3 的 `iteration_device_span`**，rank 为 24、25、27、28、29、30、31，每 rank 20 条，对应 20 个慢 iteration；其他 region 没有同类诊断后到达记录。
- rank 26 的该 span 未出现相同的 >5s 延迟。这里仅描述观测，不能据此认定故障源。
- 以各节点日志时间戳与 rank-0 wall-time 记录作差，最晚导出约晚 **11.826s**。跨节点绝对时钟可能有偏差；但“已经输出该步诊断后才到达”的文件顺序证据不依赖这些时钟。
- 当前 `iteration_correlation_wait_ms=5000`，因此 5 秒等待无法覆盖本次到达时序。

源码中的 Event exporter 在推进窗口时 query 一次，未 ready 的样本留到后续窗口再 query；这与一轮左右的辅助 span 延迟相符。日志没有直接记录每次 query 的 ready 状态，所以这仍是有代码支持的解释，不是已验证的设备端根因。不要通过增加 GPU synchronize 来强行让它就绪。

需要区分两个等待参数：

1. `--window-timeout-ms`：等待同一个 cohort 的 rank 记录到齐。这次 cohort expected=1，所以没有暴露缺 rank 问题。未来万卡 cohort 有多个 rank，若有些 span 即刻到达、另一些晚一轮到达，5 秒窗口可能先超时并拒绝迟到记录；这是外推风险，尚未在本生产日志中发生。
2. `--iteration-correlation-wait-ms`：从收到 wall time 开始，等待该步的候选证据。当前已经确实出现 140 次迟到。

建议分场景验证，不把目标万卡 25s 与当前 4.5s 混用：

| 场景 | cohort window timeout | iteration correlation wait | 状态 |
|---|---:|---:|---|
| 本日志 32 rank / PP4，先补齐辅助证据 | 先保留 5000ms | **建议 15000ms** | 15s 覆盖本次约 11.8s 导出延迟、flush 和 ticker，需复跑验证 |
| 目标万卡、25s/iter，保留当前“可能下一轮才导出”的行为 | **建议先测 35000ms** | **建议先测 40000ms** | 覆盖一个典型 25s 周期并留余量，尚未实测；若慢 iteration 超过该预算仍需调整 |

延长 correlation wait 会相应推迟诊断并多保留一些状态，不是免费的吞吐优化。更根本的后续方案是为未 ready Event 增加受控的非阻塞重试，避免只在下一轮唤醒；那属于代码变更，不是现有 flush 配置能解决的。

当前安装脚本支持 `STRAGGLER_WINDOW_TIMEOUT_MS`，但**没有传递 correlation wait 的环境变量**。不能只 export 一个新变量就认为生效。若要在安装入口暴露该设置，需要在 Analyzer 参数数组加上类似：

```bash
--iteration-correlation-wait-ms "${STRAGGLER_ITERATION_CORRELATION_WAIT_MS:-5000}"
```

本次没有写入该变更。应用后还需重新启动 Analyzer；重新 source 会复用已有 PID，无法改变已经运行的参数。

最终建议：撤回“因 region 数建议把 Python queue 提到 64”的泛化建议，对当前负载保留 **32 / 64 / 250ms / 64KiB / 256+64**；启用训练端丢样统计，优先验证 **诊断等待由 5s 延长到 15s**。万卡容量继续按实际 region 分布外推，同时补测跨轮 Event 到达场景。
