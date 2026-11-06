# Rank 异常传播图设计

## 1. 背景

`straggler-observer` 当前通过设备 Event 和主机侧迭代计时，采集 rank 的直接计算区段、
forward/loss callback 包络、完整 forward/iteration 包络以及 H2D/D2H 等指标。Analyzer
能够比较 peer/cohort、维护 rank 自身历史，并把慢迭代与 rank 证据关联起来。

在 PP、EP 等并行拓扑中，一个 rank 的设备计算退化可能传播为其他 rank 的 callback 或同步
包络变长。仅按照耗时对 rank 排序，容易把等待方误认为异常源。尤其当固定 PP/EP 后 cohort
中只有一个 rank 时，横向 ratio 恒为 1，现有 peer 检测无法产生候选。

本设计在不增加通信 hook、不测量 collective/send/recv 的前提下，引入“Rank 异常传播图”：

- 用多个直接计算 region 的自身历史退化识别疑似异常起点；
- 用 forward/EP 路径和下游同步包络识别受影响位置；
- 用 PP/EP 静态拓扑关联节点；
- 用跨 iteration 的共同出现、开始顺序和恢复顺序积累传播证据；
- 明确区分观测事实、拓扑推断和因果未知。

该图不是通信 wait-for DAG，也不能给出真实的 peer 等待时间。

## 2. 目标与非目标

### 2.1 目标

1. 当 cohort 只有一个 rank 时，仍能通过自身历史识别直接计算退化。
2. 把 rank 分成疑似异常源、前向路径受影响和下游同步受影响三类证据角色。
3. 展示异常可能沿哪些 PP/EP 拓扑关系传播。
4. 通过连续 iteration 抑制单轮抖动，并保存异常 episode 的开始、持续和恢复过程。
5. 输出结构化 JSON，供日志、告警和后续图形界面消费。
6. 保持训练热路径无新增 collective、barrier、synchronize 或阻塞回压。

### 2.2 非目标

1. 不测量通信本体耗时。
2. 不识别 collective 中具体哪个 peer 最晚到达。
3. 不声称某个 rank 正在等待另一个 rank。
4. 不把 `suspected_source` 等同于硬件故障、压力注入进程或已确认根因。
5. 不使用跨节点 `timestamp_ns` 推导严格的操作先后顺序。
6. 不把所有 EP rank 展开成两两实际依赖边。

## 3. 为什么不引入通信 hook

Python 层包装异步通信通常只能看到调用发起或 enqueue 的主机耗时。即使在通信调用前后记录
设备 Event，区间也可能混入 stream 排队、上游依赖、collective 等待和其他设备工作；当通信
运行在其他 stream 上时，解释更加困难。后续同步点暴露出的等待也不一定发生在原因位置。

因此本设计只使用现有 region 的观测语义：

- 直接计算 region 更接近本 rank 的设备计算退化；
- `forward_callback_span` 表示 forward/EP 路径受影响；
- `loss_callback_span` 和 device/iteration 包络表示下游同步或传播影响；
- PP/EP 边仅表示静态拓扑关联。

## 4. 术语和证据角色

### 4.1 `suspected_source`

表示本 rank 的多个直接计算 region 相对自身历史持续退化，因而可能是异常传播的起点。

直接计算 region：

- `mlp_compute`
- `local_expert_compute`
- `attention_core_compute`

它不表示：

- 已确认硬件故障；
- 已确认压力进程位于该 rank；
- 已排除 HBM 争用、降频、设备排队等其他原因。

### 4.2 `affected_path`

表示本 rank 的 `forward_callback_span` 相对自身历史显著变长，但没有足够的多 region 直接
计算证据成为 `suspected_source`。它用于描述 forward/EP 路径受影响。

它不表示该 rank 已被证明在等待某个特定 peer。

### 4.3 `downstream_sync_affected`

表示 loss、optimizer 或较大设备包络出现额外耗时，更像异常传播后的同步受影响位置。主要
证据包括：

- `loss_callback_span`
- `forward_device_span`
- `iteration_device_span`
- `optimizer_update_compute`

外部展示不使用 `downstream_waiter` 作为确定性名称，因为没有通信观测时无法确认等待对象。
如需兼容旧字段，可将内部 scope `downstream_sync_wait` 映射为展示角色
`downstream_sync_affected`。

### 4.4 角色可以重叠

一个 rank 可以同时具有多类证据。例如，疑似源 rank 自己的 forward callback 也可能变长。
输出保留全部 `role_tags`，同时根据以下优先级选择图上的 `primary_role`：

```text
suspected_source > affected_path > downstream_sync_affected
```

## 5. 自身历史异常检测

### 5.1 历史键

历史按以下上下文隔离：

```text
(job_id, hostname, global_rank, region,
 provider, model_layout_signature, vp_stage, call_index,
 work_units_bucket)
```

对 `work_units > 0` 且适合归一化的 region，使用单位工作量耗时；其余使用原始
`elapsed_ms`。

### 5.2 基线

每个历史键保存最近 `W=32` 个正常样本：

```text
baseline = median(history)
mad      = median(abs(x - baseline))
self_z   = (current - baseline) / max(1.4826 * mad, epsilon)
ratio    = current / max(baseline, epsilon)
excess   = current - baseline
```

异常 episode 中的样本不进入正常基线，避免基线被持续故障抬高。历史不足
`temporal_min_samples` 时状态为 `warming_up`，不得当成正常样本或异常证据。

### 5.3 直接计算源条件

MVP 复用当前设备级融合阈值：

```text
连续异常 iteration >= 3
异常直接计算 region 数量 >= 2
最强 region ratio >= 1.30
第二 region ratio >= 1.10
适用时 self_z >= 5.0
```

当某些模型实际只有一个可用直接计算 region 时，默认不降级为 source；后续可增加显式配置，
要求更高 ratio、更长 streak 和慢迭代关联后才允许单 region source。

### 5.4 单 rank cohort

自身历史检测必须独立于 peer/cohort ratio。即使：

```text
expected_per_cohort = 1
peer ratio = 1
```

也要生成 `SelfAnomalyEvidence` 并进入 iteration 关联和设备级融合。peer 检测继续作为横向
证据，但不再是自身历史证据的前置条件。

## 6. Rank 节点状态

每个 `(job_id, iteration_id, global_rank)` 聚合为一个节点观测：

```text
RankIterationEvidence
  direct_compute[]
  forward_path[]
  downstream_sync[]
  primary_role
  role_tags[]
  evidence_status
```

其中 `evidence_status` 为：

- `ready`：历史已就绪且本轮有样本；
- `warming_up`：自身历史样本不足；
- `unknown`：因采样轮转或丢样，本轮没有对应 region；
- `normal`：历史就绪且未达到异常阈值；
- `abnormal`：达到当前 region 的异常阈值。

缺失样本必须标记为 `unknown`，不能用于增加正常 streak。

## 7. 静态拓扑图

### 7.1 PP 关联

PP 边连接同一逻辑 lane 的相邻 pipeline stage：

```text
PP forward:  pp0 -> pp1 -> ... -> ppN
PP backward: ppN -> ... -> pp1 -> pp0
```

现有 MetricRecord 只有本 rank 的拓扑坐标。MVP 可以在已验证的固定布局中按坐标恢复 PP
关联；更稳妥的方式是在拓扑诊断中一次性输出 `pp_group_ranks`。这不是通信计时，也不会在
训练循环中新增 collective。

### 7.2 EP 关联

EP 使用虚拟 group 节点，不建立 rank 两两全连接：

```text
rank 8  --\
rank 9  ---- EP group(pp=1) ---- affected ranks
...     --/
```

建议一次性输出 `ep_group_ranks`，避免依赖 global rank 的算术排列。

### 7.3 边语义

所有静态和动态边必须携带：

```json
{
  "inferred": true,
  "observed_wait": false
}
```

边表示“存在拓扑关联且异常模式具有传播一致性”，不表示实际通信等待。

## 8. 动态传播证据

### 8.1 布尔定义

对 iteration `i`：

```text
S(u, i) = rank u 在 i 中为 suspected_source
A(v, i) = rank v 在 i 中为 affected_path 或 downstream_sync_affected
```

仅对存在静态 PP/EP 关联的 `(u, v)` 维护动态边。

### 8.2 传播比例

在最近 `K=10` 个有效 iteration 中：

```text
source_iterations(u)
  = S(u, i) 为真的 iteration 数

supporting_iterations(u, v)
  = S(u, i) 和 A(v, i) 同时为真的 iteration 数

propagation_ratio(u, v)
  = supporting_iterations / source_iterations
```

只有 `u` 的 source 证据状态已知时，该轮才能进入分母。采样缺失导致的 `unknown` 不进入分母，
也不作为反证。

最低证据要求：

```text
source_iterations >= 3
supporting_iterations >= 3
```

### 8.3 颜色

```text
propagation_ratio < 0.50       灰色虚线或默认隐藏
0.50 <= ratio < 0.80          橙色虚线
ratio >= 0.80                 红色虚线
```

颜色仅表示共同异常的一致程度。图例必须说明“非通信等待时间、非因果概率”。

### 8.4 开始顺序

对每个异常 episode 记录：

```text
source_onset_iteration
affected_onset_iteration
onset_lag = affected_onset_iteration - source_onset_iteration
```

解释：

- `onset_lag > 0`：受影响 rank 晚于疑似源出现异常；
- `onset_lag = 0`：同轮出现；
- `onset_lag < 0`：受影响 rank 更早出现异常，传播假设存在矛盾。

考虑采样轮转，默认允许 `±1` iteration 的不确定范围。开始顺序不进入 MVP 的颜色公式，单独
作为支持或矛盾字段展示。

### 8.5 恢复顺序

记录：

```text
source_last_abnormal_iteration
affected_last_abnormal_iteration
recovery_lag = affected_last_abnormal_iteration
             - source_last_abnormal_iteration
```

疑似源恢复后，受影响节点同轮或稍后恢复，可作为传播假设的辅助证据。恢复顺序同样不进入
MVP 的颜色公式。

## 9. 动态边状态机

### 9.1 状态

`insufficient_evidence`

- 静态拓扑关联存在，但有效 source/support 样本不足；
- 图上默认不显示，调试模式可显示灰色虚线。

`active`

- 当前轮 `S(u, i)` 和 `A(v, i)` 同时成立；
- 按 `propagation_ratio` 显示橙色或红色。

`source_active_effect_absent`

- 当前轮 `S(u, i)` 成立，但 `A(v, i)` 明确为正常；
- `source_iterations` 增加，`supporting_iterations` 不增加；
- 这是传播关系的反证，不是恢复状态；
- `propagation_ratio` 会自然下降。

`draining`

- source 已明确恢复，但 effect 仍然异常；
- 可能是下游影响尚未消退，也可能存在其他异常源；
- 显示淡橙色，并输出 `recovery_lag`；
- 默认最多保留 5 个有效 iteration，超时后结束本 episode，避免永久挂边。

`recovering`

- source 和 effect 都连续 3 个有效 iteration 明确正常；
- 边变灰；
- `unknown` 不增加 clean streak。

`hidden`

- source 和 effect 都连续 5 个有效 iteration 明确正常；
- 当前图隐藏动态边；
- 历史 episode、累计支持次数和历史传播比例继续保留。

### 9.2 状态转换

```text
insufficient_evidence
    -> active                         证据数达到最低要求且当前共同异常

active
    -> source_active_effect_absent    source 异常、effect 明确正常
    -> draining                       source 恢复、effect 仍异常
    -> recovering                     两者开始连续正常

source_active_effect_absent
    -> active                         再次共同异常
    -> recovering                     两者连续正常

draining
    -> active                         source 再次异常且 effect 仍异常
    -> recovering                     两者连续正常
    -> hidden                         draining 超时并关闭 episode

recovering
    -> active                         异常再次共同出现
    -> hidden                         clean streak 达到 5
```

## 10. 多源和多路径处理

同一个 affected rank 可能与多个 source rank 有拓扑关联。MVP 不强行选择唯一原因，而是：

1. 保留所有达到最低证据要求的候选边；
2. 按 `propagation_ratio`、`supporting_iterations`、拓扑距离排序；
3. UI 默认展示每个 affected rank 的 Top 3 入边；
4. JSON 保留完整候选；
5. 不把多个入边的比例归一化成概率。

EP group 的共同影响优先聚合到 group 虚拟节点，避免一个源对多个 rank 的相同传播现象被重复
解释为大量独立因果边。

## 11. 输出协议

新增事件 `straggler_rank_propagation`：

```json
{
  "schema_version": 1,
  "event": "straggler_rank_propagation",
  "job_id": "job-1",
  "iteration_id": 64,
  "nodes": [
    {
      "global_rank": 2,
      "hostname": "train-a",
      "pp_rank": 0,
      "ep_rank": 2,
      "primary_role": "suspected_source",
      "role_tags": ["suspected_source", "affected_path"],
      "direct_compute_regions": 2,
      "strongest_ratio": 6.2,
      "corroborating_ratio": 5.8,
      "streak": 12,
      "evidence_status": "abnormal"
    },
    {
      "global_rank": 11,
      "hostname": "train-b",
      "pp_rank": 1,
      "ep_rank": 3,
      "primary_role": "affected_path",
      "role_tags": ["affected_path"],
      "forward_callback_ratio": 5.9,
      "streak": 10,
      "evidence_status": "abnormal"
    }
  ],
  "edges": [
    {
      "from": 2,
      "to": 11,
      "relation": "ep_associated",
      "state": "active",
      "source_iterations": 8,
      "supporting_iterations": 7,
      "propagation_ratio": 0.875,
      "source_onset_iteration": 48,
      "affected_onset_iteration": 49,
      "onset_lag": 1,
      "source_last_abnormal_iteration": 55,
      "affected_last_abnormal_iteration": 56,
      "recovery_lag": 1,
      "inferred": true,
      "observed_wait": false
    }
  ]
}
```

输出只在以下情况产生：

- iteration 已完成默认关联等待；
- 至少存在一个异常节点；
- 节点或边状态相对上一轮发生变化，或者达到周期性摘要间隔。

这样可以避免每轮重复输出完全相同的大图。

## 12. Analyzer 内部数据结构建议

```rust
struct SelfAnomalyEvidence {
    region: String,
    value: f64,
    baseline: f64,
    ratio: f64,
    self_z: Option<f64>,
    excess_ms: f64,
    temporal_samples: usize,
    status: EvidenceStatus,
}

struct RankIterationEvidence {
    global_rank: i64,
    hostname: String,
    pp_rank: i32,
    ep_rank: i32,
    direct_compute: Vec<SelfAnomalyEvidence>,
    forward_path: Vec<SelfAnomalyEvidence>,
    downstream_sync: Vec<SelfAnomalyEvidence>,
    primary_role: Option<PropagationRole>,
    role_tags: Vec<PropagationRole>,
}

struct PropagationEdgeKey {
    job_id: String,
    from_rank: i64,
    to_rank: i64,
    relation: TopologyRelation,
}

struct PropagationEdgeState {
    state: EdgeState,
    source_iterations: VecDeque<i64>,
    supporting_iterations: VecDeque<i64>,
    source_onset_iteration: Option<i64>,
    affected_onset_iteration: Option<i64>,
    source_last_abnormal_iteration: Option<i64>,
    affected_last_abnormal_iteration: Option<i64>,
    clean_streak: usize,
    draining_iterations: usize,
    episodes_seen: u64,
}
```

实际实现应使用有界 ring/deque 或位图，所有 job/rank/edge 状态都受 TTL 和全局容量限制。

## 13. 与现有 Analyzer 的集成

### 13.1 `RankHistory`

复用现有历史上下文、median/MAD 和 episode 恢复逻辑，新增一个不依赖 peer `bad` 的自身历史
判断结果。原有 peer/cohort 结果保持不变。

### 13.2 cohort finalize

当前 cohort finalize 中先计算 peer ratio，再计算 temporal assessment。需要把自身历史证据
从 `peer bad` 前置条件中拆出：

```text
self_bad = temporal history 已就绪 && ratio/self_z 达标
peer_bad = 原有 cohort 判定
```

两者分别进入：

- `self_bad`：Rank 异常传播和直接计算融合；
- `peer_bad`：保留现有 NodeAlert 和横向异常语义；
- `self_bad && peer_bad`：两类证据同时成立，提高详情页解释力，但 MVP 不额外修改颜色。

### 13.3 `IterationGate`

在当前 timing/candidate 关联等待完成后：

1. 聚合同 iteration 的 `SelfAnomalyEvidence`；
2. 为每个 rank 分类角色；
3. 更新 rank episode；
4. 根据静态拓扑更新动态边；
5. 输出 `straggler_rank_propagation`；
6. 再执行现有 slowdown/notification 流程。

传播图不改变现有慢迭代门控和钉钉通知结论。初期只输出本地结构化 JSON。

### 13.4 资源边界

新增配置建议：

```text
--propagation-enabled=false
--propagation-window-iterations=10
--propagation-min-source-iterations=3
--propagation-min-supporting-iterations=3
--propagation-orange-ratio=0.50
--propagation-red-ratio=0.80
--propagation-recovering-iterations=3
--propagation-hide-iterations=5
--propagation-draining-timeout-iterations=5
--max-propagation-ranks-per-job=<bounded>
--max-propagation-edges-per-job=<bounded>
```

发布初期默认关闭，通过实验任务显式开启。

## 14. 可视化建议

节点：

- 红色实心：`suspected_source`
- 橙色实心：`affected_path`
- 蓝色实心：`downstream_sync_affected`
- 灰色：正常、warming up 或 unknown；三者使用不同边框/图标区分

边：

- 灰色虚线：静态拓扑关系或传播比例不足 0.50
- 橙色虚线：传播比例 `[0.50, 0.80)`
- 红色虚线：传播比例 `>= 0.80`
- 淡橙色点线：`draining`
- 灰色点线：`recovering`

边标签优先显示原始计数：

```text
7/8 iterations · onset +1 · inferred
```

不要只显示 `87.5%`，避免用户把它误读为因果概率。

## 15. 示例：global rank 2 计算压力

假设 rank 2 在 iteration 48 开始出现两个直接计算 region 退化：

```text
rank 2:
  mlp_compute            6.2x baseline
  attention_core_compute 5.8x baseline
```

连续 3 轮后，rank 2 成为 `suspected_source`。如果 PP1 的部分 rank 在
`forward_callback_span` 中持续变长，它们成为 `affected_path`。某些最后 stage rank 的
`loss_callback_span` 或完整设备包络变长，则成为 `downstream_sync_affected`。

如果 rank 10 的 callback 较短，它保持正常或 unknown；系统不能为了补齐 PP 链而把它强制标为
受影响。传播边只连接实际具有异常证据的节点或 EP group 虚拟节点。

压力结束后，如果 rank 2 的直接计算首先恢复，相关 forward/loss 证据随后恢复，则保存
`recovery_lag`。这增强人工排查时对传播假设的理解，但不升级为已确认因果关系。

## 16. 测试计划

### 16.1 单元测试

1. cohort 大小为 1 时，自身历史异常仍能产生 source evidence。
2. 历史不足时输出 warming up，不产生 source。
3. 两个直接计算 region 达标且连续 3 轮后成为 source。
4. 单 region 异常默认不能成为 source。
5. unknown 不增加 normal/clean streak，也不进入传播比例分母。
6. `7/8` 支持轮得到 `0.875`，边为红色。
7. source 异常、effect 正常时分母增加、分子不增加。
8. onset/recovery lag 正确处理 iteration 跳号。
9. recovering 第 3 个有效正常 iteration 生效，hidden 第 5 个生效。
10. draining 超时能够关闭 episode。
11. rank 多角色时 primary role 优先级正确。
12. 状态容量、TTL 和淘汰不会无界增长。

### 16.2 回放测试

使用已有 raw metric JSONL 构造三类场景：

1. rank 2 直接计算退化，PP/EP 相关 callback 随后退化；
2. 只有 callback 变长，没有直接计算证据；
3. 所有 rank 同时变慢，无法形成唯一 source。

预期第三种场景输出多个 source 或 `source_ambiguous`，不能强行选择单一根因。

### 16.3 性能测试

验证：

- Analyzer CPU 和 RSS 增量；
- 大 world size 下 rank/edge 状态容量；
- JSON 输出大小和频率；
- 不改变训练侧 hook 次数、Event 数量和训练吞吐。

## 17. 分阶段实施

### Phase 1：自身历史源证据

- 拆分 `self_bad` 和 `peer_bad`；
- 支持单 rank cohort；
- 输出 rank 角色，不生成边。

### Phase 2：静态拓扑和传播计数

- 建立 PP/EP 推断关系；
- 实现 `source_iterations`、`supporting_iterations` 和传播比例；
- 输出动态边 JSON。

### Phase 3：episode 状态机

- 增加 onset、recovery、draining、recovering 和 hidden；
- 增加容量、TTL 和 episode 历史统计。

### Phase 4：图形和告警集成

- 在本地 chart 或外部消费端绘图；
- 经过回放和压测验证后，再决定是否在钉钉摘要中展示。

## 18. 风险与限制

1. 共同异常不等于因果关系；公共上游问题可能使多个 rank 同时异常。
2. 采样轮转会造成 onset/recovery 误差，必须保留 unknown 语义。
3. PP/EP 拓扑关联不是实际通信调用关系，尤其在 VP、重叠通信和自定义调度下。
4. 多个 source 同时存在时，传播比例不能分解各 source 的独立贡献。
5. callback/device 包络可能包含本地工作和同步等待，不能解释成纯等待时间。
6. HBM 压力可能同时影响多个直接计算 region，因此 source 表示设备侧退化位置，不表示退化类型。
7. 跨节点时间戳不用于严格排序；所有动态关系以 iteration ID 和 episode 为基础。

## 19. 验收标准

实现完成后应满足：

1. 在固定 PP/EP 后单样本 cohort 中，已知受压 rank 能依靠至少两个直接计算 region 的自身历史
   被标记为 `suspected_source`。
2. callback 或 loss 包络变长、但直接计算正常的 rank 不会被标为 source。
3. 每条动态边都能用原始的 `supporting/source` 计数解释颜色。
4. 输出明确包含 `inferred=true` 和 `observed_wait=false`。
5. unknown/丢样不会被当成恢复。
6. 连续正常后边按状态机变灰并隐藏，历史 episode 仍可查询。
7. 不新增训练侧通信 hook、collective、barrier 或 synchronize。

