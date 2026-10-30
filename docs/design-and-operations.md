# Straggler Observer 设计与运维指南

本文档描述 Straggler Observer 的设计目标、核心数据流、采样和分析状态机、X1W MUSA 适配、部署方式、配置参考、验收流程与扩展规范。README 用于快速开始；本文档用于生产部署、代码维护和问题定位。

## 1. 目标与非目标

### 1.1 目标

Straggler Observer 用于在 Megatron-LM 大规模训练中定位节点级慢卡或慢节点，首阶段覆盖以下类型：

- 纯计算变慢，例如 MLP 或本地 Expert 计算；
- 激活或梯度从设备拷贝到主机变慢（D2H）；
- CPU optimizer 参数从主机回拷设备变慢（H2D）；
- X1W 异步 checkpoint staging 变慢。

系统必须满足以下约束：

1. 训练 rank 不执行额外的 world collective 或 barrier；
2. 训练 rank 不调用设备级 `synchronize()`；
3. 指标发送必须有界、非阻塞、fail-open；
4. Agent 或 Analyzer 故障只能导致观测数据丢失，不能回压训练；
5. 比较必须发生在同构且工作量一致的 cohort 内；
6. 一次抖动不能直接触发慢节点告警。

### 1.2 非目标

当前版本不负责：

- 对通信 collective、PP send/recv 或 barrier 本身计时；
- 自动修复、隔离或重启慢节点；
- 提供强一致、可靠送达的指标链路；
- 持久化 Analyzer 状态；
- 为公网或不可信网络提供鉴权与加密；
- 在整迭代 CUDA Graph replay 内自动恢复 Python hook 覆盖率。

## 2. 总体架构

```text
Megatron training rank
  ├─ monkey patch / execution context
  ├─ accelerator Event pair
  ├─ delayed nonblocking query worker
  └─ nonblocking Unix datagram
              │
              ▼
       node-agent（每节点一个）
  ├─ UDS 接收与协议校验
  ├─ 有界批量聚合
  └─ 持久 TCP、长度帧、处理后 ACK/重试
              │
              ▼
       analyzer（作业外管理节点）
  ├─ cohort 聚合
  ├─ median / MAD 统计
  ├─ 连续坏观测状态
  └─ JSON line 告警到 stdout
```

组件职责如下：

| 组件 | 语言 | 部署位置 | 主要职责 |
| --- | --- | --- | --- |
| Rank patch | Python | 每个训练进程 | 注入 hook、记录 Event、延迟查询、发送单条指标 |
| Node Agent | Rust | 每个训练节点一个 | 汇聚本机 rank 指标并批量转发 |
| Analyzer | Rust | 独立管理节点 | 构建 cohort、计算异常、维护历史、输出告警 |
| Protocol | Python/Rust | 两侧共享语义 | 定义 MetricRecord、MetricBatch 和 NodeAlert |

## 3. 核心不变量

实现和扩展必须保持以下不变量：

- 同一 `region` 在一个采样窗口中最多成功 claim 一次；
- 一次样本最多创建两个 accelerator Event；
- Event 在训练线程上记录，在后续窗口由后台线程调用 `query()`；
- Event 未完成时不轮询，只等待下一次窗口推进；
- Python pending 队列和 Agent 批次均有容量上限；
- 所有观测链路错误都不得向训练主路径抛出；
- Analyzer 只比较 CohortKey 完全相同的样本；
- 已 finalize 的 cohort 在墓碑有效期内不得重新建窗；
- “连续坏”指连续的、严格递增的已观测窗口均为坏；正常观测会立即中断 streak。

## 4. Python 注入与启动过程

安装 wheel 后，解释器通过 `site-packages/megatron_straggler_patch.pth` 注册轻量
监听（支持 Python 3.8–3.15，其中 3.15 使用同名 `.start`）。此时只加载独立 bootstrap 模块，不加载
观察器主体、Torch 或 Megatron，也不输出 capability 日志。首次导入 Megatron 前
安装通用 import hooks；如果原程序先导入 `musa_patch`，则等待该模块完成平台替换，
再安装 X1W 观察器。普通脚本、`python -m` 和 spawn worker 都采用同一机制。

`MCORE_STRAGGLER_AUTO_INSTALL=0` 关闭自动接入；`python -S` 不处理启动文件。
已有 launcher/显式安装仍可使用，bootstrap 会让它们负责初始化，避免重复安装或
重入 X1W 的安装锁。wheel 启动入口不添加 `--log-straggler`，也不启动 Agent/Analyzer。
下述 launcher 路径用于源码/editable 安装或需要平台兼容初始化的部署。

### 4.1 通用 launcher

通用入口为：

```bash
python -m megatron_straggler_patch.launcher /path/to/Megatron-LM/pretrain_gpt.py [ARGS ...]
```

执行顺序：

1. 将脚本路径解析为绝对路径；
2. 把脚本父目录插入 `sys.path[0]`；
3. 调整 `sys.argv`，使被执行脚本看到正确入口和参数；
4. 调用 `patch.install()`；
5. 使用 `runpy.run_path(..., run_name="__main__")` 执行原脚本。

脚本目录在安装 patch 之前进入 `sys.path`，使未安装的 Megatron 源码也能从任意工作目录启动。`install()` 只注册 import 回调，不主动导入 Torch、Megatron 或可选实现；原训练入口决定模块的加载顺序。

### 4.2 X1W launcher

X1W 入口为：

```bash
python -m megatron_straggler_patch.x1w_launcher /path/to/pretrain_deepseekv3.py [ARGS ...]
```

执行顺序：

1. 准备脚本目录和参数；
2. 首先导入 `musa_patch`；
3. 安装通用 patch 和默认 hook；
4. 修复 Megatron 与 `musa_patch.training` 中保存的 `stimer`；
5. 安装 checkpoint D2H 与 optimizer H2D hook；
6. 执行原训练入口。

`musa_patch` 必须最先加载，否则 torch、Megatron 或 Transformer Engine 可能在补丁生效前保存错误的设备实现。

### 4.3 Monkey patch 范围

`patch.install()` 注册以下动作，在目标模块导入完成后执行；已加载的模块立即处理：

- 将 `megatron.core.utils.StragglerDetector` 替换为兼容实现；
- 将 `megatron.core.utils.__straggler__` 替换为同一单例；
- 尝试修复已导入训练模块的 `stimer`；
- 安装 execution context hook；
- 安装默认区域 hook；
- 解析并安装可选的额外 hook。

安装过程是幂等的，同一模块可注册多个 hook，reload 后会对重新定义的函数再挂载。
内置规则同时覆盖 `TEGroupedMLP.forward` 与 `SequentialMLP.forward`，无需为本地 MoE
额外配置 `MCORE_STRAGGLER_EXTRA_HOOKS`。该变量仅用于自定义区域。

尚未导入的模块显示 `pending:module-not-imported`；模块加载后更新为 `installed`、
`already-installed` 或 `skipped:<ExceptionType>`。launcher 在启动及后续目标模块完成
加载时输出 `straggler_capabilities`，诊断本身不会触发目标模块导入。未使用的可选模块
可一直保持 pending。hook 安装失败不影响正常导入；训练模块自身的导入异常原样抛出。
已导入模块可以补挂，但补挂前其他代码保存的函数别名无法追回，因此仍应由 launcher
或训练入口前的 `import megatron_straggler_patch.auto` 启用观察器。

## 5. Execution Context

系统包装 `schedules.forward_step()` 以发布元数据，并用 `forward_device_span` 记录低频设备 Event 包络。该包络可能包含 pipeline 通信，因此只作为 rank 级前向路径证据，不冒充具体算子根因：

```text
iteration_id
microbatch_id
num_microbatches
vp_stage
```

这些数据存储在 Python `ContextVar` 中，因此嵌套计算 hook 可以读取当前 forward 元数据，同时在 scope 退出时自动恢复旧值。

每个 execution context 还为每个 region 维护 `_region_calls`，以产生从 0 开始的 `call_index`。`vp_stage + call_index` 用于区分同一个 rank 上的虚拟 pipeline chunk 和本地层调用位置。

不属于 micro-batch 的 optimizer/checkpoint 区域使用：

```text
iteration_id     = -1
microbatch_id    = -1
num_microbatches = 0
vp_stage         = -1
call_index       = 0
```

## 6. 默认采样区域

运行时 hook 的异常隔离由 `safety.py` 统一实现。观测代码在受保护的准备/收尾区执行，
训练原函数在保护区之外调用一次。上下文退出异常不会替换训练原始异常，上下文返回
`True` 也不能吞掉训练异常。观测内部错误停用该组件并限频记录组件名和错误类型，
不重试训练。detector facade 和 launcher 启动诊断也遵守这个边界。
optimizer H2D 的 Event 使用原有 copy stream，不增加等待依赖；注册失败撤销观测自身
回调，不能撤销时保留停用的空回调，训练原有 copy 回调保持有效。checkpoint 的字节
统计只遍历普通 list/tuple，generator 等输入留给原函数消费。

| Hook | Region | work_units | 要求 execution context | 说明 |
| --- | --- | ---: | --- | --- |
| 完整 `train_step` 当前设备流 | `iteration_device_span` | 0 | 显式 iteration context | 每轮一个 Event 包络，发现 kernel 间排队/外部设备争用；不等同于具体算子 |
| `schedules.forward_step` 当前设备流 | `forward_device_span` | 0 | 是 | 每轮轮转一个 micro-batch；可能包含 PP/collective 等待，只定位受影响路径 |
| 实际 `forward_step_func` 回调 | `forward_callback_span` | 0 | 是 | 包含 batch 准备和模型内部通信，排除 scheduler 随后调用的 loss |
| 前向回调返回的实际 `loss_func` | `loss_callback_span` | 0 | 是 | 包含 loss 本地处理和可能的 collective 等待，不含 scheduler 在回调后的缩放等处理 |
| `MLP.forward` | `mlp_compute` | 输入 tensor numel | 是 | 普通 MLP 计算 |
| `TEGroupedMLP/SequentialMLP.forward` | `local_expert_compute` | 输入 token tensor numel | 是 | 本地 Expert 计算 |
| attention `_run_core_attention` / 低层 fallback | `attention_core_compute` | 输入 tensor numel | 是 | 嵌套去重；仅 TP1/CP1 |
| `MixedPrecisionOptimizer/FP32Optimizer.step_with_ready_grads` | `optimizer_update_compute` | 0 | 否 | optimizer 更新计算；仅作辅助证据 |
| `schedules.forward_step` 用户回调，或新版 `megatron.core.utils`/旧版 `megatron.training.utils` 的 `get_batch_on_this_tp_rank` 内 CPU `Tensor.cuda/musa` | `batch_h2d` | 单次源 tensor bytes | 是；旧 helper scope 可无 context | 输入 batch H2D |
| `_DeepepManager.get_permuted_hidden_states_by_experts` 内的 `Tensor.item` | `deepep_metadata_d2h` | scalar tensor bytes | 是 | DeepEP token-count D2H/同步 |
| `TEGroupedMLP/SequentialMLP.forward` 内的 `Tensor.tolist` | `expert_metadata_d2h` | token-count tensor bytes | 是 | Expert metadata D2H/同步 |
| `ChunkOffloadHandler.offload` | `activation_d2h` | 输入 tensor bytes | 是 | 激活 D2H |
| `ChunkOffloadHandler.reload` | `activation_h2d` | CPU state tensor bytes | 是 | 激活 H2D |
| `HybridDeviceOptimizer._set_sub_optimizer_grads` | `optimizer_d2h` | 0 | 否 | optimizer 梯度 D2H |
| X1W checkpoint preload | `checkpoint_d2h` | staging tensor bytes | 否 | checkpoint staging |
| X1W optimizer copy-back | `optimizer_h2d` | sub-optimizer 参数 bytes | 否 | CPU 参数 H2D |


检测结果中的 rank 统一是 `attribution_role=affected_rank`，表示采样区段相对 peer/cohort
更慢，不表示已找到故障源。Analyzer 按 region 写入 `attribution_scope`：

| attribution_scope | Region | 归因边界 |
| --- | --- | --- |
| `forward_path_ep_coupled` | `forward_callback_span` | 前向回调和机内/机间 EP 路径的综合耗时；用于识别前向异常及拓扑传播，不单独证明 rank 是故障源 |
| `downstream_sync_wait` | `loss_callback_span` | 前向之后的 loss/同步等待，作为下游影响证据，不参与故障源排序 |
| `synchronization_coupled` | `forward_device_span`、`iteration_device_span` | 可能包含通信/peer 等待，不能独立作为本地计算退化证据 |
| `auxiliary_synchronization_possible` | `optimizer_update_compute` | 仅辅助证据，可能包含分布式同步 |
| `direct_compute_observation` | 三个主 compute region | 更接近本 rank 的直接计算退化，但不能替代硬件遥测 |
| `direct_transfer_observation` | H2D/D2H region | 直接测量本调用；外部竞争注入进程本身不可见 |
| `region_observation` | 自定义 region | 由 hook 边界决定，包含 wait 时同样可能发生归因反转 |
`work_units` 不进入 CohortKey。不同 Expert-DP rank 的路由 token 数可以不同；
Analyzer 在 `local_expert_compute` 分析阶段使用单位 token/元素耗时进行归一化，
避免精确 token 数将同一执行位置拆成大量不足样本的 cohort。

前向回调在每次 scheduler 调用时动态包装，支持位置/关键字参数、partial 和可调用对象；
不修改训练脚本模块中的原函数。平台包装后仅保留 `(*args, **kwargs)` 签名，或签名无法读取时，按标准 scheduler
约定用第 0 个位置参数作为回调；存在已知固定位置参数时优先按名称定位，不猜测未知
固定参数。启动能力记录的 scheduler 条目通过 `callback_binding` 输出参数名、位置及
`named_parameter` / `positional_fallback` / `keyword_only_fallback` 绑定策略。
回调返回普通二元 tuple/list 时，仅替换其中可调用的
loss，保留 output 对象和容器类型；不支持的返回结构原样传递并最多警告一次。
loss 返回值和业务异常均原样传播，异常不会触发重试。包装器不主动执行 loss。
`loss_func=None`、非最后 PP/VP stage 未调用 loss，以及 `collect_non_loss_data=True`
或 loss 关键字 `non_loss_data=True` 均不产生 loss 采样。

三个区段独立申请 ticket，每个 region 每窗口仍最多一对 Event。当前流 Event 仅覆盖
已有流依赖可见的工作；不新增 synchronize 或 Work.wait，也不测量精确通信/等待时间。
VP/site 独立轮转可导致区段对应不同调用，应先匹配执行上下文再并列查看，不做跨调用
相减。三个区段不保证相加等于完整 forward。新增区段均不进入设备退化融合的主计算
证据集合；Top-K 仍为受影响区段排序，并不因这次采样扩展而成为根因排序。

真实 MUSA 验收需分别在模型前向和 loss 路径注入干扰，确认耗时增长落在预期区段；
再复现上游 rank 10 和末级 rank 18 场景，核对本地计算指标与 loss 等待增长。
Python 假设备测试仅验证采样边界、异步导出及 Event 数量，不替代设备流语义验证。

## 7. AsyncEventSampler 状态机

### 7.1 claim

每次 wrapper 进入时调用 `claim(region)`：

1. 读取 execution context；
2. 若 hook 要求 context 但当前不存在，直接返回；
3. 检查 detector 是否启用；
4. 检查当前窗口是否满足采样步长；
5. 记录已观察到的本地 site；
6. 计算目标 micro-batch 和 site；
7. 检查当前 region 是否已经被 claim；
8. 返回不可变 `SamplingTicket`。

采样窗口序号为：

```text
sample_index = window_id // sample_every_windows
```

目标 micro-batch 为：

```text
target_microbatch = sample_index % num_microbatches
```

目标 site 轮转为：

```text
site_rotation = sample_index // num_microbatches
target_site   = ordered_observed_sites[site_rotation % site_count]
```

因此降采样不会因为窗口步长和 micro-batch 数存在公约数而永久跳过某些 micro-batch。

### 7.2 start / finish

claim 成功后：

1. 创建 start Event 和 stop Event；
2. 在调用方当前 stream 记录 start Event；
3. 执行原函数；
4. 在相同语义的 stream 上记录 stop Event；
5. 将 `PendingSample` 放入有界 pending 队列。

创建或记录 Event 失败时样本被放弃，原业务调用继续执行。

### 7.3 advance_window

iteration timing 可使用显式预期时间，或只配置阈值/warmup 来启用自动基线。启用时，每个 rank 在一次成功的 `train_step` 返回后推进窗口。三个 iteration 变量全空或配置非法导致其停用时，由 Megatron 调用 `stimer.report()` 推进窗口。迭代 hook 和 `stimer.report()` 不会重复推进：

1. `window_id += 1`；
2. 清空本窗口 captured region；
3. 清空本窗口 target site cache；
4. 向后台线程发送最多一个 wake token。

wake queue 容量为 1，多次快速推进会合并唤醒，但后台线程读取的是最新 `window_id`，不会造成同步等待。

### 7.4 延迟 query

后台线程只在收到 wake token 后执行一次扫描：

- 只查询 `ticket.window_id < current_window` 的 Event；
- `stop_event.query() == false` 时把样本放回队列；
- 超过 `event_timeout_s` 时丢弃；
- 完成后调用 `elapsed_time(start, stop)`；
- 构造 MetricRecord 并通过非阻塞 UDS 发送；
- 任何 query、序列化或发送错误只增加丢弃计数。

线程不会定时轮询，也不会调用 `synchronize()`。

## 8. 数据传输计时

### 8.1 作用域 Tensor 原语

batch 和 MoE metadata 使用两层 wrapper：外层目标方法只在 `ContextVar` 中发布
`region + 允许的 Tensor operation`，内层 Tensor primitive wrapper 仅在 scope 匹配时
调用 `claim()`。因此不会把模型初始化、日志 `.item()` 或任意 `.to()` 误归类为传输
region。作用域外只增加一次 `ContextVar.get()` 和空值分支；claim 失败时不计算 tensor
字节数，也不创建 Event。

primitive 的 start/stop Event 直接包围 `.cuda/.musa/.item/.tolist`，而不是包围包含
数据读取、通信或 Expert 计算的整个高层函数。D2H 只接受 accelerator tensor，H2D 只
接受 CPU tensor，避免把同设备 no-op 计入传输。

### 8.2 Batch H2D

`get_batch_on_this_tp_rank()` 建立 `batch_h2d` scope，并捕获其中的 CPU tensor
`.cuda(non_blocking=True)` 或 `.musa(non_blocking=True)`。每个 Tensor 调用是一个可轮转
site，`work_units` 为该源 tensor 的字节数。Event 不包含调用前的 dataset `next()`，也
不包含返回前发生在采样原语之外的 TP broadcast。

### 8.3 MoE metadata D2H

DeepEP 在 permute 前对 token count 执行 `.sum().item()`，Grouped/Sequential Expert
会对 `tokens_per_expert` 执行 `.tolist()`。两者搬运字节量很小，但通常伴随 accelerator
到 host 的同步，慢节点更可能表现为固定延迟而非带宽下降，因此分别使用
`deepep_metadata_d2h` 和 `expert_metadata_d2h`，避免和大块 activation/checkpoint D2H
共享历史基线。

### 8.4 Checkpoint D2H

当前 Megatron 的
`megatron.core.dist_checkpointing.strategies.filesystem_async.FileSystemWriterAsync`
以及旧 X1W `musa_patch.ckpt_torch_dist.filesystem_async.FileSystemWriterAsync_patch` 的
`preload_tensors()` 都会尝试安装。wrapper 保持原 `staticmethod` 描述符，在执行原实现
前统计 bucket 中 tensor 总字节数，并用通用 Event pair 包围原 preload。

生产适配时必须确认传入的 `write_buckets` 是可重复遍历的容器；如果上游未来改为一次性 iterator，应先物化或调整字节统计，避免消费输入。

若 X1W 设置 `ENABLE_ASYNC_CKPT=1`，`musa_patch.checkpointing` 会将 save/load 改到
DLrover flash-checkpoint。这条路径不经过上述两个 `FileSystemWriterAsync` 类，当前版本
不会把它标记成 `checkpoint_d2h`，必须针对实际 DLrover staging 入口增加适配。

### 8.5 Optimizer H2D

系统包装 `_register_param_copy_back_gpu_hook()`，在平台原生 copy-back post-hook 前后注册两个 post-hook：

```text
start hook
  ├─ H2D stream wait 当前默认 stream
  └─ 在 H2D stream 记录 start Event

platform copy hook
  ├─ non_blocking CPU → device copies
  └─ 保持平台原有依赖关系

stop hook
  └─ 在 H2D stream 记录 stop Event
```

start hook 先把依赖等待排入 H2D stream，再记录 start Event，因此 elapsed time 不包含上游默认 stream 在 start 前的计算。

每个窗口只允许 `optimizer_h2d` claim 一次，所以当存在多个 CPU sub-optimizer 时，当前版本采样第一个成功命中的 sub-optimizer，而不是整个 optimizer step。

`--use-distributed-optimizer` 只表示按 DP 分片 optimizer state，不会创建
`HybridDeviceOptimizer`。只有启用 `--optimizer-cpu-offload` 并实际创建 CPU
sub-optimizer 时，`optimizer_d2h/optimizer_h2d` 才会产生记录；capability 中的
`installed` 仅表示类方法成功包装，不代表该类在任务中实例化或调用。

## 9. 指标协议

### 9.1 MetricRecord

每个训练 rank 发送一条 JSON MetricRecord：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `schema_version` | integer | 当前固定为 1 |
| `job_id` | string | Slurm job 或 JOB_ID |
| `window_id` | integer | rank 本地报告窗口 |
| `timestamp_ns` | integer | 指标生成 wall-clock 时间 |
| `hostname` | string | 训练 rank 主机名 |
| `global_rank` / `local_rank` | integer | Megatron rank 信息 |
| `pp_rank` / `ep_rank` | integer | pipeline / expert rank |
| `expert_dp_rank` | integer | Expert-DP rank |
| `model_layout_signature` | string | 操作者提供的同构布局签名 |
| `region` | string | 采样区域 |
| `elapsed_ms` | float | accelerator Event elapsed time |
| `work_units` | integer | numel、bytes 或 0；用于分析阶段归一化，不参与 CohortKey |
| `provider` | string | `musa`、`cuda` 或测试 provider |
| execution fields | integer | iteration、micro-batch、VP 和 call site |
| `expected_iteration_ms` | optional float | 显式配置或 rank 0 自动学习的 `train_step` 预期时间；自动 warmup 期间省略 |
| `iteration_overrun_ratio` | optional float | 相对预期值允许超出的比例；存在时表示该作业启用了 iteration gate |
| `iteration_warmup` | optional integer | 自动模式的总校准轮数（首轮丢弃），或显式基线模式下不上报 timing 的预热轮数 |

自动模式下非 rank-0 样本不携带 rank-0 的预期值，但会携带 overrun ratio 和 warmup 作为门控标记；Analyzer 使用 rank-0 的 `iteration_wall_time` 记录完成实际判断和候选关联，不要求为此增加 collective。

Rust 协议层拒绝非法 schema、空 job/host/region、超长 region/layout、非有限或负 elapsed time。

### 9.2 MetricBatch

Node Agent 将多条 MetricRecord 封装为：

```json
{
  "schema_version": 1,
  "agent_instance_id": "train-042-1234-...",
  "batch_seq": 42,
  "agent_hostname": "train-042",
  "sent_at_ns": 123456789,
  "records": []
}
```

TCP 使用 u32 长度前缀 JSON frame。批次携带 agent_instance_id 与单调 batch_seq；超过 max_frame_bytes 的逻辑批次会二分缩小。Analyzer 完成状态更新后返回 ACK，断线或 ACK 超时时 Agent 重连并重发未确认批次。

### 9.3 NodeAlert

Analyzer 将告警输出为一行 JSON，包含原始 rank 信息、原始耗时、work_units、
`analysis_mode`、`detection_method`、`comparison_baseline`、ratio、robust-z、
连续坏次数和 cohort 覆盖率。`robust_z_applied` 表示 robust-z 是否参与本次
判定；单位工作量模式还会输出 `normalized_ms_per_work_unit` 与
`cohort_median_normalized_ms_per_work_unit`。传输告警还包含
`estimated_excess_ms`、`dynamic_excess_threshold_ms`、`temporal_self_z`、
`temporal_peer_z` 和 `temporal_samples`，用于解释各层去噪结果。stdout 应由
日志采集系统接管。

### 9.4 原始 rank 记录调试

发布环境使用 `STRAGGLER_DEBUG_RECORDS=0|1|auto`。0 完全关闭；1 对每条有效记录始终
输出；auto 在内存中维护默认 64 MiB 的全局环形缓冲，首次收到已通过 iteration
状态机顺序检查的慢 iteration 后，只回放并继续输出对应 JOB。它连续看到默认 3 个正常
iteration 后关闭；持续慢时继续流式采集直到恢复，内存缓冲仍有界。stdout 日志应由部署环境轮转。

auto 启停分别输出 `straggler_auto_debug_started` 和
`straggler_auto_debug_stopped`。事件包含触发/当前 iteration、停止原因、回放记录数与
字节数，以及因容量被淘汰的累计记录数和字节数。前置缓冲按估算的字符串及条目保留字节
严格淘汰最旧记录；不会无界增长。累计淘汰数跨越 1、2、4、8…阈值时输出
`straggler_auto_debug_records_dropped` 聚合事件。JOB 过期 GC 同时清理其缓冲、
活动会话状态。

Analyzer 的 `--debug-records` 默认关闭。打开后，每条通过 `MetricRecord::is_valid()`
校验的输入都会在进入 iteration/cohort/history 处理前，以
`event=straggler_raw_metric` 额外输出一行 JSON。原始协议对象保存在 `record` 字段中，
外层同时保存 `agent_hostname` 和 `batch_sent_at_ns`。因此输出也会包含随后被判为重复、
迟到或已 finalize 的有效输入，这正是线上的原始接收视图。

分析同 cohort peer 时必须同时匹配 `job_id`、`window_id`、`pp_rank`、`ep_rank`、
`region`、`model_layout_signature`、`iteration_id`、`microbatch_id`、
`num_microbatches`、`vp_stage` 和 `call_index`；`work_units` 不属于 CohortKey。可先提取：

```bash
jq -c 'select(.event == "straggler_raw_metric") | .record' analyzer.log > raw-metrics.jsonl
```

该模式同步增加每条记录的 JSON 序列化与 stdout 写入。以 `(9).log` 对应规模估算，
1619 个 iteration 会额外产生约 15.7 万行，因此只应短时启用，不应用作万卡任务的
常态日志。跨节点分析不应使用 `timestamp_ns` 直接排序，因为各 rank 时钟未保证同步。

## 10. Node Agent 设计

### 10.1 UDS 接收

每台训练节点启动一个 Agent。所有本机 rank 向同一个 Unix datagram socket 非阻塞发送。Agent 对收到的数据执行 JSON 解析和 MetricRecord 校验，无效数据静默丢弃。

### 10.2 批量转发

满足以下任一条件时 flush：

- 缓存记录数达到 `batch_size`；
- `flush_ms` 定时器触发；
- Agent 收到 Ctrl-C 准备退出。

iteration_wall_time 进入高优先级有界队列，其他记录进入普通有界队列。TCP 断线采用指数退避重连，未确认批次会重发；队列满时 fail-open 丢弃并累计统计，绝不反压训练 rank。

### 10.3 Socket 路径安全

启动时：

1. 创建 socket 父目录；
2. 使用 `symlink_metadata` 检查现有路径；
3. 仅当目标是真正的 Unix socket 时删除陈旧路径；
4. 普通文件、目录和符号链接会导致 Agent 明确报错，不会被删除。

bind 成功后记录 socket 的 `(device, inode)`。退出时只有当前路径仍是 Unix socket 且身份与启动时一致才删除，避免旧 Agent 删除新 Agent 的 socket 或误删替代文件。

## 11. Analyzer 设计

### 11.1 CohortKey

只有以下字段完全相同的样本才会比较：

```text
job_id
window_id
pp_rank
ep_rank
region
model_layout_signature
iteration_id
microbatch_id
num_microbatches
vp_stage
call_index
```

`expert_dp_rank` 不进入 CohortKey，因为同一个 PP+EP 位置的不同 Expert-DP
副本正是要互相比较的对象。`work_units` 也不进入 CohortKey；它是分析权重，
不能再作为要求精确相等的分组维度。

### 11.2 窗口完成条件

每个 cohort 保存：

- `first_seen`：第一条记录抵达时间；
- `records`：按 global rank 去重的 MetricRecord。

满足任一条件后 finalize：

```text
unique_record_count >= expected_per_cohort
或
now - first_seen >= window_timeout
```

只有样本数达到 `min_samples` 才进入统计分析。ready cohort 按 `window_id` 排序后处理，避免 HashMap 遍历顺序扰乱 rank 历史。

### 11.3 已完成窗口墓碑

finalize 后将完整 CohortKey 写入墓碑表。接收路径在创建 WindowState 前查询墓碑，命中时丢弃迟到或重复记录。

墓碑保留时间为：

```text
max(4 * window_timeout, 60 seconds)
```

定时器周期性清理过期墓碑，以限制长期内存增长。超过墓碑 TTL 的极端迟到数据不属于正常 TCP 重连时延范围；生产环境仍应通过网络隔离和覆盖率监控发现异常链路。

### 11.4 工作量归一化、Median 与 MAD

Cohort 建立后再选择分析值，不要求各 rank 的 `work_units` 精确相同：

```text
local_expert_compute 或 region 名包含 d2h/h2d
且 cohort 内所有 work_units > 0：
    analysis_value = elapsed_ms / work_units
    analysis_mode  = elapsed_ms_per_work_unit

其他 region，或上述 cohort 任一 work_units == 0：
    analysis_value = elapsed_ms
    analysis_mode  = elapsed_ms
```

因此 Expert 计算比较的是单位 token/元素耗时，传输区域比较的是单位 byte 耗时。
如果需要归一化的 cohort 中出现零工作量，整组统一回退到原始耗时，避免在同一
cohort 中混合不同量纲；该情况累计到
`cohorts_zero_work_units_fallback`。

名称包含 H2D/D2H 且 `work_units < transfer_min_bytes` 的记录在接收计数后直接
过滤，不创建 cohort 或 history。默认边界为 16 MiB（16777216 bytes）且包含
边界；debug 模式仍输出这些有效 raw record。

对一个 cohort 始终计算 `analysis_value` 的 median、MAD 和 robust-z，随后根据
配置的期望 cohort 大小自动选择判定方法：

```text
expected_per_cohort == 2 且收到 2 条记录：
    detection_method   = pairwise_ratio
    comparison_baseline = min(analysis_value)
    ratio               = analysis_value / comparison_baseline
    bad                 = ratio >= effective_ratio_threshold
    robust_z_applied    = false

其他 cohort：
    detection_method   = median_mad
    comparison_baseline = median(analysis_value)
    ratio               = analysis_value / comparison_baseline
    bad                 = ratio >= effective_ratio_threshold
                          AND robust_z >= robust_z_threshold
    robust_z_applied    = true

H2D/D2H：effective_ratio_threshold = transfer_ratio_threshold（默认 2.0）
其他区域：effective_ratio_threshold = ratio_threshold（默认 1.30）
```

`pairwise_ratio` 的告警与慢迭代候选携带 `pair_peer`。钉钉慢迭代告警以纵向 Markdown
文字块展示身份与判定数据：每个候选包含受影响 rank、global/local/PP/EP/expert-DP rank、
hostname、`host_ip`、peer、region、scope、ratio、额外耗时、解释度、坏窗口以及
signal/impact 置信度。单项 NodeAlert 分为受影响 rank 与 pair peer 两个文字段落。
median/MAD cohort 没有唯一 pair，因此 `pair_peer` 为空或省略，并在钉钉中显示“无固定 pair”。
`host_ip` 由 Analyzer 以 TCP 对端地址覆盖填充；它是
Analyzer 实际观察到的源 IP，在 NAT 或代理环境下不保证等于物理机管理 IP。
正文保留可直接阅读、搜索和复制的纵向文字；慢迭代消息末尾可附动态 rank 前向耗时
柱状图。图表使用全部已收到的原始前向采样，不受文字机器 Top 3 或 rank 候选 Top-K
截断。正常对照仅来自此前最近 4 个正常迭代；按 PP 动态选取变化明显的阶段，并保留
阶段内较正常的 rank 作为对照，不将图表差异解释为因果证明。

### 设备计算退化融合

Analyzer 以 `job_id + hostname + global_rank + window_id` 汇合计算证据。主证据为
`mlp_compute`、`local_expert_compute`、`attention_core_compute`；
`optimizer_update_compute` 只是辅助证据。一个窗口只有在至少两个不同主 region 到齐后
才会被评估，其中最强 ratio 必须达到 `--ratio-threshold`（默认 1.30），第二主证据
必须达到 `--device-corroborating-ratio-threshold`（默认 1.10），并在 Median+MAD
模式下分别通过 robust-z。连续 `--required-bad-windows`（默认 3）个已评估窗口才产生
`suspected_device_compute_degradation`；单主 region 窗口为 inconclusive，不推进也不
清空 streak。连续 3 个已评估健康窗口关闭 episode。

该状态机不依赖 iteration slowdown 门控，避免真实计算吞吐退化因尚未达到 80% 整体
迭代增幅而静默。单 region `NodeAlert` 仍写入结构化日志，但设备计算 region 不以它
直接触发外部通知。没有频率、温度、功耗和 ECC 遥测时，融合结果只能称为“疑似设备
计算性能退化”，不能确认降频或具体硬件故障。

其中 robust-z 始终按以下公式计算并输出，便于诊断：

```text
median   = median(analysis_value)
MAD      = median(abs(analysis_value - median))
robust_z = (analysis_value - median) / (1.4826 * MAD + epsilon)
epsilon  = max(abs(median) * 1e-9, f64::EPSILON)
```

两样本场景中 MAD robust-z 的慢样本上限约为 `0.6745`，因此不能作为有效门槛；
pairwise 分支直接比较慢值/快值，并继续依靠 `required_bad_windows` 提供时间确认。
只有明确配置 `expected_per_cohort=2` 才会启用该分支；大 cohort 因丢包只收到
两个样本时不会误切换为 DP2 策略。

对于名称包含 H2D/D2H 的传输 region，peer 判定之后还要通过时序去噪。先计算：

```text
estimated_baseline_ms = comparison_baseline * work_units
excess_ms             = max(0, elapsed_ms - estimated_baseline_ms)
self_log              = log(analysis_value)
peer_log_ratio        = log(ratio)
```

每个 rank 保存健康的 `self_log`、`peer_log_ratio` 和 `excess_ms` 基线。基线达到
`temporal_min_samples` 后计算历史 median/MAD：

```text
self_z = (self_log - historical_median(self_log)) /
         max(1.4826 * historical_MAD(self_log), log(1.01))

peer_z = (peer_log_ratio - historical_median(peer_log_ratio)) /
         max(1.4826 * historical_MAD(peer_log_ratio), log(1.01))

dynamic_excess_threshold_ms = max(
    transfer_min_excess_ms,
    historical_median(excess_ms)
      + temporal_z_threshold * 1.4826 * historical_MAD(excess_ms)
)
```

传输信号必须同时满足 peer ratio/robust-z、动态绝对门槛、self-z 和 peer-z。
未完成时序基线预热时仍可作为弱候选进入 iteration correlation，但不会形成传输
高置信度 NodeAlert。确认异常的样本不写回健康基线，避免故障把阈值逐步抬高。

`comparison_baseline` 小于等于 0 时不分析该 cohort。告警里的
`cohort_median_ms` 始终是原始 `elapsed_ms` 中位数；单位工作量模式额外输出
`normalized_ms_per_work_unit` 和
`cohort_median_normalized_ms_per_work_unit`。`ratio` 使用告警中的
`comparison_baseline`，是否应用 robust-z 由 `robust_z_applied` 明确表示。
Analyzer stats 使用 `cohorts_analyzed_raw`、
`cohorts_analyzed_per_work_unit`、`cohorts_zero_work_units_fallback`、
`cohorts_analyzed_median_mad` 和 `cohorts_analyzed_pairwise_ratio` 说明实际采用的
归一化与检测路径；`records_received` 包含全部有效非 timing 记录，
`records_filtered_below_min_bytes` 统计未进入传输分析的小记录。

### 11.5 上下文历史、连续证据与 episode

传输 region 的状态容量按以下完整上下文键维护：

```text
job_id + hostname + global_rank + region
+ provider + model_layout_signature + vp_stage + call_index + transfer_work_units_bucket
```

`work_units_bucket` 是向上取整的二进制数量级，仅对传输 region 生效。不同调用点和
明显不同传输大小的历史分别保留，因此采样轮转离开某个调用点再返回时无需重新预热；
这些状态仍统一受 `max_rank_histories` 和 rank-history TTL 约束。某个上下文自身收到
乱序窗口时，才会清空该上下文的统计基线、连续证据和 episode 状态。
非传输 compute region 继续使用 `job_id + hostname + global_rank + region`，不会因为
本地层调用点数量扩大 history 基数。

每次观测：

1. 要求 `window_id` 严格大于该 rank/region 上一次已处理窗口；
2. 重复或乱序会清空该上下文的旧历史；
3. 将完成全部去噪后的 `signal_bad` 放入长度不超过 `history_windows` 的队列；
4. 从队尾向前统计连续 `true` 数量；
5. 当前为坏且连续数量达到 `required_bad_windows` 时开启一个告警 episode；
6. episode 激活期间不重复输出 NodeAlert；连续
   `episode_recovery_windows` 个干净观测后关闭，之后的新异常才能再次告警。

例如 `坏、好、坏、好、坏` 不会告警；`好、好、坏、坏、坏` 在阈值为 3 时告警。

这里使用“连续已观测窗口”而不是要求 `window_id + 1`，因为 rank 侧允许 `sample_every_windows > 1`。TCP 序列缺口、UDS/有界队列丢弃和主动降采样在协议层无法完全区分，因此告警必须同时关注 `cohort_received / cohort_expected`。

### 11.6 作业级迭代影响门控

设置任一 iteration timing 变量后，通用适配包装
`megatron.training.training.train_step()`。只设置 overrun ratio 或 warmup、未设置
`MCORE_STRAGGLER_EXPECTED_ITERATION_MS` 时，global rank 0 收集前
`MCORE_STRAGGLER_ITERATION_WARMUP` 个成功 iteration 的主机墙钟耗时。第 1 个观测直接
丢弃，以排除首次编译、缓存初始化和内存分配；其余观测取中位数，作为该训练进程后续
固定使用的预期时间。校准 iteration 不发送 timing，从下一次成功 iteration 开始判断。
中位数还能降低后续单次抖动对基线的影响；默认收集 5 轮并使用第 2～5 轮，自动模式下
warmup 必须至少为 2。显式设置预期时间会覆盖自动基线，并维持原来的 warmup 跳过语义。

X1W Kimi 的 `train()` 使用模块局部 `musa_patch.training.train_step()`，平台适配器也会
包装这个实际调用入口。只有 global rank 0 使用 `time.perf_counter_ns()` 记录主机墙钟
耗时；不插入 accelerator Event、collective、barrier 或新的 `synchronize()`。

X1W 各版本的训练循环不保证存在 post-step 同步。适配器在模块局部 `train_step`
入口开始计时，成功返回时结束并推进采样窗口，通过非阻塞 UDS 发送
`region=iteration_wall_time`。该值是主机侧调用耗时，不保证覆盖尚未完成的异步设备工作；
设备耗时由独立 Event 采样记录。适配器不包装或新增同步调用，异常退出的 step 不上报。

Analyzer 使用任务随记录携带的理论值和允许超出比例计算：

```text
overrun_ratio = actual_iteration_ms / expected_iteration_ms - 1
slow          = overrun_ratio >= configured_overrun_ratio
```

例如理论值 26000 ms、允许超出 0.80 时，实际值必须达到 46800 ms 才进入慢迭代
状态。理论值由训练进程显式配置或自动学习，而不是配置在 Analyzer 上，因此同一个
Analyzer 能同时接收不同模型和 JOB_ID。

Analyzer 还按 JOB 维护 iteration 慢速 streak；默认
`required_slow_iterations=5`，只有 iteration ID 严格连续且每轮都满足 slow 判定时才累加。
正常轮或 ID 跳变重置计数，重复/乱序 timing 被忽略且不推进 streak。这是 Analyzer
告警门控，不改变训练侧和 Node Agent 的采样。

rank 相对检测与作业影响采用以下组合：

| 迭代影响 | rank 证据 | 动作 |
| --- | --- | --- |
| 正常 | 有或无 | 输出 timing/NodeAlert JSON，不发送迭代钉钉通知 |
| 超阈值但 streak 未满 | 有或无 | 输出 timing 和 diagnostic（含候选），不输出 slowdown/钉钉 |
| 连续严重变慢且 streak 已满 | 有 | 输出 slowdown，分别附前向/直接路径与下游同步等待候选，各自按不同 rank 取 Top-K |
| 连续严重变慢且 streak 已满 | 无 | 输出 slowdown，标记未定位并提示排查通信、数据和 optimizer |

Analyzer 会为同一 `JOB_ID + iteration_id` 暂存 timing 和受影响 rank 条目，允许来自不同 Agent 的两类 TCP batch
记录乱序到达。连续慢轮数达到门槛后，当前 iteration 默认等待 5 秒再通知，使对应 cohort
有时间 finalize。timing/slowdown JSON 与钉钉正文都会携带当前连续数和要求值。
条目不要求已经形成 NodeAlert；所有 ratio 大于 1 的样本都可进入分组 Top-K。前向/直接路径使用独立的 `iteration_forward_top_k`（默认 12），下游 loss 等待使用 `iteration_top_k`（默认 3），optimizer、device/iteration 同步等辅助证据使用 `iteration_auxiliary_top_k`（默认 3）。三组各自排序，避免辅助观测或 loss 等待挤掉前向/EP 线索。同一 rank 可在不同组分别出现，以保留阶段差异。每项携带
`attribution_role`、`attribution_scope`，pairwise 模式额外携带 `pair_peer`。
`high_confidence=true` 表示统计信号通过 peer/temporal/absolute/streak 门槛；
它和解释度都不直接证明故障源。Analyzer 将采样点的单次额外耗时乘以
`max(num_microbatches, 1)` 得到 `projected_iteration_excess_ms`，并计算：

```text
explanation_ratio  = projected_iteration_excess_ms /
                     max(actual_iteration_ms - expected_iteration_ms, epsilon)
impact_confidence  = high_confidence &&
                     explanation_ratio >= min_explanation_ratio
```

slowdown JSON 输出 `signal_confidence_candidates`、`impact_confidence_candidates` 和最大
解释度。`high_confidence_candidates` 继续等于统计信号高置信度数量；为兼容既有消费者，
`causal_confidence` 与 `causal_confidence_candidates` 保留字段，当前分别为 `false` 和 `0`；
同步等待、统计异常和解释度都不构成故障源的因果证明。解释度是可能超过 100% 的外推估计。
钉钉只使用“受影响 rank”“高解释度关联”和 `impact_confidence`，不再称为根因候选。
单位工作量条目的估算额外耗时为 `elapsed_ms - comparison_baseline * work_units`，
原始耗时模式为 `elapsed_ms - comparison_baseline`。

慢迭代诊断还独立输出 `topology_residual_candidates`。对 `forward_callback_span`，Analyzer
使用每 rank 的历史中位数计算有符号耗时变化，在每个 PP 内按主机聚合同一主机上不同 EP rank
的变化中位数，再与其他主机的中位数比较。主机偏离达到
`max(25 ms, 4.5 × 1.4826 × peer-host MAD)` 并同方向连续至少 3 轮，才显示为拓扑残差候选。
检测包含高于和低于同 PP 主机变化的两侧偏离；低侧偏离可能表示该机进入同步点的时间与同伴
不同，不能据此认定它是源或等待方。该候选不增加 `high_confidence`、`impact_confidence` 或
`causal_confidence` 计数，仅作为机器级排查线索。钉钉最多输出 3 台不同主机，按残差绝对值与
自适应阈值的比值排序；同一主机若出现在多个 PP，只保留得分最高的 PP 项。再与 rank 候选按
主机合并，拓扑偏离机器优先展示，每台机器只摘要最强 rank 证据；原始 JSON 保留完整 rank 列表。
没有拓扑偏离时，高置信的前向路径或直接计算证据优先于 loss callback 和同步等待候选；解释度只在
证据类别相同时参与排序。

未设置理论迭代时间、但设置了 overrun ratio 或 warmup 时，会安装计时 hook 并自动学习
基线；三个 iteration 变量全空或配置非法时，hook 停用，NodeAlert 保持原来的直接通知
行为。iteration 状态同样具有 TTL
和硬容量上限；stats 的 `iteration_gate` 给出正常/慢迭代、候选抑制和
有/无高置信度定位的通知计数。`train_step()` 计时覆盖 forward、backward 和 optimizer，
不包含其外部的 evaluation、checkpoint 保存或日志处理。

当 Analyzer 配置 `--suppressed-anomaly-log` 时，统计信号已经形成 episode、但
iteration 未达到慢阈值的 hook 候选会写入独立 JSONL。事件名为
`straggler_hook_anomaly_suppressed`，抑制原因为
`iteration_below_threshold`。只有 episode 首次确认的候选会写入；同一 iteration
按 `hostname + global_rank + region` 去重并保留更强候选，数量受
`--suppressed-anomaly-max-candidates-per-iteration` 限制。timing 与候选的跨 Agent TCP
到达顺序不影响结果；慢 iteration 会清除待写候选，避免与正式 slowdown 重复落盘。

该文件使用追加 JSONL，并在写入下一行会超过
`--suppressed-anomaly-max-bytes` 时轮转为 `.1`、`.2` 等备份，最多保留
`--suppressed-anomaly-retained-files` 个。stats 中
`hook_anomalies_recorded`、`hook_anomalies_write_failed`、
`hook_anomalies_dropped_capacity` 和 `hook_anomaly_log_rotations`
分别反映写入、失败、容量丢弃和轮转次数。日志写失败会记录到 stderr，但不会中止检测。

## 12. 11904 卡拓扑计算

对 `tp1-pp31-ep8-cp1`：

```text
training DP = world / (TP * PP * CP)
            = 11904 / 31
            = 384

Expert DP   = training DP / EP
            = 384 / 8
            = 48
```

因此固定 `pp_rank + ep_rank` 后的同构 cohort 期望大小是 48，而不是节点数或 248。

固定 batch 时 micro-batch 数为：

```text
global_batch_size / (micro_batch_size * training_DP)
```

实现实际读取每次 `forward_step()` 的 `num_microbatches`，因此支持 ramp-up batch size。

## 13. 构建与安装

```bash
cd /path/to/straggler-observer/rust
cargo build --release --workspace

cd ../python
python -m pip install --no-deps -e .
```

不安装 Python 包时：

```bash
export PYTHONPATH=/path/to/straggler-observer/python/src:$PYTHONPATH
```

建议将 Rust 二进制部署到所有训练节点和管理节点的固定只读目录，例如 `/opt/straggler/bin`。

## 14. 推荐部署顺序

### 14.1 启动 Analyzer

```bash
/opt/straggler/bin/straggler-analyzer \
  --bind 10.0.0.10:39091 \
  --expected-per-cohort 48 \
  --min-samples 36 \
  --window-timeout-ms 5000 \
  --ratio-threshold 1.30 \
  --transfer-ratio-threshold 2.0 \
  --robust-z-threshold 5.0 \
  --history-windows 5 \
  --required-bad-windows 3 \
  --required-slow-iterations 5 \
  --transfer-min-bytes 16777216
```

Analyzer 应运行在训练作业之外的管理节点。若必须共节点部署，应绑定专用 CPU 和内存，并避免与训练 rank 争用核心。

以上阈值是部署示例和保守起点，不是对所有模型、并行布局和集群规模都成立的生产推荐值。小规模降频或延迟注入实验中使用的宽松阈值只用于验证采集、传输和告警链路，不得直接外推到生产。

### 14.2 每节点启动一个 Agent

```bash
export MCORE_STRAGGLER_SOCKET=/tmp/straggler-${SLURM_JOB_ID}.sock

/opt/straggler/bin/straggler-node-agent \
  --socket-path "$MCORE_STRAGGLER_SOCKET" \
  --analyzer-addr 10.0.0.10:39091 \
  --batch-size 64 \
  --flush-ms 250 \
  --max-datagram-bytes 4096 &
```

不要让每个 GPU rank 启动一个 Agent。推荐使用 Slurm 每节点一个 task 的独立 step、prolog 或受监督的 systemd scope。

### 14.3 启动训练

```bash
export MCORE_STRAGGLER_SOCKET=/tmp/straggler-${SLURM_JOB_ID}.sock
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=tp1-pp31-ep8-cp1-v1
export MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS=1
export MCORE_STRAGGLER_QUEUE_CAPACITY=32
export MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS=30

python -m megatron_straggler_patch.launcher \
  /path/to/Megatron-LM/pretrain_gpt.py \
  --log-straggler \
  [MEGATRON ARGS ...]
```

`--disable-straggler-on-startup` 在当前无控制端口实现中表示全程关闭。

## 15. 配置参考

### 15.1 Rank 环境变量

| 变量 | 默认值 | 建议 | 说明 |
| --- | --- | --- | --- |
| `MCORE_STRAGGLER_AGENT_SOCKET` | 无 | X1W 使用 | 优先级高于 legacy 名称 |
| `MCORE_STRAGGLER_SOCKET` | `/dev/shm/...` | 显式设置 | Agent UDS 路径 |
| `MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE` | `unknown` | 必须设置 | 隔离不同模型布局 |
| `MCORE_STRAGGLER_QUEUE_CAPACITY` | `32` | 32–128 | rank pending Event 上限 |
| `MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS` | `1` | 先 1 后调高 | 采样窗口步长 |
| `MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS` | `30` | 大于最长正常 step | Event 等待超时 |
| `MCORE_STRAGGLER_EXPECTED_ITERATION_MS` | 空 | 自动模式留空 | 固定 `train_step()` 毫秒值；留空且另两项至少设置一项时自动学习，7 秒填写 `7000` |
| `MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO` | 启用后 `0.80` | 按业务容忍度设置 | 允许相对理论值超出的比例；可单独设置以启用自动模式 |
| `MCORE_STRAGGLER_ITERATION_WARMUP` | 启用后 `5` | 5 或更高 | 自动模式总校准轮数，首轮丢弃、其余取中位数；最小为 2；显式模式下为跳过轮数 |
| `MCORE_STRAGGLER_COMPAT_CONTEXT_REGION` | 空 | 通常不要设置 | 恢复包含通信的旧 context 计时 |
| `MCORE_STRAGGLER_EXTRA_HOOKS` | 空 | 谨慎使用 | JSON 额外 hook 配置 |

无效额外 hook JSON 会被标记为 skipped，不会终止训练。环境变量中的整数和浮点值仍应由部署系统做格式校验。

### 15.2 Agent 参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--socket-path` | 必填 | 本机 UDS 路径 |
| `--analyzer-addr` | 必填 | Analyzer TCP 地址 |
| `--batch-size` | 64 | 最大逻辑批次记录数 |
| `--flush-ms` | 250 | 定时 flush 周期 |
| `--max-datagram-bytes` | 4096 | 单条 rank UDS 接收缓冲区 |
| `--max-frame-bytes` | 65536 | 单个 TCP JSON frame 上限；逻辑批次超限时自动二分 |
| `--send-queue-capacity` | 256 | 普通批次有界队列 |
| `--priority-queue-capacity` | 64 | iteration timing 高优先级有界队列 |
| `--reconnect-initial-ms` | 100 | TCP 首次重连退避 |
| `--reconnect-max-ms` | 5000 | TCP 重连退避上限 |
| `--ack-timeout-ms` | 5000 | 处理完成 ACK 超时，超时后重连重发 |
| `--stats-interval-ms` | 5000 | Agent transport stats 输出周期 |

### 15.3 Analyzer 参数

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--bind` | `0.0.0.0:39091` | TCP 监听地址 |
| `--max-frame-bytes` | 65536 | 单个 TCP frame 硬上限 |
| `--ingest-queue-capacity` | 4096 | TCP 接收任务与分析循环之间的有界批次队列 |
| `--max-tcp-connections` | 4096 | 同时连接硬上限 |
| `--max-agent-sequences` | 100000 | Agent 去重序列状态硬上限，另受 TTL 清理 |
| `--agent-sequence-ttl-ms` | 3600000 | Agent 去重序列状态保留时间 |
| `--expected-per-cohort` | 48 | 完整 cohort 样本数 |
| `--min-samples` | 8 | 超时后允许分析的最少样本 |
| `--window-timeout-ms` | 5000 | cohort 等待时间 |
| `--ratio-threshold` | 1.30 | 非传输区域的相对基线倍率阈值；1.30 表示至少慢 30% |
| `--device-corroborating-ratio-threshold` | 1.10 | 设备融合中第二个主计算 region 的最低倍率 |
| `--transfer-ratio-threshold` | 2.0 | H2D/D2H 相对基线倍率阈值 |
| `--robust-z-threshold` | 5.0 | Median+MAD 模式的 robust-z 阈值；DP2 pairwise 不应用 |
| `--history-windows` | 5 | 每 rank/region 历史容量 |
| `--required-bad-windows` | 3 | 连续坏观测阈值 |
| `--transfer-min-bytes` | 16777216 | H2D/D2H 进入 cohort 分析的最小单次字节数 |
| `--transfer-min-excess-ms` | 0.10 | H2D/D2H 相对 peer 的最小绝对额外耗时地板 |
| `--temporal-baseline-windows` | 32 | 每 rank 当前传输上下文的健康基线容量 |
| `--temporal-min-samples` | 8 | 启用传输 self/peer 时序判定所需基线样本数 |
| `--temporal-z-threshold` | 5.0 | 传输 self 和 peer log-ratio 历史 robust-z 门槛，同时用于动态 excess MAD 倍数 |
| `--episode-recovery-windows` | 3 | 激活 episode 关闭前所需连续干净观测数 |
| `--min-explanation-ratio` | 0.05 | 受影响 rank 成为慢迭代高解释度关联所需最低比例 |
| `--debug-records` | false | 输出每条有效原始 rank 记录；仅用于短时诊断 |
| `--auto-debug-records` | false | 首次慢 iteration 自动回放并采集对应 JOB；与 `--debug-records` 互斥 |
| `--auto-debug-buffer-bytes` | 67108864 | auto 模式全局前置环形缓冲字节上限 |
| `--auto-debug-recovery-iterations` | 3 | auto 会话关闭所需连续正常 iteration |
| `--auto-debug-post-alert-iterations` | 3 | 已弃用；兼容旧命令，不再截断故障窗口 |
| `--max-pending-cohorts` | 0（自动） | `PP × EP × region_slots × concurrent_windows × 2`，最小 1024；正值显式覆盖 |
| `--max-finalized-tombstones` | 0（自动） | `PP × EP × region_slots × ceil(finalized_TTL/window_ms) × 2`，最小 10000 |
| `--max-rank-histories` | 0（自动） | `world_size × region_slots`，默认限制在 200000～500000；正值显式覆盖 |
| `--topology-world-size` | 1 | 自动 history 公式的 world size；发行脚本传入节点数×每节点卡数 |
| `--topology-pp` / `--topology-ep` | 1 / 1 | 自动 cohort 容量公式的 PP、EP |
| `--capacity-region-slots` | 32 | 每个 PP×EP 预留的 region/context 槽位 |
| `--capacity-concurrent-windows` | 8 | pending 同时保留窗口预算 |
| `--capacity-window-ms` | 1000 | finalized cohort 速率预算中的窗口周期 |
| `--max-active-jobs` | 10000 | 活跃 job 跟踪上限 |
| `--finalized-ttl-ms` | 60000 | 墓碑 TTL 下限，实际不小于 4 倍窗口超时 |
| `--rank-history-ttl-ms` | 1800000 | history 无更新后的 TTL |
| `--job-idle-ttl-ms` | 3600000 | job 无数据后的整体清理 TTL |
| `--state-gc-interval-ms` | 1000 | 状态 GC 周期 |
| `--max-iteration-states` | 50000 | `JOB_ID + iteration_id` 门控状态硬上限 |
| `--iteration-state-ttl-ms` | 300000 | timing/候选关联状态 TTL |
| `--iteration-correlation-wait-ms` | 5000 | 慢 iteration 等待候选乱序到达的时间 |
| `--required-slow-iterations` | 5 | 同一 JOB 严格连续慢 iteration 的告警门槛 |
| `--iteration-top-k` | 3 | slowdown 告警最多携带的候选数 |
| `--iteration-forward-top-k` | 12 | slowdown 告警最多携带的前向/直接路径 rank 数 |
| `--iteration-auxiliary-top-k` | 3 | slowdown 告警最多携带的 optimizer/device 同步辅助 rank 数 |
| `--suppressed-anomaly-log` | 未启用 | 被正常 iteration 门控抑制的 hook episode 独立 JSONL 路径 |
| `--suppressed-anomaly-max-bytes` | 67108864 | 活跃 JSONL 的轮转上限（字节） |
| `--suppressed-anomaly-retained-files` | 5 | 最多保留的轮转备份数 |
| `--suppressed-anomaly-max-candidates-per-iteration` | 64 | 每个正常 iteration 最多写入的去重候选数 |

应保证 `required_bad_windows <= history_windows`、
`temporal_min_samples <= temporal_baseline_windows`，否则 Analyzer 启动失败。
当 `expected-per-cohort=2` 时，`min-samples` 必须为 2，防止单条残缺
cohort 被分析并重置 rank 的连续坏历史。

传输 history 的基数大致随“活跃 rank × 传输 region × 已采样上下文”增长。生产部署应
观察 stats 中的 `rank_histories` 与 `rank_histories_evicted_capacity`；后者持续增长表示
基线在容量淘汰后反复预热，需要在可接受 RSS 范围内提高 `--max-rank-histories`。

### 15.4 生产阈值与自动校准

生产环境不应要求使用者在作业启动前人工找到一组通用的 `ratio_threshold`、
`robust_z_threshold` 和 `required_bad_windows`。这些低层统计参数会随 cohort
大小、模型结构、micro-batch 数、采样区域、调用点轮转周期和硬件代际变化。
期望大小为 2 的 cohort 自动使用 pairwise ratio，不应用 cohort robust-z；传输
region 再用有方向的 peer log-ratio 历史和 rank 自身历史补充时序统计。更大的 cohort
使用 Median+MAD。两样本方法的横截面证据仍弱于 DP30 等大 cohort，必须依靠动态
绝对门槛、时间基线、注入演练和误报预算验证，不能把小规模验收参数直接外推到数千卡训练。

当前实现已有作业级理论 iteration 影响门控，但 rank 定位仍使用固定阈值和严格连续
坏观测，因此必须注意以下耦合：

- site 每经过 `num_microbatches` 个采样窗口轮换一次；
- 不同层和调用点对降频、访存或通信异常的敏感度不同；
- history 当前按 `job_id + hostname + global_rank + region` 聚合，不区分 `call_index` 和 `analysis_mode`；
- 一个正常观测会立即中断 streak；
- 大规模作业同时执行大量比较，即使单次误报概率很低，也会产生不可接受的告警量。

因此，类似 `ratio=1.05、robust-z=1、required=1` 的配置只适合故障注入和端到端通路验收。生产上线前，当前版本至少应经过以下阶段：

1. **Warm-up**：训练初期只采集不告警，覆盖稳定训练阶段的主要 micro-batch 和本地调用点；
2. **Shadow**：使用候选阈值记录判定分布，但不触发外部故障处置；
3. **分 region 校准**：分别评估 compute、D2H 和 H2D，不强制共享阈值；
4. **规模化回放**：按生产 cohort 大小评估每小时误报数、漏报率和首次发现延迟；
5. **注入验收**：注入已知 rank 的计算降速、降频和传输延迟，确认告警主要定位目标 rank；
6. **渐进启用**：先只告警，再接入自动化处置，并保留快速回退开关。

长期目标是将用户配置从低层统计阈值提升为业务目标，例如“最小可关注性能下降比例”“每作业每小时误报预算”和“最大允许发现延迟”。Analyzer 应据此自动完成：

- 按 `region + layout + parallel ranks + call site + analysis_mode` 建立可比基线；
- 同时使用相对差异、robust score 和绝对耗时影响，忽略统计显著但业务影响极小的变化；
- 使用 K-of-N、EWMA 或 CUSUM 等时间证据，避免严格连续窗口与 site 轮转相互冲突；
- 按作业规模控制多重比较带来的误报，例如使用告警预算、异常排名或 FDR；
- 使用 `suspected -> confirmed -> recovering -> recovered` 状态机，并对同一异常执行去重和冷却；
- 输出候选 rank、ratio、robust-z、绝对差值和被哪个门槛过滤，支持事后回放和自动校准。

这些能力尚未由当前 Analyzer 实现。在完成自动校准和告警状态机之前，文档中的固定阈值只能视为显式、可审计的过渡配置，而不是免调参的生产策略。

## 16. 额外 Hook 扩展

示例：

```bash
export MCORE_STRAGGLER_EXTRA_HOOKS='[
  {
    "path": "my_package.layers:PureCompute.forward",
    "region": "custom_compute",
    "work_units": "numel",
    "require_execution_context": true
  }
]'
```

约束：

- `path` 和 `region` 必须是非空字符串；
- `work_units` 只能为 `numel`、`nbytes` 或 `zero`；
- `require_execution_context` 必须是 JSON boolean；
- hook 方法必须是纯本地计算或明确的本地数据传输；
- 不要包围 collective、send/recv、wait、barrier 或包含它们的高层函数；
- region 名称应稳定，长度不超过 128；
- 新 region 上线前应明确使用原始耗时还是单位工作量耗时，并验证 `work_units`
  的单位在所有 rank 上一致。当前自动归一化适用于精确名称
  `local_expert_compute` 以及名称包含 `d2h`/`h2d` 的 region；其他自定义
  compute region 使用原始耗时。

新增协议字段时必须同步修改 Python dataclass、Rust protocol、兼容默认值和两侧测试。破坏性字段变更必须提升 `schema_version`。

## 17. 告警消费与监控

建议日志系统解析 Analyzer stdout，并至少建立以下监控：

- 每 region 的 `cohort_received / cohort_expected`；
- 每节点 UDS 发送丢弃率；
- rank pending queue full 次数；
- Event timeout 和 query failure 次数；
- Agent 进程存活、TCP 重连、未确认重试、队列丢弃与 sequence gap；
- Analyzer 窗口数量、历史键数量和进程 RSS；
- state 中五类状态的当前量/上限，以及 resource_counters 是否增长；
- `iteration_gate` 中 timing、normal/slow、候选抑制及有/无高置信度定位计数；
- 每 region 的 `cohorts_analyzed_raw`、`cohorts_analyzed_per_work_unit`、
  `cohorts_zero_work_units_fallback`、`cohorts_analyzed_median_mad` 和
  `cohorts_analyzed_pairwise_ratio`；

Analyzer 每次输出 straggler_analyzer_stats 时会 best-effort 读取 Linux /proc/self/status 的 VmRSS，以 KiB 写入 state.rss_kib。也可用 ps -o pid,rss,%mem,cmd -C straggler-analyzer 独立核对。建议状态使用率达到 80% 或任一容量淘汰计数增长时告警。
- 告警关联的 MUSA/GPU 频率、温度、功耗、ECC、PCIe 与 NUMA 数据。

### 17.1 钉钉通知

慢迭代通知默认在后台生成 PNG 柱状图，使用 Rust 渲染和内嵌中文字体。
发布启动器默认将图片写在 `analyzer.log` 同一目录；直接重定向输出时也自动检测日志
目录。`STRAGGLER_DINGTALK_CHART_DIR` 可覆盖保存位置；无法检测日志目录时回退到
`$OUTPUT_DIR/straggler-charts`，否则 `./straggler-charts`。消息末尾列出每张图的服务器
绝对路径。可选的 `STRAGGLER_DINGTALK_CHART_BASE_URL` 指定目录的 HTTP(S) 图片
服务地址。Webhook 本身不能上传本地 PNG；未提供图片地址时正常保存图片并发送路径，
配置地址后额外附 Markdown 图片。服务器文件路径在钉钉里仅显示为文字。
设置 `STRAGGLER_DINGTALK_CHART_ENABLED=false` 可关闭图表和对应缓存。
图表只在通过冷却和入队后绘制；绘图失败继续发送文字，图片文件最多保留 128 张。
数据缓存有独立的作业、待关联迭代、rank 和调用样本上限，并跟随作业 TTL 清理。

在 Analyzer 进程环境中设置 `STRAGGLER_DINGTALK_WEBHOOK` 即可启用钉钉自定义机器人
通知；未设置或为空时保持关闭。Webhook 是密钥，应通过 Kubernetes Secret、Slurm
受保护环境文件或等价凭据系统注入，不要写进 Git、命令行参数和日志。Analyzer 使用
HTTPS，并且不会在启动或错误日志中打印 URL。

未设置理论迭代时间时，通知仍是 Analyzer 输出 `NodeAlert` 后的附加动作。设置理论值
后，NodeAlert 只作为定位证据：正常 iteration 不发钉钉；严重变慢的 iteration 发送一条
job 级通知，带实际/理论耗时、超出比例和 Top-K hostname/rank/region。没有候选时也会
通知并标记“未定位”，避免通信、数据或 optimizer 类退化静默。消息标题及正文都含
“发现”，满足机器人的关键词安全设置。

发送路径与检测路径隔离：检测线程只向 256 条有界 Tokio channel 执行非阻塞
`try_send`，HTTP 由单独 worker 处理；队列满或 worker 关闭时只丢通知，不丢 JSON
告警，也不回压 Agent/训练。每轮 HTTP 请求单次超时 10 秒，失败最多再重试两次，
轮内退避为 500 ms 和 1500 ms。整轮失败后消息仍保留在 worker 中，轮间按 5 秒开始
指数退避并封顶 60 秒，直到同一消息发送成功。worker 使用 FIFO，因此当前消息恢复前，
后续不同 key 的已入队消息会等待；同 key 在 pending 期间不会重复入队。

旧 NodeAlert 按 `(JOB_ID, hostname, global_rank, region, alert_type)` 冷却，iteration slowdown
按 `JOB_ID` 冷却。可用以下变量调整，设为 0 可关闭冷却：

```bash
export STRAGGLER_DINGTALK_WEBHOOK='https://oapi.dingtalk.com/robot/send?access_token=<secret>'
export STRAGGLER_DINGTALK_COOLDOWN_SECONDS=300
```

`straggler_analyzer_stats.dingtalk` 提供 `enabled`、`enqueued`、`sent`、`failed`、
`recovered_after_retry`、`pending_delivery`、`suppressed_cooldown`、
`suppressed_pending`、`dropped_queue_full`、`dropped_queue_closed`。`failed`
累计“耗尽三次 HTTP 请求”的失败轮数，不再表示消息永久失败；`recovered_after_retry`
表示经历过失败后最终补发成功的消息数，`pending_delivery` 是正在重试或排队的条数。
`suppressed_pending` 表示 cooldown 已过或关闭、但相同 key 仍待发送而被合并的次数。

可靠补发仅覆盖已被 channel 接纳且 Analyzer 进程仍存活的消息；它不是磁盘 outbox。
进程重启不会恢复内存队列，队列已满时的新通知仍会被丢弃并计入 `dropped_queue_full`。

告警解释顺序：

1. 先检查 cohort 覆盖率；
2. 确认 layout 和 execution fields 一致，并检查 work_units 单位及归一化模式；
3. 检查同一 hostname 上是否多个 rank 同时变慢；
4. 对照硬件频率、温度和链路遥测；
5. 必要时注入可控延迟复现，而不是仅依赖单次线上告警。

## 18. 故障模式与处理

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| 没有任何指标 | detector 未启用、provider 不可用、hook skipped | 检查 `--log-straggler`、安装结果和设备 Event API |
| rank 有指标但 Analyzer 无数据 | Agent 未启动、UDS 路径不一致、TCP 被阻断或持续重连 | 对照 socket 环境变量和 Agent 参数 |
| cohort_received 很低 | TCP sequence gap、UDS/队列丢弃、rank hook 覆盖不完整或 execution fields 不一致 | 检查 Agent、网络和 cohort key |
| `local_expert_compute` 单位工作量回退增长 | 某些 rank 上报 `work_units=0` | 检查 token 工作量提取与 hook 输入 |
| Agent 拒绝 socket 路径 | 路径已被普通文件/符号链接占用 | 检查配置，不要手工强删未知文件 |
| 不产生连续告警 | `required_bad_windows` 太高或历史容量太小 | 检查两个参数及正常窗口是否中断 streak |
| 没有 iteration timing | 尚未完成自动 warmup、实际 train_step 入口未包装、rank0 UDS 丢包 | 检查 warmup 设置、capability 中 Megatron/X1W train_step 状态和 rank0 stats |
| slowdown 无 rank 候选 | 瓶颈可能在通信、数据、optimizer，或计算 cohort 尚未完成 | 检查 Top-K 等待时间、覆盖率及外部遥测 |
| CUDA Graph 下无 compute 指标 | replay 不再执行 Python wrapper | 改用 graph 内 Event 或 graph 外稳定边界 |
| Event timeout 增长 | step 太长、设备异常或 report 推进不足 | 调大超时并检查设备与训练进度 |

## 19. 验收流程

### 19.1 开发机测试

```bash
PYTHONPATH=python/src python -m unittest discover -s python/tests -v

cd rust
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

覆盖重点包括：

- Event 延迟 query 和重试；
- micro-batch/site 轮转；
- launcher 脚本目录导入；
- 非法额外 hook fail-open；
- Analyzer 连续坏 streak；
- finalized window 拒绝迟到数据；
- Agent 不删除普通文件；
- Agent 只清理自己绑定的 socket。

### 19.2 单设备 MUSA 探测

```bash
python python/tools/x1w_musa_probe.py
```

期望输出：

- `provider` 为 `musa`；
- `region` 为 `checkpoint_d2h`；
- `elapsed_ms > 0`；
- `work_units` 等于 staging tensor bytes。

### 19.3 小规模集群

1. 启动一个 Analyzer；
2. 每节点启动一个 Agent；
3. 运行固定 batch 的短训练；
4. 确认每个核心 region 的 cohort 覆盖率；
5. 对单卡注入可控计算延迟或降频；
6. 确认连续阈值前不告警、达到阈值后只定位目标 hostname/rank；
7. 停止 Agent 或 Analyzer，确认训练不中断；
8. 对比 patch 开关前后的 tokens/s、step p50/p99 和 CPU 利用率。

### 19.4 扩容到生产

扩容前必须确认：

- `expected_per_cohort` 按实际 TP/PP/EP/CP 计算；
- `model_layout_signature` 在所有 rank 一致且版本化；
- 管理网允许 Agent 到 Analyzer 的 TCP；
- Analyzer stdout 已接入日志系统；
- 对低覆盖率和进程退出配置告警；
- 完成至少一次真实慢节点注入演练。
- 已完成 warm-up 和 shadow 观测，并按实际规模评估误报预算；
- 验收参数与生产参数分离，自动化处置未复用宽松的通路验证阈值；
- 已检查 `required_bad_windows` 与 micro-batch/site 轮转周期的关系。

## 20. 安全与资源边界

- Analyzer 应绑定受控管理网地址，不要暴露到公网；
- UDS 路径应位于作业专属目录或包含 job ID；
- Agent 会拒绝删除非 socket 路径；
- TCP 当前无消息级鉴权，网络侧必须限制发送源；
- Analyzer 仍是单进程内存状态，应监控周期统计中的 state.rss_kib 和各状态使用率；
- pending、墓碑、rank history、iteration gate 和活跃 job 均有默认硬上限及 TTL；达到容量时淘汰最旧观测状态并累计 resource_counters；
- 训练 rank 队列满时丢指标，不得通过扩大到无界队列解决；
- Analyzer/Agent 应限制 CPU 与内存，避免争用训练资源。

## 21. 已知限制与后续方向

建议按优先级推进：

1. 在已有 iteration warm-up/候选日志之上增加 shadow 模式和自动阈值校准；
2. 用 K-of-N、EWMA 或 CUSUM 替代与 site 轮转耦合的严格连续 streak；
3. 增加告警状态机、去重、冷却、恢复事件和作业级误报预算；
4. 增加显式 job-end 协议，使作业结束后无需等待空闲 TTL；
5. 将现有 Analyzer JSON 自监控接入统一指标系统；
6. 为 TCP 链路增加 mTLS/消息认证和跨 Analyzer 重启的持久确认状态；
7. 为小工作量固定开销和非线性算子增加分桶或回归归一化模型；
8. 增加 Analyzer 双实例、状态持久化和故障切换；
9. 支持 graph 内 Event 或更稳定的 CUDA Graph 外采样点；
10. 在可信边界不足的部署中增加消息认证；
11. 增加真实 MUSA optimizer H2D 集成测试，而不只使用 fake stream。
12. 为 `ENABLE_ASYNC_CKPT=1` 的 DLrover flash-checkpoint 增加独立 D2H staging 适配。

任何优化都必须优先保持“训练路径无 collective、无 synchronize、无阻塞回压”这一核心边界。

### 21.1 压力注入回归验证中发现的两个具体盲区（2026-10 日志复核）

通过真实训练日志（jb-aitrain-163560564344248960）结合 `replay-pressure`
注入工具复核三类压力（`kernel_stress.py --mode compute/hbm`、
`transfer_stress.py --direction h2d/d2h`）对定位能力的影响，确认了两个与条目 7
相关、但此前未被量化记录的具体风险：

- **`batch_h2d` 在标准训练配置下对 `transfer_min_bytes` 默认值 100% 不可见**。
  `forward_step`/`get_batch_on_this_tp_rank` 中单次 H2D 拷贝的真实负载通常只有
  数十 KiB 量级（示例日志中稳定为 32768 bytes），远低于默认 16 MiB 边界，因此
  `records_filtered_below_min_bytes` 会吞掉该 region 的全部记录——cohort 从不
  建立，任何打在输入 batch H2D 路径上的传输类压力（含真实 PCIe 争抢）都不会
  被分析，也不会体现在 `decisions_*`/`alerts_*` 任一计数器中。在为条目 7 设计
  分桶/回归归一化模型时，应同时允许按 region 配置独立的最小字节边界（而非仅
  一个全局 `transfer_min_bytes`），否则修复小工作量归一化后这类 region 仍会在
  过滤阶段被提前丢弃。
- **流水线/EP 同步传播会让同机其他 rank 的前向回调耗时高于注入 rank**。因此
  `forward_callback_span` 用来呈现前向/EP 路径异常并按独立 Top-K 保留；它不能单独
  将其中耗时最大的 rank 标为故障源。`loss_callback_span` 独立归入下游等待候选，
  不与前向候选争夺展示名额。根因标记仍要求同一 rank 至少两个主计算 region 出现
  自身历史退化和 peer 异常；若无这类直接佐证，报告路径影响并保持根因未定位。

短故障诊断使用 `straggler_iteration_diagnostic`，结构与 slowdown 相同，但不触发通知；
`diagnostics_emitted` 与正式 `notifications_emitted` 分开统计。每轮关联等待后只输出一次。
内部候选容量默认 256，通过 `--iteration-candidate-capacity` 调整；展示分为前向/直接路径、下游 loss 等待、辅助/同步三组，各组按不同 rank 取 Top-K。`optimizer_update_compute` 不算前向证据，`forward_device_span` 不算 loss 等待证据。`forward_callback_span` 可参与自身历史分析和前向路径候选排序，但只有多个主计算 region 的自身退化证据才能把 rank 标为 `suspected_source`；`loss_callback_span` 只作为下游影响展示。
