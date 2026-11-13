# 部署与诊断手册

部署命令、平台适配、告警输出与验收细节。项目概览见 [README](../README.md)，设计原理与配置参考见 [设计与运维指南](design-and-operations.md)。

## 构建

```bash
cd /home/yang/135-data/data/a100-megatron/straggler-observer/rust
cargo build --release --workspace

cd ../python
python -m pip wheel --no-deps . --wheel-dir ../dist
python -m pip install --force-reinstall --no-deps ../dist/megatron_straggler_patch-0.1.0-py3-none-any.whl
```

wheel 将启动文件安装到当前解释器的 `site-packages` 根目录，普通 Python 和
torchrun worker 启动时都会自动注册监听；首次导入 Megatron 时才加载观察器。
同一个纯 Python wheel 支持 Python 3.8–3.15：3.8–3.14 使用 `.pth`，3.15 使用
同名 `.start` 启动入口。这是启动方式的版本分工，并非要求 Python 3.15 才能运行。
构建依赖会按解释器版本选择兼容的 setuptools；安装已构建 wheel 不需要构建工具。
启动文件均登记在 wheel 的 `RECORD` 中，`pip uninstall megatron-straggler-patch`
会一起移除。`MCORE_STRAGGLER_AUTO_INSTALL=0` 可临时关闭自动接入。

开发时也可以 `pip install --no-deps -e .`，或把 `python/src` 加入 `PYTHONPATH`；
这两种方式不安装自动启动文件，继续使用 launcher 或显式导入 `auto`。
单独解压 wheel 后仅添加 `PYTHONPATH` 不会执行 `.pth`，应使用 pip 安装到 worker
实际使用的 Python 环境。`python -S` 禁用了 `site`，同样不会自动启用观察器。

制作 Kimi-K2/X1W 可分发包时运行：

```bash
RELEASE_LABEL=stat-denoise ./scripts/release/kimi_k2/package_release.sh
```

脚本会构建 release 二进制，在 `dist/` 生成 `.tar.gz` 和 `.sha256`，并校验归档内容与
checksum。包名固定追加本地构建日期 `YYYYMMDD`；工作区有未提交改动时再增加
`-dirty`。也可以通过 `RELEASE_DATE` 指定日期，通过 `VERSION` 指定日期前的基础
版本。包内 `RELEASE-METADATA` 记录版本、发布日期、UTC 构建时间、Git revision 和
工作区状态。详细选项可运行脚本的 `--help`。

### Tag CI

GitLab CI 只在推送 Tag 时创建流水线。流水线会执行 Python/Shell 校验、Rust
格式检查、Clippy 和全部测试，然后构建 release 二进制并调用同一个发布脚本。
最终的 `.tar.gz` 与 `.sha256` 会上传到 Generic Package Registry，并自动创建与
Tag 同名的 GitLab Release；可以从 `Deploy → Releases` 直接下载。流水线也会在
`package-release` Job Artifacts 中保留一份制品作为构建记录。
`python-test` Job Artifacts 另外提供包含自动启动入口的 `.whl`。

推荐使用语义化版本 Tag：

```bash
git tag -a v0.1.0 -m "Release v0.1.0"
git push gitlab v0.1.0
```

CI 生成的包名仍会按照现有约定附加 UTC 构建日期，例如
`straggler-observer-v0.1.0-20261009.tar.gz`。

## 11904 卡部署参数

`tp1-pp31-ep8-cp1` 下，训练数据并行大小是
`11904 / (TP * PP * CP) = 11904 / 31 = 384`。EP=8 在这个 DP 轴内切分，
所以 Expert DP 是 `384 / 8 = 48`。同一个 `pp_rank + ep_rank` 的同构
Analyzer cohort 不是 248，而是 48 个 Expert-DP 副本。

普通固定 batch 配置的 micro-batch 数为
`global_batch_size / (micro_batch_size * 384)`；实际实现从每次
`schedules.forward_step()` 的 `num_microbatches` 和 `current_microbatch` 读取，
因此也支持 ramp-up batch size。cohort 进一步固定
`region + layout + iteration + microbatch + vp_stage + call_index`；`work_units`
不再参与严格分组，而是在分析阶段用于工作量归一化：

```bash
/opt/straggler/bin/straggler-analyzer \
  --bind 10.0.0.10:39091 \
  --expected-per-cohort 48 \
  --min-samples 36 \
  --ratio-threshold 1.30 \
  --transfer-ratio-threshold 2.0 \
  --robust-z-threshold 5.0 \
  --transfer-min-bytes 16777216 \
  --history-windows 5 \
  --required-bad-windows 3 \
  --required-slow-iterations 5
```

Analyzer 最好运行在训练作业之外的可观测/管理节点。若只能放在训练节点，
应绑定 CPU 和内存资源，并避免与 rank 争用核心。它不需要 GPU/MUSA。

每台训练节点启动一个 Agent，所有本机 rank 共用一个 socket：

```bash
export MCORE_STRAGGLER_SOCKET=/tmp/straggler-${SLURM_JOB_ID}.sock
/opt/straggler/bin/straggler-node-agent \
  --socket-path "$MCORE_STRAGGLER_SOCKET" \
  --analyzer-addr 10.0.0.10:39091 \
  --batch-size 64 \
  --flush-ms 250 &
```

在 Slurm 中应使用“每节点一个 task”的独立 step 或 prolog 启动 Agent；不要让
每个 GPU rank 各启动一个 Agent。Agent/Analyzer 异常只会丢观测数据，不会
回压或中止训练。

## 启动未修改的 Megatron 入口

Patch 必须早于 `pretrain_gpt.py` 导入，因为原入口在模块加载时保存了
`StragglerDetector` 实例。安装 wheel 后已自动满足这个顺序，可直接运行原训练命令：

```bash
export MCORE_STRAGGLER_SOCKET=/tmp/straggler-${SLURM_JOB_ID}.sock
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=tp1-pp31-ep8-cp1-v1
export MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS=1
export MCORE_STRAGGLER_QUEUE_CAPACITY=32
export MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS=30

# 不设置 EXPECTED：丢弃第 1 轮，取第 2～5 轮的中位数作为预期时间。
export MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO=0.80
export MCORE_STRAGGLER_ITERATION_WARMUP=5
# 可选：显式覆盖自动基线。26000 ms 超出 80% 即 actual >= 46800 ms。
# export MCORE_STRAGGLER_EXPECTED_ITERATION_MS=26000

python /path/to/Megatron-LM/pretrain_gpt.py \
  --log-straggler \
  <其余原训练参数>
```

分布式训练同样直接使用原 `torchrun ... pretrain_gpt.py --log-straggler ...` 命令。
`.pth` 负责安装观察器，不修改训练参数；`--log-straggler`、采样配置以及
Agent/Analyzer 的启动仍按原方式提供。源码或 editable 安装继续使用
`python -m megatron_straggler_patch.launcher SCRIPT [ARGS ...]`。

### 单机 4 卡 A100 快速验收

仓库提供了一键脚本，默认使用相邻目录的 `../Megatron-LM`，构建两个 Rust
二进制，启动本机 Analyzer 和 Node Agent，再以 `TP=1, PP=1, DP=4` 运行 mock
训练：

```bash
MEGATRON_ROOT=/path/to/Megatron-LM \
bash scripts/run_a100_4gpu.sh
```

该拓扑的四个 rank 属于同一个 Analyzer cohort，因此
`expected-per-cohort=min-samples=4`。训练日志、Agent 日志和 Analyzer 告警写入
`logs/<job-id>/`。重复运行且不需要重新编译时可设置 `SKIP_BUILD=1`；其余训练参数
可以追加在脚本命令末尾，环境变量 `TRAIN_ITERS`、`MASTER_PORT`、
`RATIO_THRESHOLD` 和 `REQUIRED_BAD_WINDOWS` 也可覆盖默认值。Analyzer 只输出告警，
健康运行且没有慢卡时 `analyzer.log` 只有启动行是正常现象。

### TP1-PP2 的 DP2/DP4 验收

同一份脚本通过 `DP_SIZE` 切换两种拓扑：

```bash
# 4 卡：TP1-PP2-DP2
DP_SIZE=2 MEGATRON_ROOT=/path/to/Megatron-LM bash scripts/run_a100_tp1_pp2.sh

# 8 卡：TP1-PP2-DP4
DP_SIZE=4 MEGATRON_ROOT=/path/to/Megatron-LM bash scripts/run_a100_tp1_pp2.sh
```

脚本会把 `expected-per-cohort` 和 `min-samples` 设置为 DP size。DP2 自动使用
`pairwise_ratio`，按慢值/快值比较且不把 robust-z 作为门槛；DP4 使用
`median_mad`。两种方法都继续要求 `required-bad-windows` 个连续坏观测。
默认 global batch 为 16，因此 DP2 每个 iteration 有 4 个 micro-batch，DP4 有
2 个。

`--disable-straggler-on-startup` 在当前无控制端口实现中表示全程关闭，不要同时
使用。现有 `--straggler-ctrlr-port` 和 `--straggler-minmax-count` 仅为 CLI/API
兼容保留，不参与新分析。

## Micro-batch 和本地调用点轮转

外置 patch 包装 `schedules.forward_step()` 来发布执行元数据，并采样
`forward_device_span`；该包络可能包含通信等待，仅用于观察受影响路径。
hook 动态包装本次传入的 `forward_step_func` 及其返回的 `loss_func`，分别采样
`forward_callback_span` 和 `loss_callback_span`，不依赖训练脚本中的函数名称。
平台包装器若把 scheduler 签名变成 `(*args, **kwargs)`，hook 按标准 scheduler
约定从第 0 个位置参数读取回调；关键字传入仍按名称识别。启动 `straggler_capabilities`
的 scheduler 条目会附带 `callback_binding`，其中 `mode=positional_fallback`、
`positional_index=0` 表示已启用该兼容分支。有已知固定位置参数但缺少回调参数名时，
不会猜测固定参数的含义。启动诊断说明绑定策略，实际采集仍需核对 rank stats/Analyzer。
嵌套的计算/D2H hook 能读到：

```text
iteration_id, microbatch_id, num_microbatches, vp_stage
```

第 k 个实际采样窗口选择：

```text
target_microbatch = k % num_microbatches
target_site       = (k // num_microbatches) % observed_local_sites
```

`observed_local_sites` 是该 region 已看到的 `(vp_stage, call_index)` 集合。因此先
轮转覆盖所有 micro-batch，再轮转到下一个 VP chunk/本地层调用点，同时仍保持
每个 region 每个采样窗口只有一对 Event。`optimizer_d2h` 不属于某个 micro-batch，
其这些字段为 `-1/0`。

三个 forward/loss 区段各自申请采样资格；完整 forward 未被选中不会关闭内部回调采样。
`loss_callback_span` 仅在 scheduler 实际执行 loss 时产生，非最后 PP/VP stage 没有该记录
是正常现象。`loss_func=None` 和 `collect_non_loss_data=True` 不产生 loss 样本。
前向回调的返回值必须是普通二元 tuple/list 才会包装 loss；其他形式原样返回，且每次
hook 安装最多警告一次。loss 的返回值（含两项或三项形式）和训练异常均原样传递。

两个新 region 的 `work_units=0`，按原始耗时比较。`forward_callback_span` 标为
`forward_path_ep_coupled`，用于识别前向/EP 路径异常；`loss_callback_span` 标为
`downstream_sync_wait`，只描述下游影响。它们记录当前设备流上的 Event 区段，不额外
同步，不能解释成纯计算或纯通信时间。不同 region 的 VP/site 轮转可能选择不同调用，
不能跨调用相减；即使调用一致，scheduler 自身处理和异步执行也使三者不保证可加。
慢迭代告警分别保留前向/直接路径、下游 loss 等待、optimizer/device 同步辅助候选，避免不同阶段互相挤掉线索。
callback 可参与路径判断，但不会单独把 rank 标成 `suspected_source`。

若入口由另一个 Python 模块控制，也可以在导入 Megatron 训练入口前执行：

```python
import megatron_straggler_patch.auto  # 注册自动 import hooks
```

观察器会在目标模块导入完成后自动挂载内置 hook；已加载模块会立即补挂。
无需手工指定挂载时机，也无需为 `TEGroupedMLP` / `SequentialMLP` 分别配置 hook。
wheel 已负责自动启用；仅源码/editable 方式需要 launcher 或上面的入口导入。

启动时尚未加载的模块在 `straggler_capabilities` 中显示
`pending:module-not-imported`，加载后会输出更新的 capability 记录。
未使用的可选实现保持 pending 是正常现象；模块存在但目标方法不匹配则显示
`skipped:<ExceptionType>`。诊断不会为了查看签名主动加载模块。

## X1W MUSA 平台适配

X1W 的 `musa_patch` 必须先于 Megatron/Transformer Engine 相关模块加载。
安装 wheel 后，如果原训练入口已经先导入 `musa_patch`，观察器会等平台补丁执行完毕，
再自动选择 X1W 适配器；不会在平台初始化中途包装即将被替换的函数。
如果原入口依赖专用 launcher 来导入 `musa_patch`，仍需保留专用 launcher。
MetaX fused-kernel 修复、X1W native 的 reload/LayerNorm 等兼容动作也仍由相应
launcher 或原训练环境负责，`.pth` 不主动选择或加载这些平台补丁。
专用适配层按以下顺序启动：

```text
import musa_patch
→ 安装通用 StragglerDetector 和 compute hooks
→ 安装 batch H2D 与 MoE metadata D2H 作用域 hook
→ 向 megatron.training.training 与 musa_patch.training 注入同一个 stimer
→ 安装当前 Megatron 和旧 X1W async-checkpoint D2H hook
→ 安装 X1W CPU optimizer H2D hook
→ 执行原训练入口
```

源码目录布局：

```text
/mnt/zccl-bucket/000987/yangrudan/x10000/
├── straggler-observer/
└── megatron_async_save/
    ├── Megatron-LM/
    └── megatron-lm-musa-patch/
```

启动前设置：

```bash
export X1W_ROOT=/mnt/zccl-bucket/000987/yangrudan/x10000
export PYTHONPATH=$X1W_ROOT/straggler-observer/python/src:\
$X1W_ROOT/megatron_async_save/megatron-lm-musa-patch:\
$X1W_ROOT/megatron_async_save/Megatron-LM:$PYTHONPATH
export MCORE_STRAGGLER_AGENT_SOCKET=/tmp/straggler-${SLURM_JOB_ID}.sock
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=tp1-pp31-ep8-cp1-x1w-v1
```

用专用 launcher 运行未修改入口：

```bash
python -m megatron_straggler_patch.x1w_launcher \
  $X1W_ROOT/megatron_async_save/megatron-lm-musa-patch/examples/deepseek-v3/pretrain_deepseekv3.py \
  --log-straggler \
  <其余原训练参数>
```

通用 hook 还会安装作用域传输探针。它不全局统计任意 `.cuda()`、`.item()` 或
`.tolist()`；只有调用位于指定 Megatron 方法内时才尝试 claim：

- `schedules.forward_step()` 调用用户 forward 回调期间，以及新版
  `megatron.core.utils` 或旧版 `megatron.training.utils` 中
  `get_batch_on_this_tp_rank()` 内的 CPU tensor `.cuda()/musa()` 记为 `batch_h2d`；
- `_DeepepManager.get_permuted_hidden_states_by_experts()` 内的 `.item()` 记为
  `deepep_metadata_d2h`；
- `TEGroupedMLP.forward()` 或 `SequentialMLP.forward()` 内的 `.tolist()` 记为
  `expert_metadata_d2h`。

Event 直接包围实际 Tensor 原语，所以 `batch_h2d` 不包含 dataset `next()` 或函数后续
的 TP broadcast。`work_units` 是被采样源 tensor 的字节数；同一 region 每个窗口仍只
记录一对 Event，并通过 micro-batch/site 轮转覆盖重复调用。作用域外的 Tensor 方法只
执行一次 `ContextVar` 空值判断，不创建 Event、不计算字节数，也不改变返回值。CPU 与
accelerator 的判定优先使用真实 `tensor.device.type`；不能依赖 X1W Transformer Engine
重写后对 CPU tensor 也返回 `True` 的 `Tensor.is_cuda`。

现代 Megatron 的 `pretrain_gpt.get_batch()` 会在调用
`get_batch_on_this_tp_rank()` 之前执行 `.cuda()`。入口脚本通过 `runpy` 以
`__main__` 执行，安装阶段无法直接包装这个尚未定义的函数，因此兼容 scope 放在稳定的
`megatron.core.pipeline_parallel.schedules.forward_step()` 外层。它只捕获该 forward
回调内以 CPU tensor 为源的 `.cuda()/musa()`，设备 tensor、broadcast 和普通计算不会
被计为 `batch_h2d`；每个采样窗口仍只接受第一个成功 claim 的 batch copy。

`checkpoint_d2h` 同时尝试当前 Megatron 的
`megatron.core.dist_checkpointing.strategies.filesystem_async.FileSystemWriterAsync`
和旧 X1W 的 `FileSystemWriterAsync_patch`。wrapper 保留原 `staticmethod` 描述符，
统计本 rank 本次 checkpoint staging 的总 tensor 字节数，并包围平台现有的
`tensor.to("cpu", ...)`。这个 region 不属于 micro-batch，执行元数据字段为 `-1/0`；
Event 在下一个 log window 才 query。启用 `ENABLE_ASYNC_CKPT=1` 后改走的 DLrover
flash-checkpoint 不使用这两个类，仍需单独适配其 staging 入口。

`optimizer_h2d` 不包围整个 optimizer step。适配层在
`HybridDeviceOptimizer._register_param_copy_back_gpu_hook()` 注册的平台原生
CPU 参数回拷 post-hook 前后各注册一个轻量 post-hook，并在相同 `_h2d_stream`
上记录 Event：

```text
H2D stream wait dependency → start Event → non_blocking CPU→MUSA copies → stop Event
```

依赖等待先于 start Event 入队，因此 elapsed time 不包含上游默认 stream 的计算；
stop Event 仍延迟到后续 log window 非阻塞 query。每个窗口只采第一个命中的 CPU
sub-optimizer，`work_units` 是该 sub-optimizer 回拷参数的总字节数。未启用 optimizer
CPU offload 时不会产生这个 region。

在训练前可运行单设备真机探测：

```bash
PYTHONPATH=$X1W_ROOT/straggler-observer/python/src:\
$X1W_ROOT/megatron_async_save/megatron-lm-musa-patch:\
$X1W_ROOT/megatron_async_save/Megatron-LM \
python $X1W_ROOT/straggler-observer/python/tools/x1w_musa_probe.py
```

成功时输出一行 JSON，`provider` 应为 `musa`、`region` 应为
`checkpoint_d2h`，并包含非零 `elapsed_ms` 和 `work_units`。

内置区域无需额外配置。自定义区域的 hook 可通过 JSON 注册，在对应模块导入时自动安装：

```bash
export MCORE_STRAGGLER_EXTRA_HOOKS='[
  {"path":"my_package.layers:PureCompute.forward","region":"custom_compute","work_units":"numel","require_execution_context":true}
]'
```

只应 hook 不包含 collective、send/recv、wait 或 barrier 的纯计算方法。`work_units`
可为 `numel`、`nbytes` 或 `zero`。默认要求 hook 位于 pipeline forward 上下文中；
仅对 optimizer 等确定不属于 micro-batch 的区域设置
`"require_execution_context": false`。

## Analyzer 输出

每行是一条节点定位告警，例如：

```json
{"schema_version":1,"job_id":"123","hostname":"train-b","host_ip":"10.0.0.26","alert_type":"compute_slow_node","region":"forward_device_span","global_rank":26,"local_rank":2,"pp_rank":1,"ep_rank":2,"expert_dp_rank":1,"attribution_role":"affected_rank","attribution_scope":"synchronization_coupled","pair_peer":{"hostname":"train-a","host_ip":"10.0.0.18","global_rank":18,"local_rank":2,"pp_rank":1,"ep_rank":2,"expert_dp_rank":0,"elapsed_ms":112.3,"work_units":0},"window_id":19,"iteration_id":47,"elapsed_ms":239.3,"analysis_mode":"elapsed_ms","detection_method":"pairwise_ratio","robust_z_applied":false,"ratio":2.128,"bad_windows":4,"cohort_received":2,"cohort_expected":2}
```

所有 `NodeAlert`、慢迭代 Top-K 和抑制异常文件中的 rank 都统一定义为
**受影响 rank**：它是该采样区段耗时相对 peer/cohort 更大的 rank，不等同于故障注入点、
硬件故障源或通信阻塞源。`attribution_role=affected_rank` 固化这一语义；
`attribution_scope` 说明观测边界：

| attribution_scope | 适用 region | 能否直接当作故障源 |
| --- | --- | --- |
| `forward_path_ep_coupled` | `forward_callback_span` | 用于识别前向及 EP 传播，不能单独证明故障源 |
| `downstream_sync_wait` | `loss_callback_span` | 下游影响位置，不参与故障源排序 |
| `synchronization_coupled` | `forward_device_span`、`iteration_device_span` | 不能；可能主要测到 peer/通信导致的等待 |
| `auxiliary_synchronization_possible` | `optimizer_update_compute` | 不能；optimizer 路径可能包含分布式等待 |
| `direct_compute_observation` | `mlp_compute`、`local_expert_compute`、`attention_core_compute` | 更接近本 rank 计算退化，但仍需硬件遥测确认根因 |
| `direct_transfer_observation` | 名称含 H2D/D2H 的 region | 直接测到该调用变慢；外部竞争进程本身不在采集范围内 |
| `region_observation` | 自定义 region | 取决于 hook 是否包含通信、wait 或同步 |

DP2 的 `pairwise_ratio` 会同时输出 `pair_peer`。钉钉慢迭代告警使用适合聊天框阅读的
纵向 Markdown 文字块：每个候选单独显示受影响 rank、节点、IP、拓扑 rank、peer、ratio、
额外耗时、解释度与置信度；单项 NodeAlert 分别显示受影响 rank 与 pair peer。更大 cohort
使用 median/MAD，没有唯一 pair，因此文字中明确显示“无固定 pair”，不会伪造配对。`host_ip` 由
Analyzer 接收 TCP 连接时读取对端地址并覆盖填充，不依赖 hostname DNS；在 NAT/代理网络下
它表示 Analyzer 实际看到的源 IP。
Analyzer 进程继承的 `OUTPUT_DIR` 非空时，两类告警都会在消息末尾追加该输出目录。
告警正文不使用 Markdown 表格、图片或 emoji 箭头，便于在桌面端与移动端直接阅读、搜索和复制。

大于两个样本的 cohort 需同时满足相对中位数倍率、MAD robust-z 和连续窗口
次数。DP2 使用 peer ratio。H2D/D2H 默认只分析单次工作量不小于
16 MiB（16777216 bytes）的记录，并使用独立的 2.0 倍 ratio 门槛；更小的传输不会
创建 cohort 或 history。对于通过大小和 ratio 门槛的 H2D/D2H，还必须通过绝对
额外耗时、rank 自身历史和配对 log-ratio 历史三层门槛，避免小基线把微秒抖动
放大成慢节点。
`local_expert_compute` 和 D2H/H2D region 在 cohort 内所有
`work_units > 0` 时输出 `analysis_mode=elapsed_ms_per_work_unit`，并附带
`normalized_ms_per_work_unit` 与 cohort 对应中位数；`ratio`、`robust_z`
基于该归一化值。当 `expected-per-cohort=2` 时，Analyzer 自动输出
`detection_method=pairwise_ratio`，`ratio` 使用慢值/快值，且
`robust_z_applied=false`；更大的 cohort 使用 `median_mad`。D2H region 输出
`d2h_slow_node`，H2D region 输出
`h2d_slow_node`，其余输出 `compute_slow_node`。后续可由日志采集系统消费 stdout，再关联 MUSA 频率、温度、
ECC、PCIe/NUMA 等硬件遥测。

单个 compute region 的异常仍会输出上述 `NodeAlert` 供调试，但不会被当作设备故障
直接通知。设备级融合与 iteration 80% 门控相互独立；默认要求两个主 region，最强
`ratio >= 1.30`、第二证据 `ratio >= 1.10`，且适用时都通过 robust-z，连续 3 个
已评估窗口才输出：

```json
{"schema_version":1,"event":"straggler_device_compute_degradation","alert_type":"suspected_device_compute_degradation","job_id":"123","hostname":"train-042","host_ip":"10.0.0.42","global_rank":337,"expert_dp_rank":1,"attribution_role":"affected_rank","attribution_scope":"corroborated_direct_compute","window_id":21,"consecutive_bad_windows":3,"required_bad_windows":3,"strongest_ratio":1.36,"corroborating_ratio":1.14,"evidence":[{"region":"mlp_compute","ratio":1.36},{"region":"attention_core_compute","ratio":1.14}]}
```

该结论只表示多个本地计算区段同步退化。项目不采集硬件遥测，因此不能据此确认
GPU 已降频或断言具体硬件故障；需要与频率、温度、功耗限制、ECC 等外部数据关联。
设备级告警当前只写本地结构化输出，不新增外部通知数据披露。

传输去噪默认参数为：

```bash
export STRAGGLER_TRANSFER_MIN_BYTES=16777216
export STRAGGLER_TRANSFER_RATIO_THRESHOLD=2.0
export STRAGGLER_TRANSFER_MIN_EXCESS_MS=0.10
export STRAGGLER_TEMPORAL_BASELINE_WINDOWS=32
export STRAGGLER_TEMPORAL_MIN_SAMPLES=8
export STRAGGLER_TEMPORAL_Z_THRESHOLD=5.0
export STRAGGLER_EPISODE_RECOVERY_WINDOWS=3
export STRAGGLER_MIN_EXPLANATION_RATIO=0.05
export STRAGGLER_REQUIRED_SLOW_ITERATIONS=5
```

时间基线按 provider、layout、VP stage、call index 和传输 work-unit 数量级隔离；
各上下文独立保留，采样轮转后返回原调用点不需要重新预热。基线就绪后，传输异常必须同时满足 peer 判定、动态绝对
门槛、self robust-z 和 peer log-ratio robust-z。动态绝对门槛为固定噪声地板与
历史 `median(excess)+k*MAD(excess)` 的较大者。持续异常只在 episode 首次确认时
输出，连续 3 个干净观测后才允许下一次告警。

需要比较异常 rank 与同 cohort 的全部正常 peer 时，推荐让 Analyzer 在首次慢 iteration
出现时自动采集对应 JOB。发布安装脚本可在 source 前设置；仓库中的本地 Analyzer
直启脚本（`run_a100_*.sh`、`run_musa_4gpu.sh`）也读取同一个环境变量：

```bash
export STRAGGLER_DEBUG_RECORDS=auto
```

auto 模式始终维护一个默认 64 MiB 的全局有界前置缓冲，但不会常态写出 raw 日志。
现有 iteration 状态机接受某个 JOB 的首次慢 iteration 后，Analyzer 输出
`straggler_auto_debug_started`，回放缓冲中该 JOB 的记录，并只继续输出该 JOB。
连续 3 个正常 iteration 后输出 `straggler_auto_debug_stopped` 并停止。持续慢期间
继续流式写出原始记录，覆盖完整故障窗口；活跃记录不累积在内存中。日志量随故障时长增长，
部署时应配置 Analyzer stdout 日志轮转。缓冲淘汰累计数包含在启停事件的 `buffer_records_dropped_total` 和
`buffer_bytes_dropped_total` 字段中；累计淘汰数跨越 1、2、4、8…阈值时还会输出
`straggler_auto_debug_records_dropped` 聚合事件，避免逐条淘汰刷屏。

`STRAGGLER_DEBUG_RECORDS=0` 完全关闭，`1` 保留原有的始终输出行为。auto 参数可通过
`STRAGGLER_AUTO_DEBUG_BUFFER_BYTES`、`STRAGGLER_AUTO_DEBUG_RECOVERY_ITERATIONS`
调整；`STRAGGLER_AUTO_DEBUG_POST_ALERT_ITERATIONS` 仅为旧启动命令兼容保留，不再截断故障窗口。

Debug 模式仍输出通过协议校验的小传输 raw record；stats 中的
`records_filtered_below_min_bytes` 表示其中有多少条没有进入分析。

打开后，每条通过协议校验的输入记录都会额外输出一行原始 JSON：

```json
{"schema_version":1,"event":"straggler_raw_metric","agent_hostname":"train-02","batch_sent_at_ns":123456,"record":{"job_id":"123","window_id":19,"hostname":"train-02","host_ip":"10.0.0.18","global_rank":10,"region":"batch_h2d","elapsed_ms":0.0635,"work_units":32768,"iteration_id":1901,"microbatch_id":3}}
```

完整 `MetricRecord` 位于 `record` 对象中，可按告警携带的 job、window、region、
PP/EP、iteration、microbatch、VP stage、call index 和 layout signature 找出同 cohort
所有 rank。该模式会把日志量从“stats/告警级”扩大到“每条采集记录级”，并在 Analyzer
接收循环中执行 JSON 序列化和 stdout 写入，只应用于短时诊断；采集完应取消变量或设为
`0`。`timestamp_ns` 来自各 rank，跨节点统计不要假定其时钟完全同步。

设置 `MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO` 或 `MCORE_STRAGGLER_ITERATION_WARMUP`、
但未设置 `MCORE_STRAGGLER_EXPECTED_ITERATION_MS` 时，global rank 0 会测量前
`MCORE_STRAGGLER_ITERATION_WARMUP` 个成功 iteration。第 1 个观测会被直接丢弃，以避免
首次编译、缓存初始化和内存分配污染基线；取其余 warmup 观测的耗时中位数作为本进程
后续运行的预期时间。校准轮不上报 job 级 timing；从下一个成功 iteration 开始使用该
固定基线判断。默认 warmup 为 5，即使用第 2～5 轮；自动模式下必须至少为 2。

也可以显式设置 `MCORE_STRAGGLER_EXPECTED_ITERATION_MS` 覆盖自动基线；此时保持原有
语义，跳过 iteration ID 小于 warmup 的计时。变量单位是毫秒，例如 7 秒必须填写
`7000`，不能填写 `7`。自动校准完成或显式设置后，Analyzer 每轮额外输出一条 job 级
计时记录：

```json
{"schema_version":1,"event":"straggler_iteration_timing","job_id":"123","iteration_id":1901,"actual_iteration_ms":48200.0,"expected_iteration_ms":26000.0,"overrun_ratio":0.8538,"overrun_threshold":0.8,"slow":true,"consecutive_slow_iterations":5,"required_slow_iterations":5}
```

判定公式为：

```text
overrun_ratio = actual_iteration_ms / expected_iteration_ms - 1
slow = overrun_ratio >= configured_overrun_ratio
```

通用 Megatron 包装 `megatron.training.training.train_step()`。X1W Kimi 的训练循环实际
调用模块局部的 `musa_patch.training.train_step()`，因此平台适配器额外包装该入口，并
在 `train_step` 返回后结束计时并推进采样窗口，不依赖后续同步调用。
该值为主机侧调用耗时，不保证覆盖尚未完成的异步设备工作；设备时间仍由 Event 采样。

Analyzer 默认要求同一 JOB 的 iteration ID 严格连续慢 5 轮，才在第 5 轮打开告警门控。
单个 checkpoint 等偶发长迭代仍输出 `straggler_iteration_timing`，但前四轮不会输出
`straggler_iteration_slowdown` 或发送钉钉。正常 iteration 或 iteration ID 跳变会重置
连续计数；重复、乱序 timing 不推进计数。阈值由
`--required-slow-iterations`（Kimi 发布脚本环境变量
`STRAGGLER_REQUIRED_SLOW_ITERATIONS`）配置。

每个慢迭代等待默认 5 秒关联乱序到达的样本。连续轮数不足时输出
`straggler_iteration_diagnostic`（包含候选、证据与连续轮数，不发送钉钉）；达到连续阈值时
输出原有 `straggler_iteration_slowdown` 并进入通知策略。`diagnostics_emitted` 单独统计短故障诊断。
慢迭代候选按“前向/直接路径”“下游 loss 等待”“辅助/同步”分别取 Top-K；同一 rank 可在不同组分别出现，
用于保留阶段差异。`optimizer_update_compute` 属辅助证据，`forward_device_span` 属同步证据，两者不会挤占前向或 loss 配额。条目仍称为“受影响 rank”。其单次额外耗时按 `num_microbatches` 投影到整轮，
并除以迭代相对理论值的总额外耗时得到 `explanation_ratio`。`high_confidence=true`
表示统计信号已确认；只有解释度达到 `STRAGGLER_MIN_EXPLANATION_RATIO` 时，
`impact_confidence=true` 才表示它与本次慢迭代有较强解释关联，而不是已证明的根因。
`causal_confidence` 保留字段兼容，但当前没有足够的因果证据时固定为 `false`，
不再作为 `impact_confidence` 的别名。解释度是采样外推估计，可能超过 100%，不是概率或已验证的耗时分解。

慢迭代告警还会单独给出 `topology_residual_candidates`：Analyzer 对每个 rank 的
`forward_callback_span` 使用已积累的自身历史中位数，计算有符号耗时变化；再按 PP 和主机
聚合各 EP rank 的变化中位数，并与同 PP 的其他主机比较。主机相对残差超过
`max(25 ms, 4.5 × 1.4826 × peer-host MAD)` 且同方向持续至少 3 个连续 iteration，才列为拓扑残差候选。
这个双向检查会同时保留“变化更多”和“变化更少”的主机；后者可能是同步传播线索，也可能是
负载或采样差异。钉钉最多显示 3 台不同主机，按“残差绝对值/阈值”排序，同机多个 PP 只保留
分数最高的一项；再与 rank 候选按主机合并，拓扑残差机器优先，钉钉每台机器只摘要最强 rank
证据；无拓扑残差时，高置信前向/直接计算证据排在 loss/同步等待之前。JSON 仍保留完整 rank
候选。该字段只用于优先排查，不提升 rank 的统计置信度，也不证明故障源。

本地与 Kimi 启动脚本默认把“hook 已形成异常 episode，但对应 iteration 未达到慢阈值”
的记录单独写入 `suppressed-hook-anomalies.jsonl`。该文件不触发钉钉，用于保留被作业级
门控抑制的局部退化证据；只在 episode 首次确认时写入，并在同一 iteration 内按
`hostname + global_rank + region` 去重。无论 hook 候选和 iteration timing 哪个先到，
都会在关联完成后写一次；真正的慢 iteration 不写入此文件，仍走 slowdown 告警路径。

```json
{"schema_version":1,"event":"straggler_hook_anomaly_suppressed","reason":"iteration_below_threshold","job_id":"123","iteration_id":1901,"actual_iteration_ms":28000.0,"expected_iteration_ms":26000.0,"overrun_ratio":0.0769,"overrun_threshold":0.8,"alert_type":"compute_slow_node","hostname":"train-042","host_ip":"10.0.0.42","global_rank":337,"attribution_role":"affected_rank","attribution_scope":"direct_compute_observation","region":"mlp_compute","ratio":1.31,"robust_z":8.4,"high_confidence":true}
```

默认单文件上限 64 MiB，保留 5 个轮转文件，每轮最多记录 64 个候选。直接运行 Analyzer
时必须显式传入 `--suppressed-anomaly-log PATH` 才启用；随仓库提供的启动脚本会默认
启用。对应上限参数为 `--suppressed-anomaly-max-bytes`、
`--suppressed-anomaly-retained-files` 和
`--suppressed-anomaly-max-candidates-per-iteration`。

### 钉钉机器人通知

Analyzer 可异步发送 `NodeAlert` 或作业级迭代变慢告警。Webhook 只从环境变量读取，
不应写入仓库、启动参数或日志：

```bash
# 应由 Secret/凭据管理系统注入真实值
export STRAGGLER_DINGTALK_WEBHOOK='https://oapi.dingtalk.com/robot/send?access_token=<secret>'
# 同一 JOB_ID/节点/rank/region/告警类型的发送冷却时间；默认 300 秒，0 表示关闭冷却
export STRAGGLER_DINGTALK_COOLDOWN_SECONDS=300

/opt/straggler/bin/straggler-analyzer [ANALYZER ARGS ...]
```

慢迭代消息末尾默认生成 rank 前向耗时柱状图。图表使用独立保留的
`forward_callback_span` 原始采样，不受机器 Top 3 或 rank 候选 Top-K 截断；正常对照是
同 rank、同机器、同布局此前最近 4 个正常迭代的中位数，故障期间冻结基线。
同一迭代多个采样回调先取中位数；缺少正常历史时只画本轮值并明确提示。
按自身历史变化同时达到 25 ms 和 20% 来选择需要展示的 PP，保留这些 PP 内的正常
rank 作为对照；没有明显变化或历史不足时展示现有 PP。这是图表展示规则，不改变告警
阈值、机器排名或故障源判定。每张图最多两栏、每栏 32 个 rank，超过时自动分页，
最多 8 张；图中注明实际展示与采样 rank 数，达到采样容量时提示。

使用发布包启动时，图片默认直接保存在 `analyzer.log` 同一目录，钉钉消息末尾列出
每一张 PNG 的绝对路径，无需额外设置图片目录或网址。例如：

```text
/path/to/straggler-logs/JOB/TIMESTAMP/analyzer.log
/path/to/straggler-logs/JOB/TIMESTAMP/straggler-chart-...-iteration-208-1.png
```

直接启动 Analyzer 并将标准输出或错误输出重定向到日志文件时，也会自动检测该文件
所在目录；输出经 `tee` 等管道转发、无法检测日志文件时，回退到
`$OUTPUT_DIR/straggler-charts`（未设 `OUTPUT_DIR` 时为 `./straggler-charts`）。
可用 `STRAGGLER_DINGTALK_CHART_DIR` 覆盖保存位置，或设置
`STRAGGLER_DINGTALK_CHART_ENABLED=false` 关闭图表。目录最多保留 128 张本功能
生成的 PNG，清理不会删除 `analyzer.log` 或其他文件。

消息中的服务器路径是文件位置，钉钉不会将它直接展开成图片。若以后希望在群中直接
看图，再配置 `STRAGGLER_DINGTALK_CHART_BASE_URL` 为图片目录对应的 HTTP(S)
服务地址；只有 Webhook 无法上传本地 PNG。这个选项不启动图片服务器，也不上传到
第三方。不设置它也可正常生成图片和发送完整路径。

绘图由通知 worker 的 blocking 线程执行，使用 Rust 渲染器和内嵌的精简中文字体，
无需在线上安装 Python、Matplotlib 或系统字体。只有接纳入队的告警才绘图，冷却期间
不重复绘图；失败时记录原因并继续发送文字告警。图表缓存最多 4 个作业，每个作业
保留 4 个待关联迭代及 4 个正常迭代，每轮最多 4096 个 rank、每 rank 最多 4 个不同
调用样本，按作业 TTL 清理。图表只覆盖已收到的采样，不能代表没有到达 Analyzer 的
rank；无前向采样时消息明确说明无法生成图表。

未设置或设置为空时不启用钉钉通知。未配置理论迭代时间的旧任务保持原行为，满足
rank 检测条件的 `NodeAlert` 直接通知。配置理论迭代时间后，rank 检测变为辅助定位：

- iteration 正常：保留 JSON 候选，不发钉钉；
- iteration 超阈值但连续数不足：输出 timing 与 iteration diagnostic，保留候选但不发 slowdown/钉钉；
- iteration 连续严重变慢且有候选：发送实际/理论耗时，并分别附前向/直接路径、下游 loss 等待和辅助/同步候选；
- iteration 连续严重变慢但无候选：仍发送 job 级告警，提示检查通信、数据或 optimizer。

当慢迭代只有低置信度条目时，通知把 Top-K 标为“弱相关受影响 rank”；这些条目仅用于
后续排查，不表示对应 rank 或 region 是故障源。

消息标题和正文都含机器人关键词“发现”。iteration 通知按 JOB_ID 冷却，避免同一任务
每轮连续刷屏。

HTTP 发送运行在独立 worker 中，Analyzer 检测主循环只做非阻塞 `try_send`。队列固定
为 256 条；满时只丢弃通知，不影响 JSON 告警、指标接收或训练。单次请求超时 10 秒，
每轮失败后按 500 ms、1500 ms 完成三次请求；整轮仍失败时不会丢弃已入队消息，而是按
5、10、20、40、60 秒（封顶）继续下一轮，直到发送成功。待发送期间同 key 只保留一条，
不会因 cooldown 到期重复堆积；成功后再从成功时间开始正常 cooldown。

stats 的 `dingtalk` 对象会输出 `enabled`、`enqueued`、`sent`、`failed`、
`recovered_after_retry`、`pending_delivery`、`suppressed_cooldown`、
`suppressed_pending`、`dropped_queue_full` 和 `dropped_queue_closed`。`failed`
表示耗尽三次 HTTP 请求的失败轮数，并非消息已永久丢弃。补发是进程内 FIFO 语义；
Analyzer 重启不会恢复内存队列，队列满时尚未接纳的新通知仍会计入 `dropped_queue_full`。

### W&B 实时输出（可选）

#### 三个区域的 Workspace 布局

在 Python 3.10+ 且已登录 W&B 的环境中，从仓库根目录执行一次：

```bash
python -m pip install './python[wandb-workspace]'
megatron-straggler-wandb-workspace \
  --entity cookieyang1112-zhlab --project straggler-observer
```

命令创建名为 `Straggler Observer — 训练概览` 的新 Workspace 视图并输出链接。
W&B SDK 支持 `>=0.25,<0.32`；布局工具使用 `wandb-workspaces>=0.4.2,<0.4.3`，
同时兼容 0.25 的旧 GraphQL transport 与 0.31 的 service API，避免较新布局工具
的依赖将已有 0.25 自动升级。0.4.0/0.4.1 直接导入 `wandb_gql`，不兼容 0.31。
需要固定 0.25 时可安装：

```bash
python -m pip install 'wandb==0.25.0' './python[wandb-workspace]'
```

打开输出链接或在项目的 Workspace 视图选择器中选择该视图；原有视图不会被覆盖。
重复执行会创建新的视图，因此每个项目通常只需执行一次。训练和 exporter 不需要
`wandb-workspaces` 依赖；它只用于一次性设置网页布局，也适用于已有 run。

布局按以下顺序展示，并关闭自动生成面板，避免内部指标重新铺满首页：

- **训练概览**：置顶展开，显示实际/基线耗时、变慢百分比/阈值、超阈值状态和慢迭代诊断选中的 rank 数；横轴为训练 iteration。
- **受影响 rank**：展开，显示最近 1000 条 rank 观测表、按 rank 绘制的前向/本地计算自身历史倍率，以及已有前向耗时 PNG。
- **Analyzer 诊断**：默认折叠，显示常用接收、排队、错误、内存指标及完整事件表。

`analyzer/*` 与 `debug/*` 仍上传，但禁止自动生成面板。诊断区域保留常用的七张图，
其他内部指标可在需要时手动添加。`iteration/slowdown_pct=50` 表示比基线慢 50%，
负值表示比基线快。受影响 rank 表只含异常观测，不是全部正常 rank 的连续采样。
没有告警或 PNG 时对应区域可以为空；图表生成仍受现有 Analyzer 通知配置影响。

专用表直接展示 `self_baseline_ratio`、`ratio`、PP/EP、`cohort_received`、
`self_high_confidence`、`analysis_mode` 和 `attribution_role`。`ratio` 是 peer/cohort 倍率；
比较组只有一个 rank 时恒为 1，此时重点看相对自身历史的 `self_baseline_ratio`。
例如 `9.7` 表示 Analyzer 分析值约为该调用点正常历史的 9.7 倍；单位工作量模式下
该倍率比较的是归一化耗时，不是直接比较原始毫秒。缺少历史时留空，不伪造基线。

`affected_ranks/rank_<N>/<region>/self_baseline_ratio` 与 `elapsed_ms` 来自慢迭代的候选，
由专用面板按正则合并为图，不自动展开为数百个面板。无需配置钉钉或生成 PNG 即可查看。
这些曲线只有候选采样点，不覆盖全部正常 rank；无点不能当作正常或恢复证据。
最多保留 256 条 rank/region 序列以限制指标基数，达到上限时记录
`diagnosis/rank_series_limit_reached=1`；表格仍继续记录候选。
`diagnosis/*` 的 rank 数仅统计选中的候选，并非全作业故障数；自身历史确认也不等于根因确认。

启用 W&B 的启动脚本在未提供任何 iteration timing 配置时，自动启用基线学习，
默认阈值为比基线慢 80%，保留显式配置。旧 run 缺少的百分比和专用 rank 表不能
仅凭布局生成；可用更新后的 exporter 重新导入已有日志到独立新 run，无需重跑训练：

```bash
megatron-straggler-wandb-export \
  --analyzer-log '/path/to/analyzer (23).log' \
  --job-id jb-aitrain-164138959603522176 --once
```

沿用 `WANDB_API_KEY`、`WANDB_BASE_URL`、`WANDB_ENTITY`、`WANDB_PROJECT` 环境变量。
`--once` 读取当前完整日志后刷新 Table/Artifact 并退出；未提供的 PNG 不会凭空生成。
更新布局后重新执行 Workspace 创建命令并打开新链接，旧自动分组视图不会自动改版。

可先预览布局而不联网：

```bash
PYTHONPATH=python/src python -m megatron_straggler_patch.wandb_workspace --dry-run
```

#### 安装和运行

W&B exporter 是独立 Python 进程，只 tail `analyzer.log`，不进入训练 rank、Node Agent
或 Analyzer 的接收与判定路径。基础 observer 仍支持 Python 3.8–3.15；只有启用 W&B
时才要求 exporter 使用 Python 3.10 及以上并预装可选依赖：

```bash
python3.10 -m pip install './python[wandb]'

export STRAGGLER_WANDB_ENABLED=1
export STRAGGLER_WANDB_PYTHON=python3.10   # 未设置时使用 PYTHON_BIN/python3
export WANDB_PROJECT=straggler-observer
export WANDB_ENTITY=<team>                 # 可选
export WANDB_API_KEY=<secret>              # 应由 Secret 注入
```

Kimi-K2 安装脚本以及仓库内 A100/MUSA 启动脚本只在 Analyzer 所在的 rank 0 启动一个
exporter。Python 版本不足、`wandb` 未安装、认证失败或 exporter 退出时，只写
`wandb-exporter.log`/stderr 警告，不改变训练、Agent 或 Analyzer 的返回值。作业启动
期间不会自动执行 `pip install`。

默认使用 W&B online 模式。无外网集群可沿用官方变量写到本地，实验结束后同步：

```bash
export WANDB_MODE=offline
# 训练结束后，在有网络和凭据的环境执行：
wandb sync /path/to/straggler-logs/JOB/TIMESTAMP/wandb/offline-run-*
```

自托管实例使用 `WANDB_BASE_URL`。run 默认名为 `straggler-$JOB_ID-<随机后缀>`，project 未设置时
为 `straggler-observer`；可用 `STRAGGLER_WANDB_RUN_NAME`、
`STRAGGLER_WANDB_GROUP` 和逗号分隔的 `STRAGGLER_WANDB_TAGS` 覆盖展示属性。
每次启动 exporter 都生成随机独立 run ID，并设置 `resume=never`，即使 `JOB_ID` 相同
也不会写入旧 run。自定义名称后也会添加随机后缀，方便在图例中区分。Group 默认仍为
`JOB_ID`，仅用于分组，不合并数据。Artifact 名称同样按独立 run ID 隔离。
`.wandb-exporter-state.json` 仅记录本次运行的游标用于诊断；重启不复用旧游标，
而是将当前日志从开头读取到新 run。不同日志目录的 exporter 使用各自 PID 文件，
不会因为 `JOB_ID` 相同而互相跳过启动。同一日志目录仍只启动一个 exporter。

实时输出包括 iteration timing、NodeAlert、slowdown/diagnostic、设备退化、传播摘要、
Analyzer 状态和新生成的 PNG。事件详情保存在最近 1000 行的 W&B Table 中。
`straggler_raw_metric` 不逐条调用 `wandb.log()`；完整 `analyzer.log`、suppressed JSONL
和图表在 auto-debug 停止及 exporter 正常退出时作为 Artifact 版本上传。因此 W&B
项目应使用受控权限，上传内容保留 hostname、host_ip 和原始日志。

也可绕过启动脚本手动运行：

```bash
megatron-straggler-wandb-export \
  --analyzer-log /path/to/analyzer.log \
  --job-id "$JOB_ID" \
  --chart-dir /path/to/straggler-charts
```

## 性能与失效边界

- Python hook 将观测准备、上下文进入/退出和观测收尾与原训练调用分开。
  观测内部 `Exception` 会停用对应观测路径，并最多记录一次组件错误类型；日志输出本身
  失败也不会抛回训练。原 forward、loss、optimizer 和 train_step 每次调用只执行一次，
  不因观测失败重试，返回值正常返回；原训练异常及退出信号不被观测上下文吞掉或替换。
  覆盖采样申请、Event 收尾、窗口推进、detector 初始化、启动诊断与 MUSA train_step 返回后的计时。后台 exporter 意外失败时停止采样并计入 `query_failures`。
- optimizer H2D 观测只向已有 copy stream 记录 Event，不新增 `wait_stream` 或设备同步。
  观测回调部分注册失败时撤销自身已注册回调，保留训练原有 copy 回调；第三方 optimizer
  无法移除回调时，该观测回调停用为空操作。checkpoint 字节统计不消费训练的 generator
  输入。观测初始化失败会尽量恢复原有 detector/stimer 绑定。
- 每个 region 每个 log window 最多采一次；提高
  `MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS` 可进一步降采样，轮转使用实际采样序号，
  不会因为降采样步长和 micro-batch 数有公约数而永久漏掉某些 micro-batch。
- 非目标调用仍会经过 Python wrapper 和一次采样资格判断；Tensor 传输原语在作用域外
  只读取一次 `ContextVar`。只有目标调用 claim 成功后才计算 `work_units`、创建 Event。
  后台线程只在窗口推进时被唤醒，不做 1ms 轮询。
- 迭代门控只在配置理论值后启用；只有 global rank 0 对 `train_step()` 调用两次
  `time.perf_counter_ns()` 并发送一条非阻塞 UDS 记录，不调用 `cuda.synchronize()`。
  该时间包含 forward/backward/optimizer，但不包含 `train_step()` 外的 checkpoint、
  evaluation 或日志处理。
- rank 侧队列和 UDS 均有界、非阻塞；队列满、socket 不存在、Agent/Analyzer
  宕机时直接丢指标。
- 没有 `torch.distributed` 通信、world barrier、rank 0 聚合和 pynvml。
- Agent→Analyzer 使用持久 TCP、处理后 ACK 和序号重试；训练 rank→Agent 的非阻塞 UDS 仍可在过载时丢样本，应监控两端 transport 统计和 cohort 覆盖率。
- Analyzer v1 是单进程内存状态且无鉴权；应只绑定受控管理网地址。pending、墓碑、
  rank history、iteration gate 和活跃 job 已有默认 TTL/硬上限并输出 RSS/淘汰计数；超大规模长期
  多作业部署仍应增加持久队列和双实例容灾。
- `work_units` 不进入 CohortKey，因此 MoE token 路由差异不会切碎
  `local_expert_compute` cohort。Expert 和 D2H/H2D 默认按
  `elapsed_ms / work_units` 比较；任一记录为 0 时整组回退到原始耗时，并在
  Analyzer stats 中增加 `cohorts_zero_work_units_fallback`。
- 若启用整迭代 CUDA Graph，replay 期间可能不再执行 Python 层 forward hook；这种
  模式需要在 graph 内预埋 Event 或使用 graph 外稳定边界，当前版本应先验证覆盖率。

## MUSA 集群验收

当前开发机没有 `torch_musa` 和 MUSA 设备，已验证 Python 假 Event、Patch 导入、
Rust 单测和本机端到端传输；上线前仍需在 1 节点和小规模多节点依次确认：

1. `torch.musa.Event(enable_timing=True)`、`record/query/elapsed_time` API 与语义兼容。
2. `Event.query()` 不触发设备/stream 同步，且可由窗口触发的后台 Python 线程安全调用。
3. `batch_h2d`、`deepep_metadata_d2h` 和 `expert_metadata_d2h` 的 rank stats 中
   `hook_calls/events_started/samples_exported` 持续增长。
4. D2H/H2D hook 执行时 Event 位于实际传输使用的 stream。
5. 注入单卡降频或可控计算/传输延迟后，hostname 定位正确，正常卡不误报。
6. 对比关闭/开启 patch 的 tokens/s、step p50/p99 与 CPU 利用率，再决定生产采样率。

### 故障源证据

Analyzer 为 attention/MLP/local-expert 建立按 provider、layout、调用点及工作量桶隔离的健康历史；
local-expert 使用单位工作量耗时。候选输出 `self_baseline_ratio` 和 `source_evidence_regions`。
仅当同一 rank/window 至少两个直接计算 region 同时出现自身历史退化和 peer 异常，且至少一个
满足连续异常门槛时，标记 `attribution_role=suspected_source` 并优先展示该 rank 的直接证据。
基线未就绪、仅单一 region、只有同步等待或固定 peer 差异时仍标记 `affected_rank`。
该证据不是因果证明，`causal_confidence` 仍为 false。尚未覆盖的计算阶段、同步到达顺序和
HBM 带宽本身需要额外采集；不能仅凭交换 peer 或增大 Top-K 自动恢复根因定位。
