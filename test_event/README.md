# CUDA Event 500x 开销基准

这个目录是独立测试，不导入也不修改 `straggler-observer` 的既有实现。目标是在单个训练
rank 上对比：

1. `no_events`：不插入观测 Event；
2. `rotating_1x`：每个 iteration 插入 1 对 timing Event，近似当前轮转采样；
3. `amplified_500x`：每个 iteration 插入 500 对 timing Event，即 1000 个
   `torch.cuda.Event` 对象。

生产参数默认是 `global_batch_size=15360`、`dp=32`、`micro_batch_size=1`，所以每个
rank 每个 iteration 有 480 个 microbatch。500 对 Event 会均匀分布到这 480 个
microbatch：每个至少 1 对，额外 20 对随 iteration 轮转。若生产的 micro batch
size 不是 1，必须通过参数传入真实值。

## 在 A100 节点运行

建议先跑默认测试，并保存完整原始数据：

```bash
cd /home/yang/data2/a100-megatron/straggler-observer
python test_event/benchmark_cuda_events.py \
  --global-batch-size 15360 \
  --data-parallel-size 32 \
  --micro-batch-size 1 \
  --event-multiplier 500 \
  --output-json test_event/result-a100.json
```

默认 workload 是每个 microbatch 一次 `1024x1024` FP16 GEMM。它不是 Megatron
模型的替身，而是稳定、可重复的 CUDA launch 载荷，用于隔离 Python/CUDA Event
开销。建议同时用更接近生产 iteration 时长的矩阵大小复测，例如：

```bash
python test_event/benchmark_cuda_events.py \
  --matrix-size 2048 --iterations 20 --repeats 7 \
  --output-json test_event/result-a100-2048.json
```

快速冒烟测试：

```bash
python test_event/benchmark_cuda_events.py \
  --matrix-size 256 --warmup-iterations 1 --iterations 2 --repeats 1
```

可以加验收阈值；下例在 `amplified_500x` 相对 `rotating_1x` 的 GPU 中位耗时增加
超过 2% 时返回退出码 2：

```bash
python test_event/benchmark_cuda_events.py --max-slowdown-percent 2
```

## 指标解释

- `enqueue ms/iter`：Python 主线程每次 iteration 的入队耗时，包括 Event 创建、
  `record()` 和对前序 Event 的一次非阻塞延迟查询。
- `GPU ms/iter`：相同 workload 在 CUDA 时间线上的耗时；这是判断 Event record
  是否拖慢 GPU 工作的核心指标。
- `wall ms/iter`：每轮测试端到端耗时，包含末尾唯一一次同步、最终 query、
  `elapsed_time()` 和对象回收。
- `GPU vs 1x`：相对当前轮转方式的 GPU 中位耗时变化。
- JSON 中的 `query_ms_total`、`cleanup_ms_total` 用于区分后台查询和 Event 生命周期
  管理带来的 CPU 开销。

每个 case 有独立 repeat，最终使用中位数。测试不会在 synthetic iteration 内调用
`torch.cuda.synchronize()`；每个 repeat 末尾仅同步一次，以排空工作并得到可靠的
CUDA elapsed time。边界测量使用的两个 Event 在所有 case 中都存在，且不计入
观测 Event 数。

## 多卡运行

Event 开销发生在每个训练进程内，`dp=32` 不代表单进程要创建 32 倍 Event。应先在
单张空闲 A100 上测纯开销；再按实际“每 GPU 一个进程”的方式并发运行，观察 CPU
争用和 launch 抖动。脚本在 `torchrun` 下默认选取 `LOCAL_RANK` 对应的 GPU。并发时
请给每个 rank 不同的 `--output-json` 路径，避免结果互相覆盖。

脚本只依赖 PyTorch，兼容目标环境的 Python 3.12 和 `torch 2.5.1+cu121`。最终性能
结论以空闲 A100 节点上多次运行得到的 JSON 结果为准。
