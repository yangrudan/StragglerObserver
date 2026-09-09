# CUDA Event 深队列测试

这个测试用于判断基础测试中约 12 ms 的 500x 差异，究竟主要来自 Python/CUDA
host launch，还是来自 Event marker 在设备 stream 上的串行执行。

测试首先向默认 CUDA stream 提交一个自动校准到约 100 ms 的单个
`torch.cuda._sleep` kernel，但 CPU 不调用 synchronize。随后 Python 立即提交同样的
480 个 GEMM，以及 0 对、1 对或 500 对 timing Event。默认 500 对与原测试一致，
对应 1000 个 `torch.cuda.Event` 对象。

```bash
cd /home/yang/data2/a100-megatron/straggler-observer

python test_event/benchmark_cuda_events_deep_queue.py \
  --global-batch-size 15360 \
  --data-parallel-size 32 \
  --micro-batch-size 1 \
  --event-multiplier 500 \
  --block-ms 100 \
  --output-json test_event/result-a100-deep-queue.json
```

请关注最终表格中的三个字段：

- `headroom ms = block ms - submit ms`：为正时，Python 在 blocker 完成前已经提交完
  后面的 Event 和 GEMM，即 host launch 已被 blocker 覆盖。
- `tail delta vs 1x`：blocker 之后 CUDA stream 尾部相对轮转 1x 增加的设备时间。
- `wall delta vs 1x`：500x 最终暴露到端到端关键路径上的时间。

结果判断：

- 如果 500x 的 `submit ms` 仍比 1x 多约 12 ms，但 `headroom` 为正，并且
  `wall delta`/`tail delta` 远小于 12 ms，说明原来的约 12 ms 主要是可被长 kernel
  覆盖的 host launch 开销。
- 如果 `headroom` 为正，但 `tail delta` 仍接近 12 ms，说明主要开销来自 Event
  marker 在 stream 上的设备侧执行，无法通过加深提交队列隐藏。
- 如果 `headroom` 为负，说明 blocker 不够长，应把 `--block-ms` 增加到 200 或
  500 后重测。

脚本会在相邻 repeat 中反转 case 顺序，降低 GPU 升频、温度和固定执行顺序造成的
偏差。`query()` 和 `elapsed_time()` 在 blocker 与 workload 全部结束后执行并单独
计时，不混入 `wall ms`，因此这个测试专门隔离提交和设备 stream 开销。
