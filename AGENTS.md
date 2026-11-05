# 项目上下文：MUSA 故障注入与定位实验

用户于 2026-11-04 明确要求保存以下上下文，供后续 session 使用。

## 项目位置

- 故障注入代码：`/home/yang/135-data/data/a100-megatron/replay-pressure`。
- 观测与定位代码：`/home/yang/135-data/data/a100-megatron/straggler-observer`。
- 分析故障注入机制时优先检查上述 `replay-pressure/kernel_stress.py`，不要再把注入脚本位置当作未知信息。

## 用户实际使用的两种压力注入命令

在 `replay-pressure` 目录运行。这些是用户提供的复现命令，不代表当前 session 已执行过压测。

计算压力：

```bash
MUSA_VISIBLE_DEVICES=2 python3 kernel_stress.py --backend musa --device-index 0 \
  --mode compute --dtype float16 --matrix-size 8192 --batch-kernels 16 \
  --stream-priority normal --duration-seconds 240 --report-interval-seconds 5 \
  --verify --label rank2-rootcause-forward-compute
```

HBM 显存带宽压力：

```bash
MUSA_VISIBLE_DEVICES=2 python3 kernel_stress.py --backend musa --device-index 0 \
  --mode hbm --dtype float32 --buffer-mib 256 --batch-kernels 16 \
  --stream-priority normal --duration-seconds 230 --report-interval-seconds 5 \
  --verify --label rp-hbm-1789050632-rank2
```

## 设备映射与分析约定

- 压力由独立的 `kernel_stress.py` 进程产生，不是在训练模型内部插入压力代码。
- `MUSA_VISIBLE_DEVICES=2` 选择该节点的设备 2，并将其暴露为压力进程内的逻辑设备 0；`--device-index 0` 与此匹配，不表示物理设备 0。
- 用户所说的本次压力源是训练的全局 `global_rank=2`，不是 PP1 上的 `local_rank=2`（本次对应 global_rank=10）。跨节点或设备可见性变化时，应核对 hostname、训练 local/global rank 和设备映射。
- `compute` 是 GPU GEMM 计算压力；`hbm` 是设备端显存带宽压力，不能混同为 H2D/D2H 主机传输压力。
- 两条命令是替代实验配置。分析具体日志时，要核对实际运行的是哪一种及其起止时间，不能仅凭 label 认定是哪一次运行。

## 已知实验现象，不能当作所有未来运行的固定结论

2026-11-04 的 `analyzer (20).log` 中，运行时拓扑为 world_size=32、TP=1、PP=4、EP=8、CP=1。用户明确确认向全局 rank 2 注入了计算压力。

- rank 2 的 `forward_callback_span` 正常中位数约 13.35 ms，压力期间约 88.64 ms；同位置第 48/64/80 步分别约 13.38/88.79/13.27 ms。
- rank 2 的 PP 组为 `[2, 10, 18, 26]`；rank 10 所在的 EP 组为 rank 8–15。
- PP1 多个 rank 的 callback 耗时增大，而 rank 10 的 callback 较短。这与 P2P 接收位于 callback 之前、EP dispatch 等待位于 callback 内的传播机制一致；具体等待量仍需观测验证。
- 不要把耗时最长的 rank 或节点直接认定为压力源。区分用户提供的注入事实、观测到的异常，以及尚待验证的因果解释。
- 当固定 PP/EP 后每个比较组只有一个 rank 时，横向 ratio 恒为 1，当前 analyzer 可能没有候选；需要考虑自身历史基线和通信依赖证据。
