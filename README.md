# Straggler Observer

**面向 Megatron-LM 大规模训练的低开销慢节点观测工具。**

从计算与数据传输采样出发，结合节点间对比、自身历史和迭代耗时，帮助定位训练变慢时值得优先排查的节点与 rank。

- **轻量接入** · 外置 Python patch，无需修改 Megatron-LM 源码。
- **异步采样** · 基于设备 Event，不新增 collective、barrier 或设备同步。
- **独立分析** · Rust Agent 汇聚指标，Analyzer 关联异常与作业影响，输出 JSON 告警及可选钉钉通知。
- **故障隔离** · 训练侧有界、非阻塞上报，观测组件故障不回压训练。

## 架构

```text
Megatron-LM                 每个训练节点              独立管理节点
Python Patch ──── UDS ────▶ Node Agent ── TCP/ACK ──▶ Analyzer
设备 Event · 后台采样         本机汇聚 · 批量转发         异常分析 · 告警通知
```

覆盖计算、H2D / D2H、前向路径及整轮设备时间。异常结果用于辅助排查，具体采样范围与归因边界见[设计与运维指南](docs/design-and-operations.md)。

## 快速开始

在仓库根目录构建并安装。观察器支持 Python 3.8–3.15；训练所用的 PyTorch、Megatron 和设备插件需与对应解释器兼容。构建 Agent/Analyzer 需要 Rust 工具链。

```bash
cargo build --release --workspace --manifest-path rust/Cargo.toml
python -m pip wheel --no-deps ./python --wheel-dir dist
python -m pip install --force-reinstall --no-deps dist/megatron_straggler_patch-0.1.0-py3-none-any.whl
```

wheel 安装后通过 `.pth` 自动注册 import hook，可以直接使用原来的
`python pretrain_gpt.py --log-straggler ...` 或 `torchrun ... pretrain_gpt.py --log-straggler ...`，
无需观察器 launcher 或修改训练代码。Agent/Analyzer 仍按部署文档启动。
设置 `MCORE_STRAGGLER_AUTO_INSTALL=0` 可关闭自动接入。
X1W 原入口需要先加载 `musa_patch`；依赖专用 launcher 做平台初始化的环境仍保留该入口。

在单机 4 卡 A100 环境中，可一键启动 Analyzer、Agent 和 mock 训练进行验证：

```bash
MEGATRON_ROOT=/path/to/Megatron-LM bash scripts/run_a100_4gpu.sh
```

日志写入 `logs/<job-id>/`。集群部署按 **Analyzer → 每节点一个 Agent → 训练入口** 的顺序启动，完整命令见[部署与诊断手册](docs/deployment-and-diagnostics.md)。

Python 3.10 及以上可选择安装独立 W&B exporter；基础 observer 不依赖 W&B，功能也默认关闭：

```bash
python -m pip install './python[wandb]'
export STRAGGLER_WANDB_ENABLED=1
export WANDB_PROJECT=straggler-observer
```

exporter 只读取 Analyzer 日志，故障不会回压训练或 Analyzer。完整 online、offline 和
自托管配置见部署文档。

需要“训练概览 → 受影响 rank → Analyzer 诊断（折叠）”布局时，在已登录 W&B 的
Python 3.10+ 环境安装 `./python[wandb-workspace]`，再执行一次
`megatron-straggler-wandb-workspace --entity <user-or-team> --project straggler-observer`，
打开命令输出的新 Workspace 链接即可。布局关闭自动生成面板，保留已有视图。

## 文档

| 文档 | 内容 |
| --- | --- |
| [部署与诊断](docs/deployment-and-diagnostics.md) | 构建发布、集群部署、X1W MUSA 适配、日志与钉钉通知 |
| [设计与运维](docs/design-and-operations.md) | 采样机制、分析算法、配置参考与失效边界 |
| [兼容性与验收](docs/compatibility-matrix.md) | Megatron 版本、设备平台与并行拓扑验证 |
| [Kimi-K2 发布包](scripts/release/kimi_k2/README.md) | 发布包构建与 K8S 部署 |
