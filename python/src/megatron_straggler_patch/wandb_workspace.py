"""Create a curated W&B workspace without changing an existing user view."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Optional, Sequence


def workspace_spec() -> dict:
    """Return a credential-free, inspectable layout shared by CLI and tests."""
    iteration = "observer/iteration_id"
    return {
        "name": "Straggler Observer — 训练概览",
        "auto_generate_panels": False,
        "sections": [
            {
                "name": "01 训练概览",
                "is_open": True,
                "pinned": True,
                "panels": [
                    {
                        "kind": "line",
                        "title": "迭代耗时：实际 / 基线",
                        "x": iteration,
                        "y": ["iteration/actual_ms", "iteration/expected_ms"],
                        "unit": "耗时 (ms)",
                    },
                    {
                        "kind": "line",
                        "title": "变慢百分比 / 告警阈值（负值表示更快）",
                        "x": iteration,
                        "y": ["iteration/slowdown_pct", "iteration/threshold_pct"],
                        "unit": "相对基线 (%)",
                    },
                    {
                        "kind": "line",
                        "title": "是否超过慢迭代阈值：0 正常 / 1 超阈值",
                        "x": iteration,
                        "y": ["iteration/slow"],
                        "unit": "超阈值状态",
                    },
                ],
            },
            {
                "name": "02 受影响 rank（观测线索）",
                "is_open": True,
                "panels": [
                    {"kind": "table", "key": "affected_ranks/recent"},
                    {"kind": "media", "title": "各 rank 前向耗时与历史基线对比", "key": "charts/forward_timing"},
                ],
            },
            {
                "name": "03 Analyzer 诊断",
                "is_open": False,
                "panels": [
                    {"kind": "line", "title": title, "x": "Step", "y": [metric], "unit": "数值"}
                    for title, metric in [
                        ("累计处理的采样记录", "analyzer/transport/records_processed"),
                        ("等待分析的批次数", "analyzer/transport/ingest_queue_depth"),
                        ("跟踪中的 Agent 上报序列", "analyzer/transport/tracked_agent_sequences"),
                        ("累计批次序号跳跃", "analyzer/transport/sequence_gaps"),
                        ("累计非法数据帧", "analyzer/transport/invalid_frames"),
                        ("累计超大数据帧", "analyzer/transport/oversized_frames"),
                        ("Analyzer 内存 (KiB)", "analyzer/state/rss_kib"),
                    ]
                ]
                + [{"kind": "table", "key": "events/recent"}],
            },
        ],
    }


def build_workspace(ws: Any, wr: Any, entity: str, project: str, name: Optional[str] = None) -> Any:
    spec = workspace_spec()
    sections = []
    for section in spec["sections"]:
        panels = []
        for index, panel in enumerate(section["panels"]):
            # Two columns; tables and images get the full width and their own row.
            if panel["kind"] == "line":
                panels.append(
                    wr.LinePlot(
                        title=panel["title"],
                        x=panel["x"],
                        y=panel["y"],
                        title_x="训练 iteration" if panel["x"] != "Step" else "Exporter 记录次数",
                        title_y=panel["unit"],
                        layout=wr.Layout(x=(index % 2) * 12, y=(index // 2) * 6, w=12, h=6),
                    )
                )
            elif panel["kind"] == "table":
                panels.append(
                    wr.WeavePanelSummaryTable(
                        table_name=panel["key"],
                        layout=wr.Layout(x=0, y=index * 6, w=24, h=6),
                    )
                )
            else:
                panels.append(
                    wr.MediaBrowser(
                        title=panel["title"],
                        media_keys=[panel["key"]],
                        layout=wr.Layout(x=0, y=index * 6, w=24, h=6),
                    )
                )
        sections.append(
            ws.Section(
                name=section["name"],
                is_open=section["is_open"],
                pinned=section.get("pinned", False),
                panels=panels,
            )
        )
    return ws.Workspace(
        entity=entity,
        project=project,
        name=name or spec["name"],
        auto_generate_panels=False,
        sections=sections,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Create the three-section Straggler Observer W&B workspace")
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT") or "straggler-observer")
    parser.add_argument("--name", help="Name for the new workspace view")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print layout JSON without SDK imports or network calls"
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps(workspace_spec(), ensure_ascii=False, indent=2))
        return 0
    if sys.version_info < (3, 10):
        parser.error("W&B workspace setup requires Python >=3.10")
    if not args.entity:
        parser.error("set WANDB_ENTITY or pass --entity <user-or-team>")
    try:
        import wandb_workspaces.reports.v2 as wr
        import wandb_workspaces.workspaces as ws
    except ImportError:
        print("Install workspace dependencies: python -m pip install './python[wandb-workspace]'", file=sys.stderr)
        return 2
    try:
        workspace = build_workspace(ws, wr, args.entity, args.project, args.name)
        workspace.save()
        print(workspace.url)
    except Exception as error:
        print("W&B workspace creation failed: %s" % type(error).__name__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
