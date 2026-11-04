"""Wire records shared with the node agent."""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import asdict, dataclass

ITERATION_WALL_TIME_REGION = "iteration_wall_time"


@dataclass(frozen=True)
class Topology:
    job_id: str
    hostname: str
    global_rank: int
    local_rank: int
    pp_rank: int
    ep_rank: int
    expert_dp_rank: int
    model_layout_signature: str
    runtime_topology: dict[str, int] | None = None
    tp_rank: int = -1
    resolution_error: str | None = None

    @classmethod
    def resolve(cls, global_rank: int) -> "Topology":
        pp_rank = ep_rank = expert_dp_rank = 0
        runtime_topology = None
        tp_rank = -1
        resolution_error = None
        signature = os.getenv("MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE", "unknown")
        try:
            from megatron.core import parallel_state

            pp_rank = int(parallel_state.get_pipeline_model_parallel_rank())
            ep_rank = int(parallel_state.get_expert_model_parallel_rank())
            expert_dp_rank = int(parallel_state.get_expert_data_parallel_rank())
            tp_rank = int(parallel_state.get_tensor_model_parallel_rank())
            import torch.distributed as dist

            runtime_topology = {
                "world_size": int(dist.get_world_size()),
                "pp": int(parallel_state.get_pipeline_model_parallel_world_size()),
                "ep": int(parallel_state.get_expert_model_parallel_world_size()),
                "tp": int(parallel_state.get_tensor_model_parallel_world_size()),
                "cp": int(getattr(parallel_state, "get_context_parallel_world_size", lambda: 1)()),
            }
            if signature == "unknown":
                signature = (
                    f"tp{runtime_topology['tp']}-pp{runtime_topology['pp']}"
                    f"-ep{runtime_topology['ep']}-cp{runtime_topology['cp']}"
                )
        except Exception as error:
            # Initialization may not have happened yet; retain the reason for diagnostics.
            resolution_error = f"{type(error).__name__}: {str(error)[:240]}"
        return cls(
            job_id=os.getenv("SLURM_JOB_ID", os.getenv("JOB_ID", "unknown")),
            hostname=socket.gethostname(),
            global_rank=global_rank,
            local_rank=int(os.getenv("LOCAL_RANK", "0")),
            pp_rank=pp_rank,
            ep_rank=ep_rank,
            expert_dp_rank=expert_dp_rank,
            model_layout_signature=signature,
            runtime_topology=runtime_topology,
            tp_rank=tp_rank,
            resolution_error=resolution_error,
        )


@dataclass(frozen=True)
class MetricRecord:
    schema_version: int
    job_id: str
    window_id: int
    timestamp_ns: int
    hostname: str
    global_rank: int
    local_rank: int
    pp_rank: int
    ep_rank: int
    expert_dp_rank: int
    model_layout_signature: str
    region: str
    elapsed_ms: float
    work_units: int
    provider: str
    iteration_id: int
    microbatch_id: int
    num_microbatches: int
    vp_stage: int
    call_index: int
    tp_rank: int = -1
    runtime_topology: dict[str, int] | None = None
    expected_iteration_ms: float | None = None
    iteration_overrun_ratio: float | None = None
    iteration_warmup: int | None = None

    @classmethod
    def create(
        cls,
        topology: Topology,
        window_id: int,
        region: str,
        elapsed_ms: float,
        work_units: int,
        provider: str,
        *,
        iteration_id: int = -1,
        microbatch_id: int = -1,
        num_microbatches: int = 0,
        vp_stage: int = -1,
        call_index: int = 0,
        expected_iteration_ms: float | None = None,
        iteration_overrun_ratio: float | None = None,
        iteration_warmup: int | None = None,
    ) -> "MetricRecord":
        return cls(
            runtime_topology=topology.runtime_topology,
            tp_rank=topology.tp_rank,
            schema_version=1,
            job_id=topology.job_id,
            window_id=window_id,
            timestamp_ns=time.time_ns(),
            hostname=topology.hostname,
            global_rank=topology.global_rank,
            local_rank=topology.local_rank,
            pp_rank=topology.pp_rank,
            ep_rank=topology.ep_rank,
            expert_dp_rank=topology.expert_dp_rank,
            model_layout_signature=topology.model_layout_signature,
            region=region,
            elapsed_ms=elapsed_ms,
            work_units=work_units,
            provider=provider,
            iteration_id=iteration_id,
            microbatch_id=microbatch_id,
            num_microbatches=num_microbatches,
            vp_stage=vp_stage,
            call_index=call_index,
            expected_iteration_ms=expected_iteration_ms,
            iteration_overrun_ratio=iteration_overrun_ratio,
            iteration_warmup=iteration_warmup,
        )

    def to_bytes(self) -> bytes:
        payload = {key: value for key, value in asdict(self).items() if value is not None}
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
