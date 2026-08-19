"""Single-device X1W probe for MUSA Event and checkpoint D2H instrumentation."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
import warnings


def main() -> None:
    """Run the platform adapter against one real MUSA D2H copy."""
    with tempfile.TemporaryDirectory(prefix="straggler-x1w-probe-") as directory:
        socket_path = os.path.join(directory, "agent.sock")
        receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        receiver.bind(socket_path)
        receiver.settimeout(0.1)
        os.environ["MCORE_STRAGGLER_AGENT_SOCKET"] = socket_path

        from megatron_straggler_patch.platforms.x1w_musa import install

        results = install()

        import torch
        from musa_patch.ckpt_torch_dist.filesystem_async import FileSystemWriterAsync_patch

        from megatron_straggler_patch.compat import get_detector

        detector = get_detector()
        detector.configure(world=1, rank=0, enabled=True)
        tensor = torch.ones(4096, dtype=torch.float32, device="musa")
        buckets = [("unused", "storage", ([], [(None, tensor)]))]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                staged = FileSystemWriterAsync_patch.preload_tensors(buckets, True)
            if staged[0][2][1][0][1].device.type != "cpu":
                raise RuntimeError("checkpoint preload did not produce a CPU tensor")

            payload = None
            for _ in range(10):
                detector.report()
                try:
                    payload = receiver.recv(16_384)
                    break
                except TimeoutError:
                    time.sleep(0.02)
            if payload is None:
                raise RuntimeError("no checkpoint_d2h metric received")
            metric = json.loads(payload)
            if metric["region"] != "checkpoint_d2h":
                raise RuntimeError(f"unexpected region: {metric['region']}")
            if metric["work_units"] != tensor.numel() * tensor.element_size():
                raise RuntimeError(f"unexpected work_units: {metric['work_units']}")
            print(
                json.dumps(
                    {
                        "provider": metric["provider"],
                        "region": metric["region"],
                        "elapsed_ms": metric["elapsed_ms"],
                        "work_units": metric["work_units"],
                        "execution_hook": results.get("megatron.core.pipeline_parallel.schedules:forward_step"),
                    },
                    separators=(",", ":"),
                )
            )
        finally:
            detector.close()
            receiver.close()


if __name__ == "__main__":
    main()
