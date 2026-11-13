#!/usr/bin/env python3
"""CPU-only observer load test: real release installer, synthetic rank records.

TCP mode emulates one node-agent connection per eight ranks, including real
framing, batch limits, sequence numbers and stop-and-wait ACKs. UDS mode uses
the real Python nonblocking sink and the real installed Rust node agent.
Only the test copy's webhook assignment is disabled. No training/GPU imports.
Results include the effective command lines, source/binary hashes, offered load,
ACK latency, schedule lag, /proc resource samples and analyzer health counters.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time


REGIONS = [
    "forward_callback_span", "attention_core_compute", "local_expert_compute",
    "mlp_compute", "forward_device_span", "loss_callback_span",
    "iteration_device_span", "optimizer_update_compute", "batch_h2d",
    "deepep_metadata_d2h", "expert_metadata_d2h", "checkpoint_d2h",
    "optimizer_d2h", "optimizer_h2d", "activation_d2h", "activation_h2d",
]


def dump(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def percentile(values, p):
    return sorted(values)[min(len(values) - 1, int((len(values) - 1) * p))] if values else 0


def phase(config, iteration):
    if iteration < config["warmup"]:
        return "healthy"
    if iteration < config["warmup"] + config["slow"]:
        return "slow"
    return "recovery"


def record(config, node, rank, region, slow):
    # Megatron order tp-cp-ep-dp-pp; TP=CP=1 in these experiments.
    stage_size = config["world_size"] // config["pp"]
    pp_rank = rank // stage_size
    ep_rank = rank % config["ep"]
    transfer = region.endswith(("_h2d", "_d2h"))
    elapsed = (1.0 if transfer else 13.0) + (rank % 17) * .003
    if slow and rank in config["fault_ranks"] and region in REGIONS[:4]:
        elapsed *= 6
    if slow and config["blast_radius"] and rank < config["blast_radius"] and region in REGIONS[:4]:
        elapsed *= 6
    result = dict(
        schema_version=1, job_id=config["job_id"], window_id="@WINDOW@",
        timestamp_ns="@TIME@", hostname="synthetic-node-%04d" % node,
        global_rank=rank, local_rank=rank % config["ranks_per_node"], tp_rank=0,
        pp_rank=pp_rank, ep_rank=ep_rank, expert_dp_rank=(rank % stage_size) // config["ep"],
        runtime_topology=dict(world_size=config["world_size"], tp=1, cp=1,
                              pp=config["pp"], ep=config["ep"]),
        model_layout_signature="synthetic-tp1-pp%d-ep%d-cp1" % (config["pp"], config["ep"]),
        region=region, elapsed_ms=elapsed, work_units=33554432 if transfer else 1048576,
        provider="synthetic", iteration_id="@WINDOW@", microbatch_id=0,
        num_microbatches=128, vp_stage=0, call_index=0,
        expected_iteration_ms=config["iteration_ms"],
        iteration_overrun_ratio=config["overrun_ratio"], iteration_warmup=5,
    )
    if region == "iteration_wall_time":
        result.update(elapsed_ms=config["iteration_ms"] * (2 if slow else 1),
                      work_units=0, provider="host_wall_clock", microbatch_id=-1,
                      num_microbatches=0, vp_stage=-1)
    return json.dumps(result, separators=(",", ":")).encode().replace(b'"@WINDOW@"', b'@WINDOW@').replace(b'"@TIME@"', b'@TIME@')


def templates(config, node, slow):
    regions = (REGIONS + ["capacity_slot_%02d" % i for i in range(16, config["regions"])])[:config["regions"]]
    ranks = range(node * config["ranks_per_node"], min((node + 1) * config["ranks_per_node"], config["world_size"]))
    records = [record(config, node, rank, region, slow) for rank in ranks for region in regions]
    # rank zero alone emits host iteration wall time, as in the training sampler.
    timing = [record(config, node, 0, "iteration_wall_time", slow)] if node == 0 else []
    batches = []
    instance = "scale-%s-node-%d" % (config["job_id"], node)
    for group in (records, timing):
        for offset in range(0, len(group), config["batch_size"]):
            chunk = group[offset:offset + config["batch_size"]]
            header = json.dumps(dict(schema_version=1, agent_instance_id=instance,
                                     agent_hostname="synthetic-node-%04d" % node,
                                     batch_seq="@SEQ@", sent_at_ns="@TIME@"), separators=(",", ":")).encode()
            payload = header[:-1] + b',"records":[' + b','.join(chunk) + b']}'
            payload = payload.replace(b'"@SEQ@"', b'@SEQ@').replace(b'"@TIME@"', b'@TIME@')
            # Match real agent's conservative size check.
            if len(payload) + 256 > config["max_frame_bytes"]:
                raise ValueError("batch exceeds max-frame-bytes; reduce --batch-size")
            batches.append((payload, len(chunk)))
    return records + timing, batches, instance


async def tcp_node(config, node, totals):
    healthy = templates(config, node, False)
    unhealthy = templates(config, node, True)
    instance = healthy[2]
    reader, writer = None, None

    async def deliver(payload, seq):
        nonlocal reader, writer
        backoff, deadline = .1, time.monotonic() + 60
        while True:
            try:
                if writer is None:
                    reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", config["port"]), 5)
                    writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                writer.write(struct.pack("!I", len(payload)) + payload)
                await writer.drain()
                size = struct.unpack("!I", await asyncio.wait_for(reader.readexactly(4), config["ack_timeout"]))[0]
                if size < 1 or size > config["max_frame_bytes"]:
                    raise ValueError("invalid ACK size %d" % size)
                ack = json.loads(await asyncio.wait_for(reader.readexactly(size), config["ack_timeout"]))
                if ack["agent_instance_id"] != instance or ack["batch_seq"] != seq:
                    raise ValueError("ACK identity/sequence mismatch")
                return
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError):
                totals["connect_retries"] += 1
                if writer is not None:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except OSError:
                        pass
                reader, writer = None, None
                if time.monotonic() > deadline:
                    raise
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 5)

    # An ACK proves the server accepted this socket, unlike TCP connect alone.
    # An intentionally schema-0 record is parsed but excluded from analysis,
    # keeping handshake traffic out of metric/iteration counts and histories.
    probe = json.loads(healthy[0][0].replace(b'@WINDOW@', b'0').replace(b'@TIME@', b'0'))
    probe["schema_version"] = 0
    handshake = json.dumps(dict(schema_version=1, agent_instance_id=instance,
                                agent_hostname="synthetic-node-%04d" % node,
                                batch_seq=1, sent_at_ns=time.time_ns(), records=[probe]), separators=(",", ":")).encode()
    await deliver(handshake, 1)
    seq = 1
    totals["connections"] += 1
    expected = len(range(config["worker_index"], math.ceil(config["world_size"] / config["ranks_per_node"]), config["workers"]))
    if totals["connections"] == expected:
        dump(Path(config["output"]) / ("ready-%d.json" % config["worker_index"]), dict(connections=expected))
    try:
        gate = Path(config["output"]) / "start.json"
        while not gate.exists():
            await asyncio.sleep(.1)
        start_at = json.loads(gate.read_text())["start_at"]
        for iteration in range(config["steps"]):
            due = start_at + iteration * config["interval"]
            await asyncio.sleep(max(0, due - time.time()))
            totals["schedule_lag_ms"].append(max(0, time.time() - due) * 1000)
            batches = (unhealthy if phase(config, iteration) == "slow" else healthy)[1]
            for template, count in batches:
                seq += 1
                payload = template.replace(b'@WINDOW@', str(iteration).encode()).replace(b'@SEQ@', str(seq).encode()).replace(b'@TIME@', str(time.time_ns()).encode())
                began = time.monotonic()
                totals["records_sent"] += count
                totals["bytes_sent"] += len(payload) + 4
                totals["batches_sent"] += 1
                await deliver(payload, seq)
                totals["ack_latency_ms"].append((time.monotonic() - began) * 1000)
                totals["records_acked"] += count
                totals["batches_acked"] += 1
            totals["step_finish_lag_ms"].append(max(0, time.time() - due) * 1000)
    finally:
        if writer is not None:
            writer.close()
            await writer.wait_closed()


async def worker(config, index):
    config["worker_index"] = index
    totals = dict(connections=0, connect_retries=0, records_sent=0, records_acked=0, bytes_sent=0,
                  batches_sent=0, batches_acked=0, ack_latency_ms=[],
                  schedule_lag_ms=[], step_finish_lag_ms=[], errors=[])
    nodes = math.ceil(config["world_size"] / config["ranks_per_node"])
    results = await asyncio.gather(*(tcp_node(config, node, totals)
                                     for node in range(index, nodes, config["workers"])), return_exceptions=True)
    totals["errors"] = [str(value) for value in results if isinstance(value, BaseException)]
    dump(Path(config["output"]) / ("worker-%d.json" % index), totals)


def uds_worker(config, index):
    sys.path.insert(0, str(Path(config["repo"]) / "python/src"))
    from megatron_straggler_patch.sink import UnixDatagramSink
    sink = UnixDatagramSink(config["socket"])
    def select(slow):
        return [r for r in templates(config, 0, slow)[0]
                if json.loads(r.replace(b'@WINDOW@', b'0').replace(b'@TIME@', b'0'))["global_rank"] % config["uds_workers"] == index]
    healthy, unhealthy = select(False), select(True)
    totals = dict(records_attempted=0, records_sent=0, records_dropped=0, send_us=[])
    for iteration in range(config["steps"]):
        due = config["start_at"] + iteration * config["interval"]
        time.sleep(max(0, due - time.time()))
        for template in (unhealthy if phase(config, iteration) == "slow" else healthy):
            payload = template.replace(b'@WINDOW@', str(iteration).encode()).replace(b'@TIME@', str(time.time_ns()).encode())
            began = time.perf_counter()
            sink.send(payload)
            totals["send_us"].append((time.perf_counter() - began) * 1e6)
    totals.update(records_attempted=sink.sent + sink.dropped, records_sent=sink.sent, records_dropped=sink.dropped)
    sink.close()
    dump(Path(config["output"]) / ("uds-worker-%d.json" % index), totals)


def read_process(pid):
    try:
        raw = Path("/proc/%d/stat" % pid).read_text().split(") ", 1)[1].split()
        status = Path("/proc/%d/status" % pid).read_text()
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        return dict(cpu_seconds=(int(raw[11]) + int(raw[12])) / os.sysconf("SC_CLK_TCK"),
                    rss_mib=int(fields.get("VmRSS", "0 kB").split()[0]) / 1024,
                    threads=int(fields["Threads"]), fds=len(list(Path("/proc/%d/fd" % pid).iterdir())))
    except (OSError, KeyError, ValueError):
        return None


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(config):
    repo = Path(config["repo"])
    output = Path(config["output"])
    local = Path(tempfile.mkdtemp(prefix="so-scale-"))
    config["local"] = str(local)
    release = local / "release"
    (release / "rust").mkdir(parents=True)
    (release / "scripts/lib").mkdir(parents=True)
    (release / "python").symlink_to(repo / "python", target_is_directory=True)
    for binary in ("straggler-analyzer", "straggler-node-agent"):
        shutil.copy2(repo / "rust/target/release" / binary, release / "rust" / binary)
    source = repo / "scripts/release/kimi_k2/install-straggler-observer.sh"
    # Never let synthetic alerts reach the production robot. All CLI defaults
    # and auto-debug/propagation settings stay as in the actual installer.
    lines = source.read_text().splitlines()
    matches = [i for i, line in enumerate(lines) if line.startswith("export STRAGGLER_DINGTALK_WEBHOOK=")]
    if len(matches) != 1:
        raise RuntimeError("expected one webhook assignment in installer")
    lines[matches[0]] = 'export STRAGGLER_DINGTALK_WEBHOOK=""'
    installer = release / "scripts/install-straggler-observer.sh"
    installer.write_text("\n".join(lines) + "\n")
    shutil.copy2(source.parent / "source_kimi_k2_straggler.sh", installer.parent)
    shutil.copy2(repo / "scripts/lib/wandb_exporter.sh", installer.parent / "lib")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(local / "venv")], check=True)
    # A free local port and unique JOB_ID/socket/PID files isolate live services.
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        config["port"] = reserve.getsockname()[1]
    config["job_id"] = "scale-%d-%d" % (os.getpid(), time.time_ns() % 1000000000)
    config["socket"] = str(local / "agent.sock")
    env = dict(os.environ)
    for name in list(env):
        if name.startswith(("STRAGGLER_", "MCORE_STRAGGLER_")) or name in {"WORLD_SIZE", "LOCAL_WORLD_SIZE", "SLURM_JOB_ID", "JOB_NAME", "VC_MASTER_HOSTS", "NNODES", "PP", "EP", "TQ_GPU_NUM", "GPUS_PER_NODE"}:
            del env[name]
    env.update(RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(config["port"]),
               NNODES=str(math.ceil(config["world_size"] / config["ranks_per_node"])),
               GPUS_PER_NODE=str(config["ranks_per_node"]), JOB_NAME=config["job_id"],
               STRAGGLER_TOPOLOGY_WORLD_SIZE=str(config["world_size"]),
               STRAGGLER_LOG_DIR=str(output), STRAGGLER_LOCAL_ROOT=str(local / "installed"),
               STRAGGLER_ANALYZER_PORT=str(config["port"]),
               MCORE_STRAGGLER_AGENT_SOCKET=config["socket"],
               PYTHON_BIN=str(local / "venv/bin/python"), STRAGGLER_WANDB_ENABLED="0")
    if config["debug_records"] is not None:
        env["STRAGGLER_DEBUG_RECORDS"] = config["debug_records"]
    if config.get("window_timeout_ms") is not None:
        env["STRAGGLER_WINDOW_TIMEOUT_MS"] = str(config["window_timeout_ms"])
    if config.get("correlation_wait_ms") is not None:
        env["STRAGGLER_ITERATION_CORRELATION_WAIT_MS"] = str(config["correlation_wait_ms"])
    if config.get("max_iteration_states") is not None:
        env["STRAGGLER_MAX_ITERATION_STATES"] = str(config["max_iteration_states"])
    # Deliberately leave PP/EP seeds at their production fallback 1: runtime
    # records must expand capacity and derive the actual 40-rank cohorts.
    with (output / "installer.log").open("w") as log:
        subprocess.run(["bash", "-c", 'if [[ -n $3 ]]; then ulimit -Sn "$3" || exit; fi; source "$1" && env -0 > "$2"', "scale-installer", str(installer), str(local / "environment"), str(config["service_nofile"] or "")], env=env, stdout=log, stderr=log, check=True, timeout=45)
    installed_env = dict(item.split("=", 1) for item in (local / "environment").read_text().split("\0") if "=" in item)
    config["overrun_ratio"] = float(installed_env["MCORE_STRAGGLER_ITERATION_OVERRUN_RATIO"])
    config["batch_size"] = int(installed_env.get("STRAGGLER_BATCH_SIZE", 64))
    config["max_frame_bytes"] = int(installed_env.get("STRAGGLER_MAX_FRAME_BYTES", 65536))
    pids = {kind: int(Path("/tmp/straggler-%s-%s.pid" % (kind, config["job_id"])).read_text()) for kind in ("analyzer", "agent")}
    command_lines = {name: Path("/proc/%d/cmdline" % pid).read_bytes().decode().split("\0")[:-1] for name, pid in pids.items()}
    analyzer_args = command_lines["analyzer"]
    config["analysis_drain_seconds"] = max(7, math.ceil(max(
        int(analyzer_args[analyzer_args.index(flag) + 1])
        for flag in ("--window-timeout-ms", "--iteration-correlation-wait-ms")
    ) / 1000) + 2)
    dump(output / "effective-config.json", dict(
        installer_sha256=hash_file(source),
        binary_sha256={name: hash_file(release / "rust" / name) for name in ("straggler-analyzer", "straggler-node-agent")},
        command_lines=command_lines,
        process_limits={name: Path("/proc/%d/limits" % pid).read_text() for name, pid in pids.items()},
        environment={name: value for name, value in installed_env.items() if name.startswith(("MCORE_STRAGGLER_", "STRAGGLER_")) and "WEBHOOK" not in name},
        test_changes=["webhook disabled in isolated installer copy", "W&B disabled", "isolated virtualenv, paths, localhost and free port"],
        excluded=["GPU hooks/event overhead", "cross-host network", "notification HTTP delivery and chart rendering"],
    ))
    return pids


def parse_log(path):
    stats, topologies, events = [], [], {}
    timings, alerts, lifecycle, raw_count = [], [], [], 0
    for line in path.open(errors="replace"):
        if not line.startswith("{"):
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        name = entry.get("event", entry.get("alert_type", "untyped"))
        events[name] = events.get(name, 0) + 1
        if name == "straggler_analyzer_stats":
            stats.append(entry)
        elif name == "straggler_topology":
            topologies.append(entry)
        elif name == "straggler_iteration_timing":
            timings.append(entry)
        elif name in {"straggler_auto_debug_started", "straggler_auto_debug_stopped"}:
            lifecycle.append(entry)
        elif name != "straggler_raw_metric" and ("top_k" in entry or "candidates" in entry or "affected_ranks" in entry or "ranked_candidates" in entry):
            alerts.append(entry)
        if name == "straggler_raw_metric":
            raw_count += 1
    return dict(events=events, last_stats=stats[-1] if stats else {}, topologies=topologies,
                iteration_timings=timings, alert_examples=alerts[:64], auto_debug_lifecycle=lifecycle,
                raw_records_logged=raw_count,
                max_ingest_depth=max((x["transport"]["ingest_queue_depth"] for x in stats), default=0))


def run(args):
    repo = Path(__file__).resolve().parents[2]
    if args.transport == "tcp":
        args.workers = min(args.workers, math.ceil(args.world_size / args.ranks_per_node))
    output = Path(args.output).resolve() if args.output else repo / "logs" / ("scale-%s-%s" % (args.transport, time.strftime("%Y%m%d-%H%M%S")))
    output.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(repo=str(repo), output=str(output), steps=args.warmup + args.slow + args.recovery,
                  fault_ranks=[int(x) for x in args.fault_ranks.split(",") if x],
                  uds_workers=min(args.workers, args.world_size))
    if args.world_size % (args.pp * args.ep):
        raise ValueError("world-size must be divisible by PP*EP")
    if args.transport == "uds" and args.world_size > args.ranks_per_node:
        raise ValueError("UDS test represents one physical node only")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    config["original_nofile"] = [soft, hard]
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(max(soft, 8192), hard), hard))
    config["effective_nofile"] = list(resource.getrlimit(resource.RLIMIT_NOFILE))
    processes, pids, samples = [], {}, []
    began = time.monotonic()
    try:
        pids = setup(config)
        config["start_at"] = time.time() + 8
        dump(output / "config.json", config)
        workers = args.workers if args.transport == "tcp" else config["uds_workers"]
        for index in range(workers):
            log = (output / ("worker-%d.log" % index)).open("w")
            processes.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker-config", str(output / "config.json"), "--worker-index", str(index)], stdout=log, stderr=log))
            log.close()
        print(json.dumps(dict(event="scale_started", output=str(output), pids=pids,
                              config=config)), flush=True)
        deadline = config["start_at"] + 120 + config["steps"] * args.interval + args.drain_timeout
        started = args.transport == "uds"
        startup_deadline = time.time() + args.startup_timeout
        previous = {}
        tick = 0
        with (output / "resources.jsonl").open("w") as resource_log:
            while any(proc.poll() is None for proc in processes):
                if not started and all((output / ("ready-%d.json" % i)).exists() for i in range(args.workers)):
                    config["start_at"] = time.time() + 3
                    dump(output / "start.json", dict(start_at=config["start_at"]))
                    dump(output / "config.json", config)
                    deadline = config["start_at"] + config["steps"] * args.interval + args.drain_timeout
                    started = True
                    print(json.dumps(dict(event="scale_all_nodes_connected", nodes=math.ceil(args.world_size / args.ranks_per_node))), flush=True)
                now = time.monotonic()
                sample = dict(elapsed_s=now - began, processes={})
                for name, pid in pids.items():
                    metrics = read_process(pid)
                    if metrics is None:
                        raise RuntimeError("%s exited unexpectedly" % name)
                    if name in previous:
                        old_time, old_cpu = previous[name]
                        metrics["cpu_cores"] = (metrics["cpu_seconds"] - old_cpu) / (now - old_time)
                    previous[name] = (now, metrics["cpu_seconds"])
                    sample["processes"][name] = metrics
                    if metrics["rss_mib"] > args.max_rss_mib:
                        raise RuntimeError("RSS safety limit exceeded")
                samples.append(sample)
                resource_log.write(json.dumps(sample) + "\n")
                resource_log.flush()
                tick += 1
                if tick % 10 == 0:
                    print(json.dumps(dict(event="scale_progress", **sample)), flush=True)
                if time.time() > deadline:
                    raise RuntimeError("workload exceeded drain deadline")
                if not started and time.time() > startup_deadline:
                    raise RuntimeError("not all node connections completed ACK handshake before startup deadline")
                if (output / "analyzer.log").stat().st_size > args.max_log_mib * 1048576:
                    raise RuntimeError("log safety limit exceeded")
                time.sleep(1)
        if any(proc.returncode != 0 for proc in processes):
            raise RuntimeError("load generator failed; inspect worker logs")
        # Let actual cohort/correlation waits settle before collecting the report.
        with (output / "resources.jsonl").open("a") as resource_log:
            for _ in range(config["analysis_drain_seconds"]):
                time.sleep(1)
                now = time.monotonic()
                sample = dict(elapsed_s=now - began, processes={})
                for name, pid in pids.items():
                    metrics = read_process(pid)
                    if metrics:
                        old_time, old_cpu = previous[name]
                        metrics["cpu_cores"] = (metrics["cpu_seconds"] - old_cpu) / (now - old_time)
                        previous[name] = (now, metrics["cpu_seconds"])
                        sample["processes"][name] = metrics
                if len(sample["processes"]) == len(pids):
                    samples.append(sample)
                    resource_log.write(json.dumps(sample) + "\n")
    except BaseException as error:
        dump(output / "failure.json", dict(error=str(error), config=config,
                                           last_resource_sample=samples[-1] if samples else None))
        raise
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            proc.wait(timeout=10)
        for name in ("agent", "analyzer"):
            pid = pids.get(name)
            if pid:
                try:
                    os.kill(pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                time.sleep(3 if name == "agent" else 1)
        for name in pids:
            for suffix in ("pid", "log-path"):
                path = Path("/tmp/straggler-%s-%s.%s" % (name, config["job_id"], suffix))
                if path.exists():
                    path.unlink()
    report = parse_log(output / "analyzer.log")
    report["config"] = config
    report["duration_s"] = time.monotonic() - began
    report["log_mib"] = (output / "analyzer.log").stat().st_size / 1048576
    report["resources"] = {name: dict(
        peak_rss_mib=max((s["processes"][name]["rss_mib"] for s in samples), default=0),
        peak_cpu_cores=max((s["processes"][name].get("cpu_cores", 0) for s in samples), default=0),
        mean_cpu_cores=statistics.mean([s["processes"][name]["cpu_cores"] for s in samples if "cpu_cores" in s["processes"][name]]) if len(samples) > 1 else 0,
    ) for name in pids}
    if args.transport == "tcp":
        workers = [json.loads((output / ("worker-%d.json" % i)).read_text()) for i in range(args.workers)]
        report["generator"] = {key: sum(w.get(key, 0) for w in workers) for key in ("connections", "connect_retries", "records_sent", "records_acked", "bytes_sent", "batches_sent", "batches_acked")}
        report["generator"]["errors"] = [e for w in workers for e in w["errors"]]
        for key in ("ack_latency_ms", "schedule_lag_ms", "step_finish_lag_ms"):
            values = [v for w in workers for v in w[key]]
            report["generator"][key] = dict(p50=percentile(values, .5), p95=percentile(values, .95), p99=percentile(values, .99), max=max(values, default=0))
        report["generator"]["expected_records"] = config["steps"] * (args.world_size * args.regions + 1)
        report["generator"]["offered_records_per_second"] = (args.world_size * args.regions + 1) / args.interval
    else:
        workers = [json.loads((output / ("uds-worker-%d.json" % i)).read_text()) for i in range(config["uds_workers"])]
        totals = {key: sum(w[key] for w in workers) for key in ("records_attempted", "records_sent", "records_dropped")}
        values = [v for w in workers for v in w["send_us"]]
        totals["send_us"] = dict(p50=percentile(values, .5), p99=percentile(values, .99), max=max(values, default=0))
        report["generator"] = totals
        report["agent_stats"] = [json.loads(line) for path in output.glob("node-agent-*.log") for line in path.read_text().splitlines() if line.startswith("{")][-1:]
    stats = report["last_stats"]
    problems = []
    if args.transport == "tcp":
        gen = report["generator"]
        if gen["errors"]:
            problems.append("generator connection/ACK errors")
        if gen["records_acked"] != gen["expected_records"]:
            problems.append("offered workload not fully acknowledged")
        if stats.get("transport", {}).get("records_processed") != gen["expected_records"]:
            problems.append("analyzer processed count differs from offered workload")
    else:
        if report["generator"]["records_dropped"]:
            problems.append("nonblocking UDS sink dropped samples")
        if stats.get("transport", {}).get("records_processed") != report["generator"]["records_sent"]:
            problems.append("UDS/agent records did not all reach analyzer")
    for key, value in stats.get("resource_counters", {}).items():
        if value and ("capacity" in key or key in {"late_records_rejected", "records_ignored_cohort_full"}):
            problems.append("%s=%s" % (key, value))
    for key in ("connections_rejected", "invalid_frames", "oversized_frames", "sequence_gaps", "ack_write_failures"):
        if stats.get("transport", {}).get(key):
            problems.append("transport.%s=%s" % (key, stats["transport"][key]))
    for region, values in stats.get("regions", {}).items():
        if values["cohorts_insufficient"]:
            problems.append("%s insufficient cohorts=%d" % (region, values["cohorts_insufficient"]))
    report["checks"] = dict(passed=not problems, problems=problems)
    dump(output / "report.json", report)
    print(json.dumps(dict(event="scale_complete", report=str(output / "report.json"), resources=report["resources"], generator=report["generator"], log_mib=report["log_mib"])), flush=True)
    if problems:
        raise SystemExit("scale checks failed: " + "; ".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-config")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--transport", choices=("tcp", "uds"), default="tcp")
    parser.add_argument("--world-size", type=int, default=10240)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--pp", type=int, default=32)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--regions", type=int, default=16)
    parser.add_argument("--debug-records", choices=("0", "1", "auto"), default=None,
                        help="explicit comparison override; omitted preserves installer default")
    parser.add_argument("--interval", type=float, default=25)
    parser.add_argument("--iteration-ms", type=float, default=25000)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--slow", type=int, default=6)
    parser.add_argument("--recovery", type=int, default=4)
    parser.add_argument("--fault-ranks", default="2")
    parser.add_argument("--blast-radius", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ack-timeout", type=float, default=5)
    parser.add_argument("--service-nofile", type=int, default=None,
                        help="override installer/service soft FD limit; generator retains >=8192")
    parser.add_argument("--startup-timeout", type=float, default=120)
    parser.add_argument("--drain-timeout", type=float, default=60)
    parser.add_argument("--max-rss-mib", type=float, default=8192)
    parser.add_argument("--max-log-mib", type=float, default=4096)
    args = parser.parse_args()
    if args.worker_config:
        config = json.loads(Path(args.worker_config).read_text())
        if config["transport"] == "uds":
            uds_worker(config, args.worker_index)
        else:
            asyncio.run(worker(config, args.worker_index))
    else:
        for key in ("world_size", "ranks_per_node", "pp", "ep", "regions", "interval", "workers", "iteration_ms"):
            if getattr(args, key) <= 0:
                parser.error("%s must be positive" % key)
        if args.warmup + args.slow + args.recovery <= 0:
            parser.error("at least one iteration is required")
        run(args)


if __name__ == "__main__":
    main()
