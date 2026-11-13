#!/usr/bin/env python3
"""Probe real collection defaults: flush, framing, backpressure and Event slots.

No model or GPU is required. Installer arguments are captured using the scale
harness's isolated installation. An instrumented ACK receiver measures collection
and intentionally stalls; it is not used to claim analyzer detection correctness.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import scale_observer as scale


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(.02)
    return True


def stop(pid):
    try:
        os.kill(pid, signal.SIGCONT)
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return
    def gone():
        p = Path('/proc/%d/stat' % pid)
        return not p.exists() or p.read_text().split(') ', 1)[1].startswith('Z ')
    if not wait_for(gone, 5):
        os.kill(pid, signal.SIGTERM)


def receive_exact(connection, count):
    result = bytearray()
    while len(result) < count:
        chunk = connection.recv(count - len(result))
        if not chunk:
            raise EOFError()
        result.extend(chunk)
    return bytes(result)


class AckServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.lock = threading.Lock()
        self.sequences = set()
        self.unique_records = 0
        self.duplicate_batches = 0
        self.errors = []
        self.frame_bytes = []
        self.batch_sizes = []
        self.latency_ms = []
        super().__init__(('127.0.0.1', 0), AckHandler)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()


class AckHandler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        try:
            while True:
                size = struct.unpack('!I', receive_exact(self.request, 4))[0]
                if not 0 < size <= 65536:
                    raise ValueError('frame size %d' % size)
                batch = json.loads(receive_exact(self.request, size))
                server.gate.wait()
                received = time.time_ns()
                key = (batch['agent_instance_id'], batch['batch_seq'])
                with server.lock:
                    if key in server.sequences:
                        server.duplicate_batches += 1
                    else:
                        server.sequences.add(key)
                        server.unique_records += len(batch['records'])
                        server.frame_bytes.append(size)
                        server.batch_sizes.append(len(batch['records']))
                        server.latency_ms.extend((received - r['timestamp_ns']) / 1e6 for r in batch['records'])
                ack = json.dumps(dict(schema_version=1, agent_instance_id=key[0], batch_seq=key[1]), separators=(',', ':')).encode()
                self.request.sendall(struct.pack('!I', len(ack)) + ack)
        except (EOFError, ConnectionError, OSError):
            pass
        except Exception as error:
            server.errors.append(str(error))


def payload(config, rank=0, region='mlp_compute', window=0, long_fields=False):
    record = json.loads(scale.record(config, 0, rank, region, False).replace(b'@WINDOW@', str(window).encode()).replace(b'@TIME@', str(time.time_ns()).encode()))
    if long_fields:
        record.update(job_id='j'*128, hostname='h'*255,
                      model_layout_signature='l'*256, region='r'*128, provider='p'*64)
    return json.dumps(record, separators=(',', ':')).encode()


def sender(config_path, index):
    config = json.loads(Path(config_path).read_text())
    sys.path.insert(0, str(Path(config['repo'])/'python/src'))
    from megatron_straggler_patch.sink import UnixDatagramSink
    sink = UnixDatagramSink(config['socket'])
    for iteration in range(config['rounds']):
        time.sleep(max(0, config['start_at'] + iteration * config['interval'] - time.time()))
        for region in (scale.REGIONS + ['slot_%d' % i for i in range(16, config['regions'])])[:config['regions']]:
            sink.send(payload(config, index, region, iteration))
        if index == 0:
            sink.send(payload(config, 0, 'iteration_wall_time', iteration))
    scale.dump(Path(config['case_output'])/('sender-%d.json' % index), dict(sent=sink.sent, dropped=sink.dropped))
    sink.close()


def agent_case(config, arguments, output, name, action):
    directory = output/name
    directory.mkdir()
    server = AckServer()
    socket_path = str(Path(config['local'])/(name+'.sock'))
    args = list(arguments)
    for key, value in [('--socket-path',socket_path), ('--analyzer-addr','127.0.0.1:%d' % server.server_address[1]), ('--stats-interval-ms','100')]:
        args[args.index(key)+1] = value
    logfile = directory/'agent.log'
    with logfile.open('w') as log:
        process = subprocess.Popen(args, stdout=log, stderr=log)
    samples, halt = [], threading.Event()
    def monitor():
        while not halt.wait(.05):
            reading = scale.read_process(process.pid)
            if reading:
                samples.append(reading)
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    result = {}
    try:
        if not wait_for(lambda: Path(socket_path).exists()):
            raise RuntimeError('agent socket not ready')
        result = action(server, socket_path, process, directory)
        time.sleep(.3)
    finally:
        server.gate.set()
        stop(process.pid)
        process.wait(timeout=5)
        halt.set()
        watcher.join()
        server.shutdown()
        server.server_close()
    stats = [json.loads(line) for line in logfile.read_text().splitlines() if line.startswith('{')]
    result.update(command=args, agent_exit=process.returncode,
                  received_records=server.unique_records, receiver_errors=server.errors,
                  duplicate_batches=server.duplicate_batches,
                  max_frame_bytes=max(server.frame_bytes,default=0),
                  batch_sizes=sorted(set(server.batch_sizes)),
                  latency_ms={key:scale.percentile(server.latency_ms,p) for key,p in [('p50',.5),('p99',.99),('max',1)]},
                  last_agent_stats=stats[-1] if stats else {},
                  max_normal_queue=max((x['normal_queue_depth'] for x in stats),default=0),
                  max_priority_queue=max((x['priority_queue_depth'] for x in stats),default=0),
                  peak_rss_mib=max((x['rss_mib'] for x in samples),default=0))
    scale.dump(directory/'report.json',result)
    print(json.dumps(dict(case=name,**result)),flush=True)
    return result


def socket_sender(path, blocking=True):
    connection=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
    connection.settimeout(2 if blocking else 0)
    connection.connect(path)
    return connection


def sampler_cases(config, cases=None):
    sys.path.insert(0,str(Path(config['repo'])/'python/src'))
    from megatron_straggler_patch import sampler as module
    from megatron_straggler_patch.protocol import Topology
    class Clock:
        now=0
        def monotonic(self): return self.now
    class Event:
        ready_at=0
    class Provider:
        name='cpu_fake_event'
        def create_event(self): return Event()
        def record(self,event): event.ready_at=clock.now+delay
        def query(self,event): return clock.now>=event.ready_at
        def elapsed_time(self,start,end): return 1.0
    class Sink:
        count=0
        def send(self,data): self.count+=1; return True
        def close(self): pass
    results=[]
    for regions,capacity,delay,timeout in (cases if cases is not None else [(16,32,0,30),(32,32,0,30),(40,32,0,30),(16,32,35,30),(32,32,35,30),(32,64,35,30),(16,32,60,30),(16,64,60,90)]):
        clock,sink=Clock(),Sink()
        topology=Topology('sampler-probe','probe',0,0,0,0,0,'probe',dict(world_size=8,tp=1,cp=1,pp=1,ep=1),0)
        with patch.object(module,'time',clock):
            sampler=module.AsyncEventSampler(Provider(),sink,topology,queue_capacity=capacity,event_timeout_s=timeout)
            # Deterministic virtual 25s windows, executing the actual query method
            # at exactly the window boundaries. No extra polling/synchronization.
            sampler._stop.set();sampler._signal_worker();sampler._worker.join()
            peak=0
            for window in range(10):
                clock.now=window*25
                if window:
                    sampler.advance_window();sampler._query_previous_windows()
                for region in range(regions):
                    ticket=sampler.claim('slot_%d'%region)
                    with sampler.measure(ticket,1048576): pass
                peak=max(peak,len(sampler._pending))
            clock.now+=100
            sampler.advance_window();sampler._query_previous_windows()
            results.append(dict(regions=regions,capacity=capacity,event_ready_delay_s=delay,
                                event_timeout_s=timeout,attempted=10*regions,exported=sink.count,
                                dropped_queue_full=sampler.dropped_queue_full,
                                dropped_event_timeout=sampler.dropped_event_timeout,
                                query_failures=sampler.query_failures,peak_pending=peak))
            sampler.close()
    return results


def run(output):
    repo=Path(__file__).resolve().parents[2]
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    original=resource.getrlimit(resource.RLIMIT_NOFILE)
    config=dict(repo=str(repo),output=str(output),world_size=8,pp=1,ep=1,ranks_per_node=8,
                iteration_ms=25000,fault_ranks=[],blast_radius=0,regions=32,debug_records='0',service_nofile=None)
    pids={}
    try:
        pids=scale.setup(config)
        arguments=Path('/proc/%d/cmdline'%pids['agent']).read_bytes().decode().split('\0')[:-1]
        limits={name:Path('/proc/%d/limits'%pid).read_text() for name,pid in pids.items()}
    finally:
        for pid in pids.values(): stop(pid)
        for kind in pids:
            for suffix in ['pid','log-path']:
                Path('/tmp/straggler-%s-%s.%s'%(kind,config['job_id'],suffix)).unlink(missing_ok=True)
    report=dict(nofile=original,service_limits=limits,scope='real Rust agent and Python sink; instrumented ACK receiver',
                measurement_change='agent stats interval 100ms instead of 5000ms; all collection limits unchanged',cases={})

    def sparse(server,path,process,directory):
        with socket_sender(path) as client:
            for window in range(10):
                client.send(payload(config,window=window));time.sleep(.3)
        complete=wait_for(lambda:server.unique_records==10)
        return dict(attempted=10,all_received=complete)
    report['cases']['sparse_flush']=agent_case(config,arguments,output,'sparse_flush',sparse)

    def bursts(server,path,process,directory):
        sending=dict(config,socket=path,start_at=time.time()+2,rounds=20,interval=.2,case_output=str(directory))
        scale.dump(directory/'config.json',sending)
        senders=[subprocess.Popen([sys.executable,__file__,'--send-worker',str(directory/'config.json'),'--rank',str(rank)]) for rank in range(8)]
        for child in senders: child.wait(timeout=20)
        counts=[json.loads((directory/('sender-%d.json'%rank)).read_text()) for rank in range(8)]
        sent=sum(x['sent'] for x in counts)
        complete=wait_for(lambda:server.unique_records==sent)
        return dict(attempted=20*(8*32+1),sink_sent=sent,sink_dropped=sum(x['dropped'] for x in counts),all_sent_received=complete)
    report['cases']['burst_8ranks']=agent_case(config,arguments,output,'burst_8ranks',bursts)

    def frames(server,path,process,directory):
        example=payload(config,long_fields=True)
        with socket_sender(path) as client:
            for i in range(128): client.send(payload(config,window=i,long_fields=True))
        return dict(attempted=128,datagram_bytes=len(example),all_received=wait_for(lambda:server.unique_records==128))
    report['cases']['large_frame_split']=agent_case(config,arguments,output,'large_frame_split',frames)

    def pause(server,path,process,directory,overflow=False):
        server.gate.clear()
        count=400 if overflow else 3
        began=time.monotonic()
        with socket_sender(path) as client:
            for iteration in range(count):
                for rank in range(8):
                    for region in scale.REGIONS:
                        client.send(payload(config,rank,region,iteration))
                client.send(payload(config,0,'iteration_wall_time',iteration))
        time.sleep(max(0,6.2-(time.monotonic()-began)))
        server.gate.set()
        def drained():
            lines=(directory/'agent.log').read_text().splitlines()
            stats=[json.loads(x) for x in lines if x.startswith('{')]
            return stats and stats[-1]['batches_acked']==stats[-1]['batches_queued']
        return dict(attempted=count*129,input='blocking UDS to isolate agent queue capacity',
                    receiver_pause_s=time.monotonic()-began,drained=wait_for(drained,15))
    report['cases']['ack_pause']=agent_case(config,arguments,output,'ack_pause',pause)
    report['cases']['queue_overflow']=agent_case(config,arguments,output,'queue_overflow',lambda *args:pause(*args,overflow=True))

    def stalled(server,path,process,directory,windows=1):
        sys.path.insert(0,str(repo/'python/src'))
        from megatron_straggler_patch.sink import UnixDatagramSink
        os.kill(process.pid,signal.SIGSTOP)
        time.sleep(.05)
        sinks=[UnixDatagramSink(path) for _ in range(8)]
        sndbuf=sinks[0]._socket.getsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF)
        began=time.monotonic()
        try:
            regions=scale.REGIONS+['slot_%d'%i for i in range(16,32)]
            for window in range(windows):
                for rank in range(8):
                    for region in regions: sinks[rank].send(payload(config,rank,region,window))
                sinks[0].send(payload(config,0,'iteration_wall_time',window))
        finally:
            os.kill(process.pid,signal.SIGCONT)
        elapsed=(time.monotonic()-began)*1000
        sent=sum(sink.sent for sink in sinks)
        dropped=sum(sink.dropped for sink in sinks)
        for sink in sinks: sink.close()
        return dict(attempted=257*windows,sink_sent=sent,sink_dropped=dropped,send_loop_ms=elapsed,
                    sender_socket_count=8,sender_sndbuf_bytes=sndbuf,
                    all_sent_received=wait_for(lambda:server.unique_records==sent),
                    kernel_max_dgram_qlen=Path('/proc/sys/net/unix/max_dgram_qlen').read_text().strip())
    report['cases']['receiver_stall']=agent_case(config,arguments,output,'receiver_stall',stalled)
    report['cases']['uds_overflow']=agent_case(config,arguments,output,'uds_overflow',lambda *args:stalled(*args,windows=3))
    report['sampler']=sampler_cases(config)
    problems=[]
    for name,case in report['cases'].items():
        if case['agent_exit'] or case['receiver_errors']: problems.append(name+': process/protocol failure')
        for key in ['all_received','all_sent_received','drained']:
            if key in case and not case[key]: problems.append(name+': '+key+' failed')
        if name in ['sparse_flush','burst_8ranks','large_frame_split','ack_pause']:
            if case.get('sink_dropped',0) or case['last_agent_stats']['records_dropped_queue_full']:
                problems.append(name+': unexpected sample loss')
    if not report['cases']['queue_overflow']['last_agent_stats']['records_dropped_queue_full']:
        problems.append('overflow case did not reach queue capacity')
    report['checks']=dict(passed=not problems,problems=problems)
    scale.dump(output/'report.json',report)
    print(json.dumps(dict(event='collector_probe_complete',report=str(output/'report.json'),checks=report['checks'])),flush=True)
    if problems: raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='logs/collector-probe-'+time.strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--send-worker')
    parser.add_argument('--rank',type=int,default=0)
    args=parser.parse_args()
    if args.send_worker: sender(args.send_worker,args.rank)
    else: run(args.output)
