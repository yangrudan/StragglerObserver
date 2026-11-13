#!/usr/bin/env python3
"""Compare real Analyzer processes with production-shaped, delayed metrics.

One TCP connection per simulated eight-rank node and per comparison profile.
No GPU/model is started. Only isolated test installer copies are changed.
The source fixture supplies actual region sets and baseline record fields;
synthetic slow timings and delayed auxiliary spans are explicitly injected.
"""
import argparse
import asyncio
import collections
import json
import math
import os
from pathlib import Path
import resource
import socket
import struct
import subprocess
import sys
import time

import scale_observer as scale
from collector_probe import sampler_cases, stop


def make_fixture(source, destination):
    records = {}
    for line in Path(source).open():
        if not line.startswith('{'):
            continue
        event = json.loads(line)
        if event.get('event') != 'straggler_raw_metric':
            continue
        record = event['record']
        if record['window_id'] == 20 and record['region'] != 'iteration_wall_time':
            record = dict(record)
            for field in ('job_id','hostname','host_ip','timestamp_ns'):
                record.pop(field, None)
            records.setdefault(str(record['global_rank']), []).append(record)
    if len(records) != 32 or sum(map(len, records.values())) != 240:
        raise ValueError('source window 20 does not have expected 32 ranks/240 records')
    scale.dump(destination, dict(source_sha256=scale.hash_file(source), source_window=20,
                                description='Deidentified actual baseline fields, 7/7/7/9 regions by PP', records=records))


class Client:
    def __init__(self, config, profile, node, totals):
        self.config, self.profile, self.node, self.totals = config, profile, node, totals
        self.instance = 'delay-%s-node-%d' % (config['run_id'], node)
        self.reader = self.writer = None
        self.sequence = 0

    async def send(self, records, handshake=False):
        self.sequence += 1
        payload = json.dumps(dict(schema_version=1, agent_instance_id=self.instance,
                                 agent_hostname='node-%04d' % self.node,
                                 batch_seq=self.sequence, sent_at_ns=time.time_ns(), records=records),
                             separators=(',', ':')).encode()
        if len(payload) > 65536:
            raise ValueError('frame exceeds production limit')
        began, deadline, backoff = time.monotonic(), time.monotonic()+60, .1
        while True:
            try:
                if self.writer is None:
                    self.reader, self.writer = await asyncio.wait_for(asyncio.open_connection('127.0.0.1',self.profile['port']),5)
                    self.writer.get_extra_info('socket').setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                self.writer.write(struct.pack('!I',len(payload))+payload)
                await self.writer.drain()
                size = struct.unpack('!I',await asyncio.wait_for(self.reader.readexactly(4),5))[0]
                if not 0 < size <= 65536:
                    raise ValueError('invalid ACK size')
                ack = json.loads(await asyncio.wait_for(self.reader.readexactly(size),5))
                if ack['agent_instance_id'] != self.instance or ack['batch_seq'] != self.sequence:
                    raise ValueError('ACK mismatch')
                break
            except (OSError,asyncio.TimeoutError,asyncio.IncompleteReadError):
                self.totals['retries'] += 1
                if self.writer:
                    self.writer.close()
                    try: await self.writer.wait_closed()
                    except OSError: pass
                self.reader = self.writer = None
                if time.monotonic() > deadline:
                    raise
                await asyncio.sleep(backoff)
                backoff = min(5,backoff*2)
        if not handshake:
            self.totals['records_acked'] += len(records)
            self.totals['batches_acked'] += 1
            self.totals['ack_ms'].append((time.monotonic()-began)*1000)

    async def close(self):
        if self.writer:
            self.writer.close()
            try: await self.writer.wait_closed()
            except OSError: pass


def baseline(config, node):
    result = []
    stage_size = config['world_size']//config['pp']
    for rank in range(node*8,node*8+8):
        pp = rank//stage_size
        source_pp = 0 if pp == 0 else 3 if pp == config['pp']-1 else 1
        for prototype in config['fixture']['records'][str(source_pp*8+rank%8)]:
            record = dict(prototype)
            record.update(schema_version=1,hostname='node-%04d'%node,host_ip='',
                          global_rank=rank,local_rank=rank%8,tp_rank=0,
                          pp_rank=pp,ep_rank=rank%8,expert_dp_rank=(rank%stage_size)//8,
                          runtime_topology=dict(world_size=config['world_size'],tp=1,cp=1,pp=config['pp'],ep=8),
                          model_layout_signature='tp1-pp%d-ep8-cp1'%config['pp'],
                          expected_iteration_ms=config['iteration_ms'],iteration_overrun_ratio=.8,iteration_warmup=5)
            result.append(record)
    return result


def is_delayed(config, record):
    # Exactly one eight-rank node in the final stage: seven late peers,
    # local rank 2 timely, matching the observed production shape. At scale
    # these seven cohorts also have 39 timely DP peers each.
    first_last_stage=(config['pp']-1)*(config['world_size']//config['pp'])
    return (first_last_stage <= record['global_rank'] < first_last_stage+8
            and record['ep_rank'] != 2 and record['region']=='iteration_device_span')


async def node_worker(config,node,index,totals,ready):
    prototypes = baseline(config,node)
    clients=[Client(config,p,node,totals[p['name']]) for p in config['profiles']]
    probe=dict(prototypes[0],schema_version=0,job_id='handshake',window_id=0,timestamp_ns=0)
    try:
        await asyncio.gather(*(c.send([probe],handshake=True) for c in clients))
        ready[0] += 1
        node_count=len(range(index,config['nodes'],config['workers']))
        if ready[0] == node_count:
            scale.dump(Path(config['output'])/('ready-%d.json'%index),dict(nodes=node_count))
        gate=Path(config['output'])/'start.json'
        while not gate.exists(): await asyncio.sleep(.1)
        start=json.loads(gate.read_text())['start_at']
        schedule=[]
        for iteration in range(config['steps']):
            due=iteration*config['warm_interval'] if iteration<config['warmup'] else config['warmup']*config['warm_interval']+(iteration-config['warmup'])*config['interval']
            choices=list(enumerate(config['delays'])) if not config.get('mixed_delays') else [(0,config['delays'][max(0,iteration-config['warmup'])%len(config['delays'])])]
            for job,delay in choices:
                if node==0: schedule.append((due,iteration,job,'timing'))
                schedule.append((due+.25,iteration,job,'normal'))
                if iteration>=config['warmup'] and any(is_delayed(config,r) for r in prototypes):
                    schedule.append((due+delay+.25,iteration,job,'late'))
        for due,iteration,job,kind in sorted(schedule):
            await asyncio.sleep(max(0,start+due-time.time()))
            slow=iteration>=config['warmup']
            job_id=config['run_id']+('-mixed' if config.get('mixed_delays') else '-delay-'+str(config['delays'][job]))
            records=[]
            if kind=='timing':
                record=dict(prototypes[0],region='iteration_wall_time',provider='host_wall_clock',
                            work_units=0,elapsed_ms=config['iteration_ms']*(2.2 if slow else 1),
                            microbatch_id=-1,num_microbatches=0,vp_stage=-1,call_index=0)
                records.append(record)
            else:
                for prototype in prototypes:
                    delayed=slow and is_delayed(config,prototype)
                    if delayed != (kind=='late'): continue
                    record=dict(prototype)
                    if delayed: record['elapsed_ms']*=3
                    records.append(record)
            for record in records:
                record.update(job_id=job_id,window_id=iteration,iteration_id=iteration,timestamp_ns=time.time_ns())
            for offset in range(0,len(records),64):
                chunk=records[offset:offset+64]
                await asyncio.gather(*(c.send(chunk) for c in clients))
            lag=max(0,time.time()-(start+due))*1000
            for value in totals.values(): value['schedule_finish_lag_ms'].append(lag)
    finally:
        await asyncio.gather(*(c.close() for c in clients))


async def worker(config,index):
    totals={p['name']:dict(records_acked=0,batches_acked=0,retries=0,ack_ms=[],schedule_finish_lag_ms=[]) for p in config['profiles']}
    ready=[0]
    results=await asyncio.gather(*(node_worker(config,node,index,totals,ready) for node in range(index,config['nodes'],config['workers'])),return_exceptions=True)
    errors=[str(x) for x in results if isinstance(x,BaseException)]
    scale.dump(Path(config['output'])/('worker-%d.json'%index),dict(profiles=totals,errors=errors))


def run_case(args,case):
    root=Path(__file__).resolve().parents[2]
    output=Path(args.output).resolve()/case
    output.mkdir(parents=True,exist_ok=False)
    production=case=='production32'
    profiles=[('default',5000,5000),('wait15',5000,15000)] if production else [('default',5000,5000),('wait35_40',35000,40000),('wait60_65',60000,65000)]
    config=dict(repo=str(root),output=str(output),world_size=32 if production else 10240,
                pp=4 if production else 32,nodes=4 if production else 1280,
                warmup=10 if production else 8,steps=16 if production else 14,warm_interval=1 if production else 25,interval=12 if production else 25,
                iteration_ms=4968.4507795 if production else 25000,
                delays=[12] if production else [25,50],workers=4 if production else 8,
                mixed_delays=not production,
                fixture=json.loads(Path(args.fixture).read_text()),profiles=[],
                run_id='delay-%s-%d'%(case,os.getpid()))
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(max(soft,8192),hard),hard))
    owners,processes,samples=[],[],[]
    began=time.monotonic();start=None
    try:
        for name,window,correlation in profiles:
            directory=output/name;directory.mkdir()
            service=dict(repo=str(root),output=str(directory),world_size=config['world_size'],ranks_per_node=8,
                         debug_records='0',service_nofile=None,window_timeout_ms=window,correlation_wait_ms=correlation)
            pids=scale.setup(service);owners.append((service,pids))
            config['profiles'].append(dict(name=name,port=service['port'],window_ms=window,correlation_ms=correlation))
        scale.dump(output/'config.json',config)
        for index in range(config['workers']):
            with (output/('worker-%d.log'%index)).open('w') as log:
                processes.append(subprocess.Popen([sys.executable,__file__,'--worker-config',str(output/'config.json'),'--worker-index',str(index)],stdout=log,stderr=log))
        print(json.dumps(dict(event='delay_case_started',case=case,output=str(output),profiles=config['profiles'])),flush=True)
        readiness=time.time()+120
        end=None;tick=0
        with (output/'resources.jsonl').open('w') as stream:
            while True:
                if start is None and all((output/('ready-%d.json'%i)).exists() for i in range(config['workers'])):
                    start=time.time()+3
                    scale.dump(output/'start.json',dict(start_at=start))
                    last_due=config['warmup']*config['warm_interval']+(config['steps']-config['warmup']-1)*config['interval']
                    end=start+last_due+max(max(config['delays'])+.25,max(p['correlation_ms']/1000 for p in config['profiles']))+5
                    print(json.dumps(dict(event='delay_all_connections_ready',case=case,nodes=config['nodes'],profiles=len(profiles))),flush=True)
                reading=dict(elapsed_s=time.monotonic()-began,profiles={})
                for profile,(service,pids) in zip(config['profiles'],owners):
                    metrics=scale.read_process(pids['analyzer'])
                    if not metrics or metrics['rss_mib']>8192: raise RuntimeError('analyzer exited or exceeded RSS limit')
                    reading['profiles'][profile['name']]=metrics
                samples.append(reading);stream.write(json.dumps(reading)+'\n');stream.flush()
                tick+=1
                if tick%10==0: print(json.dumps(dict(event='delay_progress',case=case,**reading)),flush=True)
                if start is None and time.time()>readiness: raise RuntimeError('connection readiness timeout')
                if end and time.time()>end:
                    if any(p.poll() is None for p in processes): raise RuntimeError('sender did not finish before analysis drain deadline')
                    break
                if any(p.poll() not in (None,0) for p in processes): raise RuntimeError('sender failed')
                time.sleep(1)
    finally:
        for process in processes:
            if process.poll() is None: process.terminate()
            process.wait(timeout=10)
        for service,pids in owners:
            for name in ('agent','analyzer'): stop(pids[name])
            for kind in pids:
                for suffix in ('pid','log-path'):
                    Path('/tmp/straggler-%s-%s.%s'%(kind,service['job_id'],suffix)).unlink(missing_ok=True)
    workers=[json.loads((output/('worker-%d.json'%i)).read_text()) for i in range(config['workers'])]
    events_per_step=(config['world_size']//config['pp'])*(7*(config['pp']-1)+9)
    expected=(events_per_step+1)*config['steps']*(1 if config.get('mixed_delays') else len(config['delays']))
    report=dict(config=config,expected_records_per_profile=expected,profiles={},errors=[e for w in workers for e in w['errors']])
    for profile,(service,pids) in zip(config['profiles'],owners):
        name=profile['name'];parsed=scale.parse_log(output/name/'analyzer.log')
        generators=[w['profiles'][name] for w in workers]
        ack=[v for w in generators for v in w['ack_ms']]
        lag=[v for w in generators for v in w['schedule_finish_lag_ms']]
        stats=parsed['last_stats']
        report['profiles'][name]=dict(window_ms=profile['window_ms'],correlation_ms=profile['correlation_ms'],
            records_acked=sum(w['records_acked'] for w in generators),records_processed=stats['transport']['records_processed'],
            ack_ms=dict(p99=scale.percentile(ack,.99),max=max(ack,default=0)),
            max_send_finish_lag_ms=max(lag,default=0),retries=sum(w['retries'] for w in generators),
            peak_rss_mib=max(s['profiles'][name]['rss_mib'] for s in samples),
            resource_counters=stats['resource_counters'],iteration_gate=stats['iteration_gate'],
            iteration_span_stats=stats['regions'].get('iteration_device_span',{}),transport=stats['transport'],
            events=parsed['events'],alerts=parsed['alert_examples'])
    issues=list(report['errors'])
    for name,value in report['profiles'].items():
        if value['records_acked']!=expected or value['records_processed']!=expected: issues.append(name+': transport record count mismatch')
        for field in ('invalid_frames','oversized_frames','sequence_gaps','connections_rejected'):
            if value['transport'][field]: issues.append(name+': transport '+field)
    best='wait15' if production else 'wait60_65'
    final=report['profiles'][best]
    if final['resource_counters']['late_records_rejected'] or final['iteration_gate']['candidate_observations_late'] or final['iteration_span_stats']['cohorts_insufficient']:
        issues.append(best+': delayed evidence still lost or late')
    for field,value in final['resource_counters'].items():
        if 'evicted_capacity' in field and value:
            issues.append(best+': '+field+'='+str(value))
    report['sampler']=sampler_cases(config,cases=[(7,32,0,30),(9,32,0,30),(9,32,26,30),(9,32,50,30),(9,32,51,30),(9,32,51,90)])
    report['checks']=dict(passed=not issues,problems=issues)
    scale.dump(output/'report.json',report)
    print(json.dumps(dict(event='delay_case_complete',case=case,report=str(output/'report.json'),checks=report['checks'],
                          summary={n:dict(processed=v['records_processed'],late_records=v['resource_counters']['late_records_rejected'],late_candidates=v['iteration_gate']['candidate_observations_late'],incomplete_spans=v['iteration_span_stats']['cohorts_insufficient'],peak_rss_mib=v['peak_rss_mib']) for n,v in report['profiles'].items()})),flush=True)
    if issues: raise RuntimeError('; '.join(issues))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',default=str(Path(__file__).parent/'fixtures/production25.json'))
    parser.add_argument('--make-fixture')
    parser.add_argument('--output',default='logs/production-delay-'+time.strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--case',choices=('production32','scale10240','all'),default='all')
    parser.add_argument('--worker-config')
    parser.add_argument('--worker-index',type=int,default=0)
    args=parser.parse_args()
    if args.make_fixture:
        Path(args.fixture).parent.mkdir(parents=True,exist_ok=True)
        make_fixture(args.make_fixture,args.fixture)
    elif args.worker_config:
        asyncio.run(worker(json.loads(Path(args.worker_config).read_text()),args.worker_index))
    else:
        for case in ('production32','scale10240') if args.case=='all' else (args.case,): run_case(args,case)


if __name__=='__main__': main()
