"""Bounded CPU-wall stages and owned-GPU samples; no model/RNG/CUDA calls.

Stage times are host wall time (GPU launches may be asynchronous), not kernel
time. nvidia-smi device utilization is a sampled duty cycle, not FLOP utilization.
Missing/unsupported metrics are null, never fabricated idle zeros.
"""
from contextlib import contextmanager
import copy
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from contextlib import nullcontext


class StageTimings:
    def __init__(self,*,clock=time.monotonic,cpu_clock=time.process_time,activity=None,record_context=None):
        self.clock=clock; self.cpu_clock=cpu_clock; self.activity=activity
        self.record_context=record_context
        self.rows={}

    @contextmanager
    def measure(self,name):
        if not re.fullmatch('[a-z0-9_./-]{1,100}',name or ''):
            raise ValueError('Fixed stage label required')
        if name not in self.rows and len(self.rows)>=128:
            raise ValueError('Stage cardinality bound reached')
        row=self.rows.setdefault(name,dict(calls=0,failed_calls=0,wall_seconds=0.,
            process_cpu_seconds=0.,max_wall_seconds=0.))
        start=self.clock(); cpu=self.cpu_clock(); failed=True
        if self.activity: self.activity(name)
        marker=self.record_context(name) if self.record_context else nullcontext()
        marker.__enter__()
        try:
            yield
            failed=False
        finally:
            marker.__exit__(None,None,None)
            wall=max(0.,self.clock()-start); used=max(0.,self.cpu_clock()-cpu)
            row['calls']+=1; row['failed_calls']+=int(failed)
            row['wall_seconds']+=wall; row['process_cpu_seconds']+=used
            row['max_wall_seconds']=max(row['max_wall_seconds'],wall)
            if self.activity: self.activity('idle_or_waiting')

    def snapshot(self):
        return dict(scope='host wall/process CPU; asynchronous GPU launches; not CUDA kernel time',
                    stages=copy.deepcopy(self.rows))


FIELDS=('uuid','index','utilization.gpu','utilization.memory','memory.used','memory.total',
        'power.draw','clocks.sm','temperature.gpu')
KEYS=('uuid','index','gpu_util_percent','memory_util_percent','memory_used_mib',
      'memory_total_mib','power_w','sm_clock_mhz','temperature_c')


def parse_gpu_sample(raw):
    rows=list(csv.reader(io.StringIO(raw.strip())))
    if len(rows)!=1 or len(rows[0])!=len(FIELDS):
        raise ValueError('Exactly one owned GPU query row required')
    result={}
    for key,value in zip(KEYS,rows[0]):
        value=value.strip()
        if key=='uuid':
            if not re.fullmatch('GPU-[a-zA-Z0-9-]+',value):
                raise ValueError('Physical GPU UUID missing')
            result[key]=value
        elif value in ('N/A','[N/A]','[Not Supported]','Not Supported'):
            result[key]=None
        else:
            number=float(value)
            if not math.isfinite(number) or number<0 or (key.endswith('percent') and number>100):
                raise ValueError('Invalid GPU metric')
            result[key]=number
    return result


class GPUUsageSampler:
    """Single owned GPU, 5s cadence, bounded12h maximum, timeout2s/query.

    Writes raw JSONL immediately on the persistent actor output root. Bounded
    samples are also returned in result.json for ordinary terminal readback.
    A sampling error never mutates training or masquerades as utilization0.
    """
    def __init__(self,path,*,gpu_id,max_seconds=1800,interval_seconds=5.,
                 command_runner=subprocess.run,clock=time.monotonic,cpu_clock=time.process_time):
        if (not re.fullmatch(r'(?:[0-9]+|GPU-[a-zA-Z0-9-]+)',gpu_id or '')
                or type(max_seconds) is not int or not 1<=max_seconds<=87300
                or interval_seconds not in (1.,5.)):
            raise ValueError('One physical GPU selector and approved sampling bounds required')
        self.path=Path(path)
        if any(p.is_symlink() for p in (self.path,*self.path.parents)) or not self.path.parent.is_dir():
            raise ValueError('Owned existing non-symlink telemetry directory required')
        self.handle=self.path.open('x',encoding='utf-8')
        self.gpu_id=gpu_id; self.limit=max_seconds; self.interval=interval_seconds
        self.runner=command_runner; self.clock=clock; self.cpu_clock=cpu_clock
        self.started=clock(); self.cpu_start=cpu_clock()
        self.samples=[]; self.errors=[]; self.bytes=0; self.uuid=None
        self.max_samples=math.ceil(max_seconds/interval_seconds)+3
        self.max_bytes=max(512*2**10,self.max_samples*1024)
        self.lock=threading.Lock(); self.stop_event=threading.Event()
        self.activity='initialization'; self.thread=None; self.closed=False

    def set_activity(self,name):
        with self.lock: self.activity=name

    def sample_once(self):
        if self.closed or self.stop_event.is_set(): return
        tick=self.clock()
        if tick-self.started>=self.limit or len(self.samples)>=self.max_samples:
            self.stop_event.set(); return
        with self.lock: phase=self.activity
        row=dict(sampled_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 elapsed_seconds=tick-self.started,phase=phase,metrics=None)
        try:
            proc=self.runner(['nvidia-smi','-i',self.gpu_id,'--query-gpu='+','.join(FIELDS),
                              '--format=csv,noheader,nounits'],text=True,capture_output=True,
                             timeout=2,check=True)
            metrics=parse_gpu_sample(proc.stdout)
            if self.uuid is not None and metrics['uuid']!=self.uuid:
                raise ValueError('Owned GPU UUID changed during sampling')
            self.uuid=metrics['uuid']; row['metrics']=metrics
        except Exception as exc:
            # Only type, not stderr/environment/credentials, enters evidence.
            row['error_type']=type(exc).__name__
        row['query_completed_at_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        row['query_wall_seconds']=max(0.,self.clock()-tick)
        row['actor_process_cpu_seconds_since_start']=max(0.,self.cpu_clock()-self.cpu_start)
        raw=json.dumps(row,sort_keys=True,allow_nan=False)+'\n'
        size=len(raw.encode())
        if self.bytes+size>self.max_bytes:
            self.errors.append('telemetry_byte_cap_reached'); self.stop_event.set(); return
        self.handle.write(raw); self.handle.flush(); self.bytes+=size
        with self.lock: self.samples.append(row)

    def _loop(self):
        try:
            while not self.stop_event.is_set():
                tick=self.clock(); self.sample_once()
                self.stop_event.wait(max(0.,self.interval-(self.clock()-tick)))
        except Exception as exc:
            self.errors.append(type(exc).__name__); self.stop_event.set()

    def start(self):
        if self.thread is not None or self.closed: raise ValueError('Sampler already started/closed')
        self.thread=threading.Thread(target=self._loop,name='owned-gpu-usage',daemon=True)
        self.thread.start()

    def snapshot(self):
        with self.lock: samples=copy.deepcopy(self.samples)
        valid=[r['metrics'] for r in samples if r['metrics'] is not None]
        summary={}
        for key in KEYS[2:]:
            values=[v[key] for v in valid if v[key] is not None]
            summary[key]=dict(valid_samples=len(values),sample_mean=sum(values)/len(values) if values else None,
                              sample_max=max(values) if values else None)
        artifact=None
        if self.closed:
            raw=self.path.read_bytes()
            artifact=dict(path=str(self.path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        return dict(enabled=True,interval_seconds=self.interval,query_timeout_seconds=2,
            maximum_samples=self.max_samples,maximum_bytes=self.max_bytes,
            samples=samples,summary=summary,errors=self.errors[:],artifact=artifact,
            sampling_complete=self.closed,coverage_seconds=(samples[-1]['elapsed_seconds']-
                samples[0]['elapsed_seconds']) if len(samples)>1 else 0.,
            limitations=['%gs point samples, not time-weighted duty cycle or FLOP utilization'%self.interval,
                'host phase is approximate at query start, not per-kernel attribution',
                'initial runtime setup before actor creation not sampled',
                'nvidia-smi memory includes device/process/allocator use, not only live tensors'])

    def close(self):
        if self.closed: return self.snapshot()
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.)
            if self.thread.is_alive():
                return dict(enabled=True,sampling_complete=False,errors=['sampler_stop_timeout'],
                            artifact=None)
        self.handle.close(); self.closed=True
        return self.snapshot()


def owned_gpu_selector():
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not re.fullmatch(r'(?:[0-9]+|GPU-[a-zA-Z0-9-]+)',visible):
        raise ValueError('Exactly one Ray physical CUDA_VISIBLE_DEVICES selector required')
    return visible


class ProcessGPUUsageSampler:
    """Independent nvidia-smi1Hz process: unaffected by training Python GIL.

    Raw UTC/query-completion timing stays visible; provider utilization windows
    still cannot be treated as exact per-batch instantaneous utilization.
    """
    def __init__(self,path,*,gpu_id,max_seconds):
        if not re.fullmatch(r'(?:[0-9]+|GPU-[a-zA-Z0-9-]+)',gpu_id or '') or not 1<=max_seconds<=87300:
            raise ValueError('Scoped owned GPU and87300s guard required')
        self.path=Path(path);self.phase_path=self.path.with_suffix('.phase.json')
        if self.path.exists() or not self.path.parent.is_dir() or any(x.is_symlink() for x in [self.path,*self.path.parents]):
            raise ValueError('New own telemetry path required')
        self.gpu_id=gpu_id;self.limit=max_seconds;self.proc=None;self.envelope=None;self.closed=False
        self.set_activity('initialization')

    def _write_phase(self,name):
        temporary=self.phase_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(phase=name,at_utc=dt.datetime.now(dt.timezone.utc).isoformat())))
        temporary.replace(self.phase_path)

    def set_activity(self,name):
        if self.envelope is None:self._write_phase(name)

    def set_envelope(self,name):
        self.envelope=name;self._write_phase(name or 'idle_or_waiting')

    def start(self):
        import sys
        if self.proc is not None:raise ValueError('Sampler already started')
        self.proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--gpu-usage-worker',str(self.path),self.gpu_id,str(self.limit),str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

    def snapshot(self):
        # Raw fullrun remains durable and packaged; result embeds only bounded tail.
        from collections import deque
        tail=deque(maxlen=50);summary={};phases={};errors={};first=None;last=None;count=0
        def accumulate(target,metrics):
            for key in KEYS[2:]:
                value=metrics.get(key)
                if value is not None:
                    row=target.setdefault(key,dict(valid_samples=0,total=0.,sample_max=None))
                    row['valid_samples']+=1;row['total']+=value
                    row['sample_max']=value if row['sample_max'] is None else max(row['sample_max'],value)
        if self.path.exists():
            with self.path.open() as handle:
                for line in handle:
                    try:row=json.loads(line)
                    except json.JSONDecodeError:
                        errors['incomplete_last_row']=errors.get('incomplete_last_row',0)+1;continue
                    count+=1;tail.append(row);first=row if first is None else first;last=row
                    if row.get('error_type'):errors[row['error_type']]=errors.get(row['error_type'],0)+1
                    metrics=row.get('metrics')
                    if metrics:
                        accumulate(summary,metrics)
                        phase=row.get('phase','');category='training/'+phase.rsplit('/',1)[-1] if phase.startswith('training/') else 'setup_or_idle'
                        accumulate(phases.setdefault(category,{}),metrics)
        for group in [summary,*phases.values()]:
            for row in group.values():row['sample_mean']=row.pop('total')/row['valid_samples']
        artifact=None
        if self.closed and self.path.exists():
            with self.path.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
            artifact=dict(path=str(self.path),bytes=self.path.stat().st_size,sha256=digest)
        if self.proc and self.proc.poll() not in (None,0,-15):errors['sampler_exit_%d'%self.proc.returncode]=1
        return dict(enabled=True,independent_process=True,interval_seconds=1.,query_timeout_seconds=2,maximum_samples=self.limit+3,maximum_bytes=max(512*2**10,(self.limit+3)*1024),
            samples=list(tail),samples_scope='Exact last50points; complete raw artifact separately',total_sample_count=count,summary=summary,point_metrics_by_phase=phases,errors=list(errors),error_counts=errors,artifact=artifact,sampling_complete=self.closed,
            coverage_seconds=last['elapsed_seconds']-first['elapsed_seconds'] if count>1 else 0.,
            limitations=['1s NVIDIA utilization.gpu points with actual query windows; not exact perbatchmeans.', 'Full rawJSONL contains setup/training/batchUTC/idle; summary separates phases.', 'Sampling starts at GPU actor modelsetup, covers all training when monitor remains healthy.'])

    def close(self):
        if not self.closed:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:self.proc.wait(timeout=4)
                except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait(timeout=3)
            self.closed=True
        value=self.snapshot()
        # SIGTERM is the expected local monitor stop, not a GPU job failure.
        if self.proc and self.proc.returncode==-15:value['errors']=[x for x in value['errors'] if x!='sampler_exit_-15']
        return value


def run_usage_worker(path,gpu_id,seconds,parent_pid):
    import signal
    sampler=GPUUsageSampler(path,gpu_id=gpu_id,max_seconds=seconds,interval_seconds=1.)
    # Only this independent process reads the phase envelope; model process has
    # no telemetry thread competing for the GIL during large copies/hash.
    def stop(signum,frame):sampler.stop_event.set()
    signal.signal(signal.SIGTERM,stop)
    phase=Path(path).with_suffix('.phase.json')
    try:
        while not sampler.stop_event.is_set() and os.getppid()==parent_pid:
            tick=time.monotonic()
            sampler.set_activity(json.loads(phase.read_text())['phase'])
            sampler.sample_once()
            sampler.stop_event.wait(max(0.,1.-(time.monotonic()-tick)))
    finally:
        sampler.close()


if __name__=='__main__':
    import sys
    if len(sys.argv)==6 and sys.argv[1]=='--gpu-usage-worker':
        run_usage_worker(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
    else:raise SystemExit('Only scoped GPU usage worker invocation supported')
