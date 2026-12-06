"""Bounded input/hash A/B; exact input bytes, DMA-fenced256MiB pinned pool."""
import datetime as dt
import hashlib
import json
import time
import warnings
from collections.abc import Mapping
import numpy as np
from shared_window_cache import TorchCudaBackend,INPUT_KEYS,arrays,input_fingerprint,tensor_bytes


def measured_fingerprint(batch,mode):
    if mode not in ('baseline','candidate') or not isinstance(batch,Mapping) or not set(INPUT_KEYS)<=set(batch):
        raise ValueError('Complete batch and reviewed variant required')
    digest=hashlib.sha256();rows=[];began=time.perf_counter()
    for key in sorted(INPUT_KEYS):
        value=batch[key]
        if hasattr(value,'detach'):
            if value.device.type!='cpu':raise ValueError('Hash CPU inputs before H2D')
            value=value.detach().contiguous().numpy()
        value=np.asarray(value);row=dict(key=key,bytes=int(value.nbytes))
        t=time.perf_counter();valid=not value.dtype.hasobject and bool(np.isfinite(value).all())
        row['finite_check_seconds']=time.perf_counter()-t
        if not valid:raise ValueError('Finite numeric input required: '+key)
        t=time.perf_counter();digest.update(json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
        row['metadata_seconds']=time.perf_counter()-t
        t=time.perf_counter();contiguous=np.ascontiguousarray(value);row['contiguous_seconds']=time.perf_counter()-t
        t=time.perf_counter();payload=contiguous.tobytes() if mode=='baseline' else memoryview(contiguous).cast('B')
        row['byte_materialization_seconds']=time.perf_counter()-t
        t=time.perf_counter();digest.update(payload);row['sha_update_seconds']=time.perf_counter()-t
        rows.append(row);del payload,contiguous
    return digest.hexdigest(),time.perf_counter()-began,rows


class InputPrepareABBackend(TorchCudaBackend):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.pool={};self.pool_events={};self.pool_bytes=0;self.pool_cap=256*2**20
        self.pool_allocations=0;self.mode='baseline';self.rows=[];self.micro_rows=[]
        self.current=None;self.benchmark_done=False;self.batch_start=None

    @staticmethod
    def utc():return dt.datetime.now(dt.timezone.utc).isoformat()

    def begin_batch(self,index,variant):
        if self.current is not None or variant not in ('warmup','baseline','candidate'):raise ValueError('Bad A/B batch boundary')
        self.mode='candidate' if variant=='candidate' else 'baseline'
        self.current=dict(batch_index=index,variant=variant,began_at_utc=self.utc(),hash_keys=[],transfer_keys=[])
        self.batch_start=time.perf_counter()

    def fingerprint(self,batch):
        sha,seconds,rows=measured_fingerprint(batch,self.mode)
        if self.current is not None:self.current.update(hash_seconds=seconds,hash_keys=rows,input_sha256=sha)
        return sha

    def pinned(self,key,value,row):
        signature=(tuple(value.shape),str(value.dtype));old=self.pool.get(key);t=time.perf_counter()
        if old is not None and old['signature']!=signature:raise ValueError('Pinned pool shape/dtype changed')
        if old is None:
            if not value.flags.c_contiguous or value.dtype.hasobject:raise ValueError('Reviewed contiguous numeric inputs required')
            if self.pool_bytes+value.nbytes>self.pool_cap:raise MemoryError('Pinned pool256MiB cap exceeded')
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='The given NumPy array is not writable')
                dtype=self.torch.from_numpy(value).dtype
            host=self.torch.empty(tuple(value.shape),dtype=dtype,device='cpu',pin_memory=True)
            old=dict(signature=signature,host=host);self.pool[key]=old
            self.pool_bytes+=value.nbytes;self.pool_allocations+=1;row['pool_allocated']=True
        else:row['pool_allocated']=False
        row['pool_lookup_or_allocate_seconds']=time.perf_counter()-t
        # A host buffer is never overwritten until its previous H2D completed.
        t=time.perf_counter();previous=self.pool_events.get(key)
        if previous is not None:previous.synchronize()
        row['reuse_dma_fence_seconds']=time.perf_counter()-t
        host=old['host'];t=time.perf_counter();np.copyto(host.numpy(),value,casting='no')
        row['numpy_to_pinned_copy_seconds']=time.perf_counter()-t
        return host

    def transfer(self,batch):
        torch=self.torch;result={};details=[];events=[];hosts=[];began=time.perf_counter()
        with torch.cuda.stream(self.stream):
            for key,value in batch.items():
                if not isinstance(value,np.ndarray):result[key]=value;continue
                row=dict(key=key,bytes=int(value.nbytes));t=time.perf_counter()
                if self.mode=='baseline':
                    copied=np.array(value,copy=True);row['numpy_copy_seconds']=time.perf_counter()-t
                    t=time.perf_counter();view=torch.from_numpy(copied);row['from_numpy_seconds']=time.perf_counter()-t
                    t=time.perf_counter();host=view.pin_memory();row['pin_allocate_and_copy_seconds']=time.perf_counter()-t
                else:host=self.pinned(key,value,row)
                hosts.append(host)
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record(self.stream);t=time.perf_counter();result[key]=host.to('cuda',non_blocking=True)
                row['h2d_enqueue_host_seconds']=time.perf_counter()-t;end.record(self.stream)
                if self.mode=='candidate':self.pool_events[key]=end
                events.append((row,start,end));details.append(row)
        t=time.perf_counter();torch.cuda.current_stream().wait_stream(self.stream)
        for tensor in arrays(result):tensor.record_stream(torch.cuda.current_stream())
        if self.current is not None:
            self.current.update(wait_stream_enqueue_seconds=time.perf_counter()-t,transfer_host_seconds=time.perf_counter()-began,transfer_keys=details)
            # Hold baseline source tensors until DMA complete too.
            self.current['_events']=events;self.current['_hosts']=hosts
        return result

    def finish_events(self,row):
        t=time.perf_counter()
        for detail,start,end in row.pop('_events',[]):
            end.synchronize();detail['h2d_cuda_event_seconds']=start.elapsed_time(end)/1000
        row['post_work_event_completion_wait_seconds']=time.perf_counter()-t;row.pop('_hosts',None)
        row['h2d_cuda_event_sum_seconds']=sum(x.get('h2d_cuda_event_seconds',0) for x in row['transfer_keys'])

    def end_batch(self):
        if self.current is None:raise ValueError('Missing A/B batch')
        row=self.current;self.finish_events(row)
        row.update(ended_at_utc=self.utc(),batch_wall_seconds=time.perf_counter()-self.batch_start,pool_bytes=self.pool_bytes,pool_allocations=self.pool_allocations)
        self.rows.append(row);self.current=None

    def benchmark(self,batch,identity,guard):
        if self.benchmark_done:raise ValueError('Benchmark cannot repeat')
        torch=self.torch;guard();original=input_fingerprint(batch)
        if original!=identity['input_sha256']:raise ValueError('Benchmark inputSHA mismatch')
        self.check_budget(tensor_bytes(batch))
        # Prime both variants, then four balanced pairs AB/BA/AB/BA.
        order=['baseline','candidate','baseline','candidate','candidate','baseline','baseline','candidate','candidate','baseline']
        for trial,mode in enumerate(order):
            guard();torch.cuda.synchronize()
            row=dict(trial=trial,variant=mode,warmup=trial<2,input_sha256=original,began_at_utc=self.utc(),hash_keys=[],transfer_keys=[])
            self.mode=mode;self.current=row;t=time.perf_counter()
            digest,seconds,keys=measured_fingerprint(batch,mode);row.update(hash_seconds=seconds,hash_keys=keys)
            if digest!=original:raise ValueError('Candidate hash changed input identity')
            payload=self.transfer(batch);self.finish_events(row)
            row.update(hash_and_transfer_completed_seconds=time.perf_counter()-t,ended_at_utc=self.utc())
            self.current=None;exact={}
            # All DtoH/byte validation is OUTSIDE measured A/B timing.
            for key,value in batch.items():
                if not isinstance(value,np.ndarray):continue
                actual=payload[key].detach().cpu().numpy()
                exact[key]=bool(actual.shape==value.shape and actual.dtype==value.dtype and actual.tobytes()==value.tobytes())
                del actual
            if not all(exact.values()):raise ValueError('H2D changed input bytes')
            row.update(device_input_byte_exact=exact,pool_bytes=self.pool_bytes)
            del payload;self.micro_rows.append(row);guard()
        if input_fingerprint(batch)!=original:raise ValueError('Benchmark mutated source')
        self.mode='baseline';self.benchmark_done=True

    def diagnostic_snapshot(self):
        return dict(schema='input-prepare-ab-v36',benchmark_done=self.benchmark_done,microbenchmark=self.micro_rows,batches=self.rows,pool_bytes=self.pool_bytes,pool_allocations=self.pool_allocations,host_pool_cap_bytes=self.pool_cap,
            limitations=['Same-input micro A/B measures input/hash only, not model speedup.',
                'Warmup1+16different normal batches alternate8baseline/8candidate, not exact same-model-state A/B.',
                'Candidate includes zero-copy hash and pinned buffer reuse; fine timers distinguish contributions.',
                'CUDA events may include scheduling delay between enqueues; not GPU utilization or kernel profiling.',
                'Each host reuse fenced before overwrite; original GPU/node/RSS/finite guards retained.'])


class PooledInputBackend(TorchCudaBackend):
    """Reviewed candidate hash and DMA-fenced pinned pool, without A/B timers."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.pool={};self.events={};self.pool_bytes=0;self.pool_cap=256*2**20

    def fingerprint(self,batch):
        if not isinstance(batch,Mapping) or not set(INPUT_KEYS)<=set(batch):
            raise ValueError('Complete native augmented batch required')
        digest=hashlib.sha256()
        for key in sorted(INPUT_KEYS):
            value=batch[key]
            if hasattr(value,'detach'):
                if value.device.type!='cpu':raise ValueError('Hash CPU inputs before H2D')
                value=value.detach().contiguous().numpy()
            value=np.asarray(value)
            if value.dtype.hasobject or not np.isfinite(value).all():raise ValueError('Finite numeric input required: '+key)
            digest.update(json.dumps([key,str(value.dtype),list(value.shape)],separators=(',',':')).encode())
            digest.update(memoryview(np.ascontiguousarray(value)).cast('B'))
        return digest.hexdigest()

    def transfer(self,batch):
        torch=self.torch;result={}
        with torch.cuda.stream(self.stream):
            for key,value in batch.items():
                if not isinstance(value,np.ndarray):result[key]=value;continue
                signature=(tuple(value.shape),str(value.dtype));old=self.pool.get(key)
                if old is not None and old['signature']!=signature:raise ValueError('Pinned pool shape/dtype changed')
                if old is None:
                    if not value.flags.c_contiguous or value.dtype.hasobject:raise ValueError('Reviewed contiguous numeric inputs required')
                    if self.pool_bytes+value.nbytes>self.pool_cap:raise MemoryError('Pinned pool256MiB cap exceeded')
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore',message='The given NumPy array is not writable')
                        dtype=torch.from_numpy(value).dtype
                    old=dict(signature=signature,host=torch.empty(tuple(value.shape),dtype=dtype,device='cpu',pin_memory=True))
                    self.pool[key]=old;self.pool_bytes+=value.nbytes
                previous=self.events.get(key)
                if previous is not None:previous.synchronize()
                host=old['host'];np.copyto(host.numpy(),value,casting='no')
                result[key]=host.to('cuda',non_blocking=True)
                end=torch.cuda.Event();end.record(self.stream);self.events[key]=end
        torch.cuda.current_stream().wait_stream(self.stream)
        for tensor in arrays(result):tensor.record_stream(torch.cuda.current_stream())
        return result
