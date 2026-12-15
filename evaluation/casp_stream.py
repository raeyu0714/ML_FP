"""Bounded prefetch / inference / asynchronous result log pipeline.
One pair in flight in the reader and one in the writer. Includes initial fill
and final drain in wall time; no pose solver or hidden data-cache assumption.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time

def run_stream(indices,load,compute,path):
    indices=list(indices)
    if not indices:raise ValueError('Empty stream')
    def load_one(i):
        t=time.perf_counter();data=load(i)
        return data,(time.perf_counter()-t)*1000
    rows=[];load_ms=0.;load_wait=0.;compute_ms=0.;write_ms=0.;write_wait=0.
    tick=time.perf_counter()
    with path.open('w') as f, ThreadPoolExecutor(max_workers=1,thread_name_prefix='casp-reader') as reader, ThreadPoolExecutor(max_workers=1,thread_name_prefix='casp-writer') as writer:
        def write_one(row):
            t=time.perf_counter()
            f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
            return (time.perf_counter()-t)*1000
        read=reader.submit(load_one,indices[0]);pending=None
        for j,i in enumerate(indices):
            t=time.perf_counter();data,io=read.result();wait=(time.perf_counter()-t)*1000
            load_ms+=io;load_wait+=wait
            if j+1<len(indices):read=reader.submit(load_one,indices[j+1])
            t=time.perf_counter();row=compute(i,data)
            elapsed=(time.perf_counter()-t)*1000
            compute_ms+=elapsed
            row=dict(row,load_service_ms=io,load_wait_ms=wait,compute_wall_ms=elapsed)
            del data
            if pending is not None:
                t=time.perf_counter();write_ms+=pending.result();write_wait+=(time.perf_counter()-t)*1000
            pending=writer.submit(write_one,row);rows.append(row)
        if pending is not None:
            t=time.perf_counter();write_ms+=pending.result();write_wait+=(time.perf_counter()-t)*1000
    wall=(time.perf_counter()-tick)*1000;n=len(rows)
    return dict(pairs=n,wall_ms=wall,amortized_ms=wall/n,pairs_per_second=1000*n/wall,
        load_service_ms=load_ms,exposed_load_wait_ms=load_wait,compute_service_ms=compute_ms,
        write_service_ms=write_ms,exposed_write_wait_ms=write_wait,
        compute_p50_ms=statistics.median(r['compute_wall_ms'] for r in rows),
        boundary='wall clock first prefetch submission through final log flush; includes decode/resize, matching, native coordinates and log write; excludes pose solver, model setup and tuning',
        queue_depth=1)
