#!/usr/bin/env python3
"""Single command: V2 CasP CPU-only A/B; same four-CPU quota throughout."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import run_all as ev

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--g2l',type=Path,default=ev.DEFAULT_G2L)
    p.add_argument('--dataset-root',type=Path)
    p.add_argument('--metadata',type=Path)
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--pthreads',default='4,8,16')
    p.add_argument('--latency-pairs',type=int,default=32)
    p.add_argument('--cnn',action='store_true',help='Also test optional Conv-BN fusion/channels-last with best native thread count')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    counts=[int(x) for x in a.pthreads.split(',')]
    if not counts or len(set(counts))!=len(counts) or not all(1<=n<=64 for n in counts):p.error('Invalid pthread counts')
    a.output.mkdir(parents=True,exist_ok=a.resume)
    env=dict(os.environ)
    for key in ('ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA','ATEN_CPU_CAPABILITY','ONEDNN_VERBOSE','DNNL_VERBOSE','MKL_ENABLE_INSTRUCTIONS'):
        env.pop(key,None)
    ev.save(a.output/'allocation.json',dict(affinity=sorted(os.sched_getaffinity(0)),cpu_threads=ev.cpu_threads(),
        cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,
        lscpu=ev.shell('lscpu','-e=CPU,CORE,SOCKET,NODE,ONLINE'),requested_pthreads=counts,
        note='pthread count is software concurrency, not additional allocated CPUs'))
    base={};rows=[]
    def run(label,opt,n,modes):
        out=a.output/label
        cmd=[sys.executable,'-u',str(ev.HERE/'run_all.py'),'--published-hybrid','--models','coordinate_casp',
             '--modes',modes,'--cpu-threads',str(a.cpu_threads),'--cpu-opt',opt,'--native-threads',str(n),
             '--output',str(out),'--g2l',str(a.g2l),'--latency-pairs',str(a.latency_pairs),'--warmup','2','--cpu-pose-check']
        for name in ('dataset_root','metadata'):
            if getattr(a,name):cmd+=['--'+name.replace('_','-'),str(getattr(a,name))]
        if a.resume and out.exists():cmd+=['--resume']
        subprocess.run(cmd,env=env,check=True)
        results=json.loads((out/'results.json').read_text())
        if len(results)!=len(modes.split(',')) or any(r['status']!='passed' for r in results):raise RuntimeError('Incomplete benchmark')
        for r in results:
            mode=r['mode']
            if label=='stock':base[mode]=r
            b=base[mode]
            if r['checkpoint']['sha256']!=b['checkpoint']['sha256'] or r['latency_indices']!=b['latency_indices']:
                raise RuntimeError('Benchmark identity mismatch')
            info=r['cpu_optimization']
            rows.append(dict(profile=label,mode=mode,torch_threads=r['cpu_threads'],native_pthreads=info.get('native_pthreads',0),
                mean_ms=r['latency_mean_ms'],p50_ms=r['latency_p50_ms'],p95_ms=r['latency_p95_ms'],
                speedup=b['latency_mean_ms']/r['latency_mean_ms'],peak_rss_kib=r['peak_process_rss_kib'],
                subset_auc5=r['cpu_subset_auc5'],delta_subset_auc5=r['cpu_subset_auc5']-b['cpu_subset_auc5'],
                mean_matches=r['mean_matches'],parity_passed=bool(info.get('parity')),isa=info['torch_cpu_capability']))
        with (a.output/'comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        ev.save(a.output/'comparison.json',rows)
    run('stock','stock',1,'cpu1,cpu_multi')
    run('projected','avx512-casp',1,'cpu1,cpu_multi')
    for i,n in enumerate(counts):
        run('pthread-'+str(n),'pthread-casp',n,'cpu1,cpu_multi' if i==0 else 'cpu_multi')
    if a.cnn:
        best=min((r for r in rows if r['mode']=='cpu_multi' and r['profile'].startswith('pthread-')),key=lambda r:r['mean_ms'])
        run('pthread-cnn-'+str(best['native_pthreads']),'pthread-casp-cnn',best['native_pthreads'],'cpu1,cpu_multi')
    print('FINISHED',a.output/'comparison.csv',flush=True)
if __name__=='__main__':main()
