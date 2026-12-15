#!/usr/bin/env python3
"""One command: same-worker AMD CPU A/B, original 32 pairs, 1T and 4T."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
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
    p.add_argument('--latency-pairs',type=int,default=32)
    p.add_argument('--models',default='coordinate_casp')
    p.add_argument('--profiles',default='stock,avx2-casp,avx512-casp,avx512-casp-cnn')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    profiles=a.profiles.split(',')
    if profiles[0]!='stock' or len(set(profiles))!=len(profiles) or not set(profiles)<= {'stock','avx512-cnn','avx512-blocked','avx2-control','avx2-casp','avx512-casp','avx512-casp-cnn'}:
        p.error('Profiles must start with stock')
    models=a.models.split(',')
    if not set(models)<=set(ev.PUBLISHED_HYBRIDS)|{'xfeat_mnn'}:p.error('Unknown model')
    a.output.mkdir(parents=True,exist_ok=a.resume)
    env=dict(os.environ)
    for key in ('ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA','ATEN_CPU_CAPABILITY','ONEDNN_VERBOSE','DNNL_VERBOSE','MKL_ENABLE_INSTRUCTIONS'):
        env.pop(key,None)
    base={}
    rows=[]
    for profile in profiles:
        out=a.output/profile
        cmd=[sys.executable,'-u',str(ev.HERE/'run_all.py'),'--published-hybrid','--modes','cpu1,cpu_multi',
             '--models',a.models,'--output',str(out),'--g2l',str(a.g2l),'--cpu-threads',str(a.cpu_threads),
             '--latency-pairs',str(a.latency_pairs),'--warmup','2','--cpu-opt',profile,'--cpu-pose-check']
        for name in ('dataset_root','metadata'):
            if getattr(a,name):cmd+=['--'+name.replace('_','-'),str(getattr(a,name))]
        if a.resume:cmd+=['--resume']
        subprocess.run(cmd,env=env,check=True)
        results=json.loads((out/'results.json').read_text())
        if len(results)!=2*len(models) or any(r['status']!='passed' for r in results):raise RuntimeError('Incomplete benchmark')
        for r in results:
            key=(r['model'],r['mode'])
            if profile=='stock':base[key]=r
            b=base[key]
            if r['checkpoint']['sha256']!=b['checkpoint']['sha256'] or r['latency_indices']!=b['latency_indices']:raise RuntimeError('Comparison mismatch')
            smoke=(out/r['model']/r['mode']/'smoke.log').read_text(errors='replace')
            # Count executed oneDNN AVX512 primitives, not merely advertised ISA.
            isa_lines=[line for line in smoke.splitlines() if 'verbose' in line.lower() and ',exec,' in line.lower() and 'avx512' in line.lower()]
            rows.append(dict(profile=profile,model=r['model'],mode=r['mode'],threads=r['cpu_threads'],
                mean_ms=r['latency_mean_ms'],p50_ms=r['latency_p50_ms'],p95_ms=r['latency_p95_ms'],
                speedup=b['latency_mean_ms']/r['latency_mean_ms'],peak_rss_kib=r['peak_process_rss_kib'],
                subset_auc5=r['cpu_subset_auc5'],delta_subset_auc5=r['cpu_subset_auc5']-b['cpu_subset_auc5'],
                mean_matches=r['mean_matches'],torch_cpu_capability=r['cpu_optimization']['torch_cpu_capability'],
                onednn_avx512_exec_lines=len(isa_lines),parity_passed=bool(r['cpu_optimization'].get('parity'))))
        with (a.output/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        ev.save(a.output/'comparison.json',rows)
    print('FINISHED',a.output/'comparison.csv')
if __name__=='__main__':main()
