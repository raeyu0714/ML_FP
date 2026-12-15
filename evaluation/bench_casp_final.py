#!/usr/bin/env python3
"""Evaluate only the final V2 CasP CPU path; no old profiles or GPU runs."""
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
    p.add_argument('--native-threads',type=int,default=8,help='Additional pthread candidate; stage tuning selects automatically')
    p.add_argument('--latency-pairs',type=int,default=32)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not 1<=a.native_threads<=64:p.error('Invalid pthread count')
    env=dict(os.environ)
    for k in ('ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA','ATEN_CPU_CAPABILITY','ONEDNN_VERBOSE','DNNL_VERBOSE','MKL_ENABLE_INSTRUCTIONS'):
        env.pop(k,None)
    cmd=[sys.executable,'-u',str(ev.HERE/'run_all.py'),'--published-hybrid','--models','coordinate_casp',
        '--modes','cpu1,cpu_multi','--cpu-opt','final-casp','--native-threads',str(a.native_threads),
        '--cpu-threads',str(a.cpu_threads),'--latency-pairs',str(a.latency_pairs),'--warmup','2',
        '--cpu-pose-check','--stream-io','--output',str(a.output),'--g2l',str(a.g2l)]
    for k in ('dataset_root','metadata'):
        if getattr(a,k):cmd+=['--'+k.replace('_','-'),str(getattr(a,k))]
    if a.resume:cmd+=['--resume']
    subprocess.run(cmd,env=env,check=True)
    rows=json.loads((a.output/'results.json').read_text())
    if len(rows)!=2 or any(r['status']!='passed' for r in rows):raise RuntimeError('Incomplete final evaluation')
    summary=[]
    for row in rows:
        info=row['cpu_optimization'];old=1249.5681 if row['mode']=='cpu1' else 644.8811
        summary.append(dict(model=row['model'],mode=row['mode'],torch_threads=row['cpu_threads'],
            native_pthreads=info['native_pthreads'],mean_ms=row['latency_mean_ms'],p50_ms=row['latency_p50_ms'],
            p95_ms=row['latency_p95_ms'],peak_rss_kib=row['peak_process_rss_kib'],
            historical_mean_ms=old,historical_speedup=old/row['latency_mean_ms'],
            subset_auc5=row['cpu_subset_auc5'],subset_auc10=row['cpu_subset_auc10'],
            subset_auc20=row['cpu_subset_auc20'],mean_matches=row['mean_matches'],
            parity=bool(info.get('parity')),sampling_exact=info['sampling_parity']['exact'],
            backbone=info['tuning']['backbone']['selected'],coarse=info['tuning']['coarse']['selected'],
            fine=info['tuning']['fine']['selected'],
            **{f'{k}_mean_ms':v for k,v in row.get('stage_mean_ms',{}).items()},
            stream_amortized_ms=row.get('stream_io',{}).get('amortized_ms'),
            stream_pairs_per_second=row.get('stream_io',{}).get('pairs_per_second'),
            stream_exposed_load_wait_ms=row.get('stream_io',{}).get('exposed_load_wait_ms'),
            stream_exposed_write_wait_ms=row.get('stream_io',{}).get('exposed_write_wait_ms')))
    with (a.output/'final_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    ev.save(a.output/'final_comparison.json',dict(rows=summary,
        note='Historical speedup uses original single-pair report latency; no same-run stock benchmark. CPU AUC uses the latency subset. Stream throughput includes pipeline fill/drain and log writes and must not be interpreted as single-pair latency.'))
    print('FINISHED',a.output/'final_comparison.csv',flush=True)

if __name__=='__main__':main()
