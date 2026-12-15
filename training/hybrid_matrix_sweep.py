"""One launch, sequential six-case sweep within one existing GPU allocation."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ARMS='hybrid_native,casp_context,edm_context,eloftr_context'
CASES=(('A',1,0,32),('B',1,1,32),('C',2,1,32),('D',4,1,32),('E',8,1,32))
MANAGED={'sweep','resume','run_id','journal_dir','model_output_dir','output_dir',
         'window_updates','next_window_updates','windows','context_arms',
         'optimizer_updates','maximum_updates','run_wall_seconds'}

def child_args(args,run_id,root,window,wall_seconds):
    cmd=[sys.executable,'-u',str(Path(__file__).with_name('run_hybrid_shared_windows.py'))]
    for key,value in vars(args).items():
        if key in MANAGED or value is None or value is False: continue
        flag='--'+key.replace('_','-')
        cmd.extend([flag,str(value)] if value is not True else [flag])
    journal=root/'journal'
    cmd.extend(['--run-id',run_id,'--journal-dir',str(journal),
        '--model-output-dir',str(journal/'models'),'--output-dir',str(root/'output'),
        '--context-arms',ARMS,'--optimizer-updates','100000','--maximum-updates','190523',
        '--windows','3','--next-window-updates',str(window),'--run-wall-seconds',str(wall_seconds)])
    return cmd

def read_jsonl(path):
    with path.open() as f:return [json.loads(line) for line in f if line.strip()]

def mean(values):
    values=list(values)
    return sum(values)/len(values) if values else None

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def summarize(root):
    windows=read_jsonl(root/'output/windows.jsonl')
    rows=read_jsonl(root/'output/training.jsonl')
    state=json.loads((root/'journal/journal.json').read_text())
    names=set(ARMS.split(','))
    cursor=state['next_batch_index']
    if (len(windows)!=3 or state.get('active_window') is not None
            or set(state['cells'])!=names or len(rows)!=cursor-90523
            or any(row['updates']!=cursor-90523 for row in state['cells'].values())):
        raise ValueError('Sweep case did not finish three jointly committed windows')
    for ref in [row['checkpoint'] for row in state['cells'].values()]+[state['data_checkpoint']]:
        path=Path(ref['path'])
        if path.stat().st_size!=ref['bytes'] or digest(path)!=ref['sha256']:
            raise ValueError('Checkpoint readback mismatch')
    if any(set(r['workers'][0])!=names or
        any(v['input_identity_sha256']!=r['input_identity_sha256'] or v['optimizer_updates']!=1
            for v in r['workers'][0].values()) for r in rows):
        raise ValueError('Shared input/cell update mismatch')
    warmup=windows[0]['batches']
    steady=rows[warmup:]
    elapsed=sum(w['window_wall_seconds']+w['boundary_timing']['since_previous_commit_seconds']
        for w in windows[1:])
    if elapsed<=0 or not steady:raise ValueError('No valid measured steady-state interval')
    one=sorted(names)[0]
    return {'updates_per_cell':cursor-90523,'measured_updates':len(steady),
        'seconds_after_initial_window':elapsed,'updates_per_hour':len(steady)*3600/elapsed,
        'mean_step_wall_seconds':mean(r['batch_step_wall_seconds'] for r in steady),
        'mean_step_interval_seconds':mean(r['step_interval_seconds'] for r in steady),
        'cell_mean_seconds':{c:mean(r['workers'][0][c]['cell_step_wall_seconds'] for r in steady) for c in sorted(names)},
        'peak_allocated_bytes':max(r['cuda_peak_allocated_bytes'] for r in rows),
        'peak_reserved_bytes':max(r['cuda_peak_reserved_bytes'] for r in rows),
        'h2d_exposed_wait_seconds':mean(r['workers'][0][one]['shared_h2d_exposed_wait_seconds'] for r in steady),
        'windows':windows,'input_hashes':[r['input_identity_sha256'] for r in rows]}

def save_report(root,report):
    path=root/'sweep-summary.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)

def run_sweep(args):
    if args.journal_dir is None:raise ValueError('Supply the same qualified paths as the previous launch, including --journal-dir')
    if args.start!=90523:raise ValueError('Sweep requires original source cursor 90523')
    parent=Path(args.journal_dir).absolute().parent.parent
    root=parent/('hybrid-sweep-'+uuid.uuid4().hex[:12])
    root.mkdir(parents=True,exist_ok=False)
    report={'status':'running','root':str(root),'cases':[],'winner':None}
    started=time.monotonic()
    # Six cases share one 23h allocation; do not give each its own 23h.
    budget=args.run_wall_seconds or 23*3600
    if not 900<budget<=23*3600:raise ValueError('Sweep allocation must be within 23h')
    cases=list(CASES)
    print(json.dumps({'status':'sweep_start','root':str(root),'cases':cases}),flush=True)
    reference=None
    for idx in range(6):
        if idx==5:
            ok=[r for r in report['cases'] if r['status']=='passed' and r['prefetch']==1]
            if not ok:break
            best=max(ok,key=lambda r:r['updates_per_hour'])
            case=('F',best['microbatch'],1,50)
        else:case=cases[idx]
        label,micro,prefetch,window=case
        remaining=int(budget-(time.monotonic()-started))-60
        if remaining<=1800:break
        # Each short case gets at most 45 minutes, including its shutdown.
        wall=min(2700,remaining)
        run_id='hybrid-sweep-'+root.name.rsplit('-',1)[-1]+'-'+label.lower()
        case_root=root/run_id
        case_root.mkdir(exist_ok=False)
        env=dict(os.environ,PYTHONHASHSEED='53',HYBRID_PAIR_MICROBATCH=str(micro),
            HYBRID_GPU_PREFETCH=str(prefetch),HYBRID_WINDOW_UPDATES=str(window),
            HYBRID_RUN_WALL_SECONDS=str(wall),HYBRID_DATA_STORE_BYTES=str(8*2**30))
        record={'case':label,'microbatch':micro,'prefetch':prefetch,'window':window,
            'run_id':run_id,'root':str(case_root),'status':'running'}
        report['cases'].append(record)
        save_report(root,report)
        print(json.dumps({'status':'sweep_case_start',**record}),flush=True)
        tick=time.monotonic()
        log=case_root/'driver.log'
        try:
            with log.open('x') as stream:
                child=subprocess.run(child_args(args,run_id,case_root,window,wall),env=env,
                    stdout=stream,stderr=subprocess.STDOUT,timeout=wall)
            record['exit_code']=child.returncode
            record['case_wall_seconds']=time.monotonic()-tick
            if child.returncode:
                # OOM is an expected capacity result. Other errors stop rather
                # than silently compare invalid data or leaked actors.
                tail=log.read_text(errors='replace')[-24000:]
                record['status']='oom' if 'CUDA out of memory' in tail or 'OutOfMemoryError' in tail else 'failed'
                record['error_tail']=tail[-3000:]
            else:
                metrics=summarize(case_root)
                hashes=metrics.pop('input_hashes')
                if reference is None:reference=hashes
                common=min(len(reference),len(hashes))
                if reference[:common]!=hashes[:common]:raise ValueError('Input schedule differs between cases')
                record.update(metrics,status='passed',matched_input_prefix=common)
        except subprocess.TimeoutExpired:
            record.update(status='timeout',error='Case exceeded wall budget; stop sweep to avoid overlapping orphaned actors')
        except Exception as exc:
            record.update(status='failed',error=repr(exc))
        save_report(root,report)
        print(json.dumps({'status':'sweep_case_end','case':label,'result':record['status'],
            'updates_per_hour':record.get('updates_per_hour'),'peak_reserved_bytes':record.get('peak_reserved_bytes'),
            'case_wall_seconds':record.get('case_wall_seconds')}),flush=True)
        if record['status'] not in ('passed','oom'):break
    passed=[r for r in report['cases'] if r['status']=='passed']
    if passed:
        best=max(passed,key=lambda r:r['updates_per_hour'])
        report['winner']={k:best[k] for k in ('case','microbatch','prefetch','window','updates_per_hour','peak_reserved_bytes','run_id')}
    report['status']='completed' if len(report['cases'])==6 and all(r['status'] in ('passed','oom') for r in report['cases']) else 'partial'
    report['elapsed_seconds']=time.monotonic()-started
    save_report(root,report)
    print(json.dumps({'status':'sweep_end','summary':str(root/'sweep-summary.json'),
        'result':report['status'],'winner':report['winner']}),flush=True)
    if report['status']!='completed':raise SystemExit(1)
