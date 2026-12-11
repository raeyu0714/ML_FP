#!/usr/bin/env python3
"""Minimal CLI entry for the isolated Hybrid shared-window lifecycle.

The CLI runs a bounded fixture integration by default; production acquisition
requires invoking the original supplier in its qualified Ray environment.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import hashlib
import re

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('fixture','qualified-original'),default='fixture')
    parser.add_argument('--windows',type=int,default=0,
                        help='Optional window-count cap; 0 means continue until optimizer target')
    parser.add_argument('--window-updates',type=int,default=None,
                        help='Legacy window size; production defaults to 8, fixture to 1')
    parser.add_argument('--next-window-updates',type=int,choices=range(1,51),metavar='1..50',
                        help='Future supply/checkpoint width, independent of existing immutable resume descriptor')
    parser.add_argument('--start',type=int,default=90523)
    parser.add_argument('--run-id',help='Unique immutable identity shared by all run outputs and nested processes')
    parser.add_argument('--output-dir',type=Path,help='Run-specific production output directory')
    parser.add_argument('--source-root',type=Path,help='Original source worktree/repository root used for runtime imports')
    parser.add_argument('--source-snapshot',type=Path,help='Owned snapshot containing objects.git and scripts/')
    parser.add_argument('--support-root',type=Path,help='Must equal --source-snapshot/scripts')
    parser.add_argument('--adapter-root',type=Path,required=False,help='Pinned Hybrid training adapter checkout')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--gpu-resources',type=int,default=1,choices=(1,),help='Reserve exactly one GPU for the local Hybrid worker')
    parser.add_argument('--ray-address',default='auto',help='Ray cluster address passed to ray.init; no credentials are read')
    parser.add_argument('--actor-python',type=Path,help='Python executable for Ray CPU actors')
    parser.add_argument('--isolated-site-packages',type=Path,help='Isolated site-packages for Ray CPU actors')
    parser.add_argument('--commit',required=False,help='Pinned source commit expected by original supplier')
    parser.add_argument('--initial-manifest',type=Path,help='Already-qualified active manifest for the initial producer window')
    parser.add_argument('--initial-manifest-sha256')
    parser.add_argument('--initial-acquisition',type=Path)
    parser.add_argument('--initial-acquisition-sha256')
    parser.add_argument('--initial-data-checkpoint',type=Path)
    parser.add_argument('--initial-data-source-commit')
    parser.add_argument('--initial-data-recipe-sha256')
    parser.add_argument('--metadata-hashes',type=Path,help='JSON inventory of exact metadata basenames and SHA-256 digests')
    parser.add_argument('--metadata-root',type=Path,help='Exact original prep_scene_info directory corresponding to the hash inventory')
    parser.add_argument('--native-root',type=Path,help='Qualified original native data root')
    parser.add_argument('--xfeat',type=Path)
    parser.add_argument('--journal-dir',type=Path)
    parser.add_argument('--model-output-dir',type=Path)
    parser.add_argument('--maximum-updates',type=int,default=None,
                        help='Absolute data cursor ceiling; defaults to start plus optimizer updates')
    parser.add_argument('--data-store-bytes',type=int,help='Hybrid endpoint store cap; default 8 GiB')
    parser.add_argument('--run-wall-seconds',type=int,help='Allocation wall budget (maximum/default 23 hours, includes 15-minute checkpoint reserve)')
    parser.add_argument('--rpc-timeout-seconds',type=int,help='Individual actor call timeout; default 3600s')
    parser.add_argument('--coordinate-full-train',action='store_true',help='Fresh four-context 100k coordinate matching; train every module from step one')
    parser.add_argument('--coordinate-init-inventory',type=Path,nargs='?',const=ROOT/'coordinate_init_inventory.json',
                        help='Opt-in 100k Hybrid coordinate continuation; defaults to bundled pinned inventory')
    parser.add_argument('--context-arms',help='Comma-separated cells; default hybrid_native. Matrix requires a new run ID.')
    parser.add_argument('--optimizer-updates',type=int,default=100000,
                        help='Hybrid optimizer steps from the fresh zero-update lineage')
    parser.add_argument('--resume',action='store_true',help='Resume the same immutable run from its validated joint journal')
    parser.add_argument('--supplier-owned-root',type=Path,help='Read-only original supplier inputs/results root')
    parser.add_argument('--supplier-output-root',type=Path,help='Existing dedicated parent for unique per-run supplier outputs, outside original inputs')
    parser.add_argument('--supplier-full-result',type=Path)
    parser.add_argument('--supplier-full-sha256')
    parser.add_argument('--supplier-base-result',type=Path)
    parser.add_argument('--supplier-base-sha256')
    parser.add_argument('--sweep',action='store_true',help='Run all six fresh matrix configurations automatically in this allocation')
    args=parser.parse_args()
    if args.coordinate_full_train or args.coordinate_init_inventory is not None:
        if args.coordinate_full_train and args.coordinate_init_inventory is not None:
            parser.error('Choose fresh coordinate training OR checkpoint continuation')
        target=100000 if args.coordinate_full_train else 10000
        if args.mode!='qualified-original' or args.sweep or args.optimizer_updates!=target:
            parser.error(f'Coordinate mode requires qualified-original, no sweep, --optimizer-updates {target}')
        if args.coordinate_init_inventory is not None and not args.coordinate_init_inventory.is_file():
            parser.error('Pinned coordinate initialization inventory missing')
        if args.context_arms is None:
            args.context_arms='hybrid_native,casp_context,edm_context,eloftr_context'
            if not args.coordinate_full_train:args.context_arms+=',hybrid_native_joint'
        if args.next_window_updates is None:args.next_window_updates=32
        os.environ.setdefault('HYBRID_PAIR_MICROBATCH','4')
        os.environ.setdefault('HYBRID_GPU_PREFETCH','1')
        os.environ.setdefault('HYBRID_SUPPLIER_VERSION','v2')
        os.environ.setdefault('HYBRID_ASYNC_ACK','1')
        os.environ.setdefault('HYBRID_PINNED_REUSE','1')
        os.environ.setdefault('HYBRID_PRUNE_CHECKPOINTS','1')
    if args.sweep:
        if args.mode!='qualified-original' or args.resume:
            parser.error('--sweep requires fresh qualified-original mode (no --resume)')
        from hybrid_matrix_sweep import run_sweep
        return run_sweep(args)
    if args.window_updates is None: args.window_updates=1 if args.mode=='fixture' else 8
    if args.mode=='fixture':
        if args.resume:
            parser.error('--resume requires --mode qualified-original')
        if args.windows!=2 or args.window_updates!=1 or args.start!=90523:
            parser.error('fixture mode is intentionally bounded to its two adjacent recovered-window-shaped fixtures')
        result=subprocess.run([sys.executable,'-I',str(ROOT/'test_hybrid_window_orchestrator_fixture.py')],
                              cwd=ROOT,check=True,text=True,capture_output=True,
                              env={**os.environ,'PYTHONHASHSEED':'53'})
        print(result.stdout,end='')
        return
    required={name:getattr(args,name) for name in ('source_root','source_snapshot','support_root','commit','actor_python','isolated_site_packages','initial_manifest',
        'initial_manifest_sha256','initial_acquisition','initial_acquisition_sha256',
        'initial_data_checkpoint','initial_data_source_commit','initial_data_recipe_sha256',
        'metadata_hashes','metadata_root','native_root','xfeat','journal_dir','model_output_dir','adapter_root',
        'supplier_owned_root','supplier_output_root','supplier_full_result','supplier_full_sha256','supplier_base_result','supplier_base_sha256')}
    absent=[name for name,value in required.items() if value is None]
    if absent:parser.error('qualified-original mode requires explicit values for: '+', '.join(absent))
    if type(args.optimizer_updates) is not int or args.optimizer_updates<1 or args.optimizer_updates>250000-args.start:
        parser.error('--optimizer-updates must fit within the remaining original native cursor range')
    if args.maximum_updates is None:
        args.maximum_updates=args.start+args.optimizer_updates
    if args.maximum_updates<0 or args.maximum_updates>250000:
        parser.error('--maximum-updates must be an absolute cursor in 0..250000')
    if args.maximum_updates<args.start or args.start+args.optimizer_updates>args.maximum_updates:
        parser.error('optimizer target would exceed the absolute data-cursor ceiling')
    if args.start+args.optimizer_updates!=args.maximum_updates:
        parser.error('for a complete-target run, absolute cursor ceiling must equal start plus optimizer target')
    if args.windows<0 or args.window_updates<1:
        parser.error('invalid window configuration')
    if not args.run_id or not re.fullmatch(r'hybrid-[A-Za-z0-9][A-Za-z0-9_-]{7,95}',args.run_id):
        parser.error('--run-id must be a unique, explicit hybrid- identity')
    if args.window_updates<1 or args.window_updates>1000:
        parser.error('--window-updates must be within the original supplier bound 1..1000')
    if len(args.initial_manifest_sha256)!=64 or not args.initial_manifest.is_file():
        parser.error('initial manifest and exact SHA-256 required')
    if not args.initial_acquisition.is_file() or len(args.initial_acquisition_sha256)!=64:
        parser.error('initial acquisition receipt and exact SHA-256 required')
    if hashlib.sha256(args.initial_manifest.read_bytes()).hexdigest()!=args.initial_manifest_sha256:
        parser.error('initial manifest SHA-256 mismatch')
    if hashlib.sha256(args.initial_acquisition.read_bytes()).hexdigest()!=args.initial_acquisition_sha256:
        parser.error('initial acquisition SHA-256 mismatch')
    if args.actor_python.is_symlink() or not args.actor_python.is_file() or not os.access(args.actor_python,os.X_OK):
        parser.error('--actor-python must be an executable regular file')
    if args.isolated_site_packages.is_symlink() or not args.isolated_site_packages.is_dir():
        parser.error('--isolated-site-packages must be an existing regular directory')
    actor_env={**os.environ,'PYTHONPATH':os.pathsep.join((str(args.isolated_site_packages.resolve()),
        str(args.support_root.resolve()),str(args.source_root.resolve()),str(args.adapter_root.resolve())))}
    dependency_check=subprocess.run([str(args.actor_python),'-c',
        'import indexed_gzip, torch; print("actor dependencies ready")'],
        env=actor_env,text=True,capture_output=True)
    if dependency_check.returncode:
        parser.error('actor Python cannot import indexed_gzip and torch from the declared runtime: '+
                     dependency_check.stderr.strip())
    if any(not p.is_file() for p in (args.metadata_hashes,args.xfeat)) or not args.native_root.is_dir():
        parser.error('metadata hash inventory, exact metadata root, XFeat weights and native root must be qualified inputs')
    if args.metadata_root.is_symlink() or not args.metadata_root.is_dir():
        parser.error('--metadata-root must be the original prep_scene_info directory, not a symlink')
    try:
        metadata_root=args.metadata_root.resolve(strict=True)
        metadata_link=(args.native_root/'prep_scene_info')
        if metadata_link.is_symlink() and metadata_link.resolve(strict=True)!=metadata_root:
            parser.error('--metadata-root differs from native-root/prep_scene_info')
        if not metadata_link.exists() or not metadata_root.samefile(metadata_link.resolve(strict=True)):
            parser.error('--metadata-root must exactly match native-root/prep_scene_info')
    except (OSError,FileNotFoundError):
        parser.error('native-root/prep_scene_info must resolve to the explicit original metadata root')
    metadata_hashes=json.loads(args.metadata_hashes.read_text())
    if not isinstance(metadata_hashes,dict) or not metadata_hashes:
        parser.error('--metadata-hashes must contain a nonempty basename-to-SHA-256 mapping')
    if any(not isinstance(name,str) or Path(name).name!=name or not re.fullmatch(r'[0-9a-f]{64}',digest or '')
           for name,digest in metadata_hashes.items()):
        parser.error('metadata inventory contains unsafe names or invalid SHA-256 values')
    present={entry.name for entry in metadata_root.iterdir()}
    if present!=set(metadata_hashes):
        parser.error('metadata inventory must cover exactly every regular file in --metadata-root')
    for name,digest in metadata_hashes.items():
        path=metadata_root/name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            parser.error(f'metadata file SHA-256 mismatch or symlink: {name}')
    if args.resume:
        if not args.journal_dir.is_dir() or not args.model_output_dir.is_dir():
            parser.error('--resume requires existing journal and model directories for this run ID')
    elif args.journal_dir.exists():
        parser.error('journal root must be new unless --resume is explicit; refusing overwrite')
    if not args.supplier_owned_root.is_dir() or not args.supplier_output_root.is_dir():
        parser.error('original supplier input root and dedicated output parent must already exist')
    if args.supplier_output_root.resolve()==args.supplier_owned_root.resolve() or args.supplier_output_root.resolve().is_relative_to(args.supplier_owned_root.resolve()):
        parser.error('--supplier-output-root must be outside the original LG input/results root')
    if args.supplier_owned_root.resolve().is_relative_to(args.supplier_output_root.resolve()):
        parser.error('--supplier-owned-root cannot be nested beneath the supplier output parent')
    if args.run_id in args.supplier_output_root.resolve().parts:
        parser.error('--supplier-output-root must be a persistent shared parent; production creates the run-specific child')
    support=args.support_root.resolve();source_root=args.source_root.resolve();snapshot=args.source_snapshot.resolve()
    if support!=snapshot/'scripts' or not (snapshot/'objects.git').is_dir():
        parser.error('--support-root must be --source-snapshot/scripts and snapshot must contain objects.git')
    if not source_root.is_dir():parser.error('--source-root must be the deployed source worktree')
    for module in ('ray_cv_shared_long.py','shared_window_data_worker.py','shared_window_native_data.py',
                   'shared_window_controller.py','shared_window_training_journal.py','shared_window_gpu_worker.py'):
        if not (support/module).is_file():parser.error(f'missing original support module: {support/module}')
    if not (ROOT/'hybrid_lg_training_window_journal.py').is_file():
        parser.error('isolated Hybrid joint journal module is missing from the deployed integration bundle')
    if not (ROOT/'hybrid_native_data_worker.py').is_file():
        parser.error('Hybrid-owned data worker extension is missing from the deployed integration bundle')
    if not (args.adapter_root/'vendor/author/train_tiny_roma_v1_outdoor.py').is_file():
        parser.error('pinned author training source missing beneath --adapter-root')
    if args.output_dir is None:args.output_dir=args.model_output_dir.parent/args.run_id/'output'
    if args.model_output_dir.absolute()!=args.journal_dir.absolute()/'models':
        parser.error('--model-output-dir must be exactly --journal-dir/models')
    run_id_components={args.run_id}
    for label,path in (('journal-dir',args.journal_dir),('model-output-dir',args.model_output_dir),
                       ('output-dir',args.output_dir)):
        if args.run_id not in path.parts:
            parser.error(f'--{label} must include the unique --run-id path component')
    if os.environ.get('PYTHONHASHSEED')!='53':
        parser.error('start process with PYTHONHASHSEED=53; do not mutate it after interpreter startup')
    from production_hybrid_ray import run
    run(args)
    return

if __name__=='__main__':main()
