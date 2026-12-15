"""Bounded two-GPU real16-cell qualification; NOT unrestricted training.

Two shared native batches, with cold GPU actor restoration between them.
No source/data download, deletion or legacy100 training-state mutation. Only
new owned disposable engineering states are advanced; formal progress stays
at the separately preserved native100 until migration/catch-up is qualified.
"""
import argparse
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import time
import traceback

RESULTS=Path('/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results')
G2L=Path('/home/VLLab_Rae/G2L')
MANIFEST_ROOT=RESULTS/'g2l-ray-tiny-first-window-split-20261010-v3'
MANIFEST_SHA='8cbb987577970e3a62d18f87cd5b51dee2b70d91a35c4048032b0372f0f930cc'
ACQUISITION_SHA='2aa517d1850e1c4c4c07863bb5a6c614161ad30f09bf92f2dd966ee80825551b'
GEOMETRY_PATH=RESULTS/'g2l-ray-tiny-first-window-geometry-only-20261011-v1/geometry.json'
GEOMETRY_SHA='99eb0b539f70d40709fe2c0abec45fad919802f2c11da95e9ad5ad86fc7cfd8e'
LEGACY_PATH=RESULTS/'g2l-ray-official-tiny-first100-20261011-v1/native_segment.pt'
LEGACY_SHA='0ccf736069d7c779ef13f02546fdfcc64b903abbf9afc94c2bb34532670eb4b8'
FIRST_INPUTS=['0d42b19775571ede43af513bd40117bec509378380077bb06e7dcfcf110f892c',
              '890719c48fbe857d0349389d313e9398bcaadbd32097218bb96774784a7f6284']
MODULES=('ray_cv_shared_window.py','shared_window_source.py','shared_window_plan.py',
    'shared_window_journal.py','shared_window_training_journal.py','shared_window_rng.py',
    'shared_window_cache.py','shared_window_checkpoints.py','shared_window_controller.py',
    'shared_window_native_data.py','shared_window_native_tiny.py','shared_window_native_lg.py',
    'shared_window_gpu_worker.py','shared_window_data_worker.py','shared_window_legacy.py',
    'ray_cv_owned_source.py','ray_cv_real_smoke.py','ray_cv_official_tiny.py',
    'tiny_staged_manifest.py','tiny_official_model.py','tiny_native_resume_qualification.py',
    'convert_megadepthx_metadata.py','matcher_ladder.py','matcher_ladder_matrix.py',
    'ladder_training_ops.py','g2l_region_geometry.py','shared_window_telemetry.py')


def run(commit,run_id,pack_path,pack_sha):
    import ray
    started=time.monotonic(); out=RESULTS/run_id
    if (not re.fullmatch('[0-9a-f]{40}',commit or '')
            or not re.fullmatch('[0-9a-f]{64}',pack_sha or '')
            or not re.fullmatch('g2l-ray-shared-window-[a-z0-9-]+',run_id or '')
            or out.exists()):
        raise ValueError('New owned bounded engineering run and pinned source required')
    if shutil.disk_usage(RESULTS).free<10*2**30+2**30:
        raise MemoryError('Reserve10GiB plus qualification output1GiB required; no cleanup')
    out.mkdir(); actors=[]; producer_actor=None
    record=dict(schema='shared-window-native16-qualification-v1',status='running',source_commit=commit,
        run_id=run_id,started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        method='two shared batches; fresh disposable16-cell engineering states; cold GPU actors between batches',
        budget=dict(total_seconds=1800,output_bytes=2**30,shared_reserve_bytes=10*2**30,
                    gpu_count=2,updates_per_trainable_cell=2,orchestrator_peak_rss_bytes=3*2**30),
        official_auc_reproduced=False,accuracy_measured=False,formal_training_updates_committed=0,
        windows=[],profiles=[],cleanup_errors=[])
    def save():
        from shared_window_journal import atomic_json
        atomic_json(out/'result.json',record)
    def check():
        if time.monotonic()-started>1800: raise TimeoutError('Total qualification1800s exhausted')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>3*2**30:
            raise MemoryError('Orchestrator total RSS exceeded3GiB')
        if shutil.disk_usage(RESULTS).free<10*2**30: raise MemoryError('Shared reserve10GiB reached')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())>2**30:
            raise MemoryError('Owned qualification output1GiB exceeded')
    def get(value):
        check()
        return ray.get(value,timeout=max(1,1800-(time.monotonic()-started)))
    try:
        check()
        from ray_cv_owned_source import deploy
        record['source_sync']=deploy(out/'source-modules',commit,pack_path,pack_sha,MODULES,check,reserve_gib=10)
        from shared_window_source import verify_owned_modules
        snapshot=record['source_sync']['snapshot']; verify_owned_modules(snapshot,commit,MODULES)
        save()
        sys.path[:0]=[str(G2L/'third_party/RoMa'),str(G2L/'third_party/accelerated_features')]
        from ray_cv_official_tiny import ROMA_PIN,XFEAT_PIN,load_native_checkpoint
        import subprocess
        for name,pin in (('RoMa',ROMA_PIN),('accelerated_features',XFEAT_PIN)):
            path=G2L/'third_party'/name
            args=['git','-c','safe.directory='+str(path),'-C',str(path)]
            if subprocess.check_output(args+['rev-parse','HEAD'],timeout=10).decode().strip()!=pin:
                raise ValueError('Third-party source pin mismatch')
            subprocess.run(args+['diff','--quiet','HEAD','--'],check=True,timeout=10)
        from tiny_staged_manifest import load_pinned_json,verify_acquired_files,verify_geometry
        manifest=load_pinned_json(MANIFEST_ROOT/'sample_manifest.json',MANIFEST_SHA,RESULTS)
        acquisition=load_pinned_json(MANIFEST_ROOT/'acquisition.json',ACQUISITION_SHA,RESULTS)
        data_root=verify_acquired_files(acquisition,manifest,MANIFEST_SHA,RESULTS,check)
        geometry=load_pinned_json(GEOMETRY_PATH,GEOMETRY_SHA,RESULTS)
        verify_geometry(geometry,MANIFEST_SHA,ACQUISITION_SHA,manifest['rows'])
        legacy=load_native_checkpoint(LEGACY_PATH,LEGACY_SHA)
        from shared_window_legacy import validate_legacy100
        validate_legacy100(legacy,LEGACY_SHA)
        metadata_path=Path(legacy['metadata_path']); metadata_path.resolve().relative_to(RESULTS.resolve())
        if metadata_path.is_symlink() or not metadata_path.is_dir(): raise ValueError('Legacy pinned metadata missing')
        metadata_hashes=copy.deepcopy(legacy['metadata_hashes']); del legacy
        native=out/'native_data'; native.mkdir()
        (native/'prep_scene_info').symlink_to(metadata_path,target_is_directory=True)
        for marker in ('Undistorted_SfM','phoenix'):
            (native/marker).symlink_to(data_root/marker,target_is_directory=True)
        from shared_window_plan import matrix_specs,canonical_sha,validate_groups
        from shared_window_native_data import DATA_PROTOCOL
        from shared_window_native_lg import native_lg_recipe
        from shared_window_native_tiny import native_tiny_recipe
        specs=matrix_specs()
        recipe=dict(schema='shared-native16-qualification-recipe-v1',seed=53,data=DATA_PROTOCOL,
            manifest_sha256=MANIFEST_SHA,acquisition_sha256=ACQUISITION_SHA,geometry_sha256=GEOMETRY_SHA,
            cells={s['cell_id']:(native_lg_recipe if s['arm'].startswith('lg_') else native_tiny_recipe)
                   (s['arm'],s['feature_state']) for s in specs},
            progress_scope='disposable qualification; original native100 preserved')
        recipe_sha=canonical_sha(recipe); record['recipe']=recipe; record['recipe_sha256']=recipe_sha
        # Engineering partition, NOT a claim of cost-balanced final assignment.
        groups=[[s['cell_id'] for s in specs if s['arm'].startswith('lg_')],
                [s['cell_id'] for s in specs if s['arm'].startswith('tiny_')]]
        validate_groups(groups); record['groups']=groups; record['group_method']='family engineering partition; final costs unmeasured'
        matrix_root=out/'matrix'; matrix_root.mkdir()
        for name in ('gpu0','gpu1','data'): (matrix_root/name).mkdir()
        from shared_window_checkpoints import TorchCheckpointStore
        data_store=TorchCheckpointStore(matrix_root/'data',source_commit=commit,recipe_sha256=recipe_sha,
            max_total_bytes=32*2**20,max_checkpoint_bytes=2**20,min_free_bytes=10*2**30)
        from shared_window_training_journal import TrainingWindowJournal
        journal=TrainingWindowJournal(matrix_root,recipe_sha,protocol_sha256=canonical_sha(DATA_PROTOCOL),
            pool_sha256=canonical_sha(manifest['pool_order_and_identity']),
            data_loader=lambda ref,step:data_store.load(ref,owner='data_stream',kind='data',progress=step))
        env=dict(PYTHONHASHSEED='53',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',
            WANDB_MODE='disabled',WANDB_SILENT='true',
            PYTHONPATH=str(Path(snapshot)/'scripts')+':'+str(G2L/'third_party/RoMa')+':'+str(G2L/'third_party/accelerated_features'))
        actor_options=dict(runtime_env={'env_vars':env})
        from shared_window_data_worker import ray_data_actor_class,RayDataProxy
        producer_config=dict(repo=snapshot,source_commit=commit,recipe_sha256=recipe_sha,
            native_root=str(native),manifest=manifest,manifest_sha256=MANIFEST_SHA,metadata_hashes=metadata_hashes,
            checkpoint_root=str(matrix_root/'data'),start_batch_index=0,saved_data_state=None,
            max_host_tensor_bytes=512*2**20,max_batch_tensor_bytes=256*2**20,max_host_rss_bytes=4*2**30,
            min_shared_free_bytes=10*2**30,max_wall_seconds=1800,generation='qualification',
            expected_input_sha256={i:sha for i,sha in enumerate(FIRST_INPUTS)})
        producer_actor=ray_data_actor_class().options(**actor_options).remote(producer_config)
        producer=RayDataProxy(producer_actor,deadline=started+1800)
        initial_data=get(producer_actor.save_data.remote('initial'))
        from shared_window_gpu_worker import ray_gpu_actor_class
        configs=[]
        for side,cells in enumerate(groups):
            configs.append(dict(cell_ids=cells,g2l_root=str(G2L),repo=snapshot,source_commit=commit,
                recipe_sha256=recipe_sha,checkpoint_root=str(matrix_root/f'gpu{side}'),
                max_checkpoint_bytes=64*2**20,max_store_bytes=440*2**20,min_shared_free_bytes=10*2**30,
                max_host_rss_bytes=10*2**30,max_gpu_allocated_bytes=30*2**30,min_gpu_free_bytes=2**30,
                cache_bytes=2**30,feature_bytes=512*2**20,max_wall_seconds=1800,
                max_updates_this_run=2,generation='qualification-first'))
        actors=[ray_gpu_actor_class().options(**actor_options).remote(cfg) for cfg in configs]
        refs={}
        for result in get([actor.initial_checkpoints.remote() for actor in actors]): refs.update(result)
        journal.initialize(refs,initial_data)
        from shared_window_controller import SharedTrainingController,RayWorkerProxy
        for window in range(2):
            check(); controller=SharedTrainingController(journal,producer,
                [RayWorkerProxy(a,deadline=started+1800) for a in actors],groups)
            plan=get(producer_actor.plan.remote(1))
            # Producer checks legacy input SHA on first decode BEFORE GPU
            # admission. Never pre-get here: it advances RNG/cursor before the
            # controller verifies the committed window-start data checkpoint.
            outcome=controller.run_window(plan)
            if outcome['actual_batch_receipts'][0]['batch_index']!=window:
                raise ValueError('Controller consumed wrong shared batch')
            profiles=get([a.profile.remote() for a in actors])
            if len({p['node_id'] for p in profiles})!=2:
                raise ValueError('Two independent GPU nodes required')
            record['windows'].append(outcome); record['profiles'].append(profiles); save()
            print('SHARED_WINDOW_PROGRESS='+json.dumps(dict(common_batches=window+1,
                completed_cells=16,trainable_cells=15,disposable_optimizer_updates_per_cell=window+1)),flush=True)
            if window==0:
                for a in actors: ray.kill(a,no_restart=True)
                actors=[]
                for cfg in configs:
                    cfg=dict(cfg,generation='qualification-cold',max_updates_this_run=1)
                    actors.append(ray_gpu_actor_class().options(**actor_options).remote(cfg))
        final=journal.load()
        if final['next_batch_index']!=2 or final['active_window'] is not None:
            raise ValueError('Joint model/data cursor did not settle at2')
        for spec in specs:
            row=final['cells'][spec['cell_id']]; expected=2 if spec['trainable'] else 0
            if row['updates']!=expected or row['pair_exposures']!=expected*8:
                raise ValueError('Actual matrix update count invalid')
        record['producer_profile']=get(producer_actor.profile.remote())
        if record['producer_profile']['decode_calls']!=2 or record['producer_profile']['put_calls']!=2:
            raise ValueError('Data was decoded/put more than once per native batch')
        record['journal']=final; record['data_endpoint_state_sha256']=__import__('shared_window_rng').rng_digest(journal.committed_data_state())
        with LEGACY_PATH.open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=LEGACY_SHA:
                raise ValueError('Preserved native100 checkpoint changed')
        record.update(status='completed_bounded_native16_window_qualification',
            legacy100_preserved=True,diagnostic_optimizer_updates=30,diagnostic_unique_shared_pair_exposures=16,
            native_input_parity_batches=2,legacy100_migration_qualified=False,
            future_window_supply_qualified=False,formal_long_training_ready=False,
            limitations=['two native batches only; no AUC/architecture rejection',
                'cold actor restore within same Ray session; cross-session and interrupted mid-window still pending',
                'all100 data bridge/migration/catch-up and further data windows not performed'])
    except Exception as exc:
        record.update(status='failed_bounded_native16_window_qualification',error_type=type(exc).__name__,error=str(exc),
                      traceback=traceback.format_exc())
        raise
    finally:
        for actor in [*actors,producer_actor]:
            if actor is not None:
                try: ray.kill(actor,no_restart=True)
                except Exception as exc: record['cleanup_errors'].append(type(exc).__name__)
        record.update(ended_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
            orchestrator_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        save(); print('SHARED_WINDOW_RESULT='+json.dumps(record,ensure_ascii=False),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('commit','run-id','source-sha256','helper-sha256','pack-sha256'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    for path,digest in [(Path(__file__),args.source_sha256),(Path(__file__).with_name('ray_cv_owned_source.py'),args.helper_sha256)]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Bootstrap source differs from published bytes')
    import ray
    from ray_cv_real_smoke import RUNTIME
    ray.init(address='auto',ignore_reinit_error=True)
    heads=[n for n in ray.nodes() if n.get('Alive') and n['Resources'].get('GPU',0)==0 and n['Resources'].get('CPU',0)==0]
    if len(heads)!=1: raise ValueError('Exact zero-Ray-CPU head required for bounded orchestration')
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    runtime=copy.deepcopy(RUNTIME)
    runtime['env_vars']=dict(PYTHONHASHSEED='53',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',
        WANDB_MODE='disabled',WANDB_SILENT='true',PYTHONPATH='scripts:'+str(G2L/'third_party/RoMa')+':'+str(G2L/'third_party/accelerated_features'))
    task=ray.remote(num_cpus=0,num_gpus=0,max_retries=0,runtime_env=runtime)(run)
    try:
        ray.get(task.options(scheduling_strategy=NodeAffinitySchedulingStrategy(heads[0]['NodeID'],soft=False)).remote(
            args.commit,args.run_id,str(Path('source.pack').resolve()),args.pack_sha256),timeout=3000)
    finally: ray.shutdown()


if __name__=='__main__': main()
