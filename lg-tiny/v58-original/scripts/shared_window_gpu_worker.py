import datetime as dt
"""Serial model-group worker and real CUDA/Ray actor implementation.

No Ray API/session/job creation, acquisition, source editing or implicit restore
from old Tiny100. A source-pinned enclosing entry must qualify data and supply
the explicit budgets. The independent groups may overlap on two GPUs.
"""
import copy
from contextlib import nullcontext
import hashlib
import gzip
from collections.abc import Mapping
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

from shared_window_cache import (DeviceBatchCache,TorchCudaBackend,
                                 input_fingerprint,tensor_bytes)
from shared_window_checkpoints import TorchCheckpointStore
from shared_window_plan import canonical_sha,matrix_specs,validate_batch_identity
from shared_window_telemetry import StageTimings


def transport_payload(batch):
    """Remove MappingProxyType for Ray serialization, retaining array content."""
    if isinstance(batch,Mapping): return {k:transport_payload(v) for k,v in batch.items()}
    if isinstance(batch,(list,tuple)): return tuple(transport_payload(v) for v in batch)
    return batch


class ModelGroupWorker:
    """Testable ownership/cache/update/restore protocol, with injected runtimes.

    Offline tests exercise the protocol, not the deferred real CUDA subclass.
    A single failed cell poisons the entire worker until a new actor restores
    the last durable states. There is never a retry from partially updated RAM.
    """
    def __init__(self,runtimes,store,backend,*,cache_bytes,feature_bytes,
                 feature_factory,check,max_updates_this_run,generation):
        specs={s['cell_id']:s for s in matrix_specs()}
        if (not runtimes or not set(runtimes)<=set(specs)
                or not any(specs[c]['trainable'] for c in runtimes)
                or type(max_updates_this_run) is not int
                or not 1<=max_updates_this_run<=250000
                or type(feature_bytes) is not int or feature_bytes<=0):
            raise ValueError('Owned nonempty trainable group and explicit bounds required')
        for cell,runtime in runtimes.items():
            if runtime.cell_id!=cell or runtime.trainable!=specs[cell]['trainable']:
                raise ValueError('Runtime cell/trainability ownership mismatch')
        self.runtimes=runtimes; self.store=store; self.backend=backend
        self.cache_bytes=cache_bytes; self.feature_bytes=feature_bytes
        self.feature_factory=feature_factory; self.check=check
        self.max_updates=max_updates_this_run; self.generation=generation
        self.pending=None; self.next_batch=None; self.cache=None; self.failed=False
        self.segment_updates=0; self.window_updates=0; self.total_seconds={}
        self.restore_audits={}
        self.cache_timings=StageTimings()
        if not hasattr(self,'timings'): self.timings=StageTimings()

    def initial_checkpoints(self):
        self.check()
        if self.pending is not None or any(r.updates for r in self.runtimes.values()):
            raise ValueError('Initial checkpoints only at settled fresh step0')
        result={}
        for cell,runtime in self.runtimes.items():
            with self.timings.measure('initial_checkpoint/'+cell):
                result[cell]=self.store.save(runtime.state_dict(),owner=cell,kind='cell',progress=0,
                                             generation=self.generation+'-initial')
        return result

    def restore(self,states):
        if self.failed: raise RuntimeError('Failed worker requires a new actor')
        if (not isinstance(states,dict) or not set(states)<=set(self.runtimes)
                or self.pending is not None):
            raise ValueError('Unknown/restored twice/unsettled worker ownership')
        try:
            self.check(); positions=set()
            for cell,row in states.items():
                runtime=self.runtimes[cell]
                if (type(row.get('updates')) is not int
                        or row.get('trainable')!=runtime.trainable
                        or row.get('pair_exposures')!=row['updates']*8):
                    raise ValueError('Journal/runtime progress or trainability changed')
                with self.timings.measure('restore_and_verify/'+cell):
                    state=self.store.load(row['checkpoint'],owner=cell,kind='cell',progress=row['updates'])
                    runtime.load_state_dict(state)
                    if runtime.updates!=row['updates']: raise ValueError('Restore skipped cell progress')
                    from shared_window_rng import rng_digest
                    before=rng_digest(state); after=rng_digest(runtime.state_dict())
                if before!=after: raise ValueError('Actual restored model/optimizer/RNG differs from durable state')
                del state
                self.restore_audits[cell]=dict(saved_state_sha256=before,restored_state_sha256=after,
                                              exact=True,progress=runtime.updates)
                if runtime.trainable: positions.add(runtime.updates)
            if len(positions)>1: raise ValueError('Pending cells have diverged window start')
            self.pending=sorted(states); self.next_batch=next(iter(positions)) if positions else None
            self.window_updates=0
            self.cache=(DeviceBatchCache(self.backend,max_tensor_bytes=self.cache_bytes,
                                        cell_ids=self.pending,timings=self.cache_timings) if self.pending else None)
            self.check()
            return self.pending[:]
        except Exception:
            self.failed=True
            raise

    def consume(self,identity,batch,cells):
        if self.failed: raise RuntimeError('Failed worker cannot consume or checkpoint')
        validate_batch_identity(identity)
        if self.pending is None or sorted(cells)!=self.pending or len(cells)!=len(set(cells)):
            raise ValueError('Consumed cells differ from restored pending ownership')
        if not cells:
            # A previously committed group must not repeat training on replay.
            if input_fingerprint(batch)!=identity['input_sha256']:
                raise ValueError('Replayed group input mismatch')
            return {}
        if self.next_batch is not None and identity['batch_index']!=self.next_batch:
            raise ValueError('Skipped/repeated global batch')
        if self.segment_updates>=self.max_updates:
            raise TimeoutError('Explicit per-cell segment update bound reached')
        try:
            self.check()
            with self.timings.measure('cache_stage_hash_h2d_and_guard'):
                self.cache.stage(identity,batch)
            result={}
            for cell in cells:
                runtime=self.runtimes[cell]; payload=self.cache.acquire(identity,cell)
                start=runtime.updates
                features=None
                needs_features=runtime.trainable and (cell.startswith('lg_') or cell.endswith('__frozen'))
                if needs_features:
                    with self.timings.measure('shared_features_or_cache_hit'):
                        features=self.cache.frozen(identity,self.feature_factory,
                                                   max_feature_bytes=self.feature_bytes)
                key='lg' if cell.startswith('lg_') else 'tiny'
                tick=time.monotonic()
                with self.timings.measure('step/'+cell):
                    out=runtime.step(payload,cached=features[key] if features is not None else None)
                if runtime.updates-start!=int(runtime.trainable):
                    raise ValueError('Runtime update count did not match trainability')
                out=dict(out,input_identity_sha256=canonical_sha(identity))
                self.total_seconds[cell]=self.total_seconds.get(cell,0.)+time.monotonic()-tick
                self.cache.release(identity,cell); result[cell]=out; self.check()
            self.cache.finish(identity)
            self.next_batch=identity['batch_index']+1
            self.segment_updates+=1; self.window_updates+=1
            return result
        except Exception:
            self.failed=True
            raise

    def checkpoints(self,cells):
        if self.failed: raise RuntimeError('Failed worker cannot checkpoint advanced RAM')
        if self.pending is None or sorted(cells)!=self.pending:
            raise ValueError('Checkpoint ownership differs from pending window')
        if cells and (not self.window_updates or self.cache.entries):
            raise ValueError('Checkpoint only after a fully consumed nonempty window')
        try:
            self.check(); result={}
            for cell in cells:
                runtime=self.runtimes[cell]
                if runtime.trainable and runtime.updates!=self.next_batch:
                    raise ValueError('Model state diverged from window endpoint')
                with self.timings.measure('checkpoint/'+cell):
                    result[cell]=self.store.save(runtime.state_dict(),owner=cell,kind='cell',
                        progress=runtime.updates,generation=self.generation+'-end'+str(self.next_batch))
            self.pending=None; self.check()
            return result
        except Exception:
            self.failed=True
            raise

    def import_native100(self,checkpoint,origin_sha,bridge,data_endpoint):
        """Explicit legacy migration, with durable exact readback and no step.

        This advances ONLY the full/unfrozen Tiny state by importing its proven
        history. It cannot initialize a common100 ledger for the other cells.
        """
        from shared_window_legacy import migrate_native100
        from shared_window_rng import rng_digest
        target='tiny_full__unfrozen'
        if (self.failed or self.pending is not None or target not in self.runtimes
                or self.runtimes[target].updates!=0):
            raise ValueError('Fresh settled owned Tiny full/unfrozen import required')
        try:
            self.check()
            runtime=self.runtimes[target]
            audit=migrate_native100(runtime,checkpoint,origin_sha,bridge,data_endpoint)
            state=runtime.state_dict(); before=rng_digest(state)
            reference=self.store.save(state,owner=target,kind='cell',progress=100,
                                      generation=self.generation+'-legacy100')
            saved=self.store.load(reference,owner=target,kind='cell',progress=100)
            if rng_digest(saved)!=before:
                raise ValueError('Durable migrated state differs from live imported state')
            runtime.load_state_dict(saved)
            after=rng_digest(runtime.state_dict())
            if after!=before:
                raise ValueError('Migrated durable state did not restore exactly')
            self.check()
            return dict(migration=audit,checkpoint=reference,
                        durable_state_sha256=before,restored_state_sha256=after,
                        exact_durable_readback=True,new_optimizer_updates=0)
        except Exception:
            self.failed=True
            raise


class CudaGroupWorker(ModelGroupWorker):
    """Real GPU1/CPU2 actor, built only by a reviewed enclosing cloud entry."""
    lg_training_method='final-only-strict-v1'

    def lg_source_modules(self):
        return ()

    def lg_bindings(self):
        from shared_window_native_lg import build_lg_runtime,shared_lg_support
        return build_lg_runtime,shared_lg_support

    def __init__(self,config):
        import torch
        from shared_window_native_lg import build_reference
        from shared_window_native_tiny import build_tiny_runtime,frozen_native_features
        required={'cell_ids','g2l_root','repo','source_commit','recipe_sha256','checkpoint_root',
                  'max_checkpoint_bytes','max_store_bytes','min_shared_free_bytes',
                  'max_host_rss_bytes','max_gpu_allocated_bytes','min_gpu_free_bytes',
                  'cache_bytes','feature_bytes','max_wall_seconds','max_updates_this_run','generation'}
        optional={'telemetry','operator_profile_batches','input_prepare_ab','selected_input_variant'}
        if (not isinstance(config,dict) or not required<=set(config)
                or set(config)-required-optional or type(config.get('telemetry',False)) is not bool
                or type(config.get('operator_profile_batches',0)) is not int
                or not 0<=config.get('operator_profile_batches',0)<=3):
            raise ValueError('Explicit reviewed worker source and resource config required')
        if (os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8'
                or os.environ.get('PYTHONHASHSEED')!='53'):
            raise ValueError('Reviewed interpreter/CUDA environment required before initialization')
        wanted={s['cell_id'] for s in matrix_specs()}
        cells=config['cell_ids']
        if not cells or len(cells)!=len(set(cells)) or not set(cells)<=wanted:
            raise ValueError('Exact owned matrix identities required')
        numeric=required-{'cell_ids','g2l_root','repo','source_commit','recipe_sha256',
                          'checkpoint_root','generation'}
        if any(type(config[k]) is not int or config[k]<=0 for k in numeric):
            raise ValueError('Positive explicit resource limits required')
        if type(config.get('input_prepare_ab',False)) is not bool:
            raise ValueError('Explicit input A/B flag required')
        if config.get('selected_input_variant','baseline') not in ('baseline','candidate'):
            raise ValueError('Reviewed long-training input variant required')
        self.config=copy.deepcopy(config); self.started=time.monotonic(); torch.set_num_threads(2)
        self.operator_profile_batches=self.config.get('operator_profile_batches',0)
        self.operator_profiler=None; self.operator_profile_error=None
        self.operator_summary=None
        if torch.cuda.device_count()!=1: raise ValueError('Ray actor must own exactly one visible GPU')
        from ray_cv_official_tiny import ROMA_PIN,XFEAT_PIN
        from shared_window_source import verify_owned_modules
        names=('shared_window_gpu_worker.py','shared_window_native_lg.py','shared_window_native_tiny.py',
               'shared_window_cache.py','shared_window_plan.py','shared_window_rng.py',
               'shared_window_checkpoints.py','shared_window_journal.py','shared_window_source.py',
               'matcher_ladder.py','matcher_ladder_matrix.py','ladder_training_ops.py',
               'g2l_region_geometry.py','tiny_official_model.py','ray_cv_official_tiny.py')
        names=names+('shared_window_legacy.py','tiny_native_resume_qualification.py','shared_window_telemetry.py','shared_window_input_ab.py')
        names=names+self.lg_source_modules()
        self.source_proof=verify_owned_modules(config['repo'],config['source_commit'],names)
        # Source verification precedes any opt-in method module import/build.
        build_lg_runtime,shared_lg_support=self.lg_bindings()
        pins={Path(config['g2l_root'])/'third_party/RoMa':ROMA_PIN,
              Path(config['g2l_root'])/'third_party/accelerated_features':XFEAT_PIN}
        for path,pin in pins.items():
            actual=subprocess.check_output(['git','-c','safe.directory='+str(path),'-C',str(path),
                                            'rev-parse','HEAD'],timeout=10).decode().strip()
            if actual!=pin: raise ValueError('Worker source HEAD differs from reviewed pin')
            subprocess.run(['git','-c','safe.directory='+str(path),'-C',str(path),
                            'diff','--quiet','HEAD','--'],check=True,timeout=10)
        # Match the qualified native100 cuDNN policy. This is not permission
        # to tighten/relax native numerical resume tolerances.
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
        import romatch
        import wandb
        romatch.DEBUG_MODE=False; romatch.LOCAL_RANK=romatch.RANK=0
        wandb.init(project='g2l-shared-window-engineering',mode='disabled',
                   dir=str(Path(config['checkpoint_root']).parent))
        self.guard()
        store=TorchCheckpointStore(config['checkpoint_root'],source_commit=config['source_commit'],
            recipe_sha256=config['recipe_sha256'],max_total_bytes=config['max_store_bytes'],
            max_checkpoint_bytes=config['max_checkpoint_bytes'],min_free_bytes=config['min_shared_free_bytes'])
        self.gpu_usage=None; self.telemetry_error=None
        if config.get('telemetry',False):
            from shared_window_telemetry import GPUUsageSampler,owned_gpu_selector
            try:
                if config.get('input_prepare_ab') or config.get('selected_input_variant'):
                    from shared_window_telemetry import ProcessGPUUsageSampler
                    self.gpu_usage=ProcessGPUUsageSampler(Path(config['checkpoint_root'])/'gpu_usage.jsonl',gpu_id=owned_gpu_selector(),max_seconds=config['max_wall_seconds'])
                else:
                    self.gpu_usage=GPUUsageSampler(Path(config['checkpoint_root'])/'gpu_usage.jsonl',
                        gpu_id=owned_gpu_selector(),max_seconds=min(1800,config['max_wall_seconds']))
                self.gpu_usage.start()
            except Exception as exc:
                self.telemetry_error=type(exc).__name__
        self.timings=StageTimings(activity=self.gpu_usage.set_activity if self.gpu_usage else None,
                                 record_context=self.operator_range if self.operator_profile_batches else None)
        with self.timings.measure('build_reference'):
            reference=build_reference(config['g2l_root'])
        self.guard()
        # One pristine frozen Tiny backbone per GPU, never shared by live models.
        with self.timings.measure('build_frozen_tiny'):
            frozen=build_tiny_runtime(config['g2l_root'],'tiny_corr','frozen')
        self.guard()
        runtimes={}
        for cell in cells:
            arm,state=cell.rsplit('__',1)
            with self.timings.measure('build_cell/'+cell):
                if arm.startswith('lg_'): runtime=build_lg_runtime(reference,arm,state)
                elif cell=='tiny_corr__frozen': runtime=frozen
                else: runtime=build_tiny_runtime(config['g2l_root'],arm,state,
                                                frozen_backbone=frozen.model.xfeat[0] if state=='frozen' else None)
            runtimes[cell]=runtime; self.guard()
        want_lg=any(c.startswith('lg_') for c in cells)
        want_tiny=any(c.startswith('tiny_') and c.endswith('__frozen') and c!='tiny_corr__frozen' for c in cells)
        def feature_factory(batch):
            return dict(lg=shared_lg_support(reference,batch) if want_lg else None,
                        tiny=frozen_native_features(frozen.model,batch) if want_tiny else None)
        self.reference=reference; self.frozen=frozen
        from shared_window_input_ab import InputPrepareABBackend,PooledInputBackend
        backend_class=InputPrepareABBackend if config.get('input_prepare_ab') else PooledInputBackend if config.get('selected_input_variant')=='candidate' else TorchCudaBackend
        backend=backend_class(max_allocated_bytes=config['max_gpu_allocated_bytes'],
                                 min_free_bytes=config['min_gpu_free_bytes'])
        super().__init__(runtimes,store,backend,cache_bytes=config['cache_bytes'],
            feature_bytes=config['feature_bytes'],feature_factory=feature_factory,check=self.guard,
            max_updates_this_run=config['max_updates_this_run'],generation=config['generation'])
        if self.operator_profile_batches:
            self.cache_timings.record_context=self.operator_range

    def operator_range(self,name):
        import torch
        return torch.profiler.record_function('g2l/'+name) if self.operator_profiler else nullcontext()

    def guard(self):
        import torch
        from shared_window_source import node_memory_guard
        node_memory_guard()
        cfg=self.config
        if time.monotonic()-self.started>cfg['max_wall_seconds']:
            raise TimeoutError('GPU actor wall budget reached')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>cfg['max_host_rss_bytes']:
            raise MemoryError('GPU actor host peak RSS cap reached')
        if shutil.disk_usage(Path(cfg['checkpoint_root']).parent).free<cfg['min_shared_free_bytes']:
            raise MemoryError('Shared storage reserve reached')
        if torch.cuda.max_memory_allocated()>cfg['max_gpu_allocated_bytes']:
            raise MemoryError('Total GPU peak exceeded, including current backward graph')
        if hasattr(self,'backend'):
            self.backend.check_budget(0)
        elif torch.cuda.mem_get_info()[0]<cfg['min_gpu_free_bytes']:
            raise MemoryError('GPU free reserve reached during model construction')

    def consume(self,identity,batch,cells):
        """Run a bounded operator trace around the first owned updates only."""
        import torch
        profiler=None
        trace_path=Path(self.config['checkpoint_root'])/'operator_profile.json.gz'
        if (self.operator_profiler is None and not self.operator_profile_error
                and self.operator_profile_batches and 1<=self.segment_updates<=self.operator_profile_batches):
            try:
                profiler=torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False,
                    profile_memory=False, with_stack=False,
                    with_flops=False)
                profiler.__enter__(); self.operator_profiler=profiler
            except Exception as exc:
                self.operator_profile_error=type(exc).__name__
                self.operator_profiler=None
        try:
            started_utc=dt.datetime.now(dt.timezone.utc).isoformat()
            if self.config.get('selected_input_variant') and self.gpu_usage:
                self.gpu_usage.set_envelope('training/batch%d/%s'%(identity['batch_index'],self.config['selected_input_variant']))
            if self.config.get('input_prepare_ab'):
                before=self.segment_updates
                if before==0 and not self.backend.benchmark_done:
                    if self.gpu_usage:self.gpu_usage.set_envelope('microbenchmark')
                    cpu_rng=torch.get_rng_state().clone(); gpu_rng=torch.cuda.get_rng_state().clone()
                    self.backend.benchmark(batch,identity,self.guard)
                    if not torch.equal(cpu_rng,torch.get_rng_state()) or not torch.equal(gpu_rng,torch.cuda.get_rng_state()):
                        raise ValueError('Transport diagnostic changed model RNG')
                    if self.segment_updates!=before:raise ValueError('Input benchmark advanced training')
                variant='warmup' if before==0 else ('baseline' if before%2 else 'candidate')
                self.backend.begin_batch(identity['batch_index'],variant)
                if self.gpu_usage:self.gpu_usage.set_envelope('training/batch%d/%s'%(identity['batch_index'],variant))
            with self.operator_range('batch/%d'%identity['batch_index']):
                result=super().consume(identity,batch,cells)
            if self.config.get('input_prepare_ab'):
                self.backend.end_batch()
                if self.gpu_usage:self.gpu_usage.set_envelope(None)
            if self.operator_profiler is not None:
                self.operator_profiler.step()
            if self.config.get('selected_input_variant'):
                ended_utc=dt.datetime.now(dt.timezone.utc).isoformat()
                for receipt in result.values():
                    receipt.update(batch_started_at_utc=started_utc,batch_completed_at_utc=ended_utc,input_prepare_variant=self.config['selected_input_variant'])
                if self.gpu_usage:self.gpu_usage.set_envelope(None)
            return result
        except Exception:
            raise
        finally:
            if self.operator_profiler is not None and (sys.exc_info()[0] or self.segment_updates>self.operator_profile_batches):
                profiler=self.operator_profiler; self.operator_profiler=None
                try:
                    profiler.__exit__(*sys.exc_info())
                    # Export before materializing aggregate rows; stream gzip to avoid
                    # a second full trace string in host RAM. Two-batch timeline
                    # mode omits shape/memory capture and preserves all events.
                    raw_trace=trace_path.with_suffix('.raw.json')
                    partial_trace=trace_path.with_suffix('.gz.part')
                    try:
                        profiler.export_chrome_trace(str(raw_trace))
                        # No raw/compressed file-size cap. Stream on disk, not RAM.
                        with raw_trace.open('rb') as source, gzip.open(partial_trace,'wb') as target:
                            shutil.copyfileobj(source,target,length=1024*1024)
                        partial_trace.replace(trace_path)
                        raw_trace.unlink()  # delete only after complete gzip is retained
                    except Exception as exc:
                        self.operator_profile_error=type(exc).__name__
                        # Keep raw and any partial output for recovery; no destructive cap.
                    rows=[]
                    for event in profiler.key_averages(group_by_input_shape=False):
                        rows.append(dict(name=event.key,count=event.count,input_shapes=event.input_shapes,
                            self_cpu_us=event.self_cpu_time_total,cpu_total_us=event.cpu_time_total,
                            self_device_us=getattr(event,'self_device_time_total',getattr(event,'self_cuda_time_total',0.)),
                            device_total_us=getattr(event,'device_time_total',getattr(event,'cuda_time_total',0.)),
                            self_device_memory_bytes=getattr(event,'self_device_memory_usage',getattr(event,'self_cuda_memory_usage',0)),
                            self_cpu_memory_bytes=event.self_cpu_memory_usage))
                    self.operator_summary=dict(scope='Instrumented batches after first warmup; times microseconds; overlapping/nested events not additive; timeline mode has no allocation capture',
                        batch_indices=list(range(identity['batch_index']-self.operator_profile_batches+1,identity['batch_index']+1)),
                        device_event_count=None, device_event_count_scope='Count original raw trace after recovery',
                        record_shapes=False,
                        profile_memory=False,
                        top_device=sorted(rows,key=lambda r:r['self_device_us'],reverse=True)[:80],
                        top_cpu=sorted(rows,key=lambda r:r['self_cpu_us'],reverse=True)[:80],
                        top_device_allocations=sorted(rows,key=lambda r:r['self_device_memory_bytes'],reverse=True)[:40])
                except Exception as exc:
                    self.operator_profile_error=type(exc).__name__
                    # A valid exported timeline survives an aggregate-summary error.

    def stop_telemetry(self):
        return self.gpu_usage.close() if self.gpu_usage else dict(enabled=False,
            requested=self.config.get('telemetry',False),error_type=self.telemetry_error)

    def profile(self,stop_telemetry=False):
        import torch
        import ray
        from shared_window_source import node_memory_snapshot
        return dict(node_id=ray.get_runtime_context().get_node_id(),device=torch.cuda.get_device_name(),
            gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            current_cuda_memory=self.backend.memory_snapshot(),
            input_preparation=(self.backend.diagnostic_snapshot() if self.config.get('input_prepare_ab') else None),
            allocator_reclaims=self.backend.allocator_reclaims,
            last_cuda_budget_snapshot=copy.deepcopy(self.backend.last_budget_snapshot),
            host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            serial_cell_wall_seconds=copy.deepcopy(self.total_seconds),segment_updates=self.segment_updates,
            lg_step_timings={cell:runtime.step_timings.snapshot()
                for cell,runtime in self.runtimes.items() if hasattr(runtime,'step_timings')},
            workflow_stage_timings=self.timings.snapshot(),
            cache_substage_timings=self.cache_timings.snapshot(),
            gpu_usage=(self.stop_telemetry() if stop_telemetry else self.gpu_usage.snapshot())
                if self.gpu_usage else dict(enabled=False,requested=self.config.get('telemetry',False),
                                           error_type=self.telemetry_error),
            restore_audits=copy.deepcopy(self.restore_audits),source_proof=self.source_proof,
            operator_profile=dict(enabled=bool(self.operator_profile_batches),
                requested_batches=self.operator_profile_batches,
                trace_path=str(Path(self.config['checkpoint_root'])/'operator_profile.json.gz')
                    if (Path(self.config['checkpoint_root'])/'operator_profile.json.gz').is_file() else None,
                trace_bytes=((Path(self.config['checkpoint_root'])/'operator_profile.json.gz').stat().st_size
                    if (Path(self.config['checkpoint_root'])/'operator_profile.json.gz').is_file() else None),
                raw_trace_path=str(Path(self.config['checkpoint_root'])/'operator_profile.json.raw.json')
                    if (Path(self.config['checkpoint_root'])/'operator_profile.json.raw.json').is_file() else None,
                captured_batch_indices=(self.operator_summary or {}).get('batch_indices',[]),
                error_type=self.operator_profile_error),
            operator_summary=self.operator_summary,
            lg_training_method=self.lg_training_method,
            node_memory=node_memory_snapshot(),
            official_training_qualified=False,initialization_included=True)

    def migrate_owned_native100(self,bridge,data_endpoint):
        """Load only the fixed SHA-bound original100; never a user path."""
        from ray_cv_official_tiny import load_native_checkpoint
        from shared_window_legacy import LEGACY_SHA
        from ray_cv_shared_window import LEGACY_PATH
        self.guard()
        checkpoint=load_native_checkpoint(LEGACY_PATH,LEGACY_SHA)
        result=self.import_native100(checkpoint,LEGACY_SHA,bridge,data_endpoint)
        del checkpoint
        self.guard()
        return result


def ray_gpu_actor_class():
    """Return a real actor class; does not start actors or request a session."""
    import ray
    return ray.remote(num_gpus=1,num_cpus=2,max_restarts=0)(CudaGroupWorker)


class MethodCudaGroupWorker(CudaGroupWorker):
    """Explicit opt-in only: layer/confidence runtime and preserved-ignore GT.

    The retained first training segment selects this subclass after the ten
    LG cells passed actual CUDA update/checkpoint checks. No further speculative
    qualification jobs are required by the user's practical execution policy.
    Tiny runtimes, detector support, cache ownership and journal stay unchanged.
    """
    lg_training_method='layer-confidence-preserve-ignore-v2'

    def lg_source_modules(self):
        return ('lg_training_method.py','shared_window_method_lg.py')

    def lg_bindings(self):
        from shared_window_method_lg import build_method_lg_runtime,method_lg_support
        return build_method_lg_runtime,method_lg_support


def ray_method_gpu_actor_class():
    """Opt-in actor definition; never start actors or create a platform session."""
    import ray
    return ray.remote(num_gpus=1,num_cpus=2,max_restarts=0)(MethodCudaGroupWorker)
