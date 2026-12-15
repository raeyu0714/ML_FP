"""Bounded two-worker orchestration, independent of model/loss implementation.

The worker protocol is explicitly injectable. Passing fixture tests does NOT
qualify native16-cell training, CUDA transport, augmentation or Ray throughput.
Each worker processes its cells serially; only the two GPU groups overlap.
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
import time

from shared_window_plan import (canonical_sha, matrix_specs, validate_groups,
                               validate_window_plan)


class SharedWindowController:
    def __init__(self,journal,producer,workers,groups,*,prefetch_batches=0):
        validate_groups(groups,cell_specs=journal.cell_specs())
        if not isinstance(workers,(list,tuple)) or len(workers)!=len(groups) or len({id(w) for w in workers})!=len(workers):
            raise ValueError('One independent worker adapter per declared group required')
        if type(prefetch_batches) is not int or prefetch_batches not in (0,1):
            raise ValueError('Only disabled or single-next-batch prefetch is qualified for implementation')
        self.journal=journal; self.producer=producer; self.workers=workers
        self.groups=copy.deepcopy(groups)
        if len(self.groups)!=1:
            raise ValueError('Hybrid comparison uses one GPU group and two producer acknowledgments')
        self.specs={s['cell_id']:s for s in self.journal.cell_specs()}
        self.model_update_base=next((row['updates'] for row in journal.load()['cells'].values()),0)
        self.prefetch_batches=prefetch_batches
        self.failed=False
        self.last_batch_timing=None

    def run_window(self,plan):
        """One durable window with streamed input tiles, not a full host window.

        On any worker error discard uncommitted RAM state. A new controller,
        producer restored to the window-start RNG, and worker restore are needed.
        Physical computations may repeat after a crash; committed updates cannot.
        No autonomous job resubmission/acquisition is performed here.
        """
        if self.failed: raise RuntimeError('Failed controller requires explicit restore')
        validate_window_plan(plan)
        try:
            return self._run(plan)
        except Exception:
            self.failed=True
            raise

    def _run(self,plan):
        started=time.monotonic()
        state=self.journal.begin(plan)
        self.before_window(state,plan)
        if self.prefetch_batches:
            capacity=getattr(self.producer,'prefetch_capacity',None)
            slots=capacity() if callable(capacity) else None
            if type(slots) is not int or slots<2:
                raise ValueError('Explicit producer capacity for current plus next batch required')
        if len(plan['batches'])>1 and len(self.groups)!=1:
            raise ValueError('A multi-batch window requires a single worker to preserve one optimizer update per batch')
        done=set(state['active_window']['completed_cells'])
        pending=self.pending_cells(state,done)
        count=len(plan['batches'])
        # Workers must restore both model state and independent training RNG.
        # The runtime supplies checkpoint serialization; journal verifies hashes.
        for worker,cells in zip(self.workers,pending):
            restore={c:copy.deepcopy(state['cells'][c]) for c in cells}
            if worker.restore(restore)!=sorted(cells):
                raise ValueError('Worker did not restore exact pending cell ownership')
        rows=[]; prefetched=None
        ack_mode=os.environ.get('HYBRID_ASYNC_ACK','1')
        if ack_mode not in ('0','1'):raise ValueError('HYBRID_ASYNC_ACK must be 0 or 1')
        ack_both=getattr(self.producer,'ack_both',None)
        async_ack=bool(self.prefetch_batches and callable(ack_both) and ack_mode=='1')
        deferred_ack=None; tail_ack_future=None
        ack_total=0.; ack_count=0
        # The existing producer permits exactly two outstanding batches. Its
        # next-batch CPU fetch can also enqueue the copy on a separate CUDA
        # stream while the current worker trains. Do not stage replay-only rows.
        async_worker=self.workers[0] if (self.prefetch_batches and pending[0]
            and getattr(self.workers[0],'gpu_prefetch_enabled',False)) else None
        def fetch_and_stage(request):
            identity,batch=self.fetch_batch(request)
            if async_worker is not None:
                batch=async_worker.stage_for_prefetch(identity,batch)
            return identity,batch
        def advance_pipeline(previous,next_request):
            # Single ordered producer task: release N-1 before requesting N+1.
            # At most TWO host leases remain outstanding; no increased RAM cap.
            seconds=0.
            if previous is not None:
                start=time.monotonic()
                ack_both(previous)
                seconds=time.monotonic()-start
            result=fetch_and_stage(next_request) if next_request is not None else None
            return result,seconds
        with ThreadPoolExecutor(max_workers=len(self.workers)+int(bool(self.prefetch_batches))) as pool:
            for offset,request in enumerate(plan['batches']):
                self.last_batch_timing=dict(batch_index=request['batch_index'],completed=False,
                                           worker_call_wall_seconds={})
                step_started=time.monotonic()
                tick=step_started
                prior_ack_seconds=0.
                if prefetched is not None:
                    if async_ack:
                        (identity,batch),prior_ack_seconds=prefetched.result()
                        if offset>=2:ack_total+=prior_ack_seconds; ack_count+=1
                    else:
                        identity,batch=prefetched.result()
                else:
                    identity,batch=fetch_and_stage(request)
                prefetched=None
                data_wait=time.monotonic()-tick; tick=time.monotonic()
                self.last_batch_timing['data_wait_seconds']=data_wait
                self.journal.bind_batch(plan,identity)
                bind_seconds=time.monotonic()-tick
                self.last_batch_timing['input_binding_seconds']=bind_seconds
                # Publish once to Ray, not serialize one copy for every model or
                # every proxy invocation. Each remote GPU still performs H2D.
                remote=all(isinstance(w,RayWorkerProxy) for w in self.workers)
                if remote and len(self.workers)!=2:
                    raise ValueError('Original Ray payload path remains defined for the two-worker GPU contract')
                if remote:
                    import ray
                    from shared_window_gpu_worker import transport_payload
                    payload=batch if isinstance(batch,ray.ObjectRef) else ray.put(transport_payload(batch))
                else: payload=batch
                tick=time.monotonic()
                group_wall=self.last_batch_timing['worker_call_wall_seconds']
                def measured_consume(side,worker,owned):
                    begin=time.monotonic()
                    try: return worker.consume(copy.deepcopy(identity),payload,list(owned))
                    finally: group_wall['worker'+str(side)]=time.monotonic()-begin
                futures=[pool.submit(measured_consume,side,w,cells)
                         for side,(w,cells) in enumerate(zip(self.workers,pending))]
                # One dedicated CPU/Ray producer advances its isolated data RNG
                # in order while these two GPU groups consume the CURRENT input.
                # Never fetch beyond this journal window or checkpoint early.
                next_request=copy.deepcopy(plan['batches'][offset+1]) if (
                    self.prefetch_batches and offset+1<len(plan['batches'])) else None
                if async_ack:
                    previous=deferred_ack
                    deferred_ack=None
                    if next_request is not None:
                        prefetched=pool.submit(advance_pipeline,previous,next_request)
                    elif previous is not None:
                        tail_ack_future=pool.submit(advance_pipeline,previous,None)
                elif next_request is not None:
                    prefetched=pool.submit(fetch_and_stage,next_request)
                receipts=[f.result() for f in futures]
                workers_wait=time.monotonic()-tick; tick=time.monotonic()
                # All consumers have returned. Release driver references to
                # current host/Ray/CUDA payload before binding the next batch.
                # Receipts contain metadata only; ACK still follows validation.
                futures.clear()
                del batch,payload
                for side,(cells,receipt) in enumerate(zip(pending,receipts)):
                    if (not isinstance(receipt,dict) or set(receipt)!=set(cells)):
                        raise ValueError('Worker receipt omitted/substituted cells')
                    for cell,row in receipt.items():
                        expected=int(self.specs[cell]['trainable'])
                        if (not isinstance(row,dict)
                                or row.get('input_identity_sha256')!=canonical_sha(identity)
                                or type(row.get('optimizer_updates')) is not int
                                or row['optimizer_updates']!=expected
                                or row.get('parameters_validated') is not True
                                or (expected and (type(row.get('loss')) not in (float,int)
                                    or not math.isfinite(row['loss'])))):
                            raise ValueError('Invalid per-cell update/input/finite receipt')
                    if side != 0:
                        raise ValueError('Single-cell Hybrid data stream has exactly one worker group')
                    # One Hybrid worker consumed the batch once; satisfy both
                    # source-owned producer leases without repeating model work.
                    if async_ack:
                        deferred_ack=copy.deepcopy(identity)
                    else:
                        self.producer.ack(identity,'gpu0')
                        self.producer.ack(identity,'gpu1')
                rows.append(dict(batch_index=identity['batch_index'],
                                 input_identity_sha256=canonical_sha(identity),workers=receipts,
                                 batch_step_wall_seconds=time.monotonic()-step_started,
                                 worker_call_wall_seconds=copy.deepcopy(group_wall),
                                 pipeline_cpu_wall_seconds=dict(data_wait=data_wait,input_binding=bind_seconds,
                                     workers_wait=workers_wait,receipt_and_ack=time.monotonic()-tick,
                                     async_ack_enabled=async_ack,prior_ack_rpc_seconds=prior_ack_seconds)))
                self.last_batch_timing.update(completed=True,workers_wait_seconds=workers_wait)
                self.after_batch(copy.deepcopy(rows[-1]))
            # Save once per checkpoint window, not per batch. Generations are
            # durable before publishing progress. Partial commits can be resumed.
            # A model/data checkpoint may never pass a deferred or failed ACK.
            # Drain the prior task, then release the final verified batch.
            drain_started=time.monotonic()
            if tail_ack_future is not None:
                _,seconds=tail_ack_future.result()
                ack_total+=seconds; ack_count+=1
            if deferred_ack is not None:
                tick=time.monotonic()
                ack_both(deferred_ack)
                ack_total+=time.monotonic()-tick; ack_count+=1
            ack_drain_seconds=time.monotonic()-drain_started
            if async_ack and ack_count!=count:
                raise ValueError('Async ACK count differs from completed window')
            tail=time.monotonic()
            futures=[pool.submit(w.checkpoints,list(cells)) for w,cells in zip(self.workers,pending)]
            for cells,future in zip(pending,futures):
                references=future.result()
                if not isinstance(references,dict) or set(references)!=set(cells):
                    raise ValueError('Missing/substituted durable per-cell checkpoints')
                for cell in cells:
                    self.journal.commit_cell(cell,plan,references[cell],
                        optimizer_updates=count if self.specs[cell]['trainable'] else 0)
        self.commit_external_cells(plan)
        self.before_advance(plan)
        state=self.journal.advance(plan)
        return dict(status='completed_adapter_window',next_batch_index=state['next_batch_index'],
                    committed_cells=len(self.specs),actual_batch_receipts=rows,
                    prefetch_batches=self.prefetch_batches,gpu_prefetch_enabled=async_worker is not None,
                    async_ack_enabled=async_ack,async_ack_rpc_total_seconds=ack_total,
                    async_ack_count=ack_count,async_ack_drain_wall_seconds=ack_drain_seconds,
                    window_wall_seconds=time.monotonic()-started,
                    checkpoint_and_commit_wall_seconds=time.monotonic()-tail,
                    timing_scope='CPU wall incl begin/restore/data/wait/checkpoint; excludes actor initialization; not GPU kernel time',
                    native_training_qualified=False)

    def fetch_batch(self,request):
        return self.producer.get(request['window_sha256'],request['batch_index'],
                                 request['pair_ids'],request['augmentation_sha256'])

    def before_window(self,state,plan):
        """Fixture controller hook; production subclass must verify data restore."""

    def after_batch(self,receipt):
        """Optional observation hook; receipts are not durable model commits."""

    def pending_cells(self,state,done):
        return [[c for c in group if c not in done] for group in self.groups]

    def commit_external_cells(self,plan):
        """Default: every cell must be actually stepped by its owning worker."""

    def before_advance(self,plan):
        """Fixture controller hook; production subclass must commit producer RNG."""


class SharedTrainingController(SharedWindowController):
    def before_window(self,state,plan):
        from hybrid_lg_training_window_journal import TrainingWindowJournal
        from shared_window_training_journal import TrainingWindowJournal as CompatibleTrainingWindowJournal
        from shared_window_rng import rng_digest
        if not isinstance(self.journal,(TrainingWindowJournal,CompatibleTrainingWindowJournal)):
            raise ValueError('Production controller requires the isolated joint Hybrid model/data journal')
        current=self.producer.data_state()
        expected=self.journal.data_checkpoint(state['data_checkpoint'],state['next_batch_index'])
        if rng_digest(current)!=rng_digest(expected):
            restore=getattr(self.producer,'restore_data_state',None)
            load=getattr(self.producer,'load_data_state',None)
            if restore is None or load is None:
                raise ValueError('Producer differs from journal; explicit durable data restore is unavailable')
            restored=load(state['data_checkpoint'],state['next_batch_index'])
            if (restored.get('pool_identity_sha256')!=expected.get('pool_identity_sha256')
                    or restored.get('protocol_sha256')!=expected.get('protocol_sha256')
                    or restored.get('rng_sha256')!=expected.get('rng_sha256')):
                raise ValueError('Loaded producer endpoint differs from journal-validated state')
            restore(restored,plan['window_sha256'])
            current=self.producer.data_state()
            if rng_digest(current)!=rng_digest(expected):
                raise ValueError('Restored producer state differs from committed journal endpoint')
        if self.producer.plan(len(plan['batches']))!=plan:
            raise ValueError('Producer pair/augmentation plan differs from journal')
        first=plan['batches'][0]
        end=plan['start_batch_index']+len(plan['batches'])
        data_identity={'source_manifest_sha256':plan['window_sha256'],
            'data_files_sha256':{},'augmentation_sha256':first['augmentation_sha256'],
            'window_sha256':plan['window_sha256'],'window_end':end}
        for worker,cells in zip(self.workers,self.groups):
            bind=getattr(worker,'bind_window',None)
            if bind is not None:
                bind(data_identity)

    def before_advance(self,plan):
        current=self.producer.data_state()
        if current['next_batch_index']!=plan['start_batch_index']+len(plan['batches']):
            raise ValueError('Producer data cursor did not consume exact window')
        old=self.journal.load()['active_window'].get('data_endpoint_checkpoint')
        if old is not None:
            # A crash after endpoint persistence must replay the same RNG, not
            # create a different generation and pretend it is a new window.
            from shared_window_rng import rng_digest
            end=plan['start_batch_index']+len(plan['batches'])
            expected=self.journal.data_checkpoint(old,end)
            if rng_digest(current)!=rng_digest(expected):
                raise ValueError('Replayed data endpoint differs from durable state')
            reference=old
        else: reference=self.producer.checkpoint_endpoint(plan)
        self.journal.commit_data_endpoint(plan,reference)


class RayWorkerProxy:
    """Proxy for pre-existing actors. No API connection/session creation here.

    A real GPU actor must implement restore/consume/checkpoints, respect its
    reserved resources, and stage each input once in DeviceBatchCache. Ray
    transfer/storage profiling is still required before long deployment.
    """
    def __init__(self,actor,*,deadline=None):
        if deadline is not None and (type(deadline) not in (float,int)
                or not math.isfinite(deadline) or deadline<=time.monotonic()):
            raise ValueError('Finite future monotonic deadline required')
        self.actor=actor
        self.deadline=deadline

    def _get(self,reference):
        import ray
        if self.deadline is None: return ray.get(reference)  # Historical fixture/diagnostic API only.
        remaining=self.deadline-time.monotonic()
        if remaining<=0: raise TimeoutError('Owned GPU operation deadline reached; no implicit retry')
        return ray.get(reference,timeout=remaining)

    def _call(self,name,*args):
        if self.deadline is not None and self.deadline<=time.monotonic():
            raise TimeoutError('Owned GPU operation deadline reached before dispatch; no implicit retry')
        return self._get(getattr(self.actor,name).remote(*args))

    def restore(self,states):
        import ray
        return self._call('restore',states)

    def consume(self,identity,batch,cells):
        import ray
        return self._call('consume',identity,batch,cells)

    def checkpoints(self,cells):
        import ray
        return self._call('checkpoints',cells)
