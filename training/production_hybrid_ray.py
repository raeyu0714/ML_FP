"""Production Ray entry using the original bounded supplier and data actor."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1<<20),b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path,digest):
    path=Path(path)
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Pinned JSON SHA-256 mismatch: '+str(path))
    return json.loads(raw)


_SUPPLY_KEYS={'root','manifest_path','manifest_sha256','acquisition_path',
              'acquisition_sha256','native_data_root'}


def _training_window_journal_class():
    """Resolve the Hybrid joint journal from this integration bundle explicitly."""
    from hybrid_lg_training_window_journal import TrainingWindowJournal
    return TrainingWindowJournal


def _committed_boundary(snapshot, descriptor, *, start, cursor_cap, target):
    """Fail-closed validation and select the unique source window ending at cursor."""
    if snapshot.get('schema')!='shared-training-window-journal-v2' or snapshot.get('active_window') is not None:
        raise ValueError('Resume currently accepts only a v2 committed window boundary')
    if snapshot.get('run_descriptor')!=descriptor:
        raise ValueError('Joint journal is not bound to this immutable run descriptor')
    cursor=snapshot.get('next_batch_index')
    cells=snapshot.get('cells',{})
    if (type(cursor) is not int or not isinstance(cells,dict) or not cells
            or any(not isinstance(row,dict) or type(row.get('updates')) is not int
                or row['updates']!=cursor-start or row.get('checkpoint') is None
                for row in cells.values())
            or not start<=cursor<=cursor_cap
            or snapshot.get('data_checkpoint') is None
            or snapshot.get('model_cursor_origin')!=start):
        raise ValueError('Committed model/data progress is inconsistent with immutable run bounds')
    if cursor>=start+target:
        raise ValueError('Requested optimizer target is already committed; nothing to resume')
    records=snapshot.get('committed_supplies')
    if not isinstance(records,list) or not records:
        raise ValueError('Resume blocked: journal lacks committed supplier provenance')
    ending=[record for record in records if isinstance(record,dict)
            and record.get('end_batch_index')==cursor]
    if len(ending)!=1:
        raise ValueError('Resume requires exactly one committed supplier record ending at journal cursor')
    record=ending[0]
    if (set(record)!={'start_batch_index','end_batch_index','supply'}
            or type(record.get('start_batch_index')) is not int
            or record['start_batch_index']<start
            or record['start_batch_index']>=cursor
            or record['end_batch_index']-record['start_batch_index']>1000):
        raise ValueError('Committed supplier range does not identify one bounded preceding window')
    supply=record['supply']
    if not isinstance(supply,dict) or set(supply)!=_SUPPLY_KEYS:
        raise ValueError('Committed supplier locator has an unexpected schema')
    for key in _SUPPLY_KEYS:
        if not isinstance(supply[key],str) or not supply[key]:
            raise ValueError('Committed supplier locator has an invalid '+key)
    for key in ('manifest_sha256','acquisition_sha256'):
        if len(supply[key])!=64 or any(c not in '0123456789abcdef' for c in supply[key]):
            raise ValueError('Committed supplier locator has invalid '+key)
    return cursor,record


def _verify_committed_supply(record, *, supplier_root, initial_root, initial_cursor):
    """Verify exact previous-window artifact ownership and pinned JSON hashes."""
    from tiny_staged_manifest import load_pinned_json
    supply=record['supply']
    root=Path(supply['root'])
    if root.is_symlink(): raise ValueError('Committed supplier root cannot be a symlink')
    root=root.resolve(strict=True)
    if root!=initial_root:
        if root.parent!=supplier_root or not root.name.startswith('window-'):
            raise ValueError('Committed supplier root escaped exact run-owned supplier root')
    artifacts=[]
    for path_key,sha_key in (('manifest_path','manifest_sha256'),('acquisition_path','acquisition_sha256')):
        candidate=Path(supply[path_key])
        if candidate.is_symlink(): raise ValueError('Committed supplier artifact cannot be symlink')
        path=candidate.resolve(strict=True); path.relative_to(root)
        if not path.is_file(): raise ValueError('Committed supplier artifact must be regular')
        artifacts.append(load_pinned_json(path,supply[sha_key],root))
    manifest,acquisition=artifacts
    start=record['start_batch_index']; end=record['end_batch_index']
    if manifest.get('start_update')!=start or manifest.get('prepared_updates')!=end-start:
        raise ValueError('Committed manifest range differs from journal range')
    native=Path(supply['native_data_root'])
    if native.is_symlink(): raise ValueError('Committed native data root cannot be symlink')
    native=native.resolve(strict=True)
    if native.parent!=root or native.name!='native_data':
        raise ValueError('Committed native data root is not the exact window native_data child')
    if acquisition.get('native_data_root')!=str(native):
        raise ValueError('Committed acquisition receipt names another native data root')
    for marker in ('Undistorted_SfM','phoenix'):
        if (native/marker).is_symlink() or not (native/marker).is_dir():
            raise ValueError('Committed native window marker is invalid: '+marker)
    return manifest,acquisition,native


def _finalize_production_run(*,journal,args,descriptor,outcomes,initial_updates,
                             recipe,source_root,supplier_root,started,model_initial_updates=0):
    """Verify the committed joint boundary and publish its truthful run receipt."""
    state=journal.load()
    target=args.optimizer_updates
    start=args.start
    if (state['next_batch_index']!=start+target
            or not state['cells'] or any(row['updates']!=target for row in state['cells'].values())
            or state['model_cursor_origin']!=start
            or state.get('active_window') is not None
            or state.get('run_descriptor')!=dict(descriptor)
            or state['data_checkpoint'] is None):
        raise ValueError('Run ended without the exact configured optimizer target and data cursor')
    receipt_path=Path(args.output_dir)/'receipt.json'
    if receipt_path.exists():raise FileExistsError(receipt_path)
    receipt={'status':'completed','scope':'Ray production integration using original WindowSupplier and NativeDataWorker actor contracts; Hybrid context cells/joint journal; Ray execution must be performed in qualified environment',
        'run_id':recipe['run_id'],'start_cursor':start,'next_batch_index':state['next_batch_index'],
        'model_initial_updates':model_initial_updates,'model_final_updates':target,
        'model_updates_this_run':target-model_initial_updates,
        'windows':len(outcomes),'initial_manifest_updates':initial_updates,
        'initial_window_cursor':[start,start+initial_updates],
        'subsequent_window_updates':args.window_updates,
        'journal':str(journal.path),'hybrid_cell':state['cells'].get('hybrid_native'),
        'cells':state['cells'],
        'run_identity':args.run_id,'source_bundle_sha256':os.environ.get('HYBRID_BUNDLE_SHA256'),
        'data_endpoint':state['data_checkpoint'],'source_root':str(source_root),
        'supplier_input_root':str(args.supplier_owned_root),'supplier_output_root':str(supplier_root),
        'ray_address':args.ray_address,'elapsed_seconds':time.monotonic()-started,
        'fixture_only':False,'ray_actually_executed':True}
    if recipe.get('matching_mode')=='coordinate-read-v1':
        receipt.update(matching_mode=recipe['matching_mode'],
            initialization_updates_per_cell=recipe['coordinate_policy']['init_updates'],
            initialization=recipe['initialization'],coordinate_policy=recipe['coordinate_policy'],
            new_optimizer_updates_per_cell=target,data_schedule_replayed=True)
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    return receipt


def run(args):
    """Single writer for a run, including producer marker links and checkpoints."""
    import fcntl
    raw=Path(args.journal_dir).absolute()
    raw.parent.mkdir(parents=True,exist_ok=True)
    lock=raw.parent.resolve()/('.'+raw.name+'.hybrid-run.lock')
    fd=os.open(lock,os.O_CREAT|os.O_RDWR|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run(args)
    finally:
        os.close(fd)


def _run(args):
    """Create the original actors, one Hybrid cell worker, and joint journal.

    Qualified data paths and source roots are supplied by the caller. This does
    not alter original modules/data or use the old LG model/checkpoint as Hybrid
    state. Supplier acquisition still uses the exact original implementation.
    """
    allocation_started=time.monotonic()
    support=Path(args.support_root).resolve()
    source_root=Path(args.source_root).resolve()
    raw_source_outputs=Path(args.supplier_owned_root)
    if raw_source_outputs.is_symlink():
        raise ValueError('Explicit original supplier input root cannot be a symlink')
    source_outputs=raw_source_outputs.resolve(strict=True)
    if not source_outputs.is_dir():
        raise FileNotFoundError('Explicit original supplier input root must be a directory')
    source_snapshot=Path(args.source_snapshot).resolve()
    if support!=source_snapshot/'scripts':
        raise ValueError('--support-root must be exactly --source-snapshot/scripts')
    if (args.start!=90523
            or not isinstance(getattr(args,'run_id',None),str)
            or not args.run_id.startswith('hybrid-')):
        raise ValueError('Production requires an explicit Hybrid run ID beginning at preserved data cursor 90523')
    resuming=bool(getattr(args,'resume',False))
    from hybrid_long_run_policy import (resolve_long_run_policy, DATA_CHECKPOINT_BYTES,
        SHARED_RESERVE_BYTES, training_cutoff, CHECKPOINT_RESERVE_SECONDS)
    long_policy=resolve_long_run_policy(args)
    allocation_deadline=allocation_started+long_policy.wall_seconds
    stop_admission_at=training_cutoff(allocation_started,long_policy)
    from hybrid_memory_monitor import (settings as memory_settings,cgroup_snapshot,
        process_snapshot,process_inventory,trim_process_heap,should_pause,
        advise_cold_files,maybe_reclaim_file_cache,file_cache_enabled)
    memory_every,memory_pause_bytes,memory_trim_every=memory_settings()
    memory_pause=[False]
    def stop_admission(): return memory_pause[0] or time.monotonic()>=stop_admission_at
    # The initial descriptor records the original launch policy. Scheduling
    # future windows is not a model/data recipe change. A legacy launcher that
    # still passes 1 is upgraded to the original LG supply width (8).
    requested=getattr(args,'next_window_updates',None)
    if requested is None: requested=os.environ.get('HYBRID_WINDOW_UPDATES')
    if requested is None: requested=max(8,args.window_updates)
    args.window_updates=int(requested)
    if not 1<=args.window_updates<=50:
        raise ValueError('LG-style future windows must be within 1..50 batches')
    # Microbatch changes the loss reduction/BN execution; it is pinned in the
    # recipe. On resume infer the stored setting when not supplied explicitly.
    setting=getattr(args,'pair_microbatch',None)
    if setting is None: setting=os.environ.get('HYBRID_PAIR_MICROBATCH')
    microbatch=int(setting) if setting is not None else None
    if microbatch is not None and microbatch not in (1,2,4,8):
        raise ValueError('HYBRID_PAIR_MICROBATCH must be 1, 2, 4 or 8')
    args_output=Path(args.output_dir or args.model_output_dir.parent/'hybrid-run-output')
    out=args_output.resolve()
    raw_journal=Path(args.journal_dir).absolute()
    raw_model=Path(args.model_output_dir).absolute()
    if raw_model!=raw_journal/'models':
        raise ValueError('--model-output-dir must be exactly the journal-owned models/ subdirectory')
    journal_root=raw_journal.resolve()
    model_root=journal_root/'models'
    if resuming:
        if not (journal_root.is_dir() and model_root.is_dir() and out.is_dir()):
            raise FileNotFoundError('Resume requires the existing run journal, model store, and output directory')
        if raw_journal.is_symlink() or raw_model.is_symlink() or out.is_symlink():
            raise ValueError('Resume output, journal, and model roots cannot be symlinks')
    elif (raw_journal.is_symlink() or raw_model.is_symlink() or out.exists() or journal_root.exists()):
        raise FileExistsError('Refusing to reuse existing production output/journal paths')
    for label,path in (('output',out),('journal',journal_root)):
        if args.run_id not in path.parts:
            raise ValueError(f'Resumed {label} path must retain the exact run ID')
    if type(args.optimizer_updates) is not int or not 1<=args.optimizer_updates<=250000-args.start:
        raise ValueError('Optimizer target must fit within the remaining native data range')
    if type(args.maximum_updates) is not int or args.maximum_updates<=args.start or args.maximum_updates>250000:
        raise ValueError('Fresh production requires a strict absolute cursor ceiling within the native schedule')
    cursor_cap=args.maximum_updates
    if args.start+args.optimizer_updates!=cursor_cap:
        raise ValueError('Fresh production cursor ceiling must equal start cursor plus exact optimizer target')
    checkpoint_path=Path(args.initial_data_checkpoint).resolve(strict=True)
    checkpoint_sha='5e883c41136b0d2e835ec1341d815a2c404ef09bfbe03b1103973a2a0f16ad81'
    if not resuming and _sha(checkpoint_path)!=checkpoint_sha:
        raise ValueError('Pinned original progress-90523 data checkpoint SHA-256 mismatch')
    from hybrid_resume_descriptor import validate_descriptor
    descriptor_path=journal_root/'run-descriptor.json'
    supplier_parent=Path(args.supplier_output_root).resolve(strict=True)
    if Path(args.supplier_output_root).is_symlink() or not supplier_parent.is_dir():
        raise ValueError('Dedicated supplier output parent must be a nonsymlink directory')
    if source_outputs.is_symlink() or not source_outputs.is_dir():
        raise FileNotFoundError('Explicit original supplier input root must be a nonsymlink directory')
    if supplier_parent==source_outputs or supplier_parent.is_relative_to(source_outputs):
        raise ValueError('Dedicated supplier output parent must be outside original input/results root')
    if source_outputs==supplier_parent or source_outputs.is_relative_to(supplier_parent):
        raise ValueError('Original supplier input root cannot be nested beneath the supplier output parent')
    if resuming:
        if descriptor_path.is_symlink() or not descriptor_path.is_file():
            raise FileNotFoundError('Resume requires a regular immutable run descriptor')
        persisted=json.loads(descriptor_path.read_text(encoding='utf-8'))
        descriptor_body={k:v for k,v in persisted.items() if k!='descriptor_sha256'}
        if (persisted.get('run_id')!=args.run_id
                or persisted.get('optimizer_updates_target')!=args.optimizer_updates
                or persisted.get('model_cursor_origin')!=args.start
                or persisted.get('data_cursor_ceiling')!=cursor_cap
                or persisted.get('source_snapshot')!=str(source_snapshot)
                or persisted.get('native_root')!=str(Path(args.native_root).resolve())
                or persisted.get('metadata_root')!=str(Path(args.metadata_root).resolve())
                or persisted.get('supplier_input_root')!=str(source_outputs)):
            raise ValueError('Resume request differs from immutable descriptor identity')
        supplier_parent=Path(args.supplier_output_root).resolve(strict=True)
        if Path(args.supplier_output_root).is_symlink() or not supplier_parent.is_dir():
            raise ValueError('Dedicated supplier output parent must be a nonsymlink directory')
        supplier_root=Path(persisted['supplier_root'])
        validated=validate_descriptor(descriptor_path,expected=descriptor_body,
            source_root=source_snapshot,runtime_file=args.xfeat,
            initial_manifest=args.initial_manifest,initial_acquisition=args.initial_acquisition,
            initial_checkpoint=checkpoint_path,supplier_input_root=source_outputs,
            supplier_output_parent=supplier_parent)
        if dict(validated)!=persisted:
            raise ValueError('Validated immutable run descriptor differs from persisted bytes')
    else:
        supplier_root=supplier_parent/('hybrid-window-supply-'+uuid.uuid4().hex)
    if resuming:
        snapshot=json.loads((journal_root/'journal.json').read_text(encoding='utf-8'))
        # The journal is fully validated after its original checkpoint store
        # is opened below. Do not trust the unverified JSON to restore weights.
        resume_cursor=snapshot.get('next_batch_index')
        if (type(resume_cursor) is not int or not args.start<=resume_cursor<cursor_cap
                or snapshot.get('run_descriptor')!=persisted):
            raise ValueError('Resume journal cursor/descriptor mismatch')
    sys.path[:0]=[str(ROOT),str(support),str(source_root)]
    import ray
    import torch
    import wandb
    if (args.device not in ('cuda','cuda:0') or not torch.cuda.is_available()
            or torch.cuda.device_count()!=1):
        raise ValueError('One-GPU production route requires exactly one CUDA device visible to the Hybrid worker')
    torch.cuda.set_device(0)
    wandb.log=lambda *unused_args,**unused_kwargs:None

    from hybrid_lg_training_window_journal import TrainingWindowJournal
    TrainingWindowJournal=_training_window_journal_class()
    from shared_window_controller import SharedTrainingController
    from shared_window_plan import canonical_sha
    from shared_window_native_data import DATA_PROTOCOL
    from shared_window_data_worker import RayDataProxy,TorchCheckpointStore
    from hybrid_native_data_worker import ray_hybrid_data_actor_class
    from hybrid_model import HybridTiny,HybridContext
    from hybrid_context_variants import make_context,parse_arms,CONTEXT_VERSION
    from hybrid_context_matrix_worker import ContextMatrixWorker
    coordinate_inventory=getattr(args,'coordinate_init_inventory',None)
    coordinate_full=bool(getattr(args,'coordinate_full_train',False))
    if coordinate_full and coordinate_inventory is not None:
        raise ValueError('Fresh coordinate training and checkpoint continuation are mutually exclusive')
    coordinate=coordinate_full or coordinate_inventory is not None
    selected=getattr(args,'context_arms',None) or os.environ.get('HYBRID_CONTEXT_ARMS')
    if coordinate:
        from hybrid_coordinate_matching import parse_cells,load_inventory,base_arm,initialize,POLICY,FULL_POLICY,VERSION
        if coordinate_full:
            from hybrid_context_variants import ARMS
            arms=sorted(ARMS) if selected is None else parse_arms(selected)
            if set(arms)!=set(ARMS):raise ValueError('Fresh 100k coordinate run requires exactly the four original contexts')
            if args.optimizer_updates!=100000:raise ValueError('Fresh coordinate training requires 100000 updates')
            coordinate_policy=FULL_POLICY
            init_rows={'kind':'pretrained_xfeat_only','sha256':_sha(args.xfeat),'seed':53}
        else:
            arms=parse_cells(selected)
            init_rows=load_inventory(coordinate_inventory,arms)
            coordinate_policy=POLICY
            if args.optimizer_updates!=10000:raise ValueError('Coordinate short train requires 10000 new updates')
    else:
        arms=parse_arms(selected)
    matrix=coordinate or arms!=['hybrid_native']
    if matrix and args.run_id=='hybrid-f7171b9f1d08':
        raise ValueError('A context matrix requires a NEW run ID; never alter the existing Hybrid lineage')
    cell_specs=[{'cell_id':cell,'trainable':True} for cell in arms]
    from hybrid_native_runtime import HybridNativeRuntime,load_checkpoint
    from tiny_official_model import training_model_class
    from shared_window_native_tiny import native_rung_class
    from romatch.losses.robust_loss_tiny_roma import RobustLosses
    from vendor.xfeat.model import XFeatModel
    from hybrid_window_orchestrator import run_original_ray_windows
    from tiny_staged_manifest import load_pinned_json,verify_acquired_files
    from shared_window_source import verify_owned_modules
    from ray_cv_shared_long import WindowSupplier
    import ray_cv_shared_long as original
    window_module=original

    args_output=Path(args.output_dir or args.model_output_dir.parent/'hybrid-run-output')
    out=args_output.resolve()
    raw_source_outputs=Path(args.supplier_owned_root)
    if raw_source_outputs.is_symlink():
        raise ValueError('Explicit original supplier input root cannot be a symlink')
    source_outputs=raw_source_outputs.resolve(strict=True)
    if not source_outputs.is_dir():
        raise FileNotFoundError('Explicit original supplier input root must be a directory')
    raw_journal=Path(args.journal_dir).absolute()
    raw_model=Path(args.model_output_dir).absolute()
    if raw_model!=raw_journal/'models':
        raise ValueError('--model-output-dir must be exactly the journal-owned models/ subdirectory')
    journal_root=raw_journal.resolve()
    model_root=journal_root/'models'
    resuming=bool(getattr(args,'resume',False))
    if resuming:
        if raw_journal.is_symlink() or raw_model.is_symlink() or out.is_symlink():
            raise ValueError('Resume output, journal, and model roots cannot be symlinks')
        if not (journal_root.is_dir() and model_root.is_dir() and out.is_dir()):
            raise FileNotFoundError('Resume requires the existing run journal, model store, and output directory')
        for label,path in (('output',out),('journal',journal_root)):
            if args.run_id not in path.parts:
                raise ValueError(f'Resumed {label} path must retain the exact run ID')
    elif (raw_journal.is_symlink() or raw_model.is_symlink()
            or out.exists() or journal_root.exists()):
        raise FileExistsError('Refusing to reuse existing production output/journal paths')
    for label,path in (('output',out),('journal',journal_root)):
        if args.run_id not in path.parts:
            raise ValueError(f'Run-specific {label} path must include the unique run ID component')
    if not 90523<=args.start<250000:
        raise ValueError('Hybrid data cursor must be within the native 250000-update schedule')
    if type(args.optimizer_updates) is not int or not 1<=args.optimizer_updates<=250000-args.start:
        raise ValueError('Fresh Hybrid optimizer target must fit within the remaining native data range')
    if type(args.maximum_updates) is not int or args.maximum_updates<=args.start or args.maximum_updates>250000:
        raise ValueError('Fresh production requires a strict absolute cursor ceiling within the native schedule')
    cursor_cap=args.maximum_updates
    if args.start+args.optimizer_updates!=cursor_cap:
        raise ValueError('Fresh production cursor ceiling must equal start cursor plus exact optimizer target')
    if args.windows<0 or args.window_updates<1 or args.window_updates>1000:
        raise ValueError('Window cap must be nonnegative; supplier windows are bounded to 1..1000')
    initial_sha=args.initial_manifest_sha256
    raw_initial_manifest=Path(args.initial_manifest)
    raw_initial_acquisition=Path(args.initial_acquisition)
    raw_source_outputs=Path(args.supplier_owned_root)
    if (raw_source_outputs.is_symlink() or raw_initial_manifest.is_symlink()
            or raw_initial_acquisition.is_symlink()):
        raise ValueError('Initial producer source artifacts must not be symlinks')
    initial_manifest_path=raw_initial_manifest.resolve(strict=True)
    source_outputs=raw_source_outputs.resolve(strict=True)
    if not source_outputs.is_dir():
        raise ValueError('Initial producer source root must be a directory')
    initial_root=initial_manifest_path.parent.resolve(strict=True)
    if initial_root==source_outputs or not initial_root.is_relative_to(source_outputs):
        raise ValueError('Initial producer window must be nested beneath the declared read-only supplier source root')
    initial_acquisition_path=raw_initial_acquisition.resolve(strict=True)
    if initial_acquisition_path.parent!=initial_root:
        raise ValueError('Initial acquisition receipt must be colocated with the exact initial manifest')
    if len(args.initial_manifest_sha256)!=64 or _sha(initial_manifest_path)!=args.initial_manifest_sha256:
        raise ValueError('Pinned initial manifest artifact SHA-256 mismatch')
    if len(args.initial_acquisition_sha256)!=64 or _sha(initial_acquisition_path)!=args.initial_acquisition_sha256:
        raise ValueError('Pinned initial acquisition artifact SHA-256 mismatch')
    initial_manifest=_json(initial_manifest_path,args.initial_manifest_sha256)
    initial_acquisition=_json(initial_acquisition_path,args.initial_acquisition_sha256)
    if initial_acquisition.get('native_data_root')!=str(initial_root/'native_data'):
        raise ValueError('Initial acquisition receipt must name the exact initial native_data child')
    initial_native_root=(initial_root/'native_data').resolve(strict=True)
    for marker in ('Undistorted_SfM','phoenix'):
        if (initial_native_root/marker).is_symlink() or not (initial_native_root/marker).is_dir():
            raise ValueError('Initial acquired native marker is invalid: '+marker)
    raw_initial_checkpoint=Path(args.initial_data_checkpoint)
    if raw_initial_checkpoint.is_symlink():
        raise ValueError('Initial producer checkpoint cannot be a symlink')
    if args.start!=90523:
        raise ValueError('Hybrid model lineage origin must remain the preserved initial cursor 90523')
    checkpoint_path=raw_initial_checkpoint.resolve(strict=True)
    checkpoint_sha='5e883c41136b0d2e835ec1341d815a2c404ef09bfbe03b1103973a2a0f16ad81'
    if not resuming and _sha(checkpoint_path)!=checkpoint_sha:
        raise ValueError('Pinned original progress-90523 data checkpoint SHA-256 mismatch')
    if resuming and not (checkpoint_path.is_file() and not checkpoint_path.is_symlink()):
        raise FileNotFoundError('Resume requires the supplied original checkpoint artifact for provenance validation')
    if (not args.initial_data_source_commit or len(args.initial_data_source_commit)!=40
            or not args.initial_data_recipe_sha256 or len(args.initial_data_recipe_sha256)!=64):
        raise ValueError('Original checkpoint source commit and recipe SHA-256 are required for envelope validation')
    checkpoint_reference={'path':str(checkpoint_path),'sha256':checkpoint_sha,
                          'bytes':checkpoint_path.stat().st_size}
    old_data_store=TorchCheckpointStore(checkpoint_path.parent,
        source_commit=args.initial_data_source_commit,recipe_sha256=args.initial_data_recipe_sha256,
        max_total_bytes=max(checkpoint_path.stat().st_size,32*2**20),
        max_checkpoint_bytes=max(checkpoint_path.stat().st_size,32*2**20),min_free_bytes=1)
    saved_data_state=(old_data_store.load(checkpoint_reference,owner='data_stream',kind='data',progress=90523)
                      if not resuming else None)
    if not resuming:
        if (saved_data_state.get('schema')!='shared-author-decoder-state-v1'
                or saved_data_state.get('next_batch_index')!=90523
                or saved_data_state.get('pool_identity_sha256')!=canonical_sha(initial_manifest['pool_order_and_identity'])
                or saved_data_state.get('protocol_sha256')!=canonical_sha(DATA_PROTOCOL)):
            raise ValueError('Original saved data state does not bind the initial manifest/protocol/cursor')
    pool_identity=initial_manifest.get('pool_order_and_identity')
    if not isinstance(pool_identity,list) or len(pool_identity)!=338:
        raise ValueError('Initial manifest must carry the original ordered 338-pool identity list')
    active_root=Path(args.native_root).resolve()
    for marker in ('prep_scene_info','Undistorted_SfM','phoenix'):
        if not (active_root/marker).is_dir():
            raise FileNotFoundError('Qualified native root is missing '+marker)
    metadata_path=Path(args.metadata_root).resolve(strict=True)
    native_metadata=active_root/'prep_scene_info'
    if native_metadata.resolve(strict=True)!=metadata_path:
        raise ValueError('Explicit metadata root differs from qualified native-root metadata link')
    metadata=json.loads(Path(args.metadata_hashes).read_text())
    if not isinstance(metadata,dict) or not metadata:
        raise ValueError('Metadata hash inventory must be a nonempty mapping')
    present={entry.name for entry in metadata_path.iterdir() if entry.is_file()}
    if present!=set(metadata):
        raise ValueError('Metadata inventory must cover exactly the original metadata directory regular files')
    for name,digest in metadata.items():
        path=metadata_path/name
        if (not isinstance(name,str) or Path(name).name!=name or path.is_symlink()
                or not isinstance(digest,str) or len(digest)!=64
                or _sha(path)!=digest):
            raise ValueError('Unsafe metadata inventory or exact file SHA-256 mismatch: '+str(name))
    commit=args.commit
    if not commit or len(commit)!=40:
        raise ValueError('Exact original source commit required')
    config_keys={'repo','source_commit','recipe_sha256','native_root','manifest','manifest_sha256',
        'metadata_hashes','checkpoint_root','start_batch_index','saved_data_state','max_host_tensor_bytes',
        'max_batch_tensor_bytes','max_host_rss_bytes','min_shared_free_bytes','max_wall_seconds',
        'generation','expected_input_sha256'}
    if resuming:
        # Existing run-owned paths are retained; no mkdir or overwrite.
        pass
    else:
        out.mkdir(parents=True)
        journal_root.mkdir(parents=True)
        model_root.mkdir()
        (journal_root/'data-state').mkdir()
    ray.init(address=args.ray_address,ignore_reinit_error=False,log_to_driver=False)
    supplier_actor=None;producer_actor=None;workers=[]
    started=time.monotonic()
    try:
        def verify(acquisition,next_manifest,digest,owned_root):
            owned_root=Path(owned_root).resolve(strict=True)
            acquisition_root=Path(acquisition['native_data_root']).resolve(strict=True)
            if acquisition_root.parent!=owned_root or acquisition_root.name!='native_data':
                raise ValueError('Acquired native root must be the exact native_data child of its owned window')
            native_data=Path(verify_acquired_files(
                acquisition,next_manifest,digest,owned_root,lambda:None)).resolve(strict=True)
            if native_data!=acquisition_root:
                raise ValueError('Verified native root differs from acquisition receipt')
            for marker in ('Undistorted_SfM','phoenix'):
                path=native_data/marker
                if path.is_symlink() or not path.is_dir():raise ValueError('Verified window marker must be a direct directory: '+marker)
            return native_data
        if resuming:
            supplier_parent=Path(args.supplier_output_root).resolve(strict=True)
            if Path(args.supplier_output_root).is_symlink() or not supplier_parent.is_dir():
                raise ValueError('Dedicated supplier output parent must be a nonsymlink directory')
            if supplier_root.parent!=supplier_parent or not supplier_root.name.startswith('hybrid-window-supply-'):
                raise ValueError('Descriptor supplier root must be the exact unique child of the declared output parent')
        else:
            supplier_root=supplier_parent/('hybrid-window-supply-'+uuid.uuid4().hex)
        if resuming:
            if not supplier_root.is_dir() or supplier_root.is_symlink():
                raise FileNotFoundError('Resume requires the exact existing supplier root')
        elif supplier_root.exists():
            raise FileExistsError('Unique supplier run directory already exists')
        if not resuming:
            supplier_root.mkdir()
        if supplier_root.resolve().parent!=supplier_parent:
            raise ValueError('Supplier output escaped its dedicated output parent')
        original.RESULTS=source_outputs
        window_module.RESULTS=source_outputs
        original.G2L=source_root
        window_module.G2L=source_root
        for name,value in getattr(args,'supplier_path_overrides',{}).items():
            if not hasattr(original,name):raise ValueError('Unknown original supplier path constant '+name)
            setattr(original,name,Path(value).resolve())
        if not all(hasattr(args,name) for name in ('supplier_full_result','supplier_full_sha256',
                'supplier_base_result','supplier_base_sha256','supplier_owned_root')):
            raise ValueError('Original supplier requires explicit full/base result artifacts and their pinned hashes')
        original.FULL_RESULT=Path(args.supplier_full_result).resolve()
        original.BASE_RESULT=Path(args.supplier_base_result).resolve()
        original.FULL_SHA=args.supplier_full_sha256
        original.BASE_SHA=args.supplier_base_sha256
        if original.FULL_RESULT.is_symlink() or not original.FULL_RESULT.is_file():raise ValueError('Supplier full result must be a regular owned artifact')
        if original.BASE_RESULT.is_symlink() or not original.BASE_RESULT.is_file():raise ValueError('Supplier base result must be a regular owned artifact')
        original.FULL_RESULT.resolve().relative_to(source_outputs)
        original.BASE_RESULT.resolve().relative_to(source_outputs)
        if supplier_root.resolve().parent!=supplier_parent:
            raise ValueError('Supplier output escaped its dedicated output parent')
        original.INTERRUPTED_SUPPLIES=()
        for module_name in ('tiny_full_content','audit_tiny_depth_complete_archive'):
            module=__import__(module_name)
            if hasattr(module,'RESULTS'):module.RESULTS=source_outputs
            if hasattr(module,'RUN'):module.RUN=source_outputs
        producer_cls=ray_hybrid_data_actor_class()
        actor_python=Path(args.actor_python).resolve()
        isolated_site=Path(args.isolated_site_packages).resolve()
        if (not actor_python.is_file() or not os.access(actor_python,os.X_OK) or actor_python.is_symlink()
                or not isolated_site.is_dir() or isolated_site.is_symlink()):
            raise ValueError('Explicit executable actor Python and isolated dependency directory required')
        actor_paths=[str(isolated_site),str(support),str(source_root),str(Path(args.adapter_root).resolve())]
        inherited_pythonpath=os.environ.get('PYTHONPATH')
        if inherited_pythonpath:
            actor_paths.extend(p for p in inherited_pythonpath.split(os.pathsep) if p)
        actor_env={'py_executable':str(actor_python),
            'env_vars':{'PYTHONPATH':os.pathsep.join(dict.fromkeys(actor_paths)),
                        'PYTHONHASHSEED':'53','CUBLAS_WORKSPACE_CONFIG':':4096:8',
                        'OMP_NUM_THREADS':'2','HYBRID_RUN_ID':args.run_id,
                        'HYBRID_MEMORY_PROFILE_EVERY':str(memory_every),
                        'HYBRID_MEMORY_PAUSE_MIB':str(memory_pause_bytes//2**20),
                        'HYBRID_MEMORY_TRIM_EVERY':str(memory_trim_every),
                        'HYBRID_FILE_CACHE_RECLAIM':os.environ.get('HYBRID_FILE_CACHE_RECLAIM','1'),
                        'HYBRID_CGROUP_RECLAIM':os.environ.get('HYBRID_CGROUP_RECLAIM','1')}}
        supplier_version=os.environ.get('HYBRID_SUPPLIER_VERSION','v2')
        if supplier_version not in ('v1','v2'):raise ValueError('HYBRID_SUPPLIER_VERSION must be v1 or v2')
        supplier_class=WindowSupplier
        supplier_args=[str(supplier_root),commit,time.time()+max(0,allocation_deadline-time.monotonic()),
            str(metadata_path),initial_manifest['pool_order_and_identity']]
        supplier_env=actor_env
        if supplier_version=='v2':
            from hybrid_persistent_supplier import persistent_supplier_class
            supplier_class=persistent_supplier_class(WindowSupplier)
            keys={'RESULTS','G2L','FULL_RESULT','FULL_SHA','BASE_RESULT','BASE_SHA',
                'INTERRUPTED_SUPPLIES','RGB_ARCHIVE','RGB_STATE','RGB_REPAIR','RGB_REPAIR_SHA','EXPANDED_CACHE'}
            keys.update(getattr(args,'supplier_path_overrides',{}))
            supplier_args.append({k:getattr(original,k) for k in keys})
            supplier_env=dict(actor_env,env_vars=dict(actor_env['env_vars'],
                PYTHONPATH=actor_env['env_vars']['PYTHONPATH']+os.pathsep+str(ROOT)))
        print(json.dumps({'status':'supplier_policy','version':supplier_version}),flush=True)
        supplier_actor=ray.remote(num_cpus=1,num_gpus=0,max_restarts=0,
            runtime_env=supplier_env)(supplier_class).options(
                name=args.run_id+'-supplier').remote(*supplier_args)
        producer_start=args.start
        producer_state=saved_data_state
        original_root=initial_native_root
        native_root=out/'native-data'
        recipe={'schema':'hybrid-native-window-ray-v1','run_id':args.run_id,
            'data_protocol':DATA_PROTOCOL,'initial_manifest_sha256':initial_sha,
            'xfeat_sha256':_sha(args.xfeat),'model':'HybridTiny/native tiny_full',
            'loss':'native RobustLosses'}
        if matrix:
            recipe.update(context_matrix_version=CONTEXT_VERSION,context_arms=arms)
        if coordinate:
            recipe.update(matching_mode=VERSION,coordinate_policy=coordinate_policy,
                initialization=init_rows,model='HybridTiny/coordinate-read+coarse+fine',
                loss='author RobustLosses raw stride8 gm_flow plus native scale8/4 refinements')
        if microbatch is None:
            if resuming:
                matches=[n for n in (1,2,4,8)
                    if canonical_sha(recipe if n==1 else dict(recipe,pair_microbatch=n))==persisted['recipe_sha256']]
                if len(matches)!=1:
                    raise ValueError('Cannot infer immutable microbatch from saved recipe')
                microbatch=matches[0]
            else:
                microbatch=1 if matrix else 2
        if microbatch!=1: recipe['pair_microbatch']=microbatch
        recipe_sha=canonical_sha(recipe)
        if resuming and recipe_sha!=persisted['recipe_sha256']:
            raise ValueError('Resume microbatch/recipe differs from saved run')
        from hybrid_resume_descriptor import make_descriptor,persist_descriptor,validate_descriptor
        descriptor_body={'schema':'hybrid-run-descriptor-v1','run_id':args.run_id,
            'recipe_sha256':recipe_sha,'optimizer_updates_target':args.optimizer_updates,
            'data_cursor_ceiling':cursor_cap,'model_cursor_origin':args.start,
            'initial_manifest_sha256':initial_sha,'initial_acquisition_sha256':args.initial_acquisition_sha256,
            'initial_data_checkpoint_sha256':checkpoint_sha,'pool_identity_sha256':canonical_sha(pool_identity),
            'protocol_sha256':canonical_sha(DATA_PROTOCOL),'source_commit':commit,
            'source_snapshot':str(source_snapshot),'native_root':str(active_root),
            'metadata_root':str(metadata_path),'metadata_inventory_sha256':_sha(args.metadata_hashes),
            'xfeat_sha256':_sha(args.xfeat),'supplier_input_root':str(source_outputs),
            'supplier_root':str(supplier_root),'window_updates':persisted['window_updates'] if resuming else args.window_updates}
        run_descriptor=make_descriptor(descriptor_body)
        descriptor_path=journal_root/'run-descriptor.json'
        if resuming:
            run_descriptor=validate_descriptor(descriptor_path,expected=descriptor_body,
                source_root=source_snapshot,runtime_file=args.xfeat,
                initial_manifest=args.initial_manifest,initial_acquisition=args.initial_acquisition,
                initial_checkpoint=checkpoint_path,supplier_input_root=source_outputs,
                supplier_output_parent=supplier_parent)
            if Path(run_descriptor['supplier_root'])!=supplier_root:
                raise ValueError('Resume must reuse the exact descriptor-bound supplier root')
        else:
            persist_descriptor(descriptor_path,run_descriptor)
        protocol_sha=canonical_sha(DATA_PROTOCOL)
        pool_sha=canonical_sha(initial_manifest['pool_order_and_identity'])
        data_root=journal_root/'data-state'
        data_store=TorchCheckpointStore(data_root,source_commit=commit,recipe_sha256=recipe_sha,
            max_total_bytes=long_policy.data_store_bytes,max_checkpoint_bytes=DATA_CHECKPOINT_BYTES,
            min_free_bytes=SHARED_RESERVE_BYTES)
        # Fail before replay if even one new immutable endpoint cannot fit.
        # No files are deleted to make a failing reservation pass.
        data_store._budget(DATA_CHECKPOINT_BYTES)
        print(json.dumps({'status':'hybrid_full_target_policy',
            'optimizer_target':args.optimizer_updates,'data_store_bytes':long_policy.data_store_bytes,
            'data_checkpoint_max_bytes':DATA_CHECKPOINT_BYTES,
            'shared_reserve_bytes':SHARED_RESERVE_BYTES,
            'run_wall_seconds':long_policy.wall_seconds,
            'checkpoint_reserve_seconds':CHECKPOINT_RESERVE_SECONDS,
            'rpc_timeout_seconds':long_policy.rpc_timeout_seconds}),flush=True)
        def data_loader(reference,progress):
            return data_store.load(reference,owner='data_stream',kind='data',progress=progress)
        journal=TrainingWindowJournal(journal_root,recipe_sha,protocol_sha256=protocol_sha,
            pool_sha256=pool_sha,data_loader=data_loader,
            cell_specs=cell_specs)
        initial_supply={'root':str(initial_acquisition_path.parent),
            'manifest_path':str(initial_manifest_path),'manifest_sha256':initial_sha,
            'acquisition_path':str(initial_acquisition_path),
            'acquisition_sha256':args.initial_acquisition_sha256,'start_update':args.start}
        active_supply=initial_supply
        active_manifest=initial_manifest
        active_sha=initial_sha
        model_updates_at_start=0
        if resuming:
            settled=journal.load()
            if settled['run_descriptor']!=dict(run_descriptor):
                raise ValueError('Validated journal descriptor mismatch')
            producer_start=settled['next_batch_index']
            producer_state=journal.committed_data_state()
            # The cell can be ahead of the common cursor during an active transaction.
            model_updates_at_start=producer_start-args.start
            active=settled['active_window']
            if active is not None and active.get('supply') is not None:
                active_supply=dict(active['supply'],start_update=producer_start)
            elif producer_start!=args.start:
                if active is None:
                    _committed_boundary(settled,dict(run_descriptor),start=args.start,
                        cursor_cap=cursor_cap,target=args.optimizer_updates)
                from hybrid_window_orchestrator import RayWindowSupplierProxy
                active_supply=RayWindowSupplierProxy(supplier_actor,ray,timeout=long_policy.rpc_timeout_seconds,
                    supplier_root=supplier_root,deadline=allocation_deadline,
                    retry_incomplete=os.environ.get('HYBRID_RETRY_INCOMPLETE_SUPPLY')=='1').acquire(producer_start,
                        min(args.window_updates,cursor_cap-producer_start))
            if active_supply is not initial_supply:
                active_sha=active_supply['manifest_sha256']
                active_manifest=_json(active_supply['manifest_path'],active_sha)
                acquired=_json(active_supply['acquisition_path'],active_supply['acquisition_sha256'])
                owned=Path(active_supply['root']).resolve(strict=True)
                if owned==initial_root:
                    if (producer_start!=args.start or active_sha!=initial_sha
                            or active_supply['acquisition_sha256']!=args.initial_acquisition_sha256):
                        raise ValueError('Resume initial supply differs from pinned origin')
                elif owned.parent!=supplier_root or owned.name!=f'window-{producer_start:06d}':
                    raise ValueError('Resume supply escaped exact run-owned range')
                original_root=verify(acquired,active_manifest,active_sha,owned)
            if active_manifest['start_update']!=producer_start:
                raise ValueError('Resume manifest must begin at the committed data cursor')
            if active is not None and active['identity']['window_sha256']!=active_sha:
                raise ValueError('Resume cannot substitute the active manifest')
        # Only this run's marker symlinks may be reset, never the source cache.
        if not resuming:
            native_root.mkdir()
            (native_root/'prep_scene_info').symlink_to(metadata_path,target_is_directory=True)
        elif native_root.is_symlink() or not native_root.is_dir() or (native_root/'prep_scene_info').resolve(strict=True)!=metadata_path:
            raise ValueError('Existing run-owned native root/metadata differs')
        for marker in ('Undistorted_SfM','phoenix'):
            link=native_root/marker
            if resuming:
                if link.exists() and not link.is_symlink():
                    raise ValueError('Resume marker must remain a run-owned symlink')
                # A crash between unlink/symlink in the original switch is
                # recoverable. Atomically replace only the run-owned link.
                staging=native_root/('.'+marker+'-'+uuid.uuid4().hex)
                staging.symlink_to((original_root/marker).resolve(strict=True),target_is_directory=True)
                os.replace(staging,link)
            else:
                link.symlink_to((original_root/marker).resolve(strict=True),target_is_directory=True)
        support_snapshot=source_snapshot
        if source_snapshot.is_symlink() or not (source_snapshot/'objects.git').is_dir():
            raise ValueError('Source snapshot must be an owned snapshot containing objects.git and scripts/')
        verify_owned_modules(source_snapshot,commit,(
            'shared_window_data_worker.py','shared_window_native_data.py','shared_window_cache.py',
            'shared_window_rng.py','shared_window_source.py','tiny_staged_manifest.py','shared_window_telemetry.py'))
        producer_config=dict(repo=str(support_snapshot),source_commit=commit,
            recipe_sha256=recipe_sha,native_root=str(native_root),manifest=active_manifest,
            manifest_sha256=active_sha,metadata_hashes=metadata,
            checkpoint_root=str(data_root),start_batch_index=producer_start,
            saved_data_state=producer_state,
            max_host_tensor_bytes=512*2**20,max_batch_tensor_bytes=256*2**20,
            max_host_rss_bytes=4*2**30,min_shared_free_bytes=5*2**30,
            max_wall_seconds=long_policy.wall_seconds,generation='hybrid-'+uuid.uuid4().hex,expected_input_sha256={})
        if set(producer_config)!=config_keys:
            raise ValueError('Original NativeDataWorker configuration contract changed')
        from hybrid_parallel_decode import settings as decode_settings,optimization_settings
        decode_workers=decode_settings()
        decode_optimizations=optimization_settings()
        producer_cpus=int(os.environ.get('HYBRID_DECODE_CPUS','2'))
        if producer_cpus not in (2,4):raise ValueError('HYBRID_DECODE_CPUS must be 2 or 4')
        colocate=os.environ.get('HYBRID_DATA_COLOCATE','0')
        if colocate not in ('0','1'):raise ValueError('HYBRID_DATA_COLOCATE must be 0 or 1')
        producer_env=actor_env
        producer_options={'num_cpus':producer_cpus}
        # Preserve the previous actor BLAS/OMP environment for the serial
        # parity reference; the parallel worker initializer limits Torch threads.
        if colocate=='1':
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
            producer_options['scheduling_strategy']=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),soft=True)
        producer_actor=producer_cls.options(runtime_env=producer_env,
            name=args.run_id+'-producer',**producer_options).remote(producer_config,
            data_store_bytes=long_policy.data_store_bytes,run_wall_seconds=long_policy.wall_seconds,
            decode_workers=decode_workers,fast_shake=decode_optimizations['HYBRID_FAST_SHAKE'],
            owned_batch_view=decode_optimizations['HYBRID_OWNED_BATCH_VIEW'])
        print(json.dumps({'status':'decode_pipeline_policy','decode_workers':decode_workers,
            'producer_reserved_cpus':producer_cpus,'optimizations':decode_optimizations,'colocate_requested':colocate=='1',
            'trainer_node_id':ray.get_runtime_context().get_node_id()}),flush=True)
        producer=RayDataProxy(producer_actor,deadline=allocation_deadline)
        if resuming:
            initial_data_ref_for_journal=None
            saved_data_state=None
        else:
            initial_data_ref=producer._call('save_data','initial')
            initial_data=data_store.load(initial_data_ref,owner='data_stream',kind='data',progress=args.start)
            if initial_data.get('next_batch_index')!=args.start:
                raise ValueError('Initial producer data checkpoint cursor differs from requested start')
            initial_data_ref_for_journal=initial_data_ref

        # Build the production Hybrid model from the same native Tiny factory and
        # XFeat weights used by the native path; checkpoint storage is separate.
        def build_runtime(cell):
            if matrix:
                # Identical Tiny/XFeat initialization in each new arm. RNG
                # is isolated per cell when the joint worker consumes batches.
                import random
                import numpy as np
                random.seed(53); np.random.seed(53); torch.manual_seed(53)
            backbone=XFeatModel()
            backbone.load_state_dict(torch.load(args.xfeat,map_location='cpu',weights_only=True),strict=True)
            tiny=native_rung_class(training_model_class(Path(args.adapter_root)/'vendor/author/train_tiny_roma_v1_outdoor.py'))(backbone,'tiny_full','unfrozen')
            tiny.exact_softmax=True
            model=HybridTiny(tiny,make_context(base_arm(cell) if coordinate else cell))
            if coordinate and not coordinate_full:initialize(model,init_rows[cell])
            model=model.to(args.device)
            objective=RobustLosses(ce_weight=.01,local_dist={4:4},depth_interpolation_mode='bilinear',
                alpha={4:.15,8:.15},c=1e-4,epe_mask_prob_th=.001)
            cell_recipe=dict(recipe,context_cell=cell) if matrix else recipe
            runtime=HybridNativeRuntime(model,objective,run_id=recipe['run_id'],recipe=cell_recipe,
                **({'lr_tiny':coordinate_policy['lr_tiny'],'lr_context':coordinate_policy['lr_context']} if coordinate else {}))
            return runtime
        runtimes={cell:build_runtime(cell) for cell in arms}
        from hybrid_native_runtime import capture_rng,restore_rng
        initial_rng=capture_rng()
        # Keep the existing single-cell worker implementation below untouched.
        if not matrix:
            model=runtimes['hybrid_native'].model
            objective=runtimes['hybrid_native'].objective
        initial_updates=initial_manifest.get('prepared_updates')
        if (initial_manifest.get('start_update')!=args.start
                or type(initial_updates) is not int or initial_updates!=8):
            raise ValueError('Fresh Hybrid run requires the exact eight-update initial producer bundle at the requested start cursor')
        if args.start+initial_updates>cursor_cap:
            raise ValueError('Initial original manifest exceeds the configured data-cursor ceiling')
        if not resuming:
            plan=producer.plan(initial_updates)
            if len(plan.get('batches',()))!=initial_updates:
                raise ValueError('Original producer plan does not cover the complete initial manifest')
            first_batch=plan['batches'][0]
            identity={'source_manifest_sha256':initial_sha,'data_files_sha256':{},
                'augmentation_sha256':first_batch['augmentation_sha256'],
                'window_sha256':initial_sha,'window_end':initial_manifest['start_update']+initial_updates}
            refs={}
            for cell,runtime in runtimes.items():
                if matrix: restore_rng(initial_rng)
                runtime.next_batch=args.start
                runtime.controller_initial_state(identity)
                initial_path=model_root/(f'{cell}-initial.pt' if matrix else 'hybrid-initial.pt')
                runtime.controller_checkpoint(initial_path)
                refs[cell]={'path':str(initial_path),'sha256':_sha(initial_path),'bytes':initial_path.stat().st_size}
            journal.initialize(refs,initial_data_ref_for_journal,start_batch_index=args.start)
            journal.bind_run_descriptor(dict(run_descriptor))
        else:
            # Validate the durable model/optimizer/RNG before starting training.
            snapshot=journal.load()
            for cell,runtime in runtimes.items():
                row=snapshot['cells'][cell]
                journal.checkpoint(row['checkpoint'])
                state=load_checkpoint(row['checkpoint']['path'])
                runtime.restore_controller_state(state,data_identity=state['data_identity'])
                if runtime.updates!=row['updates'] or runtime.next_batch!=args.start+row['updates']:
                    raise ValueError('Resume model checkpoint progress differs from journal')
                del state

        class HybridWorker:
            gpu_reservation=1
            def __init__(self):self.runtime=None;self.pending_identity=None
            def bind_window(self,identity):
                self.pending_identity=identity
            def restore(self,states):
                if not states:
                    self.runtime=None; self.pending_identity=None
                    return []
                if set(states)!={'hybrid_native'}:raise ValueError('Hybrid worker owns exactly one cell')
                row=states['hybrid_native'];journal.checkpoint(row['checkpoint'])
                state=load_checkpoint(row['checkpoint']['path'])
                fresh=HybridNativeRuntime(model,objective,run_id=recipe['run_id'],recipe=recipe)
                fresh.restore_controller_state(state,data_identity=state['data_identity'])
                if self.pending_identity is None:
                    raise ValueError('Controller did not bind the active window before restore')
                fresh.controller_bind_window(self.pending_identity)
                self.pending_identity=None
                self.runtime=fresh
                return ['hybrid_native']
            def consume(self,identity,batch,cells):
                if not cells: return {}
                if cells!=['hybrid_native'] or self.runtime is None:raise ValueError('Hybrid cell worker not restored')
                tick=time.monotonic()
                row=self.runtime.controller_consume(identity,batch)
                if torch.device(args.device).type=='cuda':torch.cuda.synchronize(args.device)
                row['cell_step_wall_seconds']=time.monotonic()-tick
                row['cell_wall_seconds']=row['cell_step_wall_seconds']
                return {'hybrid_native':row}
            def checkpoints(self,cells):
                if not cells: return {}
                if cells!=['hybrid_native'] or self.runtime is None:raise ValueError('Hybrid checkpoint ownership mismatch')
                index=self.runtime.controller_next_batch()
                path=model_root/f'hybrid-{index}-{time.time_ns()}.pt'
                if shutil.disk_usage(model_root).free<SHARED_RESERVE_BYTES+128*2**20:
                    raise MemoryError('Hybrid model checkpoint shared reserve reached')
                refpath=self.runtime.controller_checkpoint(path)
                return {'hybrid_native':{'path':str(refpath),'sha256':_sha(refpath),'bytes':refpath.stat().st_size}}
        print(json.dumps({'status':'lg_style_window_policy','resume':resuming,
            'active_manifest_batches':active_manifest['prepared_updates'],
            'future_window_batches':args.window_updates,'effective_batch':8,
            'immutable_descriptor_window_batches':run_descriptor['window_updates']}),flush=True)
        worker=ContextMatrixWorker(runtimes,journal,model_root,_sha,args.device) if matrix else HybridWorker()
        groups=[arms]
        worker_proxies=[worker]
        print(json.dumps({'status':'context_matrix_ready','cells':arms,
            'context_matrix_version':CONTEXT_VERSION if matrix else None,
            'parameters':{cell:sum(p.numel() for p in runtime.model.context.parameters())
                for cell,runtime in runtimes.items()},
            'effective_batch':8,'microbatch':microbatch,
            'shared_input':True,'one_gpu_serial_cells':True,
            'gpu_prefetch_enabled':getattr(worker,'gpu_prefetch_enabled',False),
            'gpu_stage_max_bytes':getattr(worker,'gpu_stage_max_bytes',None)}),flush=True)

        initial_root=initial_manifest_path.parent.resolve(strict=True)
        def load_supplier_artifact(path,digest):
            candidate=Path(path)
            if candidate.is_symlink():raise ValueError('Supplier manifest/acquisition cannot be symlinks')
            artifact=candidate.resolve(strict=True)
            if artifact.is_relative_to(supplier_root):
                owned=supplier_root
            elif artifact.is_relative_to(initial_root):
                owned=source_outputs
            else:
                raise ValueError('Supplier manifest/acquisition is outside the initial window and this run output')
            return load_pinned_json(artifact,digest,owned)
        manifest_loader=load_supplier_artifact
        acquisition_loader=load_supplier_artifact
        def verify_owned(acquisition,next_manifest,digest,owned_window_root):
            return verify(acquisition,next_manifest,digest,owned_window_root)

        last_step_finished=[None]
        class LoggedTraining(SharedTrainingController):
            def after_batch(self,row):
                # A log is diagnostic, not a durable commit. Resume may replay
                # an uncommitted row; identify it by invocation and batch index.
                now=time.monotonic()
                row=dict(row,invocation=invocation)
                row['optimizer_step']=row['batch_index']-args.start+1
                row['step_interval_seconds']=None if last_step_finished[0] is None else now-last_step_finished[0]
                last_step_finished[0]=now
                row['durable_commit']=False
                row['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
                row['cuda_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
                with (out/'training.jsonl').open('a',encoding='utf-8') as handle:
                    handle.write(json.dumps(row,allow_nan=False)+'\n')
                cells={cell:{'loss':v['loss'],
                    'step_seconds':v.get('cell_step_wall_seconds'),
                    'wall_seconds':v.get('cell_wall_seconds'),
                    'optimizer_updates':v['optimizer_updates']}
                    for group in row['workers'] for cell,v in group.items()}
                stage=next((v for group in row['workers'] for v in group.values()
                    if 'shared_h2d_wall_seconds' in v),{})
                transfer_fields=('gpu_prefetch_enabled','shared_h2d_wall_seconds',
                    'shared_h2d_cuda_seconds','shared_h2d_exposed_wait_seconds',
                    'shared_h2d_prefetch_lead_seconds','shared_h2d_bytes','h2d_ready_before_consume',
                    'shared_h2d_reused_pinned_bytes')
                transfer={k:stage.get(k) for k in transfer_fields}
                print(json.dumps({'status':'training_step',
                    'invocation':invocation,'step':row['optimizer_step'],
                    'batch_index':row['batch_index'],
                    'step_wall_seconds':row['batch_step_wall_seconds'],
                    'step_interval_seconds':row['step_interval_seconds'],
                    'data_wait_seconds':row['pipeline_cpu_wall_seconds']['data_wait'],
                    'journal_binding_seconds':row['pipeline_cpu_wall_seconds']['input_binding'],
                    'workers_wait_seconds':row['pipeline_cpu_wall_seconds']['workers_wait'],
                    'receipt_and_ack_seconds':row['pipeline_cpu_wall_seconds']['receipt_and_ack'],
                    'async_ack_enabled':row['pipeline_cpu_wall_seconds'].get('async_ack_enabled',False),
                    'prior_ack_rpc_seconds':row['pipeline_cpu_wall_seconds'].get('prior_ack_rpc_seconds'),
                    **transfer,
                    'cells':cells,'replay_without_model_updates':not cells,
                    'cuda_peak_allocated_bytes':row['cuda_peak_allocated_bytes'],
                    'cuda_peak_reserved_bytes':row['cuda_peak_reserved_bytes'],
                    'durable_commit':False},allow_nan=False),flush=True)
        invocation=uuid.uuid4().hex

        # Protect every generation existing at launch, including the partial
        # active model checkpoint from issue #2. Only this invocation's newly
        # jointly committed generations participate in LG-style rolling retention.
        preexisting={str(q) for root in (model_root,data_root) for q in root.iterdir()}
        recent={cell:[] for cell in arms}
        recent['data_stream']=[]
        committed_window_count=[0]
        def on_commit(result):
            state=journal.load()
            if state.get('active_window') is not None:
                raise ValueError('Cannot reclaim checkpoints during an active transaction')
            protected={Path(row['checkpoint']['path']) for row in state['cells'].values()}
            protected.add(Path(state['data_checkpoint']['path']))
            protected.add(model_root/'hybrid-initial.pt')
            removed=[]
            u=state['next_batch_index']-args.start
            milestones=(1000,5000,10024,20008,50024,75016,100000) if coordinate_full else (520,1000,2024,5000,10000)
            if coordinate and u in milestones:
                receipt=out/'coordinate-milestones.jsonl'
                with receipt.open('a',encoding='utf-8') as handle:
                    for cell,row in state['cells'].items():
                        reference=row['checkpoint']
                        handle.write(json.dumps({'cell':cell,'updates':u,'checkpoint':reference},allow_nan=False)+'\n')
                        preexisting.add(reference['path'])
            if os.environ.get('HYBRID_PRUNE_CHECKPOINTS','1')=='1':
                entries=[(cell,model_root,row['checkpoint']) for cell,row in state['cells'].items()]
                entries.append(('data_stream',data_root,state['data_checkpoint']))
                for cell,root,reference in entries:
                    q=Path(reference['path'])
                    if q.parent!=root or q.is_symlink() or not q.is_file():
                        raise ValueError('Unexpected committed checkpoint retention path')
                    if str(q) not in preexisting and q not in recent[cell]:
                        recent[cell].append(q)
                    while len(recent[cell])>2:
                        old=recent[cell][0]
                        if old in protected or str(old) in preexisting or old.parent!=root or old.is_symlink():
                            raise ValueError('Refusing to reclaim protected checkpoint')
                        old.unlink(missing_ok=True)
                        recent[cell].pop(0)
                        removed.append(str(old))
            rows=result.get('actual_batch_receipts',[])
            summary={k:v for k,v in result.items() if k!='actual_batch_receipts'}
            summary['invocation']=invocation
            summary['reclaimed_checkpoint_paths']=removed
            summary['batches']=len(rows)
            summary['window_seconds_per_update']=result['window_wall_seconds']/len(rows)
            summary['committed_optimizer_updates']=state['next_batch_index']-args.start
            summary['cell_step_timing']={}
            for cell in arms:
                samples=[v['cell_step_wall_seconds'] for row in rows
                    for group in row['workers'] for name,v in group.items()
                    if name==cell and 'cell_step_wall_seconds' in v]
                summary['cell_step_timing'][cell]={'computed_updates':len(samples),
                    'total_seconds':sum(samples),
                    'mean_seconds':sum(samples)/len(samples) if samples else None}
            stages=[next((v for group in row['workers'] for v in group.values()
                if 'shared_h2d_wall_seconds' in v),{}) for row in rows]
            summary['h2d_timing']={}
            for key in ('shared_h2d_wall_seconds','shared_h2d_cuda_seconds',
                        'shared_h2d_exposed_wait_seconds','shared_h2d_prefetch_lead_seconds'):
                values=[v[key] for v in stages if v.get(key) is not None]
                summary['h2d_timing'][key]={'count':len(values),'total':sum(values),
                    'mean':sum(values)/len(values) if values else None}
            summary['h2d_timing']['ready_before_consume_count']=sum(v.get('h2d_ready_before_consume') is True for v in stages)
            summary['data_wait_seconds']=sum(r['pipeline_cpu_wall_seconds']['data_wait'] for r in rows)
            summary['worker_wait_seconds']=sum(r['pipeline_cpu_wall_seconds']['workers_wait'] for r in rows)
            summary['journal_input_binding_seconds']=sum(r['pipeline_cpu_wall_seconds']['input_binding'] for r in rows)
            summary['receipt_and_ack_seconds']=sum(r['pipeline_cpu_wall_seconds']['receipt_and_ack'] for r in rows)
            summary['h2d_timing']['reused_pinned_bytes']=sum(v.get('shared_h2d_reused_pinned_bytes') or 0 for v in stages)
            committed_window_count[0]+=1
            number=committed_window_count[0]
            before=cgroup_snapshot()
            cache_reclaim={'status':'disabled'}
            if file_cache_enabled():
                # Journal is already committed and all producer leases returned.
                # Hint only the completed window and current durable checkpoints.
                producer_cache=ray.get(producer_actor.release_consumed_file_cache.remote(
                    state['next_batch_index']),timeout=max(1,min(120,allocation_deadline-time.monotonic())))
                checkpoint_cache=advise_cold_files([Path(row['checkpoint']['path']) for row in state['cells'].values()]
                    +[Path(state['data_checkpoint']['path'])])
                cache_reclaim=dict(producer=producer_cache,checkpoints=checkpoint_cache,
                    cgroup=maybe_reclaim_file_cache(cgroup_snapshot()))
            pressure=should_pause(cgroup_snapshot(),memory_pause_bytes)
            trimmed=trim_process_heap() if pressure or (memory_trim_every and number%memory_trim_every==0) else None
            after=cgroup_snapshot()
            memory_pause[0]=should_pause(after,memory_pause_bytes)
            # Record local process/cgroup memory without assuming RSS totals or
            # Ray logical resources equal actual physical consumption.
            pinned=getattr(worker,'prefetch',None)
            memory_row=dict(status='committed_window_memory',invocation=invocation,
                next_batch_index=state['next_batch_index'],committed_optimizer_updates=u,
                cgroup_before=before,cgroup_after=after,trainer=process_snapshot(),
                heap_trim=trimmed,file_cache_reclaim=cache_reclaim,pause_requested=memory_pause[0],pause_headroom_bytes=memory_pause_bytes,
                journal_caches=journal.memory_cache_profile(),
                manifest_entries=result.get('retained_window_manifest_count'),
                pinned_free_cache_bytes=getattr(pinned,'_free_bytes',None))
            if pressure or number%memory_every==0 or number==1:
                memory_row['process_inventory']=process_inventory()
                host_stats=getattr(torch.cuda.memory,'host_memory_stats',None)
                if callable(host_stats):
                    try:memory_row['torch_pinned_allocator_stats']=host_stats()
                    except Exception:pass
            actor_memory=result.get('decode_pipeline_profile',{}).get('actor',{}).get('memory_profile')
            if actor_memory is not None:memory_row['producer']=actor_memory
            if result.get('supplier_memory_profile') is not None:
                memory_row['supplier']=result['supplier_memory_profile']
            with (out/'memory.jsonl').open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(memory_row,allow_nan=False)+'\n')
            print(json.dumps(memory_row,allow_nan=False),flush=True)
            with (out/'windows.jsonl').open('a',encoding='utf-8') as handle:
                handle.write(json.dumps(summary,allow_nan=False)+'\n')
            print(json.dumps(summary,allow_nan=False),flush=True)
            # Full summaries are durable in windows.jsonl; the caller needs
            # only len(outcomes). Keep compact per-window cursor receipts in RAM.
            return {'next_batch_index':summary['next_batch_index']}

        # Instantiate the original NativeDataWorker for the active manifest. Its
        # actor's switch_window method updates only the run's native marker links.
        # Existing active manifest was qualified by caller; the original supplier
        # acquires each subsequent manifest/data bundle.
        outcomes=run_original_ray_windows(supplier_actor=supplier_actor,
            producer_actor=producer_actor,ray=ray,journal=journal,
            worker_proxies=worker_proxies,groups=groups,manifest_loader=manifest_loader,
            acquisition_loader=acquisition_loader,verify_acquired=verify_owned,
            start=args.start,window_updates=args.window_updates,
            windows=None if args.windows==0 else args.windows,
            total_updates=args.optimizer_updates,
            initial_manifest_sha=active_sha,timeout=long_policy.rpc_timeout_seconds,
            allocation_deadline=allocation_deadline,stop_admission=stop_admission,
            initial_native_root=str(original_root),data_store=data_store,
            initial_window_updates=active_manifest['prepared_updates'],
            initial_supply=active_supply,initial_cursor=producer_start,
            original_initial_supply_root=initial_root,
            supplier_run_root=supplier_root,
            initial_owned_root=source_outputs,
            prefetch_batches=1,prefetch_windows=True,controller_class=LoggedTraining,
            window_commit_callback=on_commit,
            retry_incomplete_supply=resuming and os.environ.get('HYBRID_RETRY_INCOMPLETE_SUPPLY')=='1',
            expected_total_updates=args.optimizer_updates)
        final_state=journal.load()
        if final_state['next_batch_index']<cursor_cap and (args.windows>0 or stop_admission()):
            active=final_state.get('active_window') is not None
            print(json.dumps({'status':'paused_with_active_window' if active else 'paused_at_committed_boundary',
                'reason':'memory_headroom' if memory_pause[0] else ('allocation_time_budget' if stop_admission() else 'window_cap'),
                'next_batch_index':final_state['next_batch_index'],
                'committed_optimizer_updates':final_state['next_batch_index']-args.start,
                'target_optimizer_updates':args.optimizer_updates,
                'journal':str(journal.path),'windows':len(outcomes)}),flush=True)
        else:
            _finalize_production_run(journal=journal,args=args,descriptor=run_descriptor,
                outcomes=outcomes,initial_updates=initial_updates,recipe=recipe,
                source_root=source_root,supplier_root=supplier_root,started=started,
                model_initial_updates=model_updates_at_start)
    finally:
        for actor in workers+[producer_actor,supplier_actor]:
            if actor is not None:
                try:ray.kill(actor,no_restart=True)
                except Exception:pass
        ray.shutdown()
