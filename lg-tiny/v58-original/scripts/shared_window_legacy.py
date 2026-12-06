"""Explicit native100 state bridge, never an implicit fresh initialization.

The data protocol is split from model RNG in the new matrix. A real replay must
match ALL100 augmented input hashes plus the consumed Python/NumPy data stream
before importing the saved model/AdamW/scheduler/scaler/model RNG unchanged.
Other14 trainable cells still require actual catch-up; no fake progress is set.
"""
import copy

from shared_window_rng import rng_digest
from tiny_native_resume_qualification import compare_resume_states,immutable_native_recipe


LEGACY_SOURCE='a48900956ed392f620db3345dec61a2f86db3da0'
LEGACY_SHA='0ccf736069d7c779ef13f02546fdfcc64b903abbf9afc94c2bb34532670eb4b8'
LEGACY_RECIPE=dict(architecture='official training-script XFeatModel complete Tiny',
    freeze_xfeat=False,initialization='official XFeat; fresh coarse/fine heads',seed=53,batch_size=8,
    input_hw=[768,1024],full_optimizer_update_target=250000,loss='official RobustLosses',
    original_pair_exposure_target=2000000,
    numeric_mode='fixed cuDNN deterministic kernels and cuBLAS4096; native grid_sample unchanged',
    sampler='official two pools; alpha=.75; 25000-entry block without replacement',
    optimizer='AdamW lr1e-4 wd.01',clip_norm=.01,
    augmentation='official translation32 + joint horizontal flip; no ImageNet normalization',
    engineering_deviations=['num_workers=0 (official8)','bounded resumable segments, not monolithic250000',
        'local pinned XFeat load instead of mutable torch.hub download',
        'exact author model definitions loaded without unavailable optional CLI benchmark imports',
        'one checkpoint per segment; official pose benchmark still separately required',
        'dedicated saved sampler generator53 matches staged metadata ordering',
        'read-only SHA-bound official metadata cache reuse; no fresh model weights reused'],
    autocast=False,official_grad_scaler=True)


def validate_legacy100(checkpoint,origin_sha):
    from ray_cv_official_tiny import ROMA_PIN,XFEAT_PIN,ARCHIVE_SHA,XFEAT_SHA
    required={'schema','identity','recipe','model','optimizer','scheduler','scaler','rng','sampler',
              'completed_updates','pair_exposures','source_commit','sampling_mode',
              'sampler_generator_state','pool_identity','metadata_hashes','metadata_path'}
    if (not isinstance(checkpoint,dict) or not required<=set(checkpoint)
            or origin_sha!=LEGACY_SHA or checkpoint['source_commit']!=LEGACY_SOURCE
            or checkpoint['schema']!='official-tiny-native-segment-v1'
            or checkpoint['completed_updates']!=100 or checkpoint['pair_exposures']!=800
            or checkpoint['sampling_mode']!='dedicated_generator53'
            or checkpoint['sampler_generator_state'] is None
            or checkpoint['identity']!=dict(roma=ROMA_PIN,xfeat=XFEAT_PIN,archive=ARCHIVE_SHA,
                initial_xfeat=XFEAT_SHA,torch_version='2.8.0+cu128')
            or immutable_native_recipe(checkpoint['recipe'])!=LEGACY_RECIPE):
        raise ValueError('Legacy100 exact source/recipe/progress/state identity required')
    if checkpoint['sampler'].get('cursor')!=800 or len(checkpoint['sampler'].get('indices',[]))!=25000:
        raise ValueError('Legacy sampler block/cursor changed')
    if set(checkpoint['rng'])!={'python','numpy','torch_cpu','torch_cuda'}:
        raise ValueError('Legacy complete model/data RNG missing')


def qualify_data_bridge(expected_inputs,actual_inputs,legacy_rng,data_endpoint):
    if (len(expected_inputs)!=100 or actual_inputs!=expected_inputs
            or any(not isinstance(x,str) or len(x)!=64 for x in expected_inputs)
            or data_endpoint.get('next_batch_index')!=100):
        raise ValueError('All100 real augmented input hashes must match legacy native100')
    # Pinned author getitem consumes NumPy for shake/flip; no random Torch
    # augmentations are enabled. DataLoader Torch base-seed draws are separated
    # explicitly, not claimed byte-identical to the producer's unused CPU RNG.
    used=('python','numpy')
    first={k:legacy_rng[k] for k in used}; second={k:data_endpoint['rng'][k] for k in used}
    if rng_digest(first)!=rng_digest(second):
        raise ValueError('Consumed legacy augmentation RNG did not continue exactly')
    return dict(schema='qualified-native100-data-bridge-v1',native_augmented_batches=100,
        batch_sequence_sha256=rng_digest(actual_inputs),data_endpoint_sha256=rng_digest(data_endpoint),
        consumed_data_rng_sha256=rng_digest(first),exact_consumed_streams=list(used),
        torch_cpu_protocol='producer-isolated; legacy loader base-seed draws not replayed',
        new_optimizer_updates=0,native_training_qualified=False)


def migrate_native100(runtime,checkpoint,origin_sha,bridge,actual_data_endpoint):
    validate_legacy100(checkpoint,origin_sha)
    if (runtime.cell_id!='tiny_full__unfrozen' or runtime.updates!=0 or runtime.failed
            or bridge.get('schema')!='qualified-native100-data-bridge-v1'
            or bridge.get('native_augmented_batches')!=100
            or bridge.get('data_endpoint_sha256')!=rng_digest(actual_data_endpoint)
            or bridge.get('consumed_data_rng_sha256')!=rng_digest(
                {k:checkpoint['rng'][k] for k in ('python','numpy')})):
        raise ValueError('Explicit real100 data bridge and fresh target full/unfrozen runtime required')
    payload=runtime.state_dict()
    for key in ('model','optimizer','scheduler','scaler','rng'):
        payload[key]=copy.deepcopy(checkpoint[key])
    payload.update(updates=100,pair_exposures=800)
    try:
        runtime.load_state_dict(payload)
        restored=runtime.state_dict()
        # Compare all legacy state keys at ZERO tolerance; recipe/provenance
        # bridge is explicit, with no scientific state hidden in a scalar loss.
        shadow=dict(checkpoint)
        for key in ('model','optimizer','scheduler','scaler','rng'): shadow[key]=restored[key]
        shadow.update(completed_updates=restored['updates'],pair_exposures=restored['pair_exposures'])
        audit=compare_resume_states(checkpoint,shadow,rtol=0,atol=0)
    except Exception:
        runtime.failed=True
        raise
    return dict(status='restored_native100_state_exactly',origin_checkpoint_sha256=origin_sha,
        restore_audit=audit,model_updates_imported=100,new_optimizer_updates=0,
        other_cell_progress_changed=False,data_protocol_bridge=copy.deepcopy(bridge))
