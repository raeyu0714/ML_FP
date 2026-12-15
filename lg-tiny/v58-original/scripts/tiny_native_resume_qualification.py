"""Actual native3-vs1+2 CUDA resume qualification, never full reproduction.

Execution is called only behind the trainer's completed staged-data/geometry
gates. Offline NumPy fixtures qualify comparison logic, not real CUDA state.
"""
import copy
from collections.abc import Mapping
import hashlib
import math
from pathlib import Path

STATE_KEYS = ('schema', 'identity', 'recipe', 'model', 'optimizer', 'scheduler', 'scaler', 'rng',
              'sampler', 'sampling_mode', 'sampler_generator_state',
              'pool_identity', 'metadata_hashes', 'completed_updates', 'pair_exposures')


def immutable_native_recipe(recipe):
    """Migrate only the legacy segment limit; preserve every scientific field.

    Old checkpoints remain untouched and SHA-pinned. Changing a job length is
    not a changed optimizer schedule or permission to reset learned state.
    """
    if not isinstance(recipe,dict) or not recipe:
        raise ValueError('Complete native recipe required')
    result=copy.deepcopy(recipe)
    if 'max_updates_this_run' in result:
        limit=result.pop('max_updates_this_run')
        if type(limit) is not int or not 1<=limit<=250000:
            raise ValueError('Invalid legacy segment budget')
    return result


def compare_resume_states(first, second, *, rtol=1e-5, atol=1e-6):
    """Compare all learned/optimizer state and RNG, not only a scalar loss.

    Floating tensor tolerances are reported; Python configuration scalars and
    integer/RNG tensors must match exactly. Metadata directory paths differ
    legitimately across arms, so compare their complete hashes, not locations.
    """
    import numpy as np
    if (not 0 <= rtol <= 1e-5 or not 0 <= atol <= 1e-6
            or set(STATE_KEYS)-set(first) or set(STATE_KEYS)-set(second)
            or not first['model'] or not second['model']):
        raise ValueError('Complete bounded native state comparison required')
    stats = {'floating_tensors': 0, 'exact_tensors': 0, 'scalar_leaves': 0,
             'max_abs_difference': 0., 'rtol': rtol, 'atol': atol}

    def array(value):
        if isinstance(value, np.ndarray):
            return value, str(value.dtype)
        if type(value).__module__.startswith('torch') and hasattr(value, 'detach'):
            import torch
            value = value.detach().cpu()
            dtype = str(value.dtype)
            # Preserve dtype identity before a lossless comparison conversion.
            if value.is_floating_point():
                value = value.to(dtype=torch.float64)
            return value.numpy(), dtype
        return None

    def visit(a, b, path):
        aa, bb = array(a), array(b)
        if aa is not None or bb is not None:
            if aa is None or bb is None or aa[1] != bb[1] or aa[0].shape != bb[0].shape:
                raise ValueError('Resume tensor shape/dtype changed: '+path)
            a, b = aa[0], bb[0]
            if np.issubdtype(a.dtype, np.floating):
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError('Nonfinite native resume tensor: '+path)
                stats['floating_tensors'] += 1
                difference = float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))) if a.size else 0.
                stats['max_abs_difference'] = max(stats['max_abs_difference'], difference)
                if not np.allclose(a, b, rtol=rtol, atol=atol):
                    raise ValueError('Native resume numeric difference exceeds tolerance: '+path)
            else:
                stats['exact_tensors'] += 1
                if not np.array_equal(a, b):
                    raise ValueError('Native resume exact tensor/RNG differs: '+path)
        elif isinstance(a, Mapping) or isinstance(b, Mapping):
            if not isinstance(a, Mapping) or not isinstance(b, Mapping) or set(a) != set(b):
                raise ValueError('Native resume mapping keys differ: '+path)
            for key in a:
                visit(a[key], b[key], path+'/'+str(key))
        elif isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            if type(a) is not type(b) or len(a) != len(b):
                raise ValueError('Native resume sequence differs: '+path)
            for i, (x, y) in enumerate(zip(a, b)):
                visit(x, y, path+'/'+str(i))
        else:
            stats['scalar_leaves'] += 1
            if (type(a) is not type(b) or a != b
                    or isinstance(a, float) and (not math.isfinite(a) or not math.isfinite(b))):
                raise ValueError('Native resume scalar/configuration differs: '+path)

    for key in STATE_KEYS:
        a,b=first[key],second[key]
        if key=='recipe':
            a,b=immutable_native_recipe(a),immutable_native_recipe(b)
        visit(a, b, key)
    return dict(stats, status='passed_native_state_comparison',
                compared_keys=list(STATE_KEYS), metadata_paths_compared=False)


def qualify_native_resume(repo, g2l, archive, data_root, out, record, save, budget,
                          native_train, staged, *, read_checkpoint=None):
    """Use the exact native trainer and saved CPU checkpoint across three arms.

    Total six diagnostic updates (48 exposures), but no committed250k training
    progress. Saves every partial arm; no checkpoint promotion on failure.
    """
    if staged is None or staged['manifest'].get('start_update', 0) != 0:
        raise ValueError('Initial native qualification requires completed first staged window')
    from tiny_staged_manifest import window_rows
    window_rows(staged['manifest'], 0, 3)
    if read_checkpoint is None:
        from ray_cv_official_tiny import load_native_checkpoint
        read_checkpoint = load_native_checkpoint
    out = Path(out)
    record['qualification_arms'] = []
    record['diagnostic_optimizer_updates'] = 0
    record['training_progress_committed_for_reproduction'] = 0
    prior = None
    states = {}
    for name, updates, resume in [('continuous3', 3, False), ('split1', 1, False), ('resume2', 2, True)]:
        budget()
        directory = out/name
        directory.mkdir(exist_ok=False)
        arm = {'name': name, 'source_commit': record['source_commit'], 'status': 'running',
               'recipe': copy.deepcopy(record['recipe']), 'updates': [],
               'qualify_public_runtime_before_training': name == 'continuous3'}
        record['qualification_arms'].append(arm)
        save()
        path, digest = (prior['checkpoint_path'], prior['checkpoint_sha256']) if resume else (None, None)
        try:
            native_train(repo, g2l, archive, data_root, directory, arm, save, budget,
                         segment_updates=updates, resume_path=path, resume_sha256=digest, staged=staged)
        except Exception as exc:
            arm.update(status='failed_native_qualification_arm', error_type=type(exc).__name__)
            save()
            raise
        expected_total = 3 if name in ('continuous3', 'resume2') else 1
        if (arm.get('status') != 'completed_native_training_segment'
                or arm.get('optimizer_updates_this_run') != updates
                or arm.get('optimizer_updates') != expected_total
                or arm.get('global_pair_exposures') != expected_total*8):
            raise ValueError('Native qualification arm failed or has wrong progress: '+name)
        checkpoint = Path(arm['checkpoint_path'])
        with checkpoint.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != arm['checkpoint_sha256']:
                raise ValueError('Qualification checkpoint bytes changed')
        record['diagnostic_optimizer_updates'] += updates
        record['diagnostic_pair_exposures'] = record['diagnostic_optimizer_updates']*8
        if name == 'continuous3':
            states['continuous'] = read_checkpoint(checkpoint, arm['checkpoint_sha256'])
        elif name == 'split1':
            prior = arm
        else:
            states['resumed'] = read_checkpoint(checkpoint, arm['checkpoint_sha256'])
        save()
        # Native frames no longer own GPU tensors; release cycle-held optimizer
        # objects before creating the next independent model. CPU states remain.
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    runtime = record['qualification_arms'][0].get('public_runtime_qualification', {})
    if runtime.get('status') != 'completed_synthetic_CUDA_runtime_qualification':
        raise ValueError('Actual public CUDA runtime qualification missing')
    budget()
    # Native losses correspond to the same successive augmented batches.
    continuous = [x['loss'] for x in record['qualification_arms'][0]['updates']]
    segmented = [x['loss'] for a in record['qualification_arms'][1:] for x in a['updates']]
    first_inputs=[x.get('input_sha256') for x in record['qualification_arms'][0]['updates']]
    second_inputs=[x.get('input_sha256') for a in record['qualification_arms'][1:] for x in a['updates']]
    if (len(first_inputs)!=3 or first_inputs!=second_inputs
            or any(not isinstance(v,str) or len(v)!=64 for v in first_inputs)):
        raise ValueError('Continuous/resumed augmented batch tensor content differs')
    record['native_batch_sequences_match']=True
    if record['qualification_arms'][2].get('resume_initial_state_restored_exactly') is not True:
        raise ValueError('Actual resumed model/optimizer/RNG restoration must match saved state exactly')
    if len(continuous) != 3 or len(segmented) != 3 or any(
            not math.isfinite(x) or not math.isfinite(y)
            or not math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-6) for x, y in zip(continuous, segmented)):
        raise ValueError('Continuous/resumed native loss sequence differs')
    record['native_loss_sequences_match']=True
    save()
    record['resume_state_comparison'] = compare_resume_states(states['continuous'], states['resumed'])
    record.update(status='completed_native_CUDA_resume_qualification',
                  public_runtime_qualification=runtime, native_loss_sequences_match=True,
                  full_training_target_reached=False, accuracy_measured=False,
                  limitations=['three updates only;25000-entry block-boundary qualification still pending',
                               'not a heldout accuracy or parameter-capacity experiment',
                               'if comparison fails, CUDA nondeterminism versus state restore must be diagnosed'])
    save()
