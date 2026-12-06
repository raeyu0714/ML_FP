"""Versioned, opt-in LG layer/confidence runtime with exact exposure accounting.

No default worker switch, Ray submission, resampling or old-checkpoint migration.
CPU use is only for synthetic qualification; deployment requires CUDA factory.
GT is still the named conservative author-warp policy, not official GlueFactory.
"""
import copy

import torch

from lg_training_method import MethodAlignedLGLadder, method_lg_recipe
from shared_window_native_lg import LGCellRuntime, shared_lg_support
from shared_window_plan import canonical_sha
from shared_window_rng import IndependentRNG, RNGBackend
from shared_window_telemetry import StageTimings

SUPPORT_POLICY = 'method-v2-preserve-ignore'
CHECKPOINT_SCHEMA = 'shared-lg-method-checkpoint-v2'


def method_lg_support(reference, batch, *, pair_observer=None):
    return shared_lg_support(reference, batch, pair_observer=pair_observer,
                             supervision_policy=SUPPORT_POLICY)


def empty_exposure_stats():
    return dict(assignment_supervised_pairs=0, all_ignore_pairs=0,
        all_ignore_batches=0, matched_pairs=0, source_points=0, target_points=0,
        unmatched_source_points=0, unmatched_target_points=0,
        ignored_source_points=0, ignored_target_points=0)


def validate_exposure_stats(stats, updates):
    if (not isinstance(stats, dict) or set(stats) != set(empty_exposure_stats())
            or any(type(v) is not int or v < 0 for v in stats.values())
            or type(updates) is not int or not 0 <= updates <= 250000):
        raise ValueError('Exact nonnegative integer exposure counters required')
    exposures = updates * 8
    if (stats['assignment_supervised_pairs'] + stats['all_ignore_pairs'] != exposures
            or stats['all_ignore_batches'] > min(updates, stats['all_ignore_pairs']//8)
            or not exposures <= stats['source_points'] <= exposures*4096
            or not exposures <= stats['target_points'] <= exposures*4096
            or stats['matched_pairs'] + stats['unmatched_source_points'] + stats['ignored_source_points'] != stats['source_points']
            or stats['matched_pairs'] + stats['unmatched_target_points'] + stats['ignored_target_points'] != stats['target_points']
            or 2*stats['matched_pairs'] + stats['unmatched_source_points'] + stats['unmatched_target_points'] < stats['assignment_supervised_pairs']):
        raise ValueError('Exposure/point totals inconsistent with optimizer batches')


def support_counts(support):
    """Check recorded counts against actual labels; never modify labels."""
    if (not isinstance(support, dict) or len(support.get('features', ())) != 2
            or len(support.get('labels', ())) != 2 or support.get('hw') != (768, 1024)):
        raise ValueError('Exact native input support required')
    labels = support['labels']
    for feature, y in zip(support['features'], labels):
        if (y.dtype != torch.long or y.ndim != 1 or not 1 <= len(y) <= 4096
                or bool((y < -2).any()) or feature['xy'].shape != (len(y), 2)
                or feature['desc'].shape != (len(y), 64)):
            raise ValueError('Native label/point/descriptor alignment changed')
    actual = dict(matched=[int((v >= 0).sum()) for v in labels],
                  unmatched=[int((v == -1).sum()) for v in labels],
                  ignored=[int((v == -2).sum()) for v in labels])
    if actual != support.get('counts') or actual['matched'][0] != actual['matched'][1]:
        raise ValueError('Recorded support counts differ from labels')
    return actual


class LGMethodCellRuntime(LGCellRuntime):
    def __init__(self, model, arm, state, *, rng_state, cuda=True):
        import kornia
        if kornia.__version__ != '0.7.2' or type(cuda) is not bool:
            raise ValueError('Pinned Kornia and explicit RNG backend required')
        if (not isinstance(model.matcher, MethodAlignedLGLadder)
                or model.matcher.arm != arm or model.feature_state != state
                or model.matcher.detach_features != (state == 'frozen')):
            raise ValueError('Versioned matcher and feature-state ownership required')
        self.torch = torch; self.model = model
        self.recipe = method_lg_recipe(arm, state)
        self.recipe.update(schema='shared-lg-method-cell-v2',
            torch_version=str(torch.__version__), support_policy=SUPPORT_POLICY,
            runtime_rng_backend='cuda' if cuda else 'cpu-synthetic-only',
            readiness='opt-in runtime; GPU/original-batch/joint-window qualification pending')
        self.recipe_sha = canonical_sha(self.recipe)
        self.cell_id = arm+'__'+state
        self.updates = 0; self.failed = False; self.trainable = True
        self.exposure_stats = empty_exposure_stats()
        self.rng = IndependentRNG(RNGBackend(torch=torch, cuda=cuda), state=rng_state)
        self.groups = model.optimizer_parameter_groups()
        wanted = {'matcher'} | ({'xfeat_backbone_fusion'} if state == 'unfrozen' else set())
        if set(self.groups) != wanted:
            raise ValueError('Method optimizer ownership changed')
        self.parameters = [p for group in self.groups.values() for p in group]
        if (not self.parameters or len({id(p) for p in self.parameters}) != len(self.parameters)
                or any(p.device.type != ('cuda' if cuda else 'cpu') for p in self.parameters)):
            raise ValueError('Duplicate or wrong-device method parameters')
        specs = [dict(params=list(ps), lr=1e-5 if name == 'xfeat_backbone_fusion' else 1e-4,
                      group_name=name) for name, ps in self.groups.items()]
        self.optimizer = torch.optim.AdamW(specs, betas=(.9, .999), eps=1e-8, weight_decay=.01)

    def step(self, batch, *, cached):
        if self.failed:
            raise RuntimeError('Failed method cell needs explicit checkpoint restore')
        # Diagnostics are not checkpoint/model state. Keep one bounded aggregate
        # and one per-batch snapshot; no extra CUDA synchronization for timing.
        timings = StageTimings()
        if not hasattr(self, 'step_timings'):
            self.step_timings = StageTimings()
        try:
            if (len(cached) != 8 or batch['im_A'].shape != (8, 3, 768, 1024)
                    or batch['im_B'].shape != (8, 3, 768, 1024)):
                raise ValueError('Exact eight native augmented inputs required')
            with timings.measure('support_validation'):
                counts = [support_counts(s) for s in cached]
            supervised = sum(bool(sum(c['matched'])+sum(c['unmatched'])) for c in counts)
            rows = []; detached_losses = []
            with self.rng.scope():
                self.model.train(True); self.optimizer.zero_grad(set_to_none=True)
                for index, support in enumerate(cached):
                    a, b = support['features']; xy = [a['xy'][None], b['xy'][None]]
                    with timings.measure('forward'):
                        if self.recipe['feature_state'] == 'unfrozen':
                            output = self.model.forward_lg(
                                [batch['im_A'][index:index+1], batch['im_B'][index:index+1]],
                                xy, return_training=True)
                        else:
                            output = self.model.forward_cached(a['desc'][None], b['desc'][None],
                                *xy, support['hw'], support['hw'], return_training=True)
                    with timings.measure('loss_and_finite_check'):
                        losses = self.model.matcher.training_loss(output, support['labels'],
                                                                  gamma=self.recipe['layer_gamma'])
                        loss = losses['total']
                        if not bool(torch.isfinite(loss)):
                            raise ValueError('Nonfinite method loss')
                    with timings.measure('backward'):
                        (loss / 8).backward()  # Preserve ALL input exposures, never /known_count.
                    # Retain only 24 detached scalar tensors, never live graphs.
                    # Read all pair loss values once instead of three times/pair.
                    detached_losses.append(torch.stack((loss.detach(),
                        losses['assignment'].detach(), losses['confidence'].detach())))
                    del output, losses, loss
                norms = {}; nonzero = {}
                with timings.measure('gradient_validation_and_norms'):
                    for name, parameters in self.groups.items():
                        grads = [p.grad for p in parameters]
                        if not grads or any(g is None for g in grads):
                            raise ValueError('Missing/nonfinite owned method gradient: '+name)
                        finite = torch.stack([torch.isfinite(g).all() for g in grads]).all()
                        active = torch.stack([torch.count_nonzero(g) != 0 for g in grads]).sum()
                        norm = torch.stack([g.detach().norm() for g in grads]).norm()
                        # Same checks/reductions, one GPU-to-CPU read per group.
                        valid, count, value = torch.stack((finite.to(norm.dtype),
                            active.to(norm.dtype), norm)).detach().cpu().tolist()
                        if not valid:
                            raise ValueError('Missing/nonfinite owned method gradient: '+name)
                        norms[name] = value; nonzero[name] = int(count)
                with timings.measure('clip_and_optimizer'):
                    torch.nn.utils.clip_grad_norm_(self.parameters, .01)
                    self.optimizer.step()  # Finite zero gradients still decay/update moments.
                with timings.measure('parameter_validation'):
                    if not bool(torch.stack([torch.isfinite(p).all() for p in self.parameters]).all()):
                        raise ValueError('Nonfinite method parameters')
                self.optimizer.zero_grad(set_to_none=True)
                with timings.measure('loss_receipt_transfer'):
                    values = torch.stack(detached_losses).cpu().tolist()
                    rows = [dict(pair_index=index, total=total, assignment=assignment,
                        confidence=confidence, counts=copy.deepcopy(counts[index]))
                        for index, (total, assignment, confidence) in enumerate(values)]
                    del detached_losses
            next_stats = copy.deepcopy(self.exposure_stats)
            next_stats['assignment_supervised_pairs'] += supervised
            next_stats['all_ignore_pairs'] += 8-supervised
            next_stats['all_ignore_batches'] += int(supervised == 0)
            for support, c in zip(cached, counts):
                next_stats['matched_pairs'] += c['matched'][0]
                for side, prefix in enumerate(('source', 'target')):
                    next_stats[prefix+'_points'] += len(support['labels'][side])
                    next_stats['unmatched_'+prefix+'_points'] += c['unmatched'][side]
                    next_stats['ignored_'+prefix+'_points'] += c['ignored'][side]
            validate_exposure_stats(next_stats, self.updates+1)
            self.updates += 1; self.exposure_stats = next_stats
            return dict(loss=sum(r['total'] for r in rows)/8, optimizer_updates=1,
                parameters_validated=True, group_grad_norms=norms,
                group_nonzero_gradient_tensors=nonzero, pair_loss_details=rows,
                assignment_supervised_pairs=supervised, all_ignore_pairs=8-supervised,
                all_ignore_batch=supervised == 0, exposure_stats=copy.deepcopy(next_stats),
                workflow_stage_timings=timings.snapshot())
        except Exception:
            self.failed = True
            raise
        finally:
            for name, row in timings.rows.items():
                total = self.step_timings.rows.setdefault(name, dict(calls=0, failed_calls=0,
                    wall_seconds=0., process_cpu_seconds=0., max_wall_seconds=0.))
                for key in ('calls', 'failed_calls', 'wall_seconds', 'process_cpu_seconds'):
                    total[key] += row[key]
                total['max_wall_seconds'] = max(total['max_wall_seconds'], row['max_wall_seconds'])

    def state_dict(self):
        if self.failed:
            raise RuntimeError('Failed method cannot publish advanced state')
        validate_exposure_stats(self.exposure_stats, self.updates)
        result = super().state_dict()
        result.update(schema=CHECKPOINT_SCHEMA, exposure_stats=copy.deepcopy(self.exposure_stats),
                      scheduler=None, scaler=None)
        return result

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or state.get('schema') != CHECKPOINT_SCHEMA
                or state.get('recipe') != self.recipe or state.get('recipe_sha256') != self.recipe_sha
                or state.get('scheduler', 'missing') is not None or state.get('scaler', 'missing') is not None):
            raise ValueError('Method version/recipe/scheduler/scaler changed; no v1 migration')
        validate_exposure_stats(state.get('exposure_stats'), state.get('updates'))
        saved = state.get('optimizer')
        if not isinstance(saved, dict) or set(saved) != {'state', 'param_groups'}:
            raise ValueError('Exact method optimizer state required')
        ids = [key for group in saved['param_groups'] for key in group['params']]
        if state['updates'] and set(saved['state']) != set(ids):
            raise ValueError('Every owned parameter must retain its AdamW moments')
        for moment in saved['state'].values():
            if (not torch.is_tensor(moment.get('step')) or moment['step'].ndim != 0
                    or float(moment['step']) != state['updates']
                    or 'exp_avg_sq' not in moment or bool((moment['exp_avg_sq'] < 0).any())):
                raise ValueError('Method optimizer step/variance drift')
        self._load_state_dict(state, schema=CHECKPOINT_SCHEMA,
            extra_keys=('exposure_stats', 'scheduler', 'scaler'),
            rng_backend=RNGBackend(torch=torch,cuda=self.recipe['runtime_rng_backend']=='cuda'))
        self.exposure_stats = copy.deepcopy(state['exposure_stats'])


def build_method_lg_runtime(reference, arm, state):
    from matcher_ladder import lg_template
    from matcher_ladder_matrix import LadderMatrixCell
    initializer = IndependentRNG(RNGBackend(torch=torch, cuda=True), seed=53)
    with initializer.scope():
        template = lg_template(seed=53, flash=False)
        matcher = MethodAlignedLGLadder(template, arm, detach_features=state == 'frozen')
        model = LadderMatrixCell(arm, state, matcher,
            xfeat_net=reference.net if state == 'unfrozen' else None).cuda()
    return LGMethodCellRuntime(model, arm, state, rng_state=initializer.state_dict())
