"""Fixed geometry/support, losses and metrics for the frozen-XFeat ladder.

No teacher labels. Unknown/occluded depth is IGNORE, never an unmatched label.
All coordinates are zero-indexed pixel centres, including Tiny readout.
"""
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F

from g2l_region_geometry import grid_to_raw, project_visible
from matcher_ladder import assignment_loss

SIZE = 640
SEEDS = (53, 59)
ENDPOINTS = (300, 3000)
HOLDOUT = ('Kōtoku-in', 'Villa_del_Principe_(Genoa)')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def pair_id(row):
    # Reversed duplicate pairs have the same identity.
    return fingerprint([row['scene'], str(row['component']), sorted(row['image_paths'])])


def select_split(rows, train_count=256, dev_per_scene=24):
    groups = {}
    for r in rows:
        groups.setdefault(r['scene'], []).append(r)
    if len(groups) != 7 or not set(HOLDOUT) <= set(groups):
        raise ValueError('Expected seven scenes and fixed two-scene development split')
    for scene in groups:
        groups[scene].sort(key=lambda r: fingerprint(['ladder-v1', pair_id(r)]))
    train_scenes = sorted(set(groups) - set(HOLDOUT))
    train = []
    for index in range(max(map(len, groups.values()))):
        for scene in train_scenes:
            if index < len(groups[scene]) and len(train) < train_count:
                train.append(groups[scene][index])
    dev = [r for s in HOLDOUT for r in groups[s][:dev_per_scene]]
    if len(train) != train_count or len(dev) != 2 * dev_per_scene:
        raise ValueError('Insufficient fixed split; do not silently shrink')
    train_images = {p for r in train for p in r['image_paths']}
    dev_images = {p for r in dev for p in r['image_paths']}
    train_hashes = {p for r in train for p in r['image_sha256']}
    dev_hashes = {p for r in dev for p in r['image_sha256']}
    if train_images & dev_images or train_hashes & dev_hashes:
        raise ValueError('Image or exact-content leakage')
    if len({pair_id(r) for r in train + dev}) != len(train + dev):
        raise ValueError('Duplicate/reversed pair in fixed selection')
    return train, dev


def select_full_matrix_split(rows):
    """Use every pinned manifest pair: five training scenes, two dev scenes.

    The legacy ``select_split`` above deliberately retains its old 256/48
    defaults for the earlier 640-pixel runner.  This separate selector keeps
    the new matrix pilot from silently inheriting that historical subset.
    """
    groups = {}
    for row in rows:
        groups.setdefault(row['scene'], []).append(row)
    if len(groups) != 7 or not set(HOLDOUT) <= set(groups):
        raise ValueError('Expected the seven pinned scenes and two historical dev scenes')
    for scene in groups:
        groups[scene].sort(key=lambda row: fingerprint(['ladder-v1', pair_id(row)]))
    train_scenes = sorted(set(groups) - set(HOLDOUT))
    if len(train_scenes) != 5:
        raise ValueError('Expected exactly five training scenes')
    train = [row for scene in train_scenes for row in groups[scene]]
    dev = [row for scene in HOLDOUT for row in groups[scene]]
    if len(rows) != 1736 or len(train) != 1272 or len(dev) != 464:
        raise ValueError('Full pinned split must contain 1272 train and 464 historical-dev pairs')
    if sorted(len(groups[scene]) for scene in HOLDOUT) != [208, 256]:
        raise ValueError('Historical dev scene counts differ from the pinned 208/256 contract')
    train_images = {path for row in train for path in row['image_paths']}
    dev_images = {path for row in dev for path in row['image_paths']}
    train_hashes = {digest for row in train for digest in row['image_sha256']}
    dev_hashes = {digest for row in dev for digest in row['image_sha256']}
    if train_images & dev_images or train_hashes & dev_hashes:
        raise ValueError('Image or exact-content leakage between full train/dev split')
    if len({pair_id(row) for row in train + dev}) != len(rows):
        raise ValueError('Duplicate/reversed pair in the complete manifest split')
    return train, dev


def exposure_schedule(seed, count, steps=3000):
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < steps:
        order.extend((int(i), bool(rng.integers(2))) for i in rng.permutation(count))
    return order[:steps]


def input_hw(value=None):
    """Normalize image dimensions as (height, width), preserving old callers."""
    if value is None:
        return (SIZE, SIZE)
    if len(value) != 2:
        raise ValueError('Expected input dimensions as (height, width)')
    height, width = map(int, value)
    if height <= 0 or width <= 0:
        raise ValueError('Input dimensions must be positive')
    return height, width


def source_queries(device='cpu', side=32, input_size=None):
    # Regular, descriptor-independent 1024 locations; centre-index convention.
    height, width = input_hw(input_size)
    y = (torch.arange(side, device=device, dtype=torch.float32) + .5) * height / side - .5
    x = (torch.arange(side, device=device, dtype=torch.float32) + .5) * width / side - .5
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((xx, yy), -1).reshape(-1, 2)


def project_input(points, shapes, depths, cameras, poses, input_size=None):
    height, width = input_hw(input_size)
    raw = grid_to_raw(np.asarray(points), (height, width), shapes[0])
    target, known = project_visible(raw, *depths, *cameras, *poses,
                                    depth_tolerance=.1, cycle_radius=3.)
    inp = grid_to_raw(target, shapes[1], (height, width))
    return target, inp, known


@torch.no_grad()
def sparse_labels(points_raw, targets_raw, known, positive=3., negative=5.):
    """Reciprocal geometry NN; ambiguity band/nonreciprocity ignored.

    Verified visible projection with NO target within 5 raw pixels means
    unmatched *within this fixed support*, not occluded in the scene.
    """
    device = points_raw[0].device
    nearest, distances = [], []
    for side in (0, 1):
        if len(points_raw[1-side]) == 0:
            nearest.append(torch.zeros(len(points_raw[side]), dtype=torch.long, device=device))
            distances.append(torch.full((len(points_raw[side]),), float('inf'), device=device))
            continue
        minima, indices = [], []
        for block in targets_raw[side].split(256):
            value, index = torch.cdist(block.double(), points_raw[1-side].double()).min(1)
            minima.append(value); indices.append(index)
        distances.append(torch.cat(minima) if minima else torch.empty(0, device=device))
        nearest.append(torch.cat(indices) if indices else torch.empty(0, dtype=torch.long, device=device))
    result = []
    for side in (0, 1):
        label = torch.full((len(points_raw[side]),), -2, dtype=torch.long, device=device)
        label[known[side] & (distances[side] >= negative)] = -1
        if len(points_raw[1-side]):
            j = nearest[side]
            mutual = nearest[1-side][j] == torch.arange(len(j), device=device)
            positive_mask = (known[side] & known[1-side][j] & mutual &
                             (distances[side] <= positive) & (distances[1-side][j] <= positive))
            label[positive_mask] = j[positive_mask]
        result.append(label)
    return result


def sample_flow(stages, queries, input_size=None):
    height, width = input_hw(input_size)
    scale = queries.new_tensor((2. / width, 2. / height))
    grid = ((queries + .5) * scale - 1).reshape(1, 1, -1, 2)
    return {s: {k: F.grid_sample(v, grid, align_corners=False)[0, :, 0].T
                for k, v in values.items()} for s, values in stages.items()}


def geometry_loss(result, labels, dense, target_shape, queries, is_lg, input_size=None):
    if is_lg:
        # Equal positive/negative category weight avoids dustbin majority
        # dominating the loss. Unknown entries contribute to neither category.
        parts = []
        for side, y in enumerate(labels):
            scores = result[0] if side == 0 else result[0].T
            categories = []
            for mask in (y >= 0, y == -1):
                if mask.any():
                    target = torch.where(y == -1, scores.shape[1]-1, y)
                    categories.append(-scores[torch.where(mask)[0], target[mask]].mean())
            if categories:
                parts.append(torch.stack(categories).mean())
        if not parts:
            raise ValueError('No known sparse labels')
        return torch.stack(parts).mean()
    height, width = input_hw(input_size)
    values = sample_flow(result, queries, (height, width))
    known, gt = dense['known'], dense['target_input']
    if not known.any():
        raise ValueError('No visible dense supervision')
    losses = []
    raw_h, raw_w = map(float, target_shape)
    scale = gt.new_tensor([raw_w / width, raw_h / height])
    xy_scale = gt.new_tensor([width, height])
    for val in values.values():
        xy = (val['flow'] + 1) * xy_scale / 2 - .5
        err = ((xy - gt) * scale).norm(dim=1)
        correct = (err.detach() <= 3).float()
        coord = F.smooth_l1_loss(xy[known], gt[known], beta=4.)
        confidence = F.binary_cross_entropy_with_logits(val['certainty'][known, 0], correct[known])
        losses.append(coord + .1 * confidence)
    return torch.stack(losses).mean()


def mnn_indices(a, b):
    if not len(a) or not len(b):
        return torch.empty(0, 2, dtype=torch.long, device=a.device)
    sim = a @ b.T
    j, i = sim.argmax(1), sim.argmax(0)
    ids = torch.arange(len(a), device=a.device)
    valid = i[j] == ids
    return torch.stack((ids[valid], j[valid]), -1)


def geometry_counts(q_raw, t_raw, depths, cameras, poses):
    target, known = project_visible(q_raw, *depths, *cameras, *poses)
    correct = known & (np.linalg.norm(t_raw - target, axis=1) <= 3.)
    return dict(matches=len(q_raw), known=int(known.sum()), correct3=int(correct.sum()),
                known_precision3=None if not known.any() else float(correct.sum()/known.sum()))


def validate_resume(payload, signature, arm, seed):
    if (payload['signature'], payload['arm'], payload['seed']) != (signature, arm, seed):
        raise ValueError('Checkpoint contract mismatch; never overwrite')
    if not 0 <= payload['step'] <= ENDPOINTS[-1] or payload['updates'] != payload['step']:
        raise ValueError('Invalid checkpoint progress')


def summarize(rows):
    from route_pose_metrics import auc
    result = {}
    for scene in ['all'] + sorted({r['scene'] for r in rows}):
        rr = [r for r in rows if scene == 'all' or r['scene'] == scene]
        if not rr:
            continue
        errors = np.array([[np.inf if p['error'] is None else p['error'] for p in r['poses']] for r in rr])
        known = sum(r['known'] for r in rr)
        frontend = [r['frontend_ms'] for r in rr]
        pipeline = [r['frontend_ms'] + p['ms'] for r in rr for p in r['poses']]
        result[scene] = dict(pairs=len(rr), correct3_per_pair=float(np.mean([r['correct3'] for r in rr])),
            known_precision3_micro=None if not known else sum(r['correct3'] for r in rr)/known,
            known_matches=known, selected_matches=sum(r['matches'] for r in rr),
            auc_percent={str(t): [100*auc(errors[:, j], t) for j in range(3)] for t in (5, 10, 20)},
            failed_pairs_by_solver_seed=(~np.isfinite(errors)).sum(0).tolist(),
            frontend_ms_p50_p95=np.percentile(frontend, [50, 95]).tolist(),
            pipeline_ms_p50_p95=np.percentile(pipeline, [50, 95]).tolist())
    return result


def assess(summaries):
    """Predeclared descriptive pilot gates, not significance/publication tests."""
    parent = dict(lg_head='xfeat_mnn', lg_self1='lg_head', lg_pair1='lg_self1',
                  lg_pair2='lg_pair1', lg_pair6='lg_pair2', tiny_coarse='tiny_corr', tiny_full='tiny_coarse')
    result = {}
    def a5(stats, scene='all'):
        return float(np.mean(stats[scene]['auc_percent']['5']))
    for arm, previous in parent.items():
        values = []
        for seed in SEEDS:
            short = summaries[f'seed{seed}-step{ENDPOINTS[0]}']
            long = summaries[f'seed{seed}-step{ENDPOINTS[-1]}']
            delta_short = a5(short[arm]) - a5(short[previous])
            delta = a5(long[arm]) - a5(long[previous])
            scene_deltas = {s: a5(long[arm], s)-a5(long[previous], s) for s in HOLDOUT}
            ratios = (np.array(long[arm]['all']['pipeline_ms_p50_p95']) /
                      np.maximum(long['xfeat_mnn']['all']['pipeline_ms_p50_p95'], 1e-9))
            values.append(dict(seed=seed, short_delta_auc5_pp=delta_short, long_delta_auc5_pp=delta,
                long_scene_delta_auc5_pp=scene_deltas,
                short_negative_long_positive=bool(delta_short < 0 and delta > 0),
                quality_gate=bool(delta >= 2 and min(scene_deltas.values()) >= 0),
                preliminary_cost_gate=bool(ratios[0] <= 1.25 and ratios[1] <= 1.5),
                pipeline_p50_p95_ratio_to_xfeat=ratios.tolist()))
        quality = all(v['quality_gate'] for v in values)
        cost = all(v['preliminary_cost_gate'] for v in values)
        result[arm] = dict(previous=previous, seeds=values,
            next_action=('candidate_for_separate_confirmation_and_timing' if quality and cost else
                         'accuracy_reference_cost_not_met' if quality else
                         'this_recipe_not_supported_for_scaling_not_architecture_rejection'))
    return result
