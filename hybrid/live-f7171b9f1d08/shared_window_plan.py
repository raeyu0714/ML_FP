"""Immutable experiment identities for the official-data shared-window matrix.

This module does not authorize downloads or launch training. Run budgets are
deliberately outside the scientific recipe and checkpoint identity.
"""
from __future__ import annotations

import hashlib
import json
import math

LG_ARMS = ('lg_head', 'lg_self1', 'lg_pair1', 'lg_pair2', 'lg_pair6')
TINY_ARMS = ('tiny_corr', 'tiny_coarse', 'tiny_full')
STATES = ('frozen', 'unfrozen')
BATCH_PAIRS = 8
FULL_UPDATES = 250000
HYBRID_CELL_SPECS = [{'cell_id':'hybrid_native','trainable':True}]


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def matrix_specs():
    return [dict(cell_id=f'{arm}__{state}', arm=arm, feature_state=state,
                 trainable=not (arm == 'tiny_corr' and state == 'frozen'))
            for arm in LG_ARMS+TINY_ARMS for state in STATES]


def validate_cell_specs(cells):
    if (not isinstance(cells,list) or not cells
            or any(not isinstance(v,dict) or not {'cell_id','trainable'} <= set(v)
                   or not isinstance(v['cell_id'],str) or not v['cell_id']
                   or type(v['trainable']) is not bool for v in cells)
            or len({v['cell_id'] for v in cells})!=len(cells)):
        raise ValueError('Nonempty unique immutable cell specifications required')
    return {v['cell_id']:{'cell_id':v['cell_id'],'trainable':v['trainable']} for v in cells}
    expected = {v['cell_id']: v for v in matrix_specs()}
    if (not isinstance(cells, list) or len(cells) != 16
            or any(not isinstance(v, dict) or v.get('cell_id') not in expected for v in cells)
            or len({v['cell_id'] for v in cells}) != 16):
        raise ValueError('Exact eight-rung frozen/unfrozen16-cell matrix required')
    for value in cells:
        if value != expected[value['cell_id']]:
            raise ValueError('Cell architecture or trainability changed')
    return expected


def balanced_groups(costs):
    """Measured longest-processing-time partition, never guess equal8 is best.

The static corr control is attached to the smaller group without assigning it
fake optimizer cost. Values are per-update measured seconds, not param counts.
"""
    cells = matrix_specs()
    wanted = {c['cell_id'] for c in cells if c['trainable']}
    if set(costs) != wanted or any(type(v) not in (int,float) or not math.isfinite(v)
                                  or v <= 0 for v in costs.values()):
        raise ValueError('Finite positive measured cost for each of15 trainable cells required')
    groups, totals = [[], []], [0., 0.]
    for cell in sorted(wanted, key=lambda c: (-costs[c],c)):
        side = min(range(2), key=lambda i:(totals[i],i))
        groups[side].append(cell); totals[side] += costs[cell]
    groups[min(range(2), key=lambda i:(totals[i],i))].append('tiny_corr__frozen')
    return dict(groups=groups, predicted_update_seconds=totals,
                method='measured_cost_LPT', verified_simultaneous_throughput=False)


def validate_groups(groups, *, cell_specs=None):
    wanted={c['cell_id'] for c in (matrix_specs() if cell_specs is None else cell_specs)}
    if (not isinstance(groups,list) or len(groups) not in (1,2) or any(not g for g in groups)
            or any(not isinstance(g,list) for g in groups)
            or len([c for g in groups for c in g])!=len(wanted)
            or {c for g in groups for c in g}!=wanted):
        raise ValueError('One or two nonempty disjoint groups covering declared cells required')


def validate_batch_identity(identity):
    required = {'window_sha256','batch_index','pair_ids','augmentation_sha256','input_sha256'}
    if not isinstance(identity,dict) or set(identity)!=required:
        raise ValueError('Complete common data identity required')
    for key in ('window_sha256','augmentation_sha256','input_sha256'):
        value=identity[key]
        if (not isinstance(value,str) or len(value)!=64
                or any(c not in '0123456789abcdef' for c in value)):
            raise ValueError('Canonical SHA256 identity required: '+key)
    if (type(identity['batch_index']) is not int or not 0<=identity['batch_index']<FULL_UPDATES
            or not isinstance(identity['pair_ids'],list) or len(identity['pair_ids'])!=BATCH_PAIRS
            or any(not isinstance(v,str) or not v for v in identity['pair_ids'])):
        raise ValueError('Exact global batch position and8 ordered pair identities required')
    # Repeated pairs across sampled blocks are legitimate official exposures.
    return canonical_sha(identity)


def validate_window_identity(identity):
    if (not isinstance(identity,dict)
            or set(identity)!={'window_sha256','start_batch_index','batches'}
            or type(identity['start_batch_index']) is not int
            or not isinstance(identity['batches'],list)
            or not 1<=len(identity['batches'])<=1000):
        raise ValueError('A bounded ordered window of1..1000 batches required')
    for offset,batch in enumerate(identity['batches']):
        validate_batch_identity(batch)
        if (batch['window_sha256']!=identity['window_sha256']
                or batch['batch_index']!=identity['start_batch_index']+offset):
            raise ValueError('Window batches must be contiguous and share the manifest SHA')
    return canonical_sha(identity)


def validate_batch_request(request):
    """A pre-decode pair/augmentation plan has no measured input SHA yet."""
    if not isinstance(request,dict) or set(request)!={
            'window_sha256','batch_index','pair_ids','augmentation_sha256'}:
        raise ValueError('Exact pre-decode batch request required')
    validate_batch_identity(dict(request,input_sha256='0'*64))
    return canonical_sha(request)


def validate_window_plan(plan):
    """Streamable checkpoint window; no need to decode1000 batches up front."""
    if (not isinstance(plan,dict) or set(plan)!={'window_sha256','start_batch_index','batches'}
            or type(plan['start_batch_index']) is not int
            or not isinstance(plan['batches'],list) or not 1<=len(plan['batches'])<=1000):
        raise ValueError('Bounded pre-decode checkpoint window plan required')
    for offset,request in enumerate(plan['batches']):
        validate_batch_request(request)
        if (request['window_sha256']!=plan['window_sha256']
                or request['batch_index']!=plan['start_batch_index']+offset):
            raise ValueError('Window plan must preserve contiguous common order')
    return canonical_sha(plan)
