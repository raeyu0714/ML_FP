"""Hybrid runtime adapter for the retained native-window batch contract."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch


SCHEMA = 'hybrid-native-window-cell-v2'
CHECKPOINT_SCHEMA = 'hybrid-native-window-checkpoint-v2'
WINDOW_START = 90523
WINDOW_END = 250000


def capture_rng():
    np_state=np.random.get_state()
    return dict(python=copy.deepcopy(random.getstate()),
                numpy={'bit_generator':np_state[0],
                       'keys':torch.from_numpy(np_state[1].copy().astype(np.int64)),
                       'position':int(np_state[2]),'has_gauss':int(np_state[3]),
                       'cached_gaussian':float(np_state[4])},
                torch_cpu=torch.get_rng_state().clone(),
                torch_cuda=[v.clone().cpu() for v in torch.cuda.get_rng_state_all()]
                    if torch.cuda.is_available() else [])


def restore_rng(state):
    if not isinstance(state, dict) or set(state) != {'python','numpy','torch_cpu','torch_cuda'}:
        raise ValueError('Incomplete Hybrid RNG checkpoint')
    py=state['python']
    if not isinstance(py,tuple) or len(py)!=3 or not isinstance(py[1],tuple):
        raise ValueError('Invalid Python RNG state')
    random.setstate(py)
    ns=state['numpy']
    if (not isinstance(ns,dict) or set(ns)!={'bit_generator','keys','position','has_gauss','cached_gaussian'}
            or not torch.is_tensor(ns['keys']) or ns['keys'].dtype!=torch.int64):
        raise ValueError('Invalid safe NumPy RNG state')
    np.random.set_state((ns['bit_generator'],ns['keys'].cpu().numpy().astype(np.uint32),
                         ns['position'],ns['has_gauss'],ns['cached_gaussian']))
    if not torch.is_tensor(state['torch_cpu']) or state['torch_cpu'].dtype!=torch.uint8:
        raise ValueError('Invalid Torch CPU RNG state')
    torch.set_rng_state(state['torch_cpu'].cpu())
    cuda_state=state['torch_cuda']
    if not isinstance(cuda_state,list) or any(not torch.is_tensor(v) or v.dtype!=torch.uint8 for v in cuda_state):
        raise ValueError('Invalid Torch CUDA RNG state')
    if torch.cuda.is_available():
        if len(cuda_state) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count changed')
        torch.cuda.set_rng_state_all(cuda_state)
    elif cuda_state:
        raise ValueError('CUDA RNG state exists on CPU-only runtime')


def _fsync_directory(path):
    fd=os.open(path,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def atomic_save_checkpoint(path, state):
    path=Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError('Never overwrite an existing Hybrid checkpoint: '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.hybrid-staging-',dir=path.parent)
    temp=Path(name)
    try:
        with os.fdopen(fd,'wb') as handle:
            torch.save(state,handle); handle.flush(); os.fsync(handle.fileno())
        os.link(temp,path)
        _fsync_directory(path.parent)
    finally:
        if temp.exists(): temp.unlink()
    return path


def load_checkpoint(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError('Hybrid checkpoint must be a regular file')
    with path.open('rb') as handle:
        return torch.load(handle,map_location='cpu',weights_only=True)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


class HybridNativeRuntime:
    """One independently identified Hybrid cell consuming NativeWindowDecoder batches."""

    def __init__(self, model, objective, *, run_id, recipe, lr_tiny=1e-5,
                 lr_context=1e-4, weight_decay=1e-4, fixture_forward=None):
        if not isinstance(run_id, str) or not run_id.startswith('hybrid-'):
            raise ValueError('Hybrid-specific run identity required')
        self.model = model
        self.objective = objective
        self.run_id = run_id
        self.recipe = copy.deepcopy(recipe)
        self.recipe.update(schema=SCHEMA, run_id=run_id)
        self.recipe_sha256 = canonical_sha(self.recipe)
        self.microbatch = self.recipe.get('pair_microbatch', 1)
        if type(self.microbatch) is not int or self.microbatch not in (1, 2, 4, 8):
            raise ValueError('pair_microbatch must be 1, 2, 4 or 8')
        self.optimizer = torch.optim.AdamW([
            {'params': model.tiny.parameters(), 'lr': lr_tiny},
            {'params': model.context.parameters(), 'lr': lr_context}],
            weight_decay=weight_decay)
        self.fixture_forward=fixture_forward
        self.updates = 0
        self.next_batch = WINDOW_START
        self.data_identity = None
        self._controller_mode=False
        self._controller_start=None

    def bind_data_identity(self, identity):
        required={'source_manifest_sha256','data_files_sha256','augmentation_sha256','window_sha256','window_end'}
        if (not isinstance(identity,dict) or set(identity)!=required
                or any(not isinstance(identity[k],str) or len(identity[k])!=64
                       for k in ('source_manifest_sha256','augmentation_sha256','window_sha256'))
                or not isinstance(identity['data_files_sha256'],dict)
                or type(identity['window_end']) is not int
                or not WINDOW_START<=self.next_batch<=identity['window_end']<=WINDOW_END):
            raise ValueError('Invalid bounded Hybrid source/window identity')
        for name,digest in identity['data_files_sha256'].items():
            if not isinstance(name,str) or not isinstance(digest,str) or len(digest)!=64:
                raise ValueError('Invalid bound data-file digest')
        self.data_identity=copy.deepcopy(identity)

    @staticmethod
    def batch_identity_sha(identity):
        return canonical_sha(identity)

    @staticmethod
    def validate_batch(batch):
        required = {'im_A', 'im_B', 'im_A_depth', 'im_B_depth', 'K1', 'K2', 'T_1to2'}
        if not isinstance(batch, dict) or not required <= set(batch):
            raise ValueError('Expected original NativeWindowDecoder collated batch')

        def tensor_shape(value, name, shapes):
            if isinstance(value, np.ndarray):
                shape = value.shape
            elif torch.is_tensor(value):
                shape = value.shape
            else:
                raise ValueError('Expected tensor or immutable CPU array for ' + name)
            if not any(tuple(shape) == expected for expected in shapes):
                raise ValueError('Invalid native batch shape for ' + name + ': ' + str(tuple(shape)))
            return shape

        a_shape = tensor_shape(batch['im_A'], 'im_A', [(8, 3, 768, 1024)])
        tensor_shape(batch['im_B'], 'im_B', [tuple(a_shape)])
        tensor_shape(batch['im_A_depth'], 'im_A_depth', [(8, 1, 768, 1024), (8, 768, 1024)])
        tensor_shape(batch['im_B_depth'], 'im_B_depth', [(8, 1, 768, 1024), (8, 768, 1024)])
        for key, shapes in (
                ('K1', [(8, 3, 3)]), ('K2', [(8, 3, 3)]), ('T_1to2', [(8, 4, 4)])):
            tensor_shape(batch[key], key, shapes)

    def step(self, batch, *, identity):
        if self.fixture_forward is None:
            from tiny_joint_context import native_pair_forward
            forward=lambda tiny,context,a,b:native_pair_forward(tiny,a,b,adapter=context)
        else:
            forward=self.fixture_forward
        from torch.nn.utils import clip_grad_norm_
        if (not isinstance(identity, dict) or set(identity) != {
                'window_sha256', 'batch_index', 'pair_ids', 'augmentation_sha256', 'input_sha256'}
                or len(identity['pair_ids']) != 8):
            raise ValueError('Original shared-window batch identity required')
        if self.data_identity is None:
            raise ValueError('Bound Hybrid data identity required before update')
        if (identity['window_sha256'] != self.data_identity['window_sha256']
                or (not self._controller_mode and identity['augmentation_sha256'] != self.data_identity['augmentation_sha256'])
                or identity['batch_index'] != self.next_batch
                or not isinstance(identity['input_sha256'],str) or len(identity['input_sha256']) != 64):
            raise ValueError('Batch identity/cursor differs from committed Hybrid state')
        device = next(self.model.parameters()).device

        def prepare(value):
            if isinstance(value, np.ndarray):
                # Cache arrays are read-only; always copy into writable, owned storage.
                value = torch.from_numpy(np.array(value, copy=True, order='C'))
            if torch.is_tensor(value):
                if value.device.type != 'cpu':
                    return value.to(device)
                return value.to(device=device, copy=True)
            if isinstance(value, dict):
                return {key: prepare(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return tuple(prepare(item) for item in value)
            if isinstance(value, list):
                return [prepare(item) for item in value]
            return value

        self.validate_batch(batch)
        batch = prepare(batch)
        self.validate_batch(batch)
        self.model.train(True)
        self.model.tiny.xfeat[0].eval()
        coordinate=self.recipe.get('matching_mode')=='coordinate-read-v1'
        if coordinate:
            from hybrid_coordinate_matching import configure_step,forward as coordinate_forward
            warm=configure_step(self)
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        for index in range(0, 8, self.microbatch):
            stop = index + self.microbatch
            pair = {k: (v[index:stop] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == 8
                        else v[index:stop] if isinstance(v, (list, tuple)) and len(v) == 8
                        else v) for k, v in batch.items()}
            if coordinate:
                raw,stages=coordinate_forward(self.model,pair['im_A'],pair['im_B'],self.recipe['context_cell'],refine=not warm)
                if warm:
                    output={8:raw}
                else:
                    # Pinned author RobustLosses supports gm_flow supervision
                    # at scale 8, using the SAME GT warp as coarse delta loss.
                    output={8:dict(stages[8],gm_flow=raw['flow'],gm_certainty=raw['certainty']),4:stages[4]}
            else:
                output, _ = forward(self.model.tiny,self.model.context,pair['im_A'],pair['im_B'])
            loss = self.objective(output, pair) * (self.microbatch / 8)
            # A batch with no visible geometry can yield a constant author
            # loss; keep a zero-gradient path for the raw matching head.
            if coordinate:loss=loss+raw['flow'].sum()*0.
            loss.backward()
            losses.append(loss.detach())
            del output, loss, pair
            if coordinate:del raw,stages
        # Do not synchronize the host twice per pair. Reject nonfinite loss or
        # gradients before the single optimizer update for the effective batch.
        total_loss = torch.stack(losses).sum()
        if not bool(torch.isfinite(total_loss)):
            raise ValueError('Nonfinite Hybrid objective')
        grad = clip_grad_norm_(list(self.model.parameters()), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        self.next_batch += 1
        return dict(loss=float(total_loss), optimizer_updates=1,
                    grad_norm=float(grad), batch_index=identity['batch_index'],
                    next_batch=self.next_batch, physical_batch=self.microbatch,
                    effective_batch=8, pair_microbatch=self.microbatch,
                    **({'matching_mode':'coordinate-read-v1','training_phase':'attention' if warm else 'joint',
                        'lr_tiny':self.optimizer.param_groups[0]['lr'],'lr_context':self.optimizer.param_groups[1]['lr']}
                       if coordinate else {}))

    def state_dict(self):
        if self.data_identity is None:
            raise ValueError('Cannot checkpoint without bound source/window identity')
        return dict(schema=CHECKPOINT_SCHEMA, run_id=self.run_id,
                    recipe=copy.deepcopy(self.recipe), recipe_sha256=self.recipe_sha256,
                    data_identity=copy.deepcopy(self.data_identity),
                    next_batch=self.next_batch, updates=self.updates,
                    model={k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                    optimizer=copy.deepcopy(self.optimizer.state_dict()), rng=capture_rng())

    def controller_cell_spec(self):
        return {'cell_id':'hybrid_native','trainable':True}

    def controller_bind_window(self,data_identity):
        if not self._controller_mode or not isinstance(data_identity,dict):
            raise ValueError('Controller window binding requires restored controller mode')
        end=data_identity.get('window_end')
        if (type(end) is not int or not self.next_batch<end<=WINDOW_END
                or data_identity.get('source_manifest_sha256')!=data_identity.get('window_sha256')
                or not isinstance(data_identity.get('data_files_sha256'),dict)
                or not isinstance(data_identity.get('augmentation_sha256'),str)
                or len(data_identity['augmentation_sha256'])!=64):
            raise ValueError('Invalid next Hybrid controller window identity')
        self.data_identity=copy.deepcopy(data_identity)

    def controller_initial_state(self, data_identity):
        end=data_identity.get('window_end') if isinstance(data_identity,dict) else None
        if (type(end) is not int or not self.next_batch < end <= WINDOW_END
                or self.next_batch>=WINDOW_END
                or not isinstance(data_identity.get('augmentation_sha256'),str)
                or len(data_identity['augmentation_sha256'])!=64
                or data_identity.get('source_manifest_sha256')!=data_identity.get('window_sha256')):
            raise ValueError('Controller integration requires a declared bounded window')
        self._controller_mode=True
        self._controller_start=self.next_batch
        self.data_identity=copy.deepcopy(data_identity)
        return self.state_dict()

    def restore_controller_state(self,state,*,data_identity):
        self.load_state_dict(state,expected_data_identity=data_identity)
        self._controller_mode=True

    def controller_consume(self,identity,batch):
        result=self.step(batch,identity=identity)
        return {'optimizer_updates':1,'loss':result['loss'],'parameters_validated':True,
                'input_identity_sha256':canonical_sha(identity),'runtime':result}

    def controller_checkpoint(self,path):
        state=self.state_dict()
        state['controller_checkpoint_id']=uuid.uuid4().hex
        return atomic_save_checkpoint(path,state)

    def controller_updates(self):
        return self.updates

    def controller_next_batch(self):
        return self.next_batch

    def load_state_dict(self, state, *, expected_data_identity):
        expected={'schema','run_id','recipe','recipe_sha256','data_identity','next_batch',
                  'updates','model','optimizer','rng'}
        if isinstance(state,dict) and 'controller_checkpoint_id' in state:
            state=copy.deepcopy(state); state.pop('controller_checkpoint_id')
        if (not isinstance(state,dict) or set(state)!=expected
                or state.get('schema')!=CHECKPOINT_SCHEMA
                or state.get('run_id')!=self.run_id or state.get('recipe')!=self.recipe
                or state.get('recipe_sha256')!=self.recipe_sha256
                or state.get('data_identity',{}).get('source_manifest_sha256')!=expected_data_identity.get('source_manifest_sha256')
                or state.get('data_identity',{}).get('data_files_sha256')!=expected_data_identity.get('data_files_sha256')
                or state.get('data_identity',{}).get('window_sha256')!=expected_data_identity.get('window_sha256')
                or state.get('data_identity',{}).get('window_end')!=expected_data_identity.get('window_end')
                or type(state.get('next_batch')) is not int
                or not WINDOW_START<=state['next_batch']<=expected_data_identity.get('window_end',-1)+1
                or not isinstance(state.get('optimizer'),dict)):
            raise ValueError('Checkpoint schema/run/recipe/data/cursor identity mismatch')
        current=self.model.state_dict()
        if set(state['model'])!=set(current): raise ValueError('Hybrid checkpoint model keys differ')
        for key,tensor in state['model'].items():
            if tensor.shape!=current[key].shape or tensor.dtype!=current[key].dtype:
                raise ValueError('Hybrid checkpoint tensor contract differs: '+key)
        self.model.load_state_dict(state['model'],strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates=state['updates']; self.next_batch=state['next_batch']
        self._controller_start=self.next_batch-self.updates
        if self._controller_start!=WINDOW_START:
            raise ValueError('Hybrid state is not a fresh step-zero training lineage')
        self.bind_data_identity(expected_data_identity)
        self._controller_mode=True
        restore_rng(state['rng'])
