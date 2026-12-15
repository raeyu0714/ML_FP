"""Crash-safe checkpoint-window journal for one shared ordered batch stream.

Weights are owned by the runtime adapter. A successful optimizer computation
is committed only with a durable SHA-bound checkpoint. A crash before commit
requires restoring that cell's previous committed checkpoint, not trusting RAM.
GPU cache tiles can be smaller than a checkpoint window. Checkpoint each cell
once per durable window, not once per optimizer update. Discarded work before
commit may be recomputed; committed optimizer steps are never double-applied.
"""
from __future__ import annotations

import contextlib
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from shared_window_plan import (BATCH_PAIRS, FULL_UPDATES, canonical_sha,
                                matrix_specs, validate_batch_identity, validate_window_plan)


def reject_symlinks(path):
    path=Path(path)
    if any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError('Journal/checkpoint paths cannot contain symlinks')


def atomic_json(path, value):
    path=Path(path); reject_symlinks(path)
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as handle:
            handle.write(raw); handle.flush(); os.fsync(handle.fileno())
        os.replace(name,path)
        directory=os.open(path.parent,os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        if os.path.exists(name): os.unlink(name)


class WindowJournal:
    def __init__(self, root, recipe_sha256, *, cell_specs=None):
        self._cell_specs=matrix_specs() if cell_specs is None else list(cell_specs)
        from shared_window_plan import validate_cell_specs
        validate_cell_specs(self._cell_specs)
        self.cell_contract_sha256=canonical_sha(self._cell_specs)
        self.root=Path(root).absolute(); reject_symlinks(self.root)
        if not re.fullmatch('[0-9a-f]{64}',recipe_sha256 or ''):
            raise ValueError('Immutable full training recipe SHA required')
        self.root.mkdir(parents=True,exist_ok=True)
        reject_symlinks(self.root)
        if self.root.is_symlink():
            raise ValueError('Journal root cannot be a symlink')
        self.root=Path(os.path.realpath(self.root))
        self.recipe_sha=recipe_sha256
        self.path=self.root/'journal.json'; self.lock_path=self.root/'.writer.lock'
        self._verified_checkpoints={}

    @contextlib.contextmanager
    def locked(self):
        reject_symlinks(self.lock_path)
        with self.lock_path.open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(lock,fcntl.LOCK_UN)

    def load(self):
        reject_symlinks(self.path)
        value=json.loads(self.path.read_text())
        self.validate(value)
        return value

    def cell_specs(self):
        return copy.deepcopy(self._cell_specs)

    def validate(self,value):
        if (value.get('schema')!='shared-window-journal-v1'
                or value.get('recipe_sha256')!=self.recipe_sha
                or value.get('cell_contract_sha256')!=self.cell_contract_sha256
                or type(value.get('next_batch_index')) is not int
                or not 0<=value['next_batch_index']<=FULL_UPDATES):
            raise ValueError('Wrong recipe/schema/global progress')
        cells=self.cell_specs()
        expected={c['cell_id']:c for c in cells}
        if set(value.get('cells',{}))!=set(expected):
            raise ValueError('Missing or substituted matrix cell')
        active=value.get('active_window')
        if active is not None:
            digest=validate_window_plan(active['identity'])
            if active.get('identity_sha256')!=digest or active['identity']['start_batch_index']!=value['next_batch_index']:
                raise ValueError('Active batch identity/cursor corrupt')
            done=active.get('completed_cells')
            if not isinstance(done,list) or len(done)!=len(set(done)) or not set(done)<=set(expected):
                raise ValueError('Invalid per-cell batch commit ledger')
            inputs=active.get('input_identities')
            if not isinstance(inputs,dict):
                raise ValueError('Actual augmented input identities missing')
            requests={str(b['batch_index']):b for b in active['identity']['batches']}
            if not set(inputs)<=set(requests):
                raise ValueError('Input binding outside planned window')
            for index,batch in inputs.items():
                validate_batch_identity(batch)
                if {k:v for k,v in batch.items() if k!='input_sha256'}!=requests[index]:
                    raise ValueError('Bound input differs from pair/augmentation plan')
            if done and set(inputs)!=set(requests):
                raise ValueError('Cannot commit models before all planned inputs are bound')
        for cell,spec in expected.items():
            row=value['cells'][cell]
            if (row.get('trainable')!=spec['trainable']
                    or type(row.get('updates')) is not int
                    or type(row.get('pair_exposures')) is not int
                    or row['pair_exposures']!=row['updates']*BATCH_PAIRS):
                raise ValueError('Cell trainability/progress corrupt')
            done=active is not None and cell in active['completed_cells']
            count=len(active['identity']['batches']) if done and spec['trainable'] else 0
            if (type(value.get('model_updates_base',0)) is not int
                    or value.get('model_updates_base',0)<0
                    or type(value.get('model_cursor_origin',0)) is not int
                    or not 0<=value.get('model_cursor_origin',0)<=value['next_batch_index']):
                raise ValueError('Model cursor origin corrupt')
            target=value.get('model_updates_base',0)+value['next_batch_index']-value.get('model_cursor_origin',0)+count
            if row['updates']!=(target if spec['trainable'] else 0):
                raise ValueError('Cell diverged from common ordered progress')
            if row.get('checkpoint') is None:
                raise ValueError('Each cell requires durable initial/current state, even static control')
            self.checkpoint(row['checkpoint'])

    def checkpoint(self,ref):
        if (not isinstance(ref,dict) or set(ref)!={'path','sha256','bytes'}
                or not re.fullmatch('[0-9a-f]{64}',ref.get('sha256',''))
                or type(ref.get('bytes')) is not int or ref['bytes']<=0):
            raise ValueError('Complete durable checkpoint reference required')
        path=Path(ref['path']).absolute(); reject_symlinks(path)
        try:
            path.relative_to(self.root.resolve(strict=True))
        except ValueError as exc:
            raise ValueError('Checkpoint path must be beneath the resolved journal root') from exc
        if '..' in path.parts or not path.is_file() or path.stat().st_size!=ref['bytes']:
            raise ValueError('Owned regular checkpoint missing or size changed')
        stat=path.stat()
        signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,ref['sha256'])
        if self._verified_checkpoints.get(str(path))!=signature:
            with path.open('rb') as handle:
                if hashlib.file_digest(handle,'sha256').hexdigest()!=ref['sha256']:
                    raise ValueError('Checkpoint content changed')
            after=path.stat()
            if (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)!=signature[:5]:
                raise ValueError('Checkpoint changed during SHA verification')
            self._verified_checkpoints[str(path)]=signature
        return ref

    def initialize(self,initial_states):
        with self.locked():
            if self.path.exists(): raise FileExistsError('Existing matrix: explicit restore required')
            if set(initial_states)!={c['cell_id'] for c in self.cell_specs()}:
                raise ValueError('All declared durable initial states required')
            value=dict(schema='shared-window-journal-v1',recipe_sha256=self.recipe_sha,
                       cell_contract_sha256=self.cell_contract_sha256,
                       next_batch_index=0,model_cursor_origin=0,model_updates_base=0,
                       active_window=None,cells={})
            for spec in self.cell_specs():
                value['cells'][spec['cell_id']]=dict(trainable=spec['trainable'],updates=0,
                    pair_exposures=0,checkpoint=self.checkpoint(initial_states[spec['cell_id']]))
            self.validate(value); atomic_json(self.path,value)
        return value

    def begin(self,identity):
        digest=validate_window_plan(identity)
        with self.locked():
            value=self.load()
            if identity['start_batch_index']!=value['next_batch_index']:
                raise ValueError('Cannot skip or replay already committed common batch')
            if value['active_window'] is not None:
                if value['active_window']['identity_sha256']!=digest:
                    raise ValueError('Resume input/augmentation/window differs')
                return value
            value['active_window']=dict(identity=copy.deepcopy(identity),identity_sha256=digest,
                                        completed_cells=[],input_identities={})
            atomic_json(self.path,value)
        return value

    def bind_batch(self,identity,batch):
        """Durably bind observed CPU inputs before models consume a streamed tile."""
        digest=validate_window_plan(identity); validate_batch_identity(batch)
        with self.locked():
            value=self.load(); active=value['active_window']
            if active is None or active['identity_sha256']!=digest:
                raise ValueError('Wrong window for input binding')
            requests={b['batch_index']:b for b in identity['batches']}
            request={k:v for k,v in batch.items() if k!='input_sha256'}
            if request!=requests.get(batch['batch_index']):
                raise ValueError('Input not in planned ordered window')
            index=str(batch['batch_index'])
            previous=active['input_identities'].get(index)
            if previous is not None and previous!=batch:
                raise ValueError('Resume changed actual augmented input content')
            active['input_identities'][index]=copy.deepcopy(batch)
            self.validate(value); atomic_json(self.path,value)
        return value

    def pending(self,identity):
        value=self.begin(identity)
        return [c['cell_id'] for c in self.cell_specs()
                if c['cell_id'] not in value['active_window']['completed_cells']]

    def commit_cell(self,cell,identity,checkpoint,*,optimizer_updates):
        digest=validate_window_plan(identity)
        with self.locked():
            value=self.load(); active=value['active_window']
            if active is None or active['identity_sha256']!=digest or cell not in value['cells']:
                raise ValueError('Unknown cell or wrong batch transaction')
            if cell in active['completed_cells']:
                raise ValueError('Duplicate cell update commit forbidden')
            row=value['cells'][cell]; expected=len(identity['batches']) if row['trainable'] else 0
            if type(optimizer_updates) is not int or optimizer_updates!=expected:
                raise ValueError('Exactly the declared window updates or static zero required')
            self.checkpoint(checkpoint)
            if row['trainable'] and checkpoint['path']==row['checkpoint']['path']:
                raise ValueError('New immutable checkpoint generation required; never overwrite old state')
            row['checkpoint']=checkpoint; row['updates']+=expected
            row['pair_exposures']+=expected*BATCH_PAIRS
            active['completed_cells'].append(cell)
            self.validate(value); atomic_json(self.path,value)
        return value

    def advance(self,identity):
        digest=validate_window_plan(identity)
        with self.locked():
            value=self.load(); active=value['active_window']
            if (active is None or active['identity_sha256']!=digest
                    or set(active['completed_cells'])!=set(value['cells'])):
                raise ValueError('All declared cells must acknowledge the same batch before advance')
            value['next_batch_index']+=len(identity['batches']); value['active_window']=None
            self.validate(value); atomic_json(self.path,value)
        return value
