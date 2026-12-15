"""Joint model/data checkpoint transaction for the real training window.

The old v1 fixture ledger intentionally had no producer state. This v2 ledger
requires a durable augmentation RNG/pool/cursor checkpoint and advances it in
the SAME atomic journal write as the common model cursor. An interrupted window
replays from the committed data start, skipping already committed model cells.
"""
import copy

from shared_window_journal import WindowJournal,atomic_json
from shared_window_plan import BATCH_PAIRS,FULL_UPDATES,matrix_specs,validate_window_plan
from shared_window_rng import rng_digest


class TrainingWindowJournal(WindowJournal):
    def __init__(self,root,recipe_sha256,*,protocol_sha256,pool_sha256,data_loader):
        super().__init__(root,recipe_sha256)
        import re
        if any(not re.fullmatch('[0-9a-f]{64}',v or '') for v in (protocol_sha256,pool_sha256)):
            raise ValueError('Exact data protocol and full pool identity required')
        if not callable(data_loader): raise ValueError('Durable data checkpoint reader required')
        self.protocol_sha=protocol_sha256; self.pool_sha=pool_sha256; self.data_loader=data_loader
        self._verified_data={}

    def data_checkpoint(self,ref,progress):
        self.checkpoint(ref)
        from pathlib import Path
        stat=Path(ref['path']).stat()
        signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,
                   ref['sha256'],progress)
        previous=self._verified_data.get(ref['path'])
        if previous is not None and previous[0]==signature:
            return copy.deepcopy(previous[1])
        state=self.data_loader(ref,progress)
        wanted={'schema','protocol_sha256','pool_identity_sha256','next_batch_index','rng','rng_sha256'}
        if (not isinstance(state,dict) or set(state)!=wanted
                or state['schema']!='shared-author-decoder-state-v1'
                or state['protocol_sha256']!=self.protocol_sha
                or state['pool_identity_sha256']!=self.pool_sha
                or type(state['next_batch_index']) is not int
                or state['next_batch_index']!=progress
                or state['rng_sha256']!=rng_digest(state['rng'])):
            raise ValueError('Data state source/protocol/pool/cursor/RNG changed')
        self._verified_data[ref['path']]=(signature,copy.deepcopy(state))
        return copy.deepcopy(state)

    def validate(self,value):
        if value.get('schema')!='shared-training-window-journal-v2':
            raise ValueError('Training requires v2 joint model/data ledger; no implicit v1 migration')
        # Retain all existing model/pair/input/commit/hash invariants.
        shadow=dict(value,schema='shared-window-journal-v1')
        super().validate(shadow)
        self.data_checkpoint(value['data_checkpoint'],value['next_batch_index'])
        active=value['active_window']
        if active is not None and active.get('data_endpoint_checkpoint') is not None:
            if len(active['input_identities'])!=len(active['identity']['batches']):
                raise ValueError('Cannot save data endpoint before all actual inputs are bound')
            end=value['next_batch_index']+len(active['identity']['batches'])
            self.data_checkpoint(active['data_endpoint_checkpoint'],end)

    def initialize(self,initial_states,initial_data,*,start_batch_index=0):
        """Explicit common start; callers must validate every model state first.

        Nonzero initialization permits a separately qualified Tiny100 migration
        plus other-cell catch-up. It does NOT authorize skipping that catch-up.
        """
        if type(start_batch_index) is not int or not 0<=start_batch_index<FULL_UPDATES:
            raise ValueError('Bounded exact common start required')
        with self.locked():
            if self.path.exists(): raise FileExistsError('Preserve existing matrix; explicit restore required')
            if set(initial_states)!={s['cell_id'] for s in matrix_specs()}:
                raise ValueError('All16 durable states required at the declared common start')
            value=dict(schema='shared-training-window-journal-v2',recipe_sha256=self.recipe_sha,
                       next_batch_index=start_batch_index,active_window=None,
                       data_checkpoint=copy.deepcopy(initial_data),cells={})
            for spec in matrix_specs():
                step=start_batch_index if spec['trainable'] else 0
                value['cells'][spec['cell_id']]=dict(trainable=spec['trainable'],updates=step,
                    pair_exposures=step*BATCH_PAIRS,checkpoint=self.checkpoint(initial_states[spec['cell_id']]))
            self.validate(value); atomic_json(self.path,value)
        return value

    def committed_data_state(self):
        value=self.load()
        return self.data_checkpoint(value['data_checkpoint'],value['next_batch_index'])

    def commit_data_endpoint(self,plan,reference):
        digest=validate_window_plan(plan)
        with self.locked():
            value=self.load(); active=value['active_window']
            if active is None or active['identity_sha256']!=digest:
                raise ValueError('Wrong active window for data checkpoint')
            previous=active.get('data_endpoint_checkpoint')
            if previous is not None and previous!=reference:
                raise ValueError('Replay changed the durable data endpoint')
            active['data_endpoint_checkpoint']=copy.deepcopy(reference)
            self.validate(value); atomic_json(self.path,value)
        return value

    def advance(self,plan):
        digest=validate_window_plan(plan)
        with self.locked():
            value=self.load(); active=value['active_window']
            if (active is None or active['identity_sha256']!=digest
                    or set(active['completed_cells'])!=set(value['cells'])
                    or active.get('data_endpoint_checkpoint') is None):
                raise ValueError('All16 cell commits AND durable data endpoint required')
            value['data_checkpoint']=active['data_endpoint_checkpoint']
            value['next_batch_index']+=len(plan['batches']); value['active_window']=None
            # If crash occurs, atomic write yields either old data+cursor/model
            # transaction or fully advanced data+cursor, never a mixed pair.
            self.validate(value); atomic_json(self.path,value)
        return value
