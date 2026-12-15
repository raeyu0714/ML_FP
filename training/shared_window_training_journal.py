"""Joint model/data checkpoint transaction for the real training window.

The old v1 fixture ledger intentionally had no producer state. This v2 ledger
requires a durable augmentation RNG/pool/cursor checkpoint and advances it in
the SAME atomic journal write as the common model cursor. An interrupted window
replays from the committed data start, skipping already committed model cells.
"""
import copy

from shared_window_journal import WindowJournal,atomic_json
from shared_window_plan import BATCH_PAIRS,FULL_UPDATES,validate_cell_specs,validate_window_plan
from shared_window_rng import rng_digest


class TrainingWindowJournal(WindowJournal):
    def __init__(self,root,recipe_sha256,*,protocol_sha256,pool_sha256,data_loader,cell_specs=None):
        self._cell_specs=[{'cell_id':'hybrid_native','trainable':True}] if cell_specs is None else list(cell_specs)
        validate_cell_specs(self._cell_specs)
        super().__init__(root,recipe_sha256,cell_specs=self._cell_specs)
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

    def cell_specs(self):
        return copy.deepcopy(self._cell_specs)

    def bind_run_descriptor(self,descriptor):
        """Bind immutable run policy before any optimizer work begins."""
        import re
        from shared_window_plan import canonical_sha
        if (not isinstance(descriptor,dict) or descriptor.get('schema')!='hybrid-run-descriptor-v1'
                or not isinstance(descriptor.get('run_id'),str)
                or not re.fullmatch('[0-9a-f]{64}',descriptor.get('descriptor_sha256',''))):
            raise ValueError('Complete immutable Hybrid run descriptor required')
        body={key:value for key,value in descriptor.items() if key!='descriptor_sha256'}
        if canonical_sha(body)!=descriptor['descriptor_sha256']:
            raise ValueError('Hybrid run descriptor SHA mismatch')
        with self.locked():
            value=self.load()
            existing=value.get('run_descriptor')
            if existing is not None and existing!=descriptor:
                raise ValueError('Run descriptor is immutable; target or source identity changed')
            value['run_descriptor']=copy.deepcopy(descriptor)
            self.validate(value); atomic_json(self.path,value)
        return value

    def validate(self,value):
        if value.get('schema')!='shared-training-window-journal-v2':
            raise ValueError('Training requires v2 joint model/data ledger; no implicit v1 migration')
        # Retain all existing model/pair/input/commit/hash invariants.
        shadow=dict(value,schema='shared-window-journal-v1')
        super().validate(shadow)
        if (value.get('cell_contract_sha256')!=self.cell_contract_sha256
                or type(value.get('model_cursor_origin')) is not int
                or not 0<=value['model_cursor_origin']<=value['next_batch_index']
                or value.get('model_updates_base')!=0):
            raise ValueError('Joint journal cell contract or model progress origin mismatch')
        descriptor=value.get('run_descriptor')
        if descriptor is not None:
            import re
            from shared_window_plan import canonical_sha
            if (not isinstance(descriptor,dict) or descriptor.get('schema')!='hybrid-run-descriptor-v1'
                    or not re.fullmatch('[0-9a-f]{64}',descriptor.get('descriptor_sha256',''))
                    or canonical_sha({k:v for k,v in descriptor.items() if k!='descriptor_sha256'})
                       !=descriptor['descriptor_sha256']
                    or descriptor.get('model_cursor_origin')!=value['model_cursor_origin']
                    or descriptor.get('recipe_sha256')!=self.recipe_sha):
                raise ValueError('Persisted run descriptor does not bind journal lineage')
        if value.get('run_descriptor') is not None:
            import re
            from shared_window_plan import canonical_sha
            descriptor=value['run_descriptor']
            if (not isinstance(descriptor,dict) or descriptor.get('schema')!='hybrid-run-descriptor-v1'
                    or not re.fullmatch('[0-9a-f]{64}',descriptor.get('descriptor_sha256',''))
                    or canonical_sha({k:v for k,v in descriptor.items() if k!='descriptor_sha256'})
                       !=descriptor['descriptor_sha256']):
                raise ValueError('Persisted Hybrid run descriptor is corrupt')
        self.data_checkpoint(value['data_checkpoint'],value['next_batch_index'])
        active=value['active_window']
        if active is not None and active.get('supply') is not None:
            import re
            supply=active['supply']
            required={'root','manifest_path','manifest_sha256','acquisition_path','acquisition_sha256','native_data_root'}
            if (not isinstance(supply,dict) or set(supply)!=required
                    or supply['manifest_sha256']!=active['identity']['window_sha256']
                    or any(not isinstance(supply[k],str) or not supply[k] for k in required)
                    or any(not re.fullmatch('[0-9a-f]{64}',supply[k])
                           for k in ('manifest_sha256','acquisition_sha256'))):
                raise ValueError('Persisted active supplier provenance is corrupt')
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
            if set(initial_states)!={s['cell_id'] for s in self.cell_specs()}:
                raise ValueError('All declared durable states required at the declared common start')
            value=dict(schema='shared-training-window-journal-v2',recipe_sha256=self.recipe_sha,
                       cell_contract_sha256=self.cell_contract_sha256,
                       next_batch_index=start_batch_index,model_cursor_origin=start_batch_index,
                       model_updates_base=0,active_window=None,
                       data_checkpoint=copy.deepcopy(initial_data),cells={})
            for spec in self.cell_specs():
                value['cells'][spec['cell_id']]=dict(trainable=spec['trainable'],updates=0,
                    pair_exposures=0,
                    checkpoint=self.checkpoint(initial_states[spec['cell_id']]))
            self.validate(value); atomic_json(self.path,value)
        return value

    def committed_data_state(self):
        value=self.load()
        return self.data_checkpoint(value['data_checkpoint'],value['next_batch_index'])

    def bind_active_supply(self,plan,supply):
        """Persist exact immutable source artifacts before consuming a window."""
        import re
        digest=validate_window_plan(plan)
        required={'root','manifest_path','manifest_sha256','acquisition_path','acquisition_sha256','native_data_root'}
        if (not isinstance(supply,dict) or set(supply)!=required
                or any(not isinstance(supply[k],str) or not supply[k] for k in required)
                or not re.fullmatch('[0-9a-f]{64}',supply['manifest_sha256'])
                or not re.fullmatch('[0-9a-f]{64}',supply['acquisition_sha256'])
                or supply['manifest_sha256']!=plan['window_sha256']):
            raise ValueError('Exact manifest/acquisition/native-root references required for active window')
        with self.locked():
            value=self.load(); active=value['active_window']
            if active is None or active['identity_sha256']!=digest:
                raise ValueError('Wrong active plan for supplier provenance')
            previous=active.get('supply')
            if previous is not None and previous!=supply:
                raise ValueError('Active supplier provenance changed; refusing resample or substitution')
            active['supply']=copy.deepcopy(supply)
            self.validate(value); atomic_json(self.path,value)
        return value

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
                raise ValueError('All declared cell commits AND durable data endpoint required')
            value['data_checkpoint']=active['data_endpoint_checkpoint']
            value['next_batch_index']+=len(plan['batches']); value['active_window']=None
            # If crash occurs, atomic write yields either old data+cursor/model
            # transaction or fully advanced data+cursor, never a mixed pair.
            self.validate(value); atomic_json(self.path,value)
        return value
