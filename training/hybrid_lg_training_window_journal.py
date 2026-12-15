"""Joint model/data checkpoint transaction for the real training window.

The old v1 fixture ledger intentionally had no producer state. This v2 ledger
requires a durable augmentation RNG/pool/cursor checkpoint and advances it in
the SAME atomic journal write as the common model cursor. An interrupted window
replays from the committed data start, skipping already committed model cells.
"""
import copy
from collections import OrderedDict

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
        self._verified_data=OrderedDict()
        self._verified_supply_artifacts=OrderedDict()
        self._verified_supply_history=[]

    def data_checkpoint(self,ref,progress):
        self.checkpoint(ref)
        from pathlib import Path
        stat=Path(ref['path']).stat()
        signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,
                   ref['sha256'],progress)
        previous=self._verified_data.get(ref['path'])
        if previous is not None and previous[0]==signature:
            self._verified_data.move_to_end(ref['path'])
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
        self._verified_data.move_to_end(ref['path'])
        while len(self._verified_data)>4:self._verified_data.popitem(last=False)
        return copy.deepcopy(state)

    def checkpoint(self,ref):
        result=super().checkpoint(ref)
        # Base cache contains file signatures only. Keep recent endpoints;
        # every evicted reference is re-hashed on its next use.
        cache=self._verified_checkpoints
        key=str(__import__('pathlib').Path(ref['path']).resolve(strict=True))
        if key in cache:
            value=cache.pop(key);cache[key]=value
        while len(cache)>32:cache.pop(next(iter(cache)))
        return result

    def memory_cache_profile(self):
        return dict(data_rng_entries=len(self._verified_data),
                    supplier_signature_entries=len(self._verified_supply_artifacts),
                    model_data_signature_entries=len(self._verified_checkpoints),
                    verified_history_records=len(self._verified_supply_history))

    def cell_specs(self):
        return copy.deepcopy(self._cell_specs)

    def bind_run_descriptor(self,descriptor):
        """Bind the immutable production run identity before window execution."""
        self._validate_run_descriptor(descriptor)
        with self.locked():
            value=self.load()
            existing=value.get('run_descriptor')
            if existing is not None and existing!=descriptor:
                raise ValueError('Run descriptor is immutable; target or source identity changed')
            value['run_descriptor']=copy.deepcopy(descriptor)
            self.validate(value); atomic_json(self.path,value)
        return value

    def _validate_run_descriptor(self,descriptor):
        import re
        from shared_window_plan import canonical_sha
        required={'schema','run_id','recipe_sha256','optimizer_updates_target',
                  'data_cursor_ceiling','model_cursor_origin','initial_manifest_sha256',
                  'initial_acquisition_sha256','initial_data_checkpoint_sha256',
                  'pool_identity_sha256','protocol_sha256','source_commit','source_snapshot',
                  'native_root','metadata_root','metadata_inventory_sha256','xfeat_sha256',
                  'supplier_input_root','supplier_root','window_updates','descriptor_sha256'}
        if not isinstance(descriptor,dict) or set(descriptor)!=required:
            raise ValueError('Complete immutable Hybrid run descriptor required')
        if (descriptor.get('schema')!='hybrid-run-descriptor-v1'
                or not isinstance(descriptor.get('run_id'),str)
                or not descriptor['run_id'].startswith('hybrid-')
                or not re.fullmatch('[0-9a-f]{64}',descriptor.get('descriptor_sha256',''))):
            raise ValueError('Complete immutable Hybrid run descriptor required')
        for key in ('recipe_sha256','initial_manifest_sha256','initial_acquisition_sha256',
                    'initial_data_checkpoint_sha256','pool_identity_sha256','protocol_sha256',
                    'metadata_inventory_sha256','xfeat_sha256'):
            if not isinstance(descriptor[key],str) or not re.fullmatch('[0-9a-f]{64}',descriptor[key]):
                raise ValueError('Invalid descriptor SHA-256: '+key)
        if (not isinstance(descriptor['source_commit'],str)
                or not re.fullmatch('[0-9a-f]{40}',descriptor['source_commit'])):
            raise ValueError('Invalid descriptor source commit')
        for key in ('source_snapshot','native_root','metadata_root','supplier_input_root','supplier_root'):
            if not isinstance(descriptor[key],str) or not descriptor[key]:
                raise ValueError('Invalid descriptor path: '+key)
        if (type(descriptor['optimizer_updates_target']) is not int
                or descriptor['optimizer_updates_target']<1
                or type(descriptor['window_updates']) is not int
                or not 1<=descriptor['window_updates']<=1000
                or type(descriptor['data_cursor_ceiling']) is not int
                or type(descriptor['model_cursor_origin']) is not int
                or descriptor['data_cursor_ceiling']!=descriptor['model_cursor_origin']+descriptor['optimizer_updates_target']):
            raise ValueError('Invalid immutable Hybrid run bounds')
        body={key:value for key,value in descriptor.items() if key!='descriptor_sha256'}
        if canonical_sha(body)!=descriptor['descriptor_sha256']:
            raise ValueError('Hybrid run descriptor SHA mismatch')
        return descriptor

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
            self._validate_run_descriptor(descriptor)
            if (descriptor['recipe_sha256']!=self.recipe_sha
                    or descriptor['model_cursor_origin']!=value['model_cursor_origin']):
                raise ValueError('Run descriptor recipe or model cursor origin differs from journal')
        self.data_checkpoint(value['data_checkpoint'],value['next_batch_index'])
        active=value['active_window']
        supplies=value.get('committed_supplies',[])
        if not isinstance(supplies,list):
            raise ValueError('Committed supplier provenance ledger is corrupt')
        if not supplies and value['next_batch_index']>value['model_cursor_origin']:
            # Legacy v2 journals remain readable, but consumers requiring source
            # recovery must explicitly reject this missing provenance.
            pass
        self._validate_committed_history(supplies,value['next_batch_index'])
        if active is not None and active.get('supply') is not None:
            self._validate_supply(active['supply'],active['identity']['window_sha256'])
        if active is not None and active.get('data_endpoint_checkpoint') is not None:
            if len(active['input_identities'])!=len(active['identity']['batches']):
                raise ValueError('Cannot save data endpoint before all actual inputs are bound')
            end=value['next_batch_index']+len(active['identity']['batches'])
            self.data_checkpoint(active['data_endpoint_checkpoint'],end)

    def initialize(self,initial_states,initial_data,*,start_batch_index=0):
        """Initialize at an exact data cursor with a fresh model-update lineage.

        The data cursor may be nonzero (for example, recovered LG cursor 90523)
        while the Hybrid optimizer starts at zero updates. These are independent
        coordinates: model_cursor_origin records the data cursor at model start.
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

    def _manifest_hash(self,path):
        import hashlib
        from pathlib import Path
        with Path(path).open('rb') as handle:
            return hashlib.file_digest(handle,'sha256').hexdigest()

    def _validate_committed_history(self,supplies,cursor):
        # The driver is the single writer. Check historical records once per
        # process and validate only newly appended records on the hot path.
        # Compare the cached prefix by value so a modified old journal row is
        # never silently accepted. Revalidate active artifacts independently.
        common=min(len(supplies),len(self._verified_supply_history))
        if supplies[:common]!=self._verified_supply_history[:common]:
            raise ValueError('Previously verified committed supply provenance changed')
        # A failed publication may leave the in-memory cache one row ahead;
        # only an unchanged common prefix can be retained in that case.
        if len(supplies)<len(self._verified_supply_history):
            self._verified_supply_history=self._verified_supply_history[:common]
        previous_end=self._verified_supply_history[-1]['end_batch_index'] if common else None
        for row in supplies[common:]:
            if (not isinstance(row,dict) or set(row)!={'start_batch_index','end_batch_index','supply'}
                    or type(row['start_batch_index']) is not int or type(row['end_batch_index']) is not int
                    or (previous_end is not None and row['start_batch_index']!=previous_end)
                    or row['end_batch_index']<=row['start_batch_index']):
                raise ValueError('Committed supplier provenance cursor chain is corrupt')
            self._validate_supply(row['supply'],committed=True)
            self._verified_supply_history.append(copy.deepcopy(row))
            previous_end=row['end_batch_index']
        if supplies and previous_end!=cursor:
            raise ValueError('Committed supplier provenance does not reach journal cursor')

    def _validate_supply(self,supply,window_sha256=None,*,committed=False):
        import hashlib
        import re
        from pathlib import Path
        required={'root','manifest_path','manifest_sha256','acquisition_path','acquisition_sha256','native_data_root'}
        if (not isinstance(supply,dict) or set(supply)!=required
                or any(not isinstance(supply[k],str) or not supply[k] for k in required)
                or (window_sha256 is not None and supply['manifest_sha256']!=window_sha256)
                or any(not re.fullmatch('[0-9a-f]{64}',supply[k])
                       for k in ('manifest_sha256','acquisition_sha256'))):
            raise ValueError('Exact manifest/acquisition/native-root references required')
        root=Path(supply['root']).resolve(strict=True)
        for path_key,sha_key in (('manifest_path','manifest_sha256'),('acquisition_path','acquisition_sha256')):
            candidate=Path(supply[path_key])
            if candidate.is_symlink(): raise ValueError('Supplier artifact cannot be symlink')
            path=candidate.resolve(strict=True)
            path.relative_to(root)
            if not path.is_file(): raise ValueError('Supplier artifact must be a regular file')
            stat=path.stat()
            signature=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,supply[sha_key])
            if self._verified_supply_artifacts.get(str(path))!=signature:
                with path.open('rb') as handle:
                    digest=hashlib.file_digest(handle,'sha256').hexdigest()
                if digest!=supply[sha_key]: raise ValueError('Supplier artifact SHA mismatch')
                self._verified_supply_artifacts[str(path)]=signature
            self._verified_supply_artifacts.move_to_end(str(path))
            while len(self._verified_supply_artifacts)>16:self._verified_supply_artifacts.popitem(last=False)
        native=Path(supply['native_data_root'])
        if native.is_symlink() or native!=root/'native_data':
            raise ValueError('Native data root must be the exact nonsymlink window child')
        # LG releases only consumed generated bodies after switching producer.
        # Historical manifests/receipts remain durable; active inputs must exist.
        if not committed or native.exists():
            if not native.resolve(strict=True).is_dir():
                raise ValueError('Native data root must be an existing directory')
            native.resolve(strict=True).relative_to(root)
        return supply

    def bind_active_supply(self,plan,supply):
        """Persist exact immutable source artifacts before consuming a window."""
        digest=validate_window_plan(plan)
        self._validate_supply(supply,plan['window_sha256'])
        with self.locked():
            value=self.load(); active=value['active_window']
            if active is None or active['identity_sha256']!=digest:
                raise ValueError('Wrong active plan for supplier provenance')
            previous=active.get('supply')
            if previous is not None and previous!=supply:
                raise ValueError('Active supplier provenance changed; refusing resample or substitution')
            active['supply']=copy.deepcopy(supply)
            self.validate(value); atomic_json(self.path,value)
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
                    or active.get('data_endpoint_checkpoint') is None
                    or active.get('supply') is None):
                raise ValueError('Supplier provenance, all declared cell commits AND durable data endpoint required')
            start=value['next_batch_index']; end=start+len(plan['batches'])
            records=value.setdefault('committed_supplies',[])
            if records and records[-1]['end_batch_index']!=start:
                raise ValueError('Committed supply provenance does not reach active window start')
            records.append(dict(start_batch_index=start,end_batch_index=end,
                                supply=copy.deepcopy(active['supply'])))
            value['data_checkpoint']=active['data_endpoint_checkpoint']
            value['next_batch_index']=end
            value['active_window']=None
            self.validate(value); atomic_json(self.path,value)
        return value
