"""Actual author dataset/augmentation adapter for qualified staged windows.

No downloader, alternate pairs, hand-written augmentation or full-window RAM
cache. The caller must provide verified acquisition/geometry/pool bindings.
"""
import copy
import hashlib
import os
from pathlib import Path
import re

from shared_window_plan import canonical_sha,validate_window_plan,BATCH_PAIRS
from shared_window_rng import IndependentRNG,RNGBackend,rng_digest
from tiny_staged_manifest import (validate_pool_metadata,verify_batch_paths,window_rows)

DATA_PROTOCOL=dict(schema='shared-author-tiny-data-v1',seed=53,batch_pairs=8,
                   input_hw=[768,1024],shake_t=32,horizontal_flip=True,
                   rot_prob=0,normalize=False,scope='official full capped pools',
                   rng='isolated Python NumPy TorchCPU stream; persistent across windows',
                   loader='author getitem and torch default_collate in exact manifest order')


def ordered_pair_id(row):
    """Direction and source scene are part of the exposure, not only basename."""
    return canonical_sha(dict(scene=row['scene'],pool=row['pool'],
                              concat_index=row['concat_index'],position=row['position'],
                              endpoints=[e['image_path'] for e in row['endpoints']]))


class NativeWindowDecoder:
    def __init__(self,dataset,manifest,manifest_sha256,*,stream,collate,check,
                 start_update=0,state=None):
        self.dataset=dataset; self.manifest=copy.deepcopy(manifest)
        if not re.fullmatch('[0-9a-f]{64}',manifest_sha256 or ''):
            raise ValueError('Exact qualified manifest SHA required')
        self.manifest_sha=manifest_sha256; self.stream=stream
        self.collate=collate; self.check=check; self.failed=False
        # Validate manifest/capped sampler before any research body is opened.
        self.base=manifest.get('start_update',0)
        self.prepared=manifest['prepared_updates']
        self.rows,_=window_rows(self.manifest,self.base,self.prepared)
        self._rows(start_update,1)
        self.next_batch=start_update
        if state is not None:
            if (state.get('schema')!='shared-author-decoder-state-v1'
                    or state.get('protocol_sha256')!=canonical_sha(DATA_PROTOCOL)
                    or state.get('pool_identity_sha256')!=canonical_sha(manifest['pool_order_and_identity'])
                    or state.get('next_batch_index')!=start_update
                    or state.get('rng_sha256')!=rng_digest(state['rng'])
                    or rng_digest(stream.state_dict())!=state['rng_sha256']):
                raise ValueError('Data checkpoint protocol/cursor/pools/RNG mismatch')
        elif start_update!=0:
            raise ValueError('Later windows require a saved data RNG, never reseed at window start')

    def checkpoint(self):
        if self.failed: raise RuntimeError('Failed decoder cannot publish advanced data state')
        rng=self.stream.state_dict()
        return dict(schema='shared-author-decoder-state-v1',protocol_sha256=canonical_sha(DATA_PROTOCOL),
                    pool_identity_sha256=canonical_sha(self.manifest['pool_order_and_identity']),
                    next_batch_index=self.next_batch,rng=rng,rng_sha256=rng_digest(rng))

    def _rows(self,start,updates):
        if (type(start) is not int or type(updates) is not int or not 1<=updates<=1000
                or start<self.base or start+updates>self.base+self.prepared):
            raise ValueError('Requested native batches outside exact qualified staged window')
        low=(start-self.base)*8
        return self.rows[low:low+updates*8]

    def plan(self,updates):
        rows=self._rows(self.next_batch,updates)
        requests=[]
        # Augmentation identity describes the persistent stream from the saved
        # window-start state. Actual transformed input SHA is bound after decode.
        lineage=self.stream.digest()
        for offset in range(updates):
            index=self.next_batch+offset
            requests.append(dict(window_sha256=self.manifest_sha,batch_index=index,
                pair_ids=[ordered_pair_id(r) for r in rows[offset*8:(offset+1)*8]],
                augmentation_sha256=canonical_sha(dict(protocol=DATA_PROTOCOL,
                    window_start_rng=lineage,start_batch=self.next_batch,batch_index=index))))
        value=dict(window_sha256=self.manifest_sha,start_batch_index=self.next_batch,batches=requests)
        validate_window_plan(value)
        return value

    def __call__(self,index):
        if self.failed: raise RuntimeError('Decoder failed; restore preceding committed data state')
        if index!=self.next_batch: raise ValueError('No skipped/repeated/out-of-order decode')
        rows=self._rows(index,1)
        self.check()
        try:
            with self.stream.scope():
                # Author getitem performs resize, joint translation, depth and
                # intrinsic updates and joint flip. Do NOT augment images only.
                result=self.collate([self.dataset[r['concat_index']] for r in rows])
                verify_batch_paths(list(zip(result['im_A_path'],result['im_B_path'])),rows)
            self.next_batch+=1
            self.check()
            return result
        except Exception:
            self.failed=True
            raise


def build_native_decoder(native_root,manifest,manifest_sha256,metadata_hashes,check,
                         *,start_update=0,state=None):
    """Use real pinned author's pools; require interpreter hash seed before import.

    native_root must already resolve to qualified image/depth and metadata roots.
    Source/whole-content/geometry qualification is the enclosing entry's gate.
    """
    import torch
    from torch.utils.data._utils.collate import default_collate
    from romatch.datasets.megadepth import MegadepthBuilder
    if os.environ.get('PYTHONHASHSEED')!='53':
        raise ValueError('PYTHONHASHSEED53 must be set when starting interpreter')
    stream=IndependentRNG(RNGBackend(torch=torch,cuda=False),seed=53)
    root=Path(native_root)
    present={p.name for p in (root/'prep_scene_info').iterdir()}
    if present!=set(metadata_hashes):
        raise ValueError('Unpinned/missing metadata directory entries; refuse unverified pickle')
    # Verify fixed metadata bytes before np.load(... allow_pickle=True).
    for name,digest in metadata_hashes.items():
        check()
        if Path(name).name!=name: raise ValueError('Unsafe metadata basename')
        path=root/'prep_scene_info'/name
        if path.is_symlink() or not path.is_file(): raise ValueError('Metadata file must be regular')
        with path.open('rb') as handle:
            if hashlib.file_digest(handle,'sha256').hexdigest()!=digest:
                raise ValueError('Pinned metadata bytes changed')
    with stream.scope():
        mega=MegadepthBuilder(str(root),loftr_ignore=True,imc21_ignore=True)
        common=dict(split='train_loftr',shake_t=32,use_horizontal_flip_aug=True,
                    rot_prob=0,ht=768,wt=1024,normalize=False)
        dataset=torch.utils.data.ConcatDataset(
            mega.build_scenes(min_overlap=.01,**common)+mega.build_scenes(min_overlap=.35,**common))
        validate_pool_metadata(manifest,dataset,metadata_hashes,check)
    if state is not None:
        stream=IndependentRNG(RNGBackend(torch=torch,cuda=False),state=state['rng'])
    return NativeWindowDecoder(dataset,manifest,manifest_sha256,stream=stream,
                               collate=default_collate,check=check,start_update=start_update,state=state)
