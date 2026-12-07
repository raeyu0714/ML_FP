import random
import unittest
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from hybrid_persistent_supplier import OrderedSamplerBlocks, PersistentManifestSampler

class BlockTests(unittest.TestCase):
    def test_cached_blocks_match_original(self):
        rng=random.Random(53)
        count=[0]
        def draw():
            count[0]+=1
            return rng.sample(range(100),25)
        cached=OrderedSamplerBlocks(draw,rng.getstate,25,100)
        for start,updates in [(12,2),(14,2),(12,1),(20,4),(0,1)]:
            ref=random.Random(53)
            first,last=start*8,(start+updates)*8
            blocks={};positions=[]
            for n in range((last-1)//25+1):
                indices=ref.sample(range(100),25)
                if (n+1)*25<=first:continue
                blocks[str(n)]=indices
                positions.extend((i,indices[i-n*25]) for i in range(max(first,n*25),min(last,(n+1)*25)))
            self.assertEqual(cached.window(start,updates),(positions,blocks,ref.getstate()))
        self.assertEqual(count[0],8)

class ManifestCompletionTests(unittest.TestCase):
    def test_cold_and_warm_sample_record(self):
        # Exercise the real sample() serialization/record completion path,
        # substituting only the heavyweight archive/pool initialization and
        # original path lookup dependency. No MegaDepth data or GPU required.
        import numpy as np
        import torch
        pool_rows=[{'name':'0000_a','entries':64,'pair_array_sha256':'a'*64,
                    'metadata_sha256':'b'*64},
                   {'name':'0000_b','entries':64,'pair_array_sha256':'c'*64,
                    'metadata_sha256':'b'*64}]
        scene=SimpleNamespace(scene_name='0000_a',
            pairs=np.tile([[0,1]],(64,1)),
            image_paths=['Undistorted_SfM/a.jpg','Undistorted_SfM/b.jpg'],
            depth_paths=['phoenix/a.h5','phoenix/b.h5'],
            intrinsics=np.stack([np.eye(3),np.eye(3)]),
            poses=np.stack([np.eye(4),np.eye(4)]),overlaps=np.ones(64))
        original=ModuleType('ray_cv_official_tiny')
        original.ARCHIVE_SHA='d'*64
        original.ROMA_PIN='e'*40
        original.locate_sample=lambda dataset,index:(scene,index%64)
        original.relative_path=lambda value:value
        rng=random.Random(53)
        sampler=PersistentManifestSampler(pool_rows)
        def initialize(archive,metadata,budget):
            sampler.dataset=range(128)
            sampler.names={'0000'}
            sampler.pool_rows=pool_rows
            sampler.numpy_after_pool_cap=np.random.RandomState(53).get_state()
            sampler.blocks=OrderedSamplerBlocks(lambda:rng.sample(range(128),25),
                rng.getstate,25,128)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,
                {'ray_cv_official_tiny':original}), patch.object(sampler,'initialize',
                side_effect=initialize) as init:
            root=Path(tmp)
            metadata=root/'metadata'; metadata.mkdir()
            for start in (0,1):
                out=root/f'window-{start}';out.mkdir()
                record={'source_commit':'f'*40,'recipe':{}}
                saved=[]
                sampler.sample(root/'unused-archive',out,record,
                    lambda:saved.append(dict(record)),lambda:None,
                    start_update=start,prepared_updates=1,prepared_metadata=metadata)
                manifest=json.loads((out/'sample_manifest.json').read_text())
                self.assertEqual(record['status'],'completed_official_sample_manifest')
                self.assertEqual(record['dataset_pool_count'],2)
                self.assertEqual(record['data_entries_after_native_cap'],128)
                self.assertEqual(record['prepared_batches'],1)
                self.assertEqual(record['prepared_pairs'],8)
                self.assertEqual(record['supplier_v2_cold'],start==0)
                self.assertEqual(record['supplier_v2_new_blocks'],1 if start==0 else 0)
                self.assertEqual(saved[-1]['dataset_pool_count'],2)
                self.assertIn('supplier_v2_manifest_rows_seconds',saved[-1])
                self.assertEqual(manifest['pool_order_and_identity'],pool_rows)
                self.assertEqual(manifest['start_update'],start)
                self.assertEqual([r['position'] for r in manifest['rows']],list(range(start*8,(start+1)*8)))
                self.assertEqual([r['concat_index'] for r in manifest['rows']],
                    random.Random(53).sample(range(128),25)[start*8:(start+1)*8])
                self.assertEqual(record['manifest_sha256'],hashlib.sha256((out/'sample_manifest.json').read_bytes()).hexdigest())
                self.assertTrue((out/'sampling_state.pt').is_file())
                self.assertEqual((out/'native_data/prep_scene_info').resolve(),metadata)
            self.assertEqual(init.call_count,1)

if __name__=='__main__':unittest.main()
