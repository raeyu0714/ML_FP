"""CPU-only tests for R3 replay lifecycle, bounded verification and memory policy."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from hybrid_lg_training_window_journal import TrainingWindowJournal
from hybrid_window_orchestrator import HybridWindowOrchestrator
from hybrid_memory_monitor import cgroup_snapshot,should_pause,settings,GIB
from shared_window_rng import rng_digest
from shared_window_plan import canonical_sha

def write(path,data):
    raw=json.dumps(data,sort_keys=True).encode()
    path.write_bytes(raw)
    return {'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}

class RecoveryTests(unittest.TestCase):
    def test_interrupted_replay_followed_by_new_windows(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,
                {'HYBRID_ASYNC_RECLAIM':'0','HYBRID_RECLAIM_SUPPLY':'0','HYBRID_DECODE_WORKERS':'0'}):
            root=Path(tmp);jr=root/'journal';jr.mkdir()
            supplier_root=root/'supplier';supplier_root.mkdir()
            source=root/'initial';source.mkdir()
            protocol=canonical_sha('protocol');pool=canonical_sha('pool')
            def data(i):
                rng={'cursor':i}
                return write(jr/f'data-{i}.json',dict(schema='shared-author-decoder-state-v1',
                    protocol_sha256=protocol,pool_identity_sha256=pool,next_batch_index=i,
                    rng=rng,rng_sha256=rng_digest(rng)))
            def model(i):return write(jr/f'model-{i}.json',{'updates':i})
            journal=TrainingWindowJournal(jr,canonical_sha('recipe'),protocol_sha256=protocol,
                pool_sha256=pool,data_loader=lambda ref,progress:json.loads(Path(ref['path']).read_text()))
            journal.initialize({'hybrid_native':model(0)},data(0))
            supplies=[];plans=[]
            for i in range(40):
                folder=supplier_root/f'window-{i:06d}';folder.mkdir()
                native=folder/'native_data';native.mkdir()
                (native/'Undistorted_SfM').mkdir();(native/'phoenix').mkdir()
                m=write(folder/'manifest.json',dict(start_update=i,prepared_updates=1))
                a=write(folder/'acquisition.json',dict(native_data_root=str(native)))
                supplies.append(dict(root=str(folder),manifest_path=m['path'],manifest_sha256=m['sha256'],
                    acquisition_path=a['path'],acquisition_sha256=a['sha256'],native_data_root=str(native)))
                plans.append(dict(window_sha256=m['sha256'],start_batch_index=i,batches=[
                    dict(window_sha256=m['sha256'],batch_index=i,pair_ids=[f'{i}-{j}' for j in range(8)],
                         augmentation_sha256='a'*64)]))
            plan=plans[0]
            journal.begin(plan);journal.bind_active_supply(plan,supplies[0])
            ident=dict(plan['batches'][0],input_sha256='b'*64)
            journal.bind_batch(plan,ident)
            before=journal.path.read_bytes()
            class Producer:
                active_sha=plan['window_sha256']
                cursor=0
                def window_identity(self):return self.active_sha
                def switch_window(self,manifest,sha,root):
                    self.active_sha=sha;self.cursor=manifest['start_update']
                def plan(self,count):return plans[self.cursor]
            class Supplier:
                def acquire(self,start,updates):return supplies[start]
            def loader(path,digest):
                raw=Path(path).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==digest
                return json.loads(raw)
            class Controller:
                def __init__(self,producer,fail):self.producer=producer;self.fail=fail
                def run_window(self,p):
                    i=p['start_batch_index']
                    identity=dict(p['batches'][0],input_sha256='b'*64)
                    journal.bind_batch(p,identity)
                    if self.fail:raise RuntimeError('injected before commit')
                    journal.commit_cell('hybrid_native',p,model(i+1),optimizer_updates=1)
                    journal.commit_data_endpoint(p,data(i+1))
                    journal.advance(p);self.producer.cursor=i+1
                    return {'next_batch_index':i+1}
            def coordinator(fail):
                p=Producer()
                c=HybridWindowOrchestrator(supplier=Supplier(),producer=p,
                    controller_factory=lambda prod:Controller(prod,fail),
                    manifest_loader=loader,acquisition_loader=loader,
                    verify_acquired=lambda a,m,s,r:a['native_data_root'],
                    start=0,window_updates=1,supplier_run_root=supplier_root,initial_owned_root=source)
                c.journal=journal;c.current=supplies[0]
                c.initial_supply_root=source/'never-used'
                return c
            with self.assertRaisesRegex(RuntimeError,'injected'):
                coordinator(True).run(windows=2,total_updates=40)
            self.assertEqual(before,journal.path.read_bytes())
            c=coordinator(False)
            result=c.run(windows=40,total_updates=40)
            self.assertEqual([r['next_batch_index'] for r in result],list(range(1,41)))
            self.assertEqual(journal.load()['cells']['hybrid_native']['updates'],40)
            self.assertIsNone(journal.load()['active_window'])
            self.assertEqual(len(journal.load()['committed_supplies']),40)
            self.assertEqual(len(c.window_hashes),1)
            self.assertEqual(len(c.native_roots),1)
            profile=journal.memory_cache_profile()
            self.assertLessEqual(profile['data_rng_entries'],4)
            self.assertLessEqual(profile['supplier_signature_entries'],16)
            self.assertLessEqual(profile['model_data_signature_entries'],32)
            self.assertEqual(profile['verified_history_records'],40)
            # Evicted historical references must still undergo real SHA checks.
            ref=data(0);Path(ref['path']).write_bytes(b'x'*ref['bytes'])
            with self.assertRaises(ValueError):journal.data_checkpoint(ref,0)

    def test_cgroup_working_set_and_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'memory.current').write_text(str(23*GIB))
            (root/'memory.max').write_text(str(24*GIB))
            (root/'memory.stat').write_text(f'inactive_file {GIB}\nanon {8*GIB}\nshmem {4*GIB}\n')
            (root/'memory.events').write_text('oom 0\noom_kill 0\n')
            row=cgroup_snapshot(root)
            self.assertEqual(row['working_set_bytes'],22*GIB)
            self.assertEqual(row['headroom_bytes'],2*GIB)
            self.assertTrue(should_pause(row,3*GIB))
            self.assertFalse(should_pause(row,0))
            self.assertFalse(should_pause(row,GIB))
            self.assertEqual(row['stat_bytes']['shmem'],4*GIB)
        with self.assertRaises(ValueError):settings({'HYBRID_MEMORY_PAUSE_MIB':'1024'})

if __name__=='__main__':unittest.main()
