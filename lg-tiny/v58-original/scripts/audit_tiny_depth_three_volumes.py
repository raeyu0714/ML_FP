"""Audit three retained HF gzip volumes as one prefix, extracting only fixed depth files.

This is a bounded data-qualification diagnostic.  It never changes the source
volumes, does not download or train, and does not reorder the official pairs.
All retained volumes are continuations of the same gzip stream; they are read
through a chained file object rather than treated as independent archives.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import datetime
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import resource
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time

ROOT = Path('/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results')
RUN = 'g2l-ray-tiny-depth-three-volume-audit-20261009-v1'
OLD_ACQ = ROOT/'g2l-ray-tiny-indexed-acquisition-20261008-v9'
PREFIX = ROOT/'g2l-ray-tiny-depth-prefix-audit-20261009-v1'
PART00 = ROOT/'official-tiny-depth-hf-part00-v1/MegaDepth_v1.tar.gz.part-00'
PART01 = ROOT/'official-tiny-depth-hf-next-volumes-v2/MegaDepth_v1.tar.gz.part-01'
PART02 = ROOT/'official-tiny-hf-third-volume-v6/MegaDepth_v1.tar.gz.part-02'
PART00_SHA = '32e05ecbbb4c42627474654e9b06f954add44269941c49c560b1d649c76c9ab1'
PART01_SHA = '8fd8024027e5de6a2ed4a3a74b1cf986b5f2cbaeab68d9d6c42e1568d9b7e553'
PART02_SHA = 'af728a8b3bff96cfa00f5291c71503c87f174c620e8f0191871b51c31a28a87d'
PART_BYTES = 45*2**30
CAP_NEW = 8*2**30
RESERVE = 20*2**30
SECONDS = 7200


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def ordinary(path):
    path = Path(path)
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError('Expected nonsymlink regular source file: '+str(path))
    return path


def digest(path, budget=lambda: None):
    h = hashlib.sha256()
    with ordinary(path).open('rb') as f:
        while chunk := f.read(4*2**20):
            budget(); h.update(chunk)
    return h.hexdigest()


def canonical(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError('Unsafe tar member')
    if 'phoenix' not in p.parts:
        return None
    return PurePosixPath(*p.parts[p.parts.index('phoenix'):]).as_posix()


class ChainReader:
    """Readable/tellable concatenation; no merged temporary archive is made."""
    def __init__(self, paths):
        self.paths = [ordinary(p) for p in paths]
        self.index = 0
        self.handles = []
        self.position = 0
        self.sizes = [p.stat().st_size for p in self.paths]

    def __enter__(self):
        self.handles = [p.open('rb') for p in self.paths]
        return self

    def __exit__(self, *args):
        for f in self.handles:
            f.close()

    def tell(self):
        return self.position

    def read(self, size=-1):
        if size is None or size < 0:
            size = sum(self.sizes)-self.position
        out = bytearray()
        while size and self.index < len(self.handles):
            chunk = self.handles[self.index].read(size)
            if chunk:
                out += chunk; self.position += len(chunk); size -= len(chunk)
            else:
                self.index += 1
        return bytes(out)

    def read1(self, size=-1):
        return self.read(size)


class CheckedReader:
    def __init__(self, source, check): self.source, self.check = source, check
    def read(self, size): self.check(); return self.source.read1(size)


def scan_chain(paths, required, destination, inventory, record, check, prior):
    complete = {}
    inventory.execute('CREATE TABLE members (name TEXT, canonical TEXT, offset INTEGER, bytes INTEGER, regular INTEGER)')
    record.update(members_seen=0, uncompressed_last_complete_offset=0,
                  compressed_bytes_read=0, boundary_kind=None, extracted_files=[])
    with ChainReader(paths) as chain, gzip.GzipFile(fileobj=chain, mode='rb') as decoder:
        try:
            with tarfile.open(fileobj=CheckedReader(decoder, check), mode='r|', bufsize=2**20) as archive:
                for member in archive:
                    check()
                    path = canonical(member.name)
                    if len(member.name.encode()) > 4096 or member.size < 0:
                        raise ValueError('Oversize member name or negative size')
                    inventory.execute('INSERT INTO members VALUES (?,?,?,?,?)',
                        (member.name, path, member.offset_data, member.size, int(member.isfile())))
                    record['members_seen'] += 1
                    record['last_member'] = member.name
                    record['compressed_bytes_read'] = chain.tell()
                    # A path already extracted from part00 is parsed again but never overwritten.
                    if path in required and path not in prior and path not in complete:
                        if not member.isfile() or member.size <= 0:
                            raise ValueError('Selected depth is nonregular/empty')
                        if record['extracted_bytes']+member.size > CAP_NEW:
                            raise RuntimeError('8GiB new extraction cap reached')
                        target = destination/path
                        target.parent.mkdir(parents=True, exist_ok=True)
                        temporary = target.with_name(target.name+'.partial')
                        h, count = hashlib.sha256(), 0
                        with archive.extractfile(member) as src, temporary.open('xb') as dst:
                            while chunk := src.read(2**20):
                                check()
                                if record['extracted_bytes']+len(chunk) > CAP_NEW:
                                    raise RuntimeError('8GiB new extraction cap reached')
                                dst.write(chunk); h.update(chunk); count += len(chunk)
                                record['extracted_bytes'] += len(chunk)
                        if count != member.size or target.exists():
                            raise ValueError('Incomplete selected member or target collision')
                        temporary.rename(target)
                        complete[path] = {'path':path,'bytes':count,'sha256':h.hexdigest(),
                                          'local_path':str(target),'archive_member':member.name,
                                          'volume_index':len(paths)-1}
                        record['extracted_files'] = list(complete.values())
                    next_offset = member.offset_data + ((member.size+511)//512)*512
                    while archive.fileobj.tell() < next_offset:
                        check(); archive.fileobj.read(min(2**20, next_offset-archive.fileobj.tell()))
                    record['uncompressed_last_complete_offset'] = next_offset
                    if record['members_seen'] % 128 == 0: inventory.commit()
            record['boundary_kind'] = 'unexpected_early_tar_end'
            raise ValueError('Tar ended before expected multi-volume gzip continuation')
        except EOFError as exc:
            if (chain.tell() != sum(ordinary(p).stat().st_size for p in paths)
                    or 'Compressed file ended before the end-of-stream marker' not in str(exc)):
                raise
            record['boundary_kind'] = 'expected_incomplete_gzip_prefix'
            record['boundary_message'] = str(exc)
        finally:
            record['compressed_bytes_read'] = chain.tell(); inventory.commit()
    return complete


def run(commit, hashes):
    started = time.monotonic(); out = ROOT/RUN
    out.mkdir(exist_ok=False); data = out/'native_data'; data.mkdir()
    record = {'schema':'tiny-depth-three-volume-audit-v1','status':'running','run_id':RUN,
              'source_commit':commit,'module_sha256':hashes,'started_at_utc':utc(),
              'steps':[],'extracted_bytes':0,'pairs':[],'AUC_measured':False,
              'optimizer_updates':0,'full_archive_integrity_verified':False,
              'decoder_resume_verified':False,'input_volumes_retained':True,
              'budget':{'worker_seconds':SECONDS,'new_depth_bytes':CAP_NEW,
                        'shared_reserve_bytes':RESERVE,'cpu':2,'ray_gpu_resource_reserved':1}}
    last_check=[0.]; last_save=[0.]
    def save():
        tmp=out/'.result.json.tmp'; tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); tmp.replace(out/'result.json')
    def check():
        now=time.monotonic()
        if now-started>SECONDS: raise TimeoutError('Two-hour worker budget reached')
        if now-last_check[0]>1:
            last_check[0]=now
            if shutil.disk_usage(ROOT).free < RESERVE+2**20: raise RuntimeError('Shared reserve below20GiB')
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 7*2**30: raise RuntimeError('Host7GiB cap reached')
        if now-last_save[0]>=30:
            last_save[0]=now; record['wall_seconds']=now-started; save()
            print('TINY_THREE_PROGRESS='+json.dumps({k:record.get(k) for k in ('active_step','wall_seconds','members_seen','compressed_bytes_read','extracted_bytes','last_member')}),flush=True)
    @contextmanager
    def step(name):
        item={'name':name,'started_at_utc':utc(),'status':'running'}; record['steps'].append(item); record['active_step']=name; tick=time.monotonic(); save(); print('TINY_THREE_STEP_START='+json.dumps(item),flush=True)
        try: yield; item['status']='completed'
        except BaseException: item['status']='failed_or_interrupted'; raise
        finally: item.update(ended_at_utc=utc(),seconds=time.monotonic()-tick); save(); print('TINY_THREE_STEP_END='+json.dumps(item),flush=True)
    save()
    try:
        with step('01_space_volume_identity_and_fixed_manifest'):
            check(); free=shutil.disk_usage(ROOT).free; record['shared_free_bytes_before']=free
            if free < RESERVE+CAP_NEW+128*2**20: raise RuntimeError('Insufficient space for8GiB cap+20GiB reserve')
            from ray_cv_acquire_tiny import validate_manifest, MANIFEST_SHA
            old=json.loads(ordinary(OLD_ACQ/'result.json').read_text()); raw=ordinary(OLD_ACQ/'sample_manifest.json').read_bytes(); manifest,required=validate_manifest(raw)
            if old['run_id'] != OLD_ACQ.name: raise ValueError('Original acquisition identity changed')
            root=Path(old['native_data_root']); root.resolve().relative_to(ROOT.resolve())
            if not root.is_dir() or root.is_symlink(): raise ValueError('Invalid retained native root')
            # The prior owned result directory may be exposed through a platform
            # symlink.  Permit only this evidence JSON after resolving it inside
            # the same persistent ROOT; source volumes remain nonsymlink-gated.
            prefix_result=(PREFIX/'result.json').resolve()
            prefix_result.relative_to(ROOT.resolve())
            if not prefix_result.is_file(): raise ValueError('Retained prefix result is not a regular file')
            pref=json.loads(prefix_result.read_text())
            if pref.get('status')!='completed_partial_prefix_with_native_geometry': raise ValueError('Part00 prefix result not qualified')
            record.update(manifest_sha256=MANIFEST_SHA,fixed_pairs=800,required_depths=len(required['depth']),required_images=len(required['image']),original_native_root=str(root),prefix_run_id=pref['run_id'])
            prior={x['path']:x for x in pref['extracted_files']}; existing={x['path']:x for x in old['files']}
            record['prior_prefix_depths']=len(prior); record['retained_files']=len(existing)
            if len(prior)!=307: raise ValueError('Unexpected part00 extracted depth count')
        with step('02_recheck_both_volume_size_and_sha256'):
            for path, expected in ((PART00,PART00_SHA),(PART01,PART01_SHA),(PART02,PART02_SHA)):
                if ordinary(path).stat().st_size != PART_BYTES or digest(path,check)!=expected: raise ValueError('Pinned volume size/SHA differs')
            record.update(part00_bytes=PART_BYTES,part01_bytes=PART_BYTES,part02_bytes=PART_BYTES,part00_sha256=PART00_SHA,part01_sha256=PART01_SHA,part02_sha256=PART02_SHA,volumes_sha_verified=True)
        with step('03_single_pass_chained_inventory_and_selective_depth_extraction'):
            db=sqlite3.connect(out/'members.sqlite')
            try: extracted=scan_chain([PART00,PART01,PART02],required['depth'],data,db,record,check,set(prior))
            finally: db.close()
        with step('04_h5_rgb_endpoint_and_pair_coverage'):
            import numpy as np, h5py
            from PIL import Image
            depths={}; images={}; h5_evidence=[]
            for path in sorted(required['depth']):
                check(); item=extracted.get(path) or prior.get(path) or existing.get(path)
                if item is None: continue
                source=Path(item['local_path']) if (path in extracted or path in prior) else root/path
                if ordinary(source).stat().st_size!=item['bytes'] or digest(source,check)!=item['sha256']: raise ValueError('Depth hash changed')
                with h5py.File(source,'r') as f:
                    if 'depth' not in f or f['depth'].ndim!=2: raise ValueError('Invalid H5 depth')
                    d=f['depth'][:]
                    if not np.isfinite(d).all() or np.any(d<0) or not np.any(d>0): raise ValueError('Invalid H5 values')
                    h5_evidence.append({'path':path,'shape_hw':list(d.shape),'positive_pixels':int((d>0).sum()),'dtype':str(d.dtype)})
                depths[path]=source; target=data/path; target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists(): target.symlink_to(source)
            for path in sorted(required['image']):
                check(); item=existing.get(path)
                if item is None: continue
                source=root/path
                if ordinary(source).stat().st_size!=item['bytes'] or digest(source,check)!=item['sha256']: raise ValueError('RGB hash changed')
                with Image.open(source) as im: im.load(); images[path]=list(im.size)
                target=data/path; target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists(): target.symlink_to(source)
            covered=[row for row in manifest['rows'] if all(e['depth_path'] in depths for e in row['endpoints'])]
            record.update(verified_h5_files=len(depths),verified_rgb_files=len(images),h5_evidence=h5_evidence,fixed_pairs_with_both_depths=len(covered),fixed_pair_coverage_fraction=len(covered)/800,missing_depth_paths=sorted(required['depth']-depths.keys()),covered_pair_positions=[r['position'] for r in covered],new_depth_files=len(extracted))
        with step('05_native_camera_and_geometry_subset'):
            from ray_cv_tiny_geometry import validate_metadata_rows,scene_info_from_row,geometry_counts,SCALES,ROMA_PIN
            metadata=ROOT/'g2l-ray-official-tiny-sampler-20261007-v1/native_data/prep_scene_info'; record['metadata_scenes_checked']=validate_metadata_rows(manifest,metadata,check)
            native=Path('/home/VLLab_Rae/G2L/third_party/RoMa'); git=['git','-c','safe.directory='+str(native),'-C',str(native)]
            if subprocess.check_output(git+['rev-parse','HEAD'],text=True,timeout=10).strip()!=ROMA_PIN or subprocess.check_output(git+['status','--porcelain'],timeout=10).strip(): raise ValueError('Native RoMa source not pinned/clean')
            record.update(official_source_commit=ROMA_PIN,geometry_function='romatch.utils.utils.get_gt_warp',geometry_subset_rule='first16 covered rows in original manifest order',input_hw=[768,1024],depth_interpolation='bilinear',relative_depth_error_threshold=.05,diagnostic_augmentation=False)
            if covered:
                sys.path.insert(0,str(native)); import torch; import romatch
                from romatch.datasets.megadepth import MegadepthScene
                from romatch.utils.utils import get_gt_warp
                torch.set_num_threads(2); torch.manual_seed(53); romatch.DEBUG_MODE=False
                if not torch.cuda.is_available(): raise RuntimeError('Native geometry CUDA unavailable')
                record.update(GPU=torch.cuda.get_device_name(0),torch_version=str(torch.__version__)); torch.cuda.reset_peak_memory_stats()
                for row in covered[:16]:
                    check(); scene=MegadepthScene(str(data),scene_info_from_row(row),ht=768,wt=1024,min_overlap=0.,max_overlap=1.,shake_t=0,normalize=False,scene_name=row['scene']+'.npy',use_horizontal_flip_aug=False,use_single_horizontal_flip_aug=False,random_eraser=None,use_randaug=False)
                    batch=scene[0]; evidence={'position':row['position'],'scene':row['scene'],'scales':{}}
                    for key in ('im_A_depth','im_B_depth','K1','K2','T_1to2'):
                        if not torch.isfinite(batch[key]).all(): raise ValueError('Nonfinite native input '+key)
                        batch[key]=batch[key][None].cuda()
                    with torch.no_grad():
                        for scale,(height,width) in SCALES.items():
                            warp,prob=get_gt_warp(batch['im_A_depth'],batch['im_B_depth'],batch['T_1to2'],batch['K1'],batch['K2'],H=height,W=width,depth_interpolation_mode='bilinear',relative_depth_error_threshold=.05); evidence['scales'][scale]=geometry_counts(warp.cpu().numpy(),prob.cpu().numpy(),height,width)
                    record['pairs'].append(evidence); del batch,scene
                record['GPU_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            record['geometry_pairs_checked']=len(record['pairs']); record['pairs_with_any_valid_query']=sum(any(s['valid_queries'] for s in p['scales'].values()) for p in record['pairs'])
        record['status']='completed_three_volume_prefix_with_native_geometry' if record.get('pairs_with_any_valid_query') else 'completed_three_volume_prefix_no_valid_geometry'
        record['next_decision']='Qualify complete official staged window before training'
    except BaseException as exc:
        record.update(status='failed_or_bounded_three_volume_diagnostic',error_type=type(exc).__name__,error=str(exc)[:3000])
    record.update(ended_at_utc=utc(),wall_seconds=time.monotonic()-started,shared_free_bytes_after=shutil.disk_usage(ROOT).free,host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,result_path=str(out/'result.json')); save(); print('TINY_THREE_RESULT='+json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True); return record


def main():
    p=argparse.ArgumentParser(); p.add_argument('--commit',required=True); p.add_argument('--module-hashes',required=True); args=p.parse_args(); hashes=json.loads(args.module_hashes)
    for name,expected in hashes.items():
        if Path(name).name!=name or digest(Path(__file__).parent/name)!=expected: raise ValueError('Uploaded module differs from verified publication')
    import ray; ray.init(address='auto')
    try:
        def worker():
            sys.path.insert(0,str(Path.cwd()/'scripts')); import audit_tiny_depth_three_volumes as audit
            for name,expected in hashes.items():
                if audit.digest(Path(audit.__file__).parent/name)!=expected: raise ValueError('Worker source identity mismatch')
            return audit.run(args.commit,hashes)
        result=ray.get(ray.remote(num_cpus=2,num_gpus=1)(worker).remote(),timeout=SECONDS+960)
        if result['status'].startswith('failed'): raise RuntimeError('Three-volume diagnostic failed; persistent result retained')
    finally: ray.shutdown()


if __name__=='__main__': main()
