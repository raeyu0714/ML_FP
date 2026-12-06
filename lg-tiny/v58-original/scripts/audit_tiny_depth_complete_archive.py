"""One complete gzip pass: full official inventory plus fixed-window depth repair.

Retain all slices. No download/deletion/training, no sampler replacements, no
claim that a tar offset is an independently restartable gzip checkpoint.
"""
from __future__ import annotations

import argparse
import bisect
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path
import resource
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time

import audit_tiny_depth_three_volumes as prior

ROOT = prior.ROOT
RUN = 'g2l-ray-tiny-depth-complete-archive-20261009-v1'
THREE = ROOT/'g2l-ray-tiny-depth-three-volume-audit-20261009-v1'
METADATA = Path('/mnt/shared/shared-storage/VLLab_Rae/G2L/datasets/tiny_official_metadata_v1/prep_scene_info.tar')
RESERVE = 10*2**30
CAP_NEW = 4*2**30
ARTIFACT_CAP = 512*2**20
SECONDS = 7200
VOLUMES = (
    (prior.PART00, prior.PART_BYTES, prior.PART00_SHA),
    (prior.PART01, prior.PART_BYTES, prior.PART01_SHA),
    (prior.PART02, prior.PART_BYTES, prior.PART02_SHA),
    (ROOT/'official-tiny-hf-fourth-volume-v1/MegaDepth_v1.tar.gz.part-03', prior.PART_BYTES,
     'b5d80e3a355741ff1250aeb3ddfde511ebe475b74f30801c85cce6889335d089'),
    (ROOT/'official-tiny-hf-fifth-volume-v1/MegaDepth_v1.tar.gz.part-04', 20188069937,
     '980647a6be6b0633df9e7ba20683118ce32e7c457c9d560af780af350a7a72ae'),
)


def owned_json(path, expected_run, expected_status, *, root=ROOT):
    resolved = Path(path).resolve()
    resolved.relative_to(Path(root).resolve())
    if not resolved.is_file() or resolved.stat().st_size > 16*2**20:
        raise ValueError('Retained evidence not a bounded regular file')
    row = json.loads(resolved.read_text())
    if row.get('run_id') != expected_run or (expected_status is not None and row.get('status') != expected_status):
        raise ValueError('Retained evidence run/status differs')
    return row


def prior_union(records, required, expected_count):
    found = {}
    for directory, record in records:
        for item in record['extracted_files']:
            name = item['path']
            if name not in required or prior.canonical(name) != name:
                raise ValueError('Prior depth outside fixed manifest')
            local = Path(item['local_path'])
            if '..' in local.parts:
                raise ValueError('Unsafe prior local source path')
            local.relative_to(Path(directory)/'native_data')
            if (type(item.get('bytes')) is not int or item['bytes'] <= 0
                    or len(item.get('sha256', '')) != 64):
                raise ValueError('Invalid prior size/SHA evidence')
            if name in found and (found[name]['bytes'], found[name]['sha256']) != (item['bytes'], item['sha256']):
                raise ValueError('Conflicting prior depth evidence')
            found[name] = item
    if len(found) != expected_count:
        raise ValueError('Prior unique depth count differs')
    return found


class TrackingReader:
    """Count decoded bytes including tar read-ahead and the gzip trailer drain."""
    def __init__(self, source, check):
        self.source, self.check = source, check
        self.bytes_read, self.tail = 0, b''

    def read(self, size):
        self.check()
        data = self.source.read(size)
        self.bytes_read += len(data)
        self.tail = (self.tail+data)[-1024:]
        return data


class SeekableSlices(io.RawIOBase):
    """Read-only bounded random access over the retained compressed slices."""
    def __init__(self, paths, check=lambda:None):
        super().__init__()
        self.paths=[prior.ordinary(p) for p in paths]
        self.offsets=[0]; self.handles=[]; self.position=0; self.check=check
        try:
            for path in self.paths:
                self.offsets.append(self.offsets[-1]+path.stat().st_size)
                self.handles.append(path.open('rb'))
        except BaseException:
            self.close(); raise

    def readable(self): return True
    def seekable(self): return True
    def writable(self): return False
    def tell(self):
        if self.closed: raise ValueError('Closed slice source')
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if self.closed: raise ValueError('Closed slice source')
        self.check()
        if whence==io.SEEK_SET: position=offset
        elif whence==io.SEEK_CUR: position=self.position+offset
        elif whence==io.SEEK_END: position=self.offsets[-1]+offset
        else: raise ValueError('Invalid seek mode')
        if position<0: raise ValueError('Negative compressed seek')
        self.position=position
        return position

    def read(self, size=-1):
        if self.closed: raise ValueError('Closed slice source')
        self.check()
        # RawIO readers may return short reads. Never allocate a whole200GiB
        # source even if an unexpected caller requests read(-1).
        available=max(0,self.offsets[-1]-self.position)
        size=min(available,16*2**20 if size is None or size<0 else min(size,16*2**20))
        blocks=[]
        while size:
            index=bisect.bisect_right(self.offsets,self.position)-1
            length=min(size,self.offsets[index+1]-self.position)
            handle=self.handles[index]; handle.seek(self.position-self.offsets[index])
            block=handle.read(length)
            if len(block)!=length: raise ValueError('Retained slice changed/truncated')
            blocks.append(block); self.position+=length; size-=length
        return b''.join(blocks)

    def readinto(self, buffer):
        data=self.read(len(buffer)); buffer[:len(data)]=data; return len(data)

    def close(self):
        for handle in self.handles: handle.close()
        super().close()


def scan_complete(paths, required, destination, database, record, check, existing,
                  *, cap=CAP_NEW, index_path=None, index_spacing_bytes=64*2**20):
    """No prefix-EOF exception is accepted for the completed archive."""
    database.execute('CREATE TABLE members(name TEXT,canonical TEXT,offset INTEGER,bytes INTEGER,regular INTEGER)')
    record.update(members_seen=0, compressed_bytes_read=0,
                  uncompressed_last_complete_offset=0, extracted_files=[],
                  full_archive_integrity_verified=False,
                  decoder_resume_verified=False, source_prefix_volume_count=len(paths))
    found = {}
    with SeekableSlices(paths,check) as chain:
        if index_path is None:
            decoder=gzip.GzipFile(fileobj=chain,mode='rb')
        else:
            import indexed_gzip
            decoder=indexed_gzip.IndexedGzipFile(fileobj=chain,spacing=index_spacing_bytes,
                     readbuf_size=2**20,buffer_size=64*2**20,skip_crc_check=False)
        with decoder:
            if index_path is not None:
                # Sequential reads do not guarantee a fully built index
                # (small single-read fixtures can finish with zero points).
                # Build explicitly, then parse in a second decompression pass;
                # do not export an empty index as reusable acquisition evidence.
                check(); tick=time.monotonic()
                decoder.build_full_index()
                check()
                record.update(gzip_index_build_seconds=time.monotonic()-tick,
                              gzip_index_build_separate_pass=True,
                              gzip_index_seek_points=len(list(decoder.seek_points())))
                if record['gzip_index_seek_points'] < 2:
                    raise ValueError('Full decoder index has no usable extent')
                decoder.seek(0)
            return _scan_decoder(paths,required,destination,database,record,check,
                                 existing,cap,index_path,index_spacing_bytes,found,chain,decoder)


def _scan_decoder(paths,required,destination,database,record,check,existing,
                  cap,index_path,index_spacing_bytes,found,chain,decoder):
    reader = TrackingReader(decoder, check)
    with tarfile.open(fileobj=reader, mode='r|', bufsize=2**20) as archive:
        for member in archive:
            check()
            name = prior.canonical(member.name)
            if len(member.name.encode()) > 4096 or member.size < 0:
                raise ValueError('Oversize name or negative member size')
            database.execute('INSERT INTO members VALUES(?,?,?,?,?)',
                             (member.name, name, member.offset_data, member.size, int(member.isfile())))
            record.update(members_seen=record['members_seen']+1,
                          last_member=member.name, compressed_bytes_read=chain.tell())
            if name in required and name not in existing:
                if name in found or not member.isfile() or member.size <= 0:
                    raise ValueError('Duplicate/nonregular/empty selected depth')
                if record['extracted_bytes']+member.size > cap:
                    raise RuntimeError('Fixed depth extraction cap reached')
                target = Path(destination)/name
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name+'.partial')
                checksum, count = hashlib.sha256(), 0
                with archive.extractfile(member) as src, temporary.open('xb') as dst:
                    while chunk := src.read(2**20):
                        check()
                        if record['extracted_bytes']+len(chunk) > cap:
                            raise RuntimeError('Fixed depth extraction cap reached')
                        dst.write(chunk); checksum.update(chunk); count += len(chunk)
                        record['extracted_bytes'] += len(chunk)
                if count != member.size or target.exists() or target.is_symlink():
                    raise ValueError('Incomplete selected member or target collision')
                temporary.rename(target)
                found[name] = {'path': name, 'bytes': count, 'sha256': checksum.hexdigest(),
                               'local_path': str(target), 'archive_member': member.name,
                               'source_complete_volume_count': len(paths)}
                record['extracted_files'] = list(found.values())
            end = member.offset_data+((member.size+511)//512)*512
            while archive.fileobj.tell() < end:
                check()
                block = archive.fileobj.read(min(2**20, end-archive.fileobj.tell()))
                if not block:
                    raise ValueError('Tar member truncated before padded end')
            record['uncompressed_last_complete_offset'] = end
            if record['members_seen'] % 128 == 0:
                database.commit()
    # Tarfile stops at the first zero header. Only draining gzip to EOF
    # verifies its CRC/ISIZE and discovers missing/corrupt final trailers.
    while reader.read(4*2**20):
        pass
    if (chain.tell() != sum(prior.ordinary(p).stat().st_size for p in paths)
            or reader.bytes_read < record['uncompressed_last_complete_offset']+1024
            or reader.tail != b'\0'*1024):
        raise ValueError('Complete tar padding/gzip exhaustion not verified')
    record.update(compressed_bytes_read=chain.tell(),
                  uncompressed_bytes_read=reader.bytes_read,
                  boundary_kind='complete_gzip_crc_and_tar_padding',
                  full_archive_integrity_verified=True)
    if index_path is not None:
        check(); target=Path(index_path)
        if target.exists() or target.is_symlink(): raise ValueError('Never overwrite an existing decoder index')
        temporary=target.with_name(target.name+'.partial')
        if temporary.exists() or temporary.is_symlink(): raise ValueError('Existing partial decoder index refused')
        decoder.export_index(str(temporary))
        temporary.rename(target)
        record.update(gzip_index_path=str(target),gzip_index_bytes=target.stat().st_size,
                      gzip_index_sha256=prior.digest(target,check),
                          gzip_index_spacing_bytes=index_spacing_bytes,
                          gzip_index_seek_points=len(list(decoder.seek_points())),
                      gzip_index_exported=True)
    database.commit()
    return found


def official_scene_paths(data):
    import numpy as np
    from ray_cv_official_tiny import relative_path
    pairs, overlaps = np.asarray(data['pairs']), np.asarray(data['overlaps'])
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or overlaps.shape != (len(pairs),)
            or not np.issubdtype(pairs.dtype,np.integer) or not np.isfinite(overlaps).all()
            or len(data['image_paths']) != len(data['depth_paths'])):
        raise ValueError('Official pair/overlap/path schema differs')
    indices = np.unique(pairs[(overlaps > .01) & (overlaps < 1)])
    if np.any(indices < 0) or np.any(indices >= len(data['image_paths'])):
        raise ValueError('Official pair endpoint index outside paths')
    return {kind:{relative_path(data[field][int(i)]) for i in indices}
            for field,kind in [('image_paths','image'),('depth_paths','depth')]}


def official_universe(archive, database, record, check):
    """Original SHA-pinned metadata, restricted NumPy pickle, no RNG recapping."""
    from ray_cv_official_tiny import ARCHIVE_SHA, EXCLUDE, metadata_member
    if prior.ordinary(archive).stat().st_size != 899297280 or prior.digest(archive, check) != ARCHIVE_SHA:
        raise ValueError('Official metadata archive size/SHA differs')
    database.execute('CREATE TABLE required(path TEXT PRIMARY KEY,kind TEXT,scene TEXT)')
    scenes = set(); images = set(); depths = set()
    metadata_hashes = {}
    with tarfile.open(archive, 'r:') as source:
        for member in source:
            check()
            if not member.isfile() or not member.name.endswith('.npy'):
                continue
            name = Path(member.name).stem
            if name in EXCLUDE:
                continue
            if name in scenes or member.size > 256*2**20:
                raise ValueError('Duplicate/oversize official scene metadata')
            scenes.add(name)
            with source.extractfile(member) as handle:
                data = metadata_member(handle)
            selected = official_scene_paths(data)
            for kind, group in [('image',images),('depth',depths)]:
                for path in sorted(selected[kind]):
                    if path in group:
                        # Same path must be bound to the same scene.
                        if database.execute('SELECT scene FROM required WHERE path=?',(path,)).fetchone()[0] != name:
                            raise ValueError('Official path shared by conflicting scenes')
                    else:
                        group.add(path)
                        database.execute('INSERT INTO required VALUES(?,?,?)',(path,kind,name))
            metadata_hashes[name] = member.name
            del data, selected
    if (len(scenes), len(images), len(depths)) != (169, 77659, 77659):
        raise ValueError('Full official universe differs from pinned169/77659 counts')
    database.commit()
    record.update(official_metadata_archive_sha256=ARCHIVE_SHA,
                  official_training_scenes=169, official_required_unique_images=len(images),
                  official_required_unique_depths=len(depths),
                  official_paths_definition='all endpoints in uncapped0.01<overlap<1 pools; high pool is a subset',
                  official_metadata_member_names=metadata_hashes)
    return images, depths


def inventory_summary(database, record):
    database.execute('CREATE INDEX members_canonical ON members(canonical)')
    duplicate = database.execute('SELECT r.path FROM required r JOIN members m ON m.canonical=r.path GROUP BY r.path HAVING count(*)>1 LIMIT 1').fetchone()
    if duplicate:
        raise ValueError('Ambiguous duplicate full-universe archive member')
    rows = database.execute('SELECT r.scene,count(*),sum(m.bytes) FROM required r JOIN members m ON m.canonical=r.path WHERE r.kind="depth" AND m.regular=1 AND m.bytes>0 GROUP BY r.scene ORDER BY r.scene').fetchall()
    missing = database.execute('SELECT r.path FROM required r LEFT JOIN members m ON m.canonical=r.path AND m.regular=1 AND m.bytes>0 WHERE r.kind="depth" AND m.canonical IS NULL ORDER BY r.path').fetchall()
    record.update(official_depth_members_in_archive=sum(r[1] for r in rows),
                  official_depth_tar_payload_bytes=sum(r[2] for r in rows),
                  official_missing_archive_depth_count=len(missing),
                  official_missing_archive_depth_examples=[r[0] for r in missing[:20]],
                  official_depth_scene_inventory=[{'scene':r[0],'files':r[1],'payload_bytes':r[2]} for r in rows],
                  full_official_files_extracted=False,
                  official_full_dataset_qualified=False)


def image_inventory_rows(database, image_database, checkpoint, record, check):
    """Measure full required RGB payload from retained member metadata only."""
    from ray_cv_acquire_tiny import canonical_member
    limit=checkpoint.get('next_header_offset')
    if type(limit) is not int or limit<=0: raise ValueError('Invalid RGB checkpoint extent')
    scenes={}; missing=[]; count=payload=0
    for name,scene in database.execute('SELECT path,scene FROM required WHERE kind="image" ORDER BY path'):
        check()
        matches=image_database.execute('SELECT name,offset,bytes FROM members WHERE path=?',(name,)).fetchall()
        if not matches:
            missing.append(name); continue
        if len(matches)!=1: raise ValueError('Ambiguous duplicate required RGB member')
        member,offset,size=matches[0]
        if (canonical_member(member,'Undistorted_SfM')!=name or type(offset) is not int
                or offset<512 or offset%512 or type(size) is not int or size<=0 or offset+size>limit):
            raise ValueError('RGB member identity/extent differs')
        count+=1; payload+=size
        item=scenes.setdefault(scene,{'scene':scene,'files':0,'payload_bytes':0})
        item['files']+=1; item['payload_bytes']+=size
    record.update(official_image_members_in_archive_index=count,
                  official_image_tar_payload_bytes=payload,
                  official_missing_archive_image_count=len(missing),
                  official_missing_archive_image_examples=missing[:20],
                  official_image_scene_inventory=[scenes[s] for s in sorted(scenes)],
                  official_image_inventory_scope='retained completed member metadata; not all RGB contents decoded or sparse index replayed',
                  official_full_dataset_qualified=False)


def retained_rgb_inventory(database, old, record, check):
    """Bind the independently completed RGB artifacts without reviving old job."""
    from ray_cv_acquire_tiny import SOURCES
    spec=next(s for s in old['sources'] if s['kind']=='image')
    official=next(s for s in SOURCES if s['kind']=='image')
    if any(spec.get(k)!=v for k,v in official.items()): raise ValueError('Original RGB source differs')
    directory=prior.OLD_ACQ/'index-image'
    pointer=prior.ordinary(directory/'checkpoint.json'); pointer_sha=prior.digest(pointer,check)
    if pointer.stat().st_size>2**20: raise ValueError('RGB checkpoint oversized')
    checkpoint=json.loads(pointer.read_bytes())
    if (checkpoint!=spec.get('index_checkpoint') or checkpoint.get('schema')!='tiny-indexed-scan-v1'
            or checkpoint.get('complete') is not True
            or any(checkpoint.get('source',{}).get(k)!=spec.get(k) for k in ('url','bytes','etag','last_modified','marker','kind'))
            or checkpoint.get('index_name') not in {'index-0.gzidx','index-1.gzidx'}):
        raise ValueError('Actual RGB completed checkpoint differs')
    index=prior.ordinary(directory/checkpoint['index_name'])
    if index.stat().st_size!=checkpoint['index_bytes'] or prior.digest(index,check)!=checkpoint['index_sha256']:
        raise ValueError('Retained RGB gzip index changed')
    source=prior.ordinary(directory/'members.sqlite')
    if any(source.with_name(source.name+s).exists() for s in ('-wal','-shm','-journal')):
        raise ValueError('RGB member database has active sidecars')
    sha=prior.digest(source,check)
    with sqlite3.connect(source.as_uri()+'?mode=ro&immutable=1',uri=True) as image_database:
        if image_database.execute('PRAGMA quick_check').fetchall()!=[('ok',)]: raise ValueError('RGB database corrupt')
        image_inventory_rows(database,image_database,checkpoint,record,check)
    if prior.digest(source,check)!=sha or prior.digest(pointer,check)!=pointer_sha:
        raise ValueError('RGB inventory changed during read-only snapshot')
    record['retained_rgb_index_snapshot']={'database_path':str(source),'database_sha256':sha,
         'checkpoint_path':str(pointer),'checkpoint_sha256':pointer_sha,
         'index_path':str(index),'index_sha256':checkpoint['index_sha256'],
         'original_source_commit':old['source_commit'],
         'digest_scope':'new_post_terminal_snapshot_not_original_result_digest'}


def batch_summary(positions, *, pairs=800, batch_size=8):
    values = list(positions)
    if (len(set(values)) != len(values)
            or any(type(p) is not int or not 0 <= p < pairs for p in values)
            or pairs % batch_size):
        raise ValueError('Invalid fixed covered positions')
    covered = set(values)
    counts = [sum(p in covered for p in range(i,i+batch_size)) for i in range(0,pairs,batch_size)]
    complete = [i for i,n in enumerate(counts) if n == batch_size]
    consecutive = 0
    for n in counts:
        if n != batch_size: break
        consecutive += 1
    return {'complete_batches':len(complete),'partial_batches':sum(0<n<batch_size for n in counts),
            'empty_batches':counts.count(0),'complete_batch_indices_zero_based':complete,
            'complete_batches_from_start':consecutive,'batch_size':batch_size,'total_batches':pairs//batch_size}


def replay_index(paths,index_path,database,items,record,check):
    """Fresh decoder, first/middle/last fixed depth in compressed archive order."""
    import indexed_gzip
    if prior.digest(index_path,check)!=record.get('gzip_index_sha256'):
        raise ValueError('Exported decoder index SHA changed before replay')
    rows=[]
    for name,item in items.items():
        matches=database.execute('SELECT offset,bytes FROM members WHERE canonical=?',(name,)).fetchall()
        if len(matches)!=1 or matches[0][1]!=item['bytes']:
            raise ValueError('Fixed member offset/size differs before replay')
        rows.append((matches[0][0],name,item))
    rows.sort()
    if not rows: raise ValueError('No fixed depth available for index replay')
    indices=sorted({0,len(rows)//2,len(rows)-1}); evidence=[]
    with SeekableSlices(paths,check) as source, indexed_gzip.IndexedGzipFile(fileobj=source,
             index_file=str(index_path),auto_build=False,readbuf_size=2**20,buffer_size=2**20,
             skip_crc_check=False) as decoder:
        # Reverse archive order forces real backwards seeks, not just a
        # monotonically increasing reread of a already buffered prefix.
        for position in reversed(indices):
            offset,name,item=rows[position]; check(); decoder.seek(offset)
            remaining=item['bytes']; checksum=hashlib.sha256(); tick=time.monotonic()
            while remaining:
                check(); block=decoder.read(min(2**20,remaining))
                if not block: raise ValueError('Reopened decoder index yielded short member')
                remaining-=len(block); checksum.update(block)
            if checksum.hexdigest()!=item['sha256']: raise ValueError('Reopened decoder index content SHA differs')
            evidence.append({'path':name,'uncompressed_offset':offset,'bytes':item['bytes'],
                             'sha256':item['sha256'],'read_seconds':time.monotonic()-tick})
    record.update(decoder_resume_verified=True,decoder_replay_samples=evidence,
                  decoder_replay_scope='fresh decoder imported exported index; reverse order first/middle/last fixed depths only; not every future member')


def run(commit, hashes):
    started = time.monotonic(); out = ROOT/RUN
    out.mkdir(exist_ok=False); data = out/'native_data'; data.mkdir()
    record = {'schema':'tiny-depth-complete-archive-v1','run_id':RUN,'source_commit':commit,
              'module_sha256':hashes,'status':'running','started_at_utc':prior.utc(),
              'steps':[],'extracted_bytes':0,'pairs':[],'optimizer_updates':0,'AUC_measured':False,
              'whole_official_equivalence_verified':False,'full_archive_integrity_verified':False,
              'budget':{'worker_seconds':SECONDS,'new_depth_bytes':CAP_NEW,
                        'artifact_bytes':ARTIFACT_CAP,'shared_reserve_bytes':RESERVE,'host_rss_bytes':7*2**30},
              'inputs_retained':True,'deleted_files':0,'downloaded_bytes':0}
    last_check, last_save = [0.], [0.]
    def save():
        temporary=out/'.result.json.tmp'; temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); temporary.replace(out/'result.json')
    def check():
        now = time.monotonic()
        if now-started > SECONDS: raise TimeoutError('Two-hour full audit budget reached')
        if now-last_check[0] >= 1:
            last_check[0]=now
            if shutil.disk_usage(ROOT).free < RESERVE+2**20: raise RuntimeError('Shared authorized10GiB reserve reached')
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 7*2**30: raise RuntimeError('Host7GiB cap reached')
            if sum(p.stat().st_size for p in out.iterdir() if p.is_file()) > ARTIFACT_CAP: raise RuntimeError('512MiB artifact cap reached')
        if now-last_save[0] >= 30:
            last_save[0]=now; record['wall_seconds']=now-started; save()
            print('TINY_COMPLETE_PROGRESS='+json.dumps({k:record.get(k) for k in ('active_step','wall_seconds','members_seen','compressed_bytes_read','extracted_bytes','last_member')}),flush=True)
    @contextmanager
    def step(name):
        row={'name':name,'started_at_utc':prior.utc(),'status':'running'}; record['steps'].append(row); record['active_step']=name; tick=time.monotonic(); save()
        print('TINY_COMPLETE_STEP_START='+json.dumps(row),flush=True)
        try: yield; row['status']='completed'
        except BaseException: row['status']='failed_or_interrupted'; raise
        finally:
            row.update(ended_at_utc=prior.utc(),seconds=time.monotonic()-tick); save()
            print('TINY_COMPLETE_STEP_END='+json.dumps(row),flush=True)
    save(); database=None
    try:
        with step('01_prior_identity_fixed_manifest_and_space'):
            check(); free=shutil.disk_usage(ROOT).free; record['shared_free_bytes_before']=free
            if free < RESERVE+CAP_NEW+ARTIFACT_CAP: raise RuntimeError('No room for4GiB extraction+512MiB artifacts+10GiB reserve')
            from ray_cv_acquire_tiny import validate_manifest, MANIFEST_SHA
            # A stopped scanner can retain a "running" journal. Require its
            # pinned source and completed RGB checkpoint, not a fabricated
            # completed overall status or a claim that its old process is live.
            old=owned_json(prior.OLD_ACQ/'result.json',prior.OLD_ACQ.name,None)
            if old.get('source_commit') != '952b63e11cc96faa20ce009ee13d997a812aa442':
                raise ValueError('Original acquisition source differs')
            image_source=next((s for s in old.get('sources',[]) if s.get('kind')=='image'),{})
            if (image_source.get('status') != 'complete_gzip_index_and_selected_endpoints'
                    or image_source.get('index_checkpoint',{}).get('complete') is not True):
                raise ValueError('Original RGB completion checkpoint not qualified')
            manifest, required=validate_manifest(prior.ordinary(prior.OLD_ACQ/'sample_manifest.json').read_bytes())
            root=Path(old['native_data_root']); root.resolve().relative_to(ROOT.resolve())
            if not root.is_dir() or root.is_symlink(): raise ValueError('Invalid original native data root')
            prefix=owned_json(prior.PREFIX/'result.json',prior.PREFIX.name,'completed_partial_prefix_with_native_geometry')
            three=owned_json(THREE/'result.json',THREE.name,'completed_three_volume_prefix_with_native_geometry')
            existing=prior_union([(prior.PREFIX,prefix),(THREE,three)],required['depth'],1076)
            original={x['path']:x for x in old['files']}
            record.update(manifest_sha256=MANIFEST_SHA,fixed_pairs=800,required_depths=1562,
                          prior_unique_depths=len(existing),original_native_root=str(root))
            fifth=owned_json(ROOT/'official-tiny-hf-fifth-volume-v1/download_state.json',
                             'g2l-ray-tiny-hf-fifth-volume-20261009-v1','completed_selected_volumes_and_mirror_sha')
            if (not fifth.get('all_five_archive_volumes_downloaded')
                    or fifth.get('shared_reserve_bytes') != RESERVE
                    or fifth.get('parts',[{}])[0].get('sha256') != VOLUMES[4][2]):
                raise ValueError('Fifth completed ledger not qualified')
            record['fifth_download_source_commit']=fifth['source_commit']
        with step('02_all_five_volume_size_and_sha256'):
            for path,size,sha in VOLUMES:
                if prior.ordinary(path).stat().st_size != size or prior.digest(path,check) != sha:
                    raise ValueError('Pinned retained volume size/SHA differs')
            record['volumes_sha_verified']=True
            record['volume_evidence']=[{'path':str(p),'bytes':n,'sha256':h} for p,n,h in VOLUMES]
        database=sqlite3.connect(out/'members.sqlite')
        with step('03_full_official_metadata_universe'):
            full_images, full_depths=official_universe(METADATA,database,record,check)
            retained_rgb_inventory(database,old,record,check)
        with step('04_complete_gzip_inventory_and_only_missing_fixed_depths'):
            extracted=scan_complete([p for p,_,_ in VOLUMES],required['depth'],data,database,record,check,set(existing),index_path=out/'depth.gzidx')
            inventory_summary(database,record)
        with step('05_h5_rgb_identity_and_fixed_batch_coverage'):
            import numpy as np, h5py
            from PIL import Image
            depths={}; images={}; h5_rows=[]
            for name in sorted(required['depth']):
                check(); item=extracted.get(name) or existing.get(name)
                if item is None: continue
                source=Path(item['local_path']); prior.ordinary(source)
                if source.stat().st_size!=item['bytes'] or prior.digest(source,check)!=item['sha256']:
                    raise ValueError('Prior/new depth size/SHA differs')
                with h5py.File(source,'r') as f:
                    if 'depth' not in f or f['depth'].ndim!=2: raise ValueError('H5depth schema differs')
                    depth=f['depth'][:]
                    if not np.isfinite(depth).all() or np.any(depth<0) or not np.any(depth>0): raise ValueError('Invalid H5depth values')
                    h5_rows.append({'path':name,'shape_hw':list(depth.shape),'positive_pixels':int((depth>0).sum())})
                    del depth
                depths[name]=source; target=data/name; target.parent.mkdir(parents=True,exist_ok=True)
                if name not in extracted: target.symlink_to(source)
            for name in sorted(required['image']):
                check(); item=original.get(name)
                if item is None: continue
                source=root/name; prior.ordinary(source)
                if source.stat().st_size!=item['bytes'] or prior.digest(source,check)!=item['sha256']:
                    raise ValueError('RGBsize/SHA changed')
                with Image.open(source) as im: im.load(); images[name]=list(im.size)
                target=data/name; target.parent.mkdir(parents=True,exist_ok=True); target.symlink_to(source)
            covered=[r for r in manifest['rows'] if all(e['depth_path'] in depths and e['image_path'] in images for e in r['endpoints'])]
            positions=[r['position'] for r in covered]
            record.update(verified_h5_files=len(depths),verified_rgb_files=len(images),h5_evidence=h5_rows,
                          fixed_pairs_with_both_depths=len(covered),fixed_pair_coverage_fraction=len(covered)/800,
                          covered_pair_positions=positions,new_unique_depth_files=len(extracted),
                          missing_depth_paths=sorted(required['depth']-depths.keys()),
                          fixed_batches=batch_summary(positions),
                          official_images_retained_exact_manifest_paths=len(full_images&images.keys()),
                          official_depths_retained_exact_manifest_paths=len(full_depths&depths.keys()))
        with step('06_reopen_exported_index_and_replay_fixed_depth_identity'):
            replay_index([p for p,_,_ in VOLUMES],out/'depth.gzidx',database,
                         existing|extracted,record,check)
        with step('07_bounded_native_geometry_and_camera_identity'):
            from ray_cv_tiny_geometry import validate_metadata_rows,scene_info_from_row,geometry_counts,SCALES,ROMA_PIN
            directory=ROOT/'g2l-ray-official-tiny-sampler-20261007-v1/native_data/prep_scene_info'
            record['metadata_scenes_checked']=validate_metadata_rows(manifest,directory,check)
            native=Path('/home/VLLab_Rae/G2L/third_party/RoMa'); git=['git','-c','safe.directory='+str(native),'-C',str(native)]
            if subprocess.check_output(git+['rev-parse','HEAD'],text=True,timeout=10).strip()!=ROMA_PIN or subprocess.check_output(git+['status','--porcelain'],timeout=10).strip(): raise ValueError('Official native source not pinned/clean')
            record.update(official_source_commit=ROMA_PIN,input_hw=[768,1024],diagnostic_seed=53,
                          geometry_subset_rule='first16 covered rows; original manifest order; no augmentation',
                          depth_interpolation='bilinear',relative_depth_error_threshold=.05)
            if covered:
                sys.path.insert(0,str(native)); import torch,romatch
                from romatch.datasets.megadepth import MegadepthScene
                from romatch.utils.utils import get_gt_warp
                torch.set_num_threads(2); torch.manual_seed(53); romatch.DEBUG_MODE=False
                if not torch.cuda.is_available(): raise RuntimeError('Native geometry CUDA unavailable')
                record.update(GPU=torch.cuda.get_device_name(0),torch_version=str(torch.__version__)); torch.cuda.reset_peak_memory_stats()
                for row in covered[:16]:
                    check(); scene=MegadepthScene(str(data),scene_info_from_row(row),ht=768,wt=1024,min_overlap=0.,max_overlap=1.,shake_t=0,normalize=False,scene_name=row['scene']+'.npy',use_horizontal_flip_aug=False,use_single_horizontal_flip_aug=False,random_eraser=None,use_randaug=False)
                    batch=scene[0]; evidence={'position':row['position'],'scene':row['scene'],'scales':{}}
                    for key in ('im_A_depth','im_B_depth','K1','K2','T_1to2'):
                        if not torch.isfinite(batch[key]).all(): raise ValueError('Nonfinite native input')
                        batch[key]=batch[key][None].cuda()
                    with torch.no_grad():
                        for scale,(height,width) in SCALES.items():
                            warp,prob=get_gt_warp(batch['im_A_depth'],batch['im_B_depth'],batch['T_1to2'],batch['K1'],batch['K2'],H=height,W=width,depth_interpolation_mode='bilinear',relative_depth_error_threshold=.05)
                            evidence['scales'][scale]=geometry_counts(warp.cpu().numpy(),prob.cpu().numpy(),height,width)
                    record['pairs'].append(evidence); del scene,batch
                record['GPU_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            record['geometry_pairs_checked']=len(record['pairs'])
            record['pairs_with_any_valid_query']=sum(any(s['valid_queries'] for s in p['scales'].values()) for p in record['pairs'])
        record.update(status='completed_full_archive_inventory_and_fixed_window_audit',
                      next_decision='Use full-universe member capacity/coverage to plan staged official acquisition; no automatic training')
    except BaseException as exc:
        record.update(status='failed_or_bounded_complete_archive_audit',error_type=type(exc).__name__,error=str(exc)[:3000])
    finally:
        if database is not None: database.close()
    record.update(ended_at_utc=prior.utc(),wall_seconds=time.monotonic()-started,
                  shared_free_bytes_after=shutil.disk_usage(ROOT).free,
                  host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  result_path=str(out/'result.json')); save()
    print('TINY_COMPLETE_RESULT='+json.dumps(record,ensure_ascii=False,allow_nan=False),flush=True)
    return record


def main():
    p=argparse.ArgumentParser(); p.add_argument('--commit',required=True); p.add_argument('--module-hashes',required=True)
    args=p.parse_args(); hashes=json.loads(args.module_hashes)
    for name,expected in hashes.items():
        if Path(name).name!=name or prior.digest(Path(__file__).parent/name)!=expected:
            raise ValueError('Source bundle hash differs')
    import ray
    ray.init(address='auto')
    try:
        def worker():
            sys.path.insert(0,str(Path.cwd()/'scripts')); import audit_tiny_depth_complete_archive as audit
            for name,expected in hashes.items():
                if audit.prior.digest(Path(audit.__file__).parent/name)!=expected: raise ValueError('Worker bundle hash differs')
            return audit.run(args.commit,hashes)
        ref=ray.remote(num_cpus=2,num_gpus=1)(worker).remote()
        try: result=ray.get(ref,timeout=SECONDS+960)
        except BaseException: ray.cancel(ref,force=True); raise
        if result['status'].startswith('failed'): raise RuntimeError('Full archive audit failed; persistent results retained')
    finally: ray.shutdown()


if __name__=='__main__': main()
