"""Bounded Linux cgroup and process-memory diagnostics, no change to guard.

Physical memory is measured via cgroup, never inferred from Ray logical memory.
PSS is diagnostic and not summed with cgroup counters. No global cache drop,
forced Ray object deletion, or change to the immutable training protocol.
"""
from __future__ import annotations
import gc
import os
from pathlib import Path

GIB=2**30

def _read_pairs(path):
    try:
        return {k:int(v) for k,v in (line.split()[:2] for line in path.read_text().splitlines())}
    except (OSError,ValueError):return {}

def cgroup_snapshot(root='/sys/fs/cgroup'):
    root=Path(root)
    try:
        current=int((root/'memory.current').read_text().strip())
        raw=(root/'memory.max').read_text().strip()
        limit=None if raw=='max' else int(raw)
    except (OSError,ValueError):
        return {'available':False}
    stats=_read_pairs(root/'memory.stat')
    events=_read_pairs(root/'memory.events')
    inactive=min(current,max(0,stats.get('inactive_file',0)))
    working=current-inactive
    wanted=('anon','file','shmem','active_file','inactive_file','active_anon',
            'inactive_anon','kernel','slab','slab_reclaimable','slab_unreclaimable',
            'pagetables','sock','file_dirty','file_writeback','unevictable')
    return {'available':True,'current_bytes':current,'limit_bytes':limit,
            'working_set_bytes':working,'headroom_bytes':None if limit is None else limit-working,
            'stat_bytes':{k:stats[k] for k in wanted if k in stats},'events':events}

def process_snapshot(pid=None,proc_root='/proc'):
    pid=os.getpid() if pid is None else int(pid)
    root=Path(proc_root)/str(pid)
    result={'pid':pid}
    try:result['comm']=(root/'comm').read_text().strip()[:64]
    except OSError:return result
    for name,fields in (('status',('VmRSS','RssAnon','RssFile','RssShmem','VmLck','VmPin','VmHWM')),
                        ('smaps_rollup',('Pss','Pss_Anon','Pss_File','Pss_Shmem','Private_Dirty','Private_Clean'))):
        try:
            for line in (root/name).read_text().splitlines():
                k,sep,v=line.partition(':')
                if sep and k in fields:
                    parts=v.split()
                    if len(parts)>=2 and parts[1]=='kB':result[k+'_bytes']=int(parts[0])*1024
        except (OSError,ValueError):pass
    return result

def process_inventory(root='/sys/fs/cgroup',limit=64):
    # Scope to this worker's cgroup; do not inspect or dump command lines,
    # environments, or unrelated users' process data.
    root=Path(root)
    try:pids=sorted({int(s) for s in (root/'cgroup.procs').read_text().split()})
    except (OSError,ValueError):return {'available':False}
    rows=[process_snapshot(pid) for pid in pids[:max(1,min(64,int(limit)))]]
    rows.sort(key=lambda r:r.get('Pss_bytes',r.get('VmRSS_bytes',0)),reverse=True)
    return {'available':True,'cgroup_process_count':len(pids),'sampled_process_count':len(rows),
            'truncated':len(rows)<len(pids),'processes':rows}

def trim_process_heap():
    """Release unused Python/glibc arenas in THIS process, not global caches."""
    import ctypes
    count=gc.collect()
    try:
        libc=ctypes.CDLL(None)
        trim=libc.malloc_trim
        trim.argtypes=[ctypes.c_size_t];trim.restype=ctypes.c_int
        trimmed=bool(trim(0))
    except (AttributeError,OSError):trimmed=None
    return {'gc_collected':count,'malloc_trim_released':trimmed}

def settings(env=None):
    env=os.environ if env is None else env
    every=int(env.get('HYBRID_MEMORY_PROFILE_EVERY','4'))
    pause_mib=int(env.get('HYBRID_MEMORY_PAUSE_MIB','3072'))
    trim_every=int(env.get('HYBRID_MEMORY_TRIM_EVERY','4'))
    if not 1<=every<=64 or not 0<=trim_every<=64 or not 0<=pause_mib<=8192:
        raise ValueError('Invalid bounded memory monitoring configuration')
    if 0<pause_mib<=1024:
        raise ValueError('Boundary pause must leave more than the original 1 GiB guard')
    return every,pause_mib*2**20,trim_every

def should_pause(snapshot,reserve_bytes):
    headroom=snapshot.get('headroom_bytes')
    return bool(reserve_bytes and headroom is not None and headroom<reserve_bytes)


# File-cache hints never unlink or mutate data, and are not an admission override.
def file_cache_enabled():
    return os.environ.get('HYBRID_FILE_CACHE_RECLAIM','1')=='1'


def advise_cold_files(paths):
    """Best-effort DONTNEED for clean pages of exact, already-consumed files."""
    import stat
    import time
    started=time.monotonic()
    result={'attempted':0,'advised':0,'bytes_advised':0,'errors':0}
    if not file_cache_enabled() or not hasattr(os,'posix_fadvise'):
        return dict(result,status='disabled_or_unsupported')
    for path in dict.fromkeys(paths):
        fd=None
        try:
            fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_NONBLOCK)
            info=os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                continue
            result['attempted']+=1
            os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
            result['advised']+=1
            result['bytes_advised']+=info.st_size
        except OSError as exc:
            result['errors']+=1
            result.setdefault('first_error',str(exc))
        finally:
            if fd is not None:os.close(fd)
    return dict(result,status='advised',seconds=time.monotonic()-started)


def advise_consumed_manifest(native_root,manifest):
    # Only qualified image/depth paths of the completed window; do not touch
    # metadata, next-window supply, original archives or unrelated files.
    paths=[]
    for key,marker in (('required_images','Undistorted_SfM'),('required_depths','phoenix')):
        for value in manifest[key]:
            rel=Path(value)
            if rel.is_absolute() or '..' in rel.parts or not rel.parts or rel.parts[0]!=marker:
                raise ValueError('Invalid qualified manifest endpoint for cache hint')
            paths.append(Path(native_root)/rel)
    return advise_cold_files(paths)


# Optional local cgroup reclaim; never use global drop_caches or swap reclaim.
# One bounded attempt per process per 30s, only on actual working-set pressure.
import threading
import time
_reclaim_lock=threading.Lock()
_last_reclaim=float('-inf')
_reclaim_unavailable=False


def maybe_reclaim_file_cache(snapshot=None,root='/sys/fs/cgroup'):
    global _last_reclaim,_reclaim_unavailable
    if not file_cache_enabled() or os.environ.get('HYBRID_CGROUP_RECLAIM','1')!='1':
        return {'status':'disabled'}
    snap=cgroup_snapshot(root) if snapshot is None else snapshot
    if not should_pause(snap,6*GIB):
        return {'status':'not_needed'}
    if _reclaim_unavailable or not _reclaim_lock.acquire(blocking=False):
        return {'status':'unavailable_or_busy'}
    try:
        now=time.monotonic()
        if now-_last_reclaim<30:
            return {'status':'cooldown'}
        _last_reclaim=now
        root=Path(root)
        # Require a finite, directly containing cgroup, not an ancestor/host.
        try:
            if (snap.get('limit_bytes') is None or str(os.getpid()) not in
                    (root/'cgroup.procs').read_text().split()):
                _reclaim_unavailable=True
                return {'status':'not_own_limited_cgroup'}
            # swappiness=0 requests file-only reclaim. Older kernels or
            # restricted containers may reject it; never fall back to swap.
            with (root/'memory.reclaim').open('w') as handle:
                handle.write(f'{GIB} swappiness=0')
            return {'status':'requested','requested_bytes':GIB}
        except OSError as exc:
            import errno
            if exc.errno!=errno.EAGAIN:
                _reclaim_unavailable=True
            return {'status':'partial_or_unavailable','errno':exc.errno,'error':str(exc)}
    finally:
        _reclaim_lock.release()
