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
