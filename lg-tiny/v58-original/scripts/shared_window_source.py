"""Verify owned required-module snapshots, never mutate the seed worktree."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys


def node_memory_snapshot(cgroup_root='/sys/fs/cgroup'):
    """Read actual container memory for admission and failure evidence."""
    root=Path(cgroup_root)
    limit=(root/'memory.max').read_text().strip()
    if limit=='max': raise ValueError('Qualified bounded cgroup memory required')
    limit=int(limit); current=int((root/'memory.current').read_text().strip())
    stats=dict(line.split() for line in (root/'memory.stat').read_text().splitlines())
    inactive_file=min(current,int(stats.get('inactive_file',0)))
    return dict(current_bytes=current,limit_bytes=limit,reserve_bytes=2**30,
                inactive_file_bytes=inactive_file,working_set_bytes=current-inactive_file,
                anon_bytes=int(stats.get('anon',0)),file_bytes=int(stats.get('file',0)),
                shmem_bytes=int(stats.get('shmem',0)))


def node_memory_guard(cgroup_root='/sys/fs/cgroup'):
    """Keep the existing1GiB node reserve; diagnostics never grant admission."""
    observed=node_memory_snapshot(cgroup_root)
    current=observed['current_bytes']; inactive_file=observed['inactive_file_bytes']
    working=observed['working_set_bytes']; limit=observed['limit_bytes']
    if limit<=2**30 or working>=limit-2**30:
        raise MemoryError('Node cgroup working set has less than1GiB reserve: '
                          f'current={current}, inactive_file={inactive_file}, '
                          f'working_set={working}, limit={limit}')
    return observed


def verify_owned_modules(snapshot,commit,names):
    root=Path(snapshot)
    if (not re.fullmatch('[0-9a-f]{40}',commit or '')
            or not names or len(names)!=len(set(names)) or len(names)>48
            or any(not re.fullmatch('[A-Za-z0-9_]+[.]py',n) for n in names)
            or any(p.is_symlink() for p in (root,*root.parents))):
        raise ValueError('Exact owned source snapshot and published module identities required')
    git_dir=root/'objects.git'
    if git_dir.is_symlink() or not git_dir.is_dir(): raise ValueError('Owned Git objects missing')
    command=['git','--git-dir='+str(git_dir)]
    if subprocess.check_output(command+['cat-file','-t',commit],timeout=10).strip()!=b'commit':
        raise ValueError('Published object is not a commit')
    proof={}
    for name in names:
        path=root/'scripts'/name
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError('Snapshot module missing/symlinked')
        raw=path.read_bytes()
        if not 0<len(raw)<=2**20: raise ValueError('Module size out of bound')
        published=subprocess.check_output(command+['ls-tree',commit,'--','scripts/'+name],timeout=10)
        match=re.fullmatch(rb'100644 blob ([0-9a-f]{40})\tscripts/'+name.encode()+rb'\n',published)
        blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if match is None or match[1].decode()!=blob:
            raise ValueError('Module bytes differ from published source: '+name)
        loaded=sys.modules.get(name[:-3])
        if loaded is not None:
            actual=Path(loaded.__file__)
            if actual.is_symlink() or actual.read_bytes()!=raw:
                raise ValueError('Loaded module differs from published source: '+name)
        proof[name]=dict(blob=blob,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
    return proof
