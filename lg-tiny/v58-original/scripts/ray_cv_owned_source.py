"""Deploy bounded exact Git modules to a new owned path; never edit the seed."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys

TRAIN_MODULES = ('ray_cv_official_tiny.py', 'ray_cv_real_smoke.py', 'ray_cv_owned_source.py',
                 'tiny_staged_manifest.py', 'tiny_official_model.py',
                 'tiny_native_resume_qualification.py', 'convert_megadepthx_metadata.py')
GEOMETRY_MODULES = ('ray_cv_tiny_geometry.py', 'ray_cv_real_smoke.py', 'ray_cv_owned_source.py',
                    'tiny_staged_manifest.py', 'tiny_indexed_acquisition.py',
                    'tiny_http_range_file.py', 'ray_cv_acquire_tiny.py')
BENCHMARK_MODULES = TRAIN_MODULES + ('tiny_full_benchmark.py', 'ray_cv_tiny_full_benchmark.py')


def deploy(destination, commit, pack_path, pack_sha256, names, check, *, reserve_gib=20):
    """Only the explicitly required module tree, not a whole-repository checkout.

    Pack SHA, commit type, Git mode/blob and every payload are checked before
    activation. Already-imported modules must match the same published bytes.
    No access to the original dirty source worktree is needed.
    """
    if type(reserve_gib) is not int or not 5 <= reserve_gib <= 20:
        raise ValueError('Explicit deployment reserve must be5..20GiB')
    destination, pack = Path(destination), Path(pack_path)
    if (not re.fullmatch('[0-9a-f]{40}', commit or '')
            or not re.fullmatch('[0-9a-f]{64}', pack_sha256 or '')
            or destination.exists() or any(p.is_symlink() for p in (destination, *destination.parents))
            or any(p.is_symlink() for p in (pack, *pack.parents))
            or not pack.is_file() or not 0 < pack.stat().st_size <= 64*2**20
            or any(not re.fullmatch('[A-Za-z0-9_]+[.]py', n) for n in names)
            or not names or len(names) != len(set(names)) or len(names) > 48):
        raise ValueError('New owned path, bounded pack and explicit unique Python modules required')
    with pack.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != pack_sha256:
            raise ValueError('Deployment source pack digest changed')
    # Existing per-run check functions take no pending-size argument. Reserve
    # an extra conservative80MiB for objects/modules before any new writes.
    check()
    if __import__('shutil').disk_usage(destination.parent).free < reserve_gib*2**30+80*2**20:
        raise RuntimeError(f'Owned deployment would violate shared{reserve_gib}GiB reserve plus80MiB pending writes')
    destination.mkdir()
    git_dir = destination/'objects.git'
    subprocess.run(['git','init','--bare',str(git_dir)],check=True,capture_output=True,timeout=10)
    command = ['git','--git-dir='+str(git_dir)]
    with pack.open('rb') as handle:
        subprocess.run(command+['index-pack','--stdin'],stdin=handle,check=True,
                       capture_output=True,timeout=60)
    if subprocess.check_output(command+['cat-file','-t',commit],timeout=10).strip() != b'commit':
        raise ValueError('Pinned source must be a Git commit')
    payloads = {}
    for name in names:
        check()
        path = 'scripts/'+name
        entry = subprocess.check_output(command+['ls-tree',commit,'--',path],timeout=10)
        match = re.fullmatch(rb'100644 blob ([0-9a-f]{40})\t'+re.escape(path.encode())+rb'\n',entry)
        if match is None:
            raise ValueError('Required script is absent, symlinked or has changed mode: '+name)
        blob = match[1].decode()
        size = int(subprocess.check_output(command+['cat-file','-s',blob],timeout=10))
        if not 0 < size <= 2**20:
            raise ValueError('Required script exceeds bounded module size')
        raw = subprocess.check_output(command+['cat-file','blob',blob],timeout=10)
        if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() != blob:
            raise ValueError('Published source object hash differs')
        loaded = sys.modules.get(name[:-3])
        if loaded is not None:
            current = Path(loaded.__file__)
            if current.is_symlink() or current.read_bytes() != raw:
                raise ValueError('Already imported module differs from pinned source: '+name)
        payloads[name] = (raw, blob)
    scripts = destination/'scripts'
    scripts.mkdir()
    proof = {}
    for name, (raw, blob) in payloads.items():
        check()
        with (scripts/name).open('xb') as handle:
            handle.write(raw)
        if (scripts/name).read_bytes() != raw:
            raise ValueError('Source payload changed after deployment')
        proof[name] = dict(bytes=len(raw), blob=blob, sha256=hashlib.sha256(raw).hexdigest())
    check()
    sys.path.insert(0, str(scripts))
    return dict(strategy='new_owned_required_modules_no_seed_mutation', snapshot=str(destination),
                source_commit=commit, source_pack_sha256=pack_sha256, modules=proof,
                shared_reserve_gib=reserve_gib, pending_write_allowance_bytes=80*2**20,
                existing_worktree_modified=False, full_repository_checkout=False)
