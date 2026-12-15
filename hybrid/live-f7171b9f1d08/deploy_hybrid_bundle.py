#!/usr/bin/env python3
"""Stage a content-addressed Hybrid source bundle once; never replace deployments."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
import tempfile


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20),b''):
            digest.update(block)
    return digest.hexdigest()


def safe_members(bundle):
    root=bundle.resolve()
    for member in bundle.rglob('*'):
        if 'results' in member.relative_to(bundle).parts or '__pycache__' in member.parts:
            continue
        if member.is_symlink():
            raise ValueError('Bundle must not contain symlinks: '+str(member))
        if member.is_file() and '__pycache__' not in member.parts and member.suffix!='.pyc':
            resolved=member.resolve(strict=True)
            resolved.relative_to(root)
            yield member


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    pack=sub.add_parser('pack')
    pack.add_argument('--source',type=Path,required=True)
    pack.add_argument('--archive',type=Path,required=True)
    stage=sub.add_parser('stage')
    stage.add_argument('--archive',type=Path,required=True)
    stage.add_argument('--sha256',required=True)
    stage.add_argument('--deploy-root',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='pack':
        source=args.source.resolve(strict=True)
        archive=args.archive.absolute()
        if archive.exists() or archive.is_symlink(): raise FileExistsError(archive)
        archive.parent.mkdir(parents=True,exist_ok=True)
        files=list(safe_members(source))
        with tarfile.open(archive,'x:gz') as tar:
            for path in sorted(files):
                relative=path.relative_to(source)
                info=tar.gettarinfo(str(path),arcname=relative.as_posix())
                info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
                with path.open('rb') as handle: tar.addfile(info,handle)
        print(sha256(archive))
        return
    if len(args.sha256)!=64 or any(c not in '0123456789abcdef' for c in args.sha256):
        parser.error('--sha256 must be a lowercase SHA-256')
    archive=args.archive.resolve(strict=True)
    if sha256(archive)!=args.sha256: raise ValueError('Uploaded bundle SHA-256 mismatch')
    deploy_root=args.deploy_root.resolve()
    deploy_root.mkdir(parents=True,exist_ok=True)
    destination=deploy_root/('bundle-'+args.sha256)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Content-addressed deployment already exists; refusing overwrite: '+str(destination))
    staging=Path(tempfile.mkdtemp(prefix='.hybrid-stage-',dir=deploy_root))
    try:
        with tarfile.open(archive,'r:gz') as tar:
            root=staging.resolve()
            for member in tar.getmembers():
                target=(staging/member.name).resolve()
                target.relative_to(root)
                if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                    raise ValueError('Only regular files/directories are allowed in source bundle')
            tar.extractall(staging,filter='data')
        os.rename(staging,destination)
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
    print(destination)


if __name__=='__main__': main()
