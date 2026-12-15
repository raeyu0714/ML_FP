#!/usr/bin/env python3
"""Check the eight published checkpoint files without importing PyTorch."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
rows=json.loads((root/'manifest.json').read_text())['checkpoints']
if len(rows)!=8 or len({r['id'] for r in rows})!=8:
    raise ValueError('Expected eight distinct final checkpoints')
for row in rows:
    path=root/row['filename']
    if not path.is_file() or path.stat().st_size!=row['bytes']:
        raise ValueError(f'Missing or wrong size: {path}')
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=row['sha256']:
        raise ValueError(f'SHA-256 mismatch: {path}')
    print('PASS',row['id'],path.name)
print('VERIFIED 8/8')
