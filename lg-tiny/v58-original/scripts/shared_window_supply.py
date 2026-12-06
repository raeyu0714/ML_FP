"""Supply a fixed next training window from the existing qualified catalog.

The caller owns decoder setup, download authority, persistent traffic ledger
and disk/time budget. This module never scans the full dataset, resamples,
submits jobs, deletes files or authorizes network use.
"""
import hashlib
import json
import os
from pathlib import Path
import time

from tiny_staged_manifest import SOURCES, window_rows


def supply_window(manifest, manifest_sha256, catalog, decoders, data_root,
                  record, save, check, *, retained_roots=(), require_retained=False):
    """Extract only fixed endpoints, reusing retained identical bodies if present.

    `catalog` is the pinned read-only complete content catalog. `decoders`
    contains the indexed RGB range reader and retained local depth reader.
    `check(pending_bytes)` enforces the caller's cumulative storage/time budget;
    range-reader callbacks must account physical traffic separately.
    """
    start = manifest.get('start_update', 0)
    window_rows(manifest, start, manifest['prepared_updates'])
    root = Path(data_root)
    record.update(schema='tiny-indexed-batch-acquisition-v1', status='supplying_fixed_window',
        manifest_sha256=manifest_sha256, native_data_root=str(root),
        window_start_update=start, prepared_pairs=len(manifest['rows']),
        updates=0, pair_exposures=0, geometry_qualified=False, data_ready=False,
        AUC_measured=False, files=[], selected_body_bytes=0, reused_files=0,
        supplied_files=0, source_metrics={})
    save()
    # Precompute only this window's extents, not all77659 bodies.
    selected = {}
    for kind, field in [('image', 'required_images'), ('depth', 'required_depths')]:
        rows = []
        for name in manifest[field]:
            item = catalog.execute(
                'SELECT kind,member,offset,bytes,sha256,detail FROM content WHERE path=?',
                (name,)).fetchone()
            if item is None or item[0] != kind:
                raise FileNotFoundError('Fixed endpoint missing from completed catalog: '+name)
            rows.append((name, *item))
        selected[kind] = sorted(rows, key=lambda row: row[3])
    started = time.monotonic()
    for kind, rows in selected.items():
        tick = time.monotonic()
        for name, _, member, offset, size, sha, detail_json in rows:
            check(size)
            target = root/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError('New window destination already exists: '+str(target))
            reused = False
            for prior_root in retained_roots:
                old = Path(prior_root)/name
                if not old.is_file() or old.is_symlink() or old.stat().st_size != size:
                    continue
                with old.open('rb') as handle:
                    if hashlib.file_digest(handle, 'sha256').hexdigest() != sha:
                        continue
                os.link(old, target)
                reused = True
                break
            if not reused:
                if require_retained:
                    raise FileNotFoundError('Completed cache endpoint missing or SHA-mismatched: '+name)
                decoder = decoders[kind]
                decoder.seek(offset)
                temporary = target.with_name(target.name+'.partial')
                remaining, digest = size, hashlib.sha256()
                with temporary.open('xb') as handle:
                    while remaining:
                        check(0)
                        body = decoder.read(min(2**20, remaining))
                        if not body:
                            raise EOFError('Truncated fixed endpoint: '+name)
                        handle.write(body)
                        digest.update(body)
                        remaining -= len(body)
                if digest.hexdigest() != sha:
                    raise ValueError('Supplied endpoint differs from qualified catalog: '+name)
                temporary.replace(target)
            record['files'].append(dict(json.loads(detail_json), path=name, kind=kind,
                archive_member=member, source_url=SOURCES[kind][1], local_path=str(target),
                bytes=size, sha256=sha, content_read_check='passed',
                qualification_basis='previous full body decode plus supplied body SHA',
                reused_retained_body=reused))
            record['selected_body_bytes'] += size
            record['reused_files'] += int(reused)
            record['supplied_files'] += int(not reused)
            save()
        record['source_metrics'][kind] = dict(files=len(rows), seconds=time.monotonic()-tick)
    record.update(status='completed_endpoint_acquisition_content_read_checks',
                  wall_seconds=time.monotonic()-started)
    save()
    return record
