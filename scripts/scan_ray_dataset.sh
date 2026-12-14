#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-/mnt/shared/shared-storage/VLLab_Rae/G2L/datasets}"
OUT="${2:-$PWD/dataset_summary.json}"
META="${MLFP_METADATA:-/home/VLLab_Rae/G2L/third_party/accelerated_features/assets/megadepth_1500.json}"
python3 - "$ROOT" "$OUT" "$META" <<'PY'
import os, sys, json, stat, socket, collections, datetime
from pathlib import Path
root=Path(sys.argv[1]).resolve(); out=Path(sys.argv[2]).resolve(); meta=Path(sys.argv[3])
if not root.is_dir(): raise SystemExit(f'Dataset root not found: {root}; pass the actual training dataset root as argument 1')
if out.is_relative_to(root): raise SystemExit('Output must be outside dataset root')
images={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff','.ppm','.pgm'}
depth_ext={'.h5','.hdf5','.pfm','.exr','.dpt'}
array_ext={'.npy','.npz','.mat','.pt','.pth','.pkl'}
metadata_ext={'.json','.jsonl','.csv','.txt','.xml','.yaml','.yml','.bin','.db'}
stats={}; errors=[]; skipped=0; seen=set(); allocated=0; unique_bytes=0

def new(): return {'files':0,'directories':0,'bytes':0,'rgb_candidate_files':0,'depth_candidate_files':0,'array_files':0,'metadata_candidate_files':0,'other_files':0,'extensions':{},'scene_candidates':set()}

def err(e): errors.append(str(e))
for base,dirs,files in os.walk(root,followlinks=False,onerror=err):
    rel=Path(base).relative_to(root); parts=rel.parts; group=parts[0] if parts else '(root)'
    s=stats.setdefault(group,new()); s['directories']+=1
    # Avoid cycles, count but do not traverse symlinks.
    syms=[d for d in dirs if (Path(base)/d).is_symlink()]; skipped+=len(syms); dirs[:]=[d for d in dirs if d not in syms]
    for name in files:
        p=Path(base)/name
        try: st=p.lstat()
        except OSError as e: err(e); continue
        if stat.S_ISLNK(st.st_mode): skipped+=1; continue
        if not stat.S_ISREG(st.st_mode): continue
        s['files']+=1; s['bytes']+=st.st_size
        key=(st.st_dev,st.st_ino)
        if key not in seen:
            seen.add(key); unique_bytes+=st.st_size; allocated+=getattr(st,'st_blocks',0)*512
        ext=p.suffix.lower() or '(none)'; row=s['extensions'].setdefault(ext,{'files':0,'bytes':0}); row['files']+=1; row['bytes']+=st.st_size
        low=[x.lower() for x in parts]; depth_hint=any('depth' in x or x in {'depths','disparity','disp'} for x in low[1:]) or 'depth' in p.stem.lower()
        # Do not treat the dataset name MegaDepth itself as a depth-map directory.
        if (ext in depth_ext) or (depth_hint and ext in images|array_ext): s['depth_candidate_files']+=1
        elif ext in images: s['rgb_candidate_files']+=1
        elif ext in array_ext: s['array_files']+=1
        elif ext in metadata_ext: s['metadata_candidate_files']+=1
        else: s['other_files']+=1
        if ext in images or ext in depth_ext:
            for x in parts:
                if x.isdigit() and len(x)>=3: s['scene_candidates'].add(x); break
    if sum(x['files'] for x in stats.values()) and len(stats)>0 and not parts: print(f'Scanning {root}',file=sys.stderr,flush=True)
keys=['files','directories','bytes','rgb_candidate_files','depth_candidate_files','array_files','metadata_candidate_files','other_files']
total={k:sum(s[k] for s in stats.values()) for k in keys}
for s in stats.values():
    s['scene_candidate_count']=len(s['scene_candidates']); s['scene_candidates']=sorted(s['scene_candidates']); s['GiB']=round(s['bytes']/2**30,4)
total.update(GiB=round(total['bytes']/2**30,4),unique_inode_bytes=unique_bytes,allocated_unique_inode_GiB=round(allocated/2**30,4))
eval_info={'path':str(meta),'exists':meta.is_file()}
if meta.is_file():
    try:
        data=json.loads(meta.read_text()); eval_info['json_type']=type(data).__name__
        if isinstance(data,list):
            pairs=[r for r in data if isinstance(r,dict) and isinstance(r.get('pair_names'),(list,tuple)) and len(r['pair_names'])==2]
            names={str(n) for r in pairs for n in r['pair_names']}; scenes={str(r['scene_id']) for r in pairs if r.get('scene_id') is not None}
            eval_info.update(rows=len(data),image_pairs=len(pairs),unique_image_paths=len(names),scene_count=len(scenes),scene_ids=sorted(scenes))
        elif isinstance(data,dict): eval_info['top_level_keys']=list(data)[:50]
    except Exception as e: eval_info['error']=str(e)
result={'hostname':socket.gethostname(),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(root),'totals':total,'top_level_groups':stats,'evaluation_metadata':eval_info,'skipped_symlinks':skipped,'scan_error_count':len(errors),'scan_errors_sample':errors[:100],'notes':['File types and scene IDs are inferred from extensions and paths; RGB candidates are not verified decoded photographs.','HDF5/PFM/EXR files are counted as depth candidates, not confirmed depth maps.','Logical bytes count directory entries; unique inode allocation deduplicates hard links.','No symlink targets scanned. Training pair count is not inferred from number of photographs.']}
out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print('\nDataset summary:',root)
print(f"{'Group':32s} {'GiB':>12s} {'Files':>12s} {'RGB cand.':>12s} {'Depth cand.':>12s} {'Scenes*':>9s}")
for name,s in sorted(stats.items()): print(f"{name[:32]:32s} {s['GiB']:12.3f} {s['files']:12,d} {s['rgb_candidate_files']:12,d} {s['depth_candidate_files']:12,d} {s['scene_candidate_count']:9,d}")
print(json.dumps({'totals':total,'evaluation_metadata':eval_info,'skipped_symlinks':skipped,'scan_error_count':len(errors)},indent=2,ensure_ascii=False)); print('Saved:',out)
PY
