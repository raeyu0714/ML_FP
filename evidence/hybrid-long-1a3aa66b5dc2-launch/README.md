# Four-arm long-training launch

- Job: `cv-hybrid-long-1a3aa66b5dc2`; source `07bfb4d724beee7d7ff208831c8dfafb613e9213`; bundle SHA-256 `1d6b21f051d98f90b319793ad83155cc842ad8f1dca87bbeabb61f431547a71b`.
- Run: `hybrid-sweep-94f0c8da10d0-d`; resume from jointly committed 328 updates/cell and data cursor 90851; goal 100000 updates/cell.
- Ray resource: one RTX 5090 GPU; no prelaunch benchmark/smoke test.
- Entrypoint: `/home/VLLab_Rae/cv-cuda-py312-v1/bin/python /mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-deployments/bundle-1d6b21f051d98f90b319793ad83155cc842ad8f1dca87bbeabb61f431547a71b/run_hybrid_shared_windows.py`, plus original qualified source/manifest/acquisition/metadata/weights/source snapshot paths from the prior invocation, `--run-id hybrid-sweep-94f0c8da10d0-d --context-arms hybrid_native,casp_context,edm_context,eloftr_context --resume --windows 0 --optimizer-updates 100000 --maximum-updates 190523`.
- Environment: `HYBRID_SUPPLIER_VERSION=v2`, `HYBRID_PAIR_MICROBATCH=4`, `HYBRID_GPU_PREFETCH=1`, `HYBRID_ASYNC_ACK=1`, `HYBRID_PINNED_REUSE=1`, `HYBRID_WINDOW_UPDATES=32`, `HYBRID_RUN_WALL_SECONDS=82800`, `HYBRID_DATA_STORE_BYTES=8589934592`, `HYBRID_RETRY_INCOMPLETE_SUPPLY=1`, `HYBRID_PRUNE_CHECKPOINTS=0`, `PYTHONHASHSEED=53`.
- Shared run directory: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-sweep-94f0c8da10d0/hybrid-sweep-94f0c8da10d0-d`.
- Live telemetry: `output/training.jsonl`, `output/windows.jsonl`; Ray Jobs API driver log; per-supply receipts under descriptor-bound supplier root.
- Journal and model/data checkpoints: `journal/journal.json`, `journal/models/`, `journal/data-state/` under the run directory.
- Launch snapshot retrieved UTC `2026-12-07T19:35:17.340230+00:00`: RUNNING; log reports first joint window committed at 360 updates/cell, cursor 90883. Live state may have advanced.
- 82800-second wall limit and 900-second checkpoint reserve are configured; reaching the allocation limit is not completion of 100000 updates. Further invocations require resume from the committed journal.
