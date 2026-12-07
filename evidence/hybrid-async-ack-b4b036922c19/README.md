# Hybrid async ACK / pinned reuse three-window run

- Job `cv-hybrid-ack-b4b036922c19`: SUCCEEDED; source commit `07bfb4d724beee7d7ff208831c8dfafb613e9213`.
- Run `hybrid-sweep-94f0c8da10d0-d`: four cells 232 → 328 updates, cursor 90755 → 90851; final active window false; all model/data checkpoint hashes verified.
- 96 contiguous batch records; each cell shared-input identity matched. GPU prefetch, async ACK and pinned reuse enabled.
- CUDA peak allocated 14596756480 bytes; reserved 17337155584 bytes (process cumulative, not per-cell).

## Window timing and ACK

- Window | batches | wall s | ACK count | ACK RPC total s | final drain wall s | reused pinned bytes
- 1 | 32 | 58.535 | 32 | 0.158394 | 0.006453 | 6241158080
- 2 | 32 | 53.127 | 32 | 0.211584 | 0.006713 | 6442485760
- 3 | 32 | 52.169 | 32 | 0.219147 | 0.005974 | 6442485760

ACK RPC total may overlap computation; do not add it to end-to-end wall time. Reused pinned bytes are cumulative transfer bytes, not retained pool size. Window wall excludes actor initialization and not all boundary waits.

## Files

- `ray-driver.log`: complete Ray Jobs API driver output.
- `training.jsonl` and `windows.jsonl`: cumulative D-run logs; filter invocation `2f126765e3fa481e95b05259593b83cd` for this run.
- `checkpoint-readback.log`: final journal and five checkpoint hashes.
- `receipts/`: three supply receipts, acquisition receipts and manifests; verified export checksums in `export-inventory.json`.
- `job-status.json`: terminal status snapshot.

No separate validation or benchmark job was run before launch. The run stopped after the requested three windows; no 100k training was started.
