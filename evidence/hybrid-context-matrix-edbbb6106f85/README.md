# Four-arm Hybrid context matrix: complete run logs

- Run `hybrid-context-matrix-edbbb6106f85`; Ray job `cv-hybrid-matrix-953c6eacb527` (SUCCEEDED; paused at requested 3-window cap).
- Source commit `cf32a5879a64a32f1d825808ba71747a630147d4`; RTX 5090, microbatch 1, effective batch 8, future window width 32.
- Driver log retrieved UTC `2026-12-07T16:46:25.955731+00:00`. Raw JSONL files are original run outputs, exported read-only and SHA-256 verified.
- Cursor 90523 → 90595; 72 jointly committed optimizer updates per cell; 3 windows (8, 32, 32). Four model and one data checkpoint hashes verified in checkpoint-readback.log.
- CUDA peak allocated: 3973436416 bytes; peak reserved: 4527751168 bytes (cumulative process peak in per-step telemetry; not independent per-cell peaks).
- All 72 recorded per-cell input identity hashes matched their shared batch identity: True.

## Timings

- Window CPU wall seconds: 21.453, 64.287, 64.058; checkpoint/commit seconds: 1.685, 1.518, 1.445.
- Mean per-cell synchronized optimizer-step wall seconds (72 steps, including warmup):
  - `casp_context`: 0.6733 s
  - `edm_context`: 0.3473 s
  - `eloftr_context`: 0.4143 s
  - `hybrid_native`: 0.3652 s
- Window wall excludes actor initialization and not all between-window elapsed time; per-cell times are synchronized wall time, not pure GPU kernel time.

## Files

- `ray-driver.log`: full Ray Jobs log as returned by the API, not individual Ray system/node logs.
- `training.jsonl`: all 72 detailed step records, timing, losses, input identities and cumulative VRAM.
- `windows.jsonl`: all 3 committed window timing records.
- `checkpoint-readback.log`: read-only final journal and file-hash verification.
- `job-status.json`: terminal status snapshot.

## SHA-256

- `checkpoint-readback.log`: `60a0f464107b8bdc0c27d1cdc3c6b6c6308c2a2906894d1b110243e9c092bc5b` (3058 bytes)
- `job-status.json`: `9905cb5e43b3bb2caf9550302b08a7be58f5ccdb374d0f2df97d3b26fccb3550` (4971 bytes)
- `ray-driver.log`: `eea43b7392717e7c6bb4b0a90e363c83b34c5ea6b3ef08a4eb2bc9c3084b2f85` (93870 bytes)
- `training.jsonl`: `dba0e61dc9faa7a2e637b27ed2f65ae4fb7f16ba1a851c020461ba86c801a660` (200251 bytes)
- `windows.jsonl`: `a65c65b08579cfb1bb59ae1b31c20ffcd6df8b377446a9e3030a7d9bb00d67db` (3499 bytes)
