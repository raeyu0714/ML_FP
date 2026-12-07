# Supplier V2 five-window resume

- Job `cv-hybrid-v2fix-16295bca1ffa`: SUCCEEDED and paused at the requested 5-window cap.
- Commit `1d9ab5a220d618f5403933311a3319e6e523276e`; run `hybrid-sweep-94f0c8da10d0-d`; microbatch 4, GPU prefetch on, window 32.
- Four cells jointly advanced from 72 to 232 updates; data cursor 90595 → 90755; no active window at final readback. Five checkpoint files verified by SHA-256.
- 160 new step records; monotonic contiguous batch indices: True; every cell input identity matches shared batch identity: True. This is not a full independently matched V1/V2 sample sequence test.
- Peak CUDA allocated 14596756480 bytes, reserved 17337155584 bytes (process cumulative, not per-cell).

## Timing

- First V2 window wall: 62.087 s; warm windows wall: 55.709, 63.435, 68.807, 72.716 s (mean 65.167 s).
- V2 warm windows 2–5: 128 updates / 283.618 s = 1624.722 updates/hour per cell, including subsequent boundary waits; excludes startup and first window.
- V1 D historical sweep reported 922.632 updates/hour on windows 2–3 after initial window; V2/V1 ratio 1.761. This is observational, different data segments, samples, timing and cache state; not a controlled matched-input benchmark or proof of speedup.

## Supplier receipts

- window | cold | init s | sampling s | manifest rows s | endpoint s
- window-090595 | True | 4.972935 | 12.533403 | 0.298166 | 3.373639
- window-090627 | False | 0.000001 | 0.000111 | 0.076773 | 10.651999
- window-090659 | False | 0.000000 | 0.000117 | 0.076280 | 10.968337
- window-090691 | False | 0.000000 | 0.000166 | 0.078083 | 10.656977
- window-090723 | False | 0.000000 | 0.000138 | 0.082019 | 10.185712

## Files

- `ray-driver.log`: full Ray Jobs API driver output.
- `training.jsonl` and `windows.jsonl`: original cumulative D-run logs, including pre-existing V1 rows; filter invocation `f45b0a91c4b74ab4acc37733bbc81dda` for V2.
- `receipts/`: five committed V2 supply-result, acquisition and manifest files, SHA-256 verified on export.
- `regression-test.log`: requested cold/warm supplier tests, 2 passed.
- `prelaunch-checkpoint-readback.log`, `final-checkpoint-readback.log`: checkpoint hash and cursor evidence.
- `export-inventory.json`: exported file SHA-256 and sizes.

Failed staging data and all pre-existing checkpoints were not deleted; original launcher explicitly retains checkpoints. No formal 100k training was started.
