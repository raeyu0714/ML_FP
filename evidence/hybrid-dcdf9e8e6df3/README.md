# Hybrid resume log and timing snapshot

- Training job: `cv-hybrid-resume-dcdf9e8e6df3` (RUNNING at log retrieval)
- Source commit: `0f53d402f65f0b19d923312a6711c0f86d4f54e8`
- Log retrieved UTC: `2026-12-07T03:44:22.117070+00:00`; live driver/forwarded-worker snapshot, not final.
- Log SHA-256: `1fc2c3d661084680173d7166c842f52a7527bca8ebf1cb27709f3cad3f7f72ef`; 64537 bytes.
- Completed window records: 96; latest logged cursor: 94312 (log, not independently checkpoint-verified).

## Checkpoint-to-checkpoint throughput

- Start: `2026-12-07T02:57:00.000380+00:00`, 3181 optimizer updates, cursor 93704.
- End: `2026-12-07T03:43:14.149266+00:00`, 3773 optimizer updates, cursor 94296.
- Elapsed between readbacks: 2774.149 seconds; 592 committed updates; average 768.236 updates/hour.
- Remaining from second checkpoint: 96227 updates; constant-rate estimate 125.257 hours; estimated completion `2026-12-12T08:58:39.866923+00:00`. This projection assumes no change in speed or interruption, and is not a guarantee.
- Both checkpoint-readback jobs independently checked model/data file sizes and SHA-256; full provenance in accompanying JSON records. The readback timestamp is used as the timing proxy, not the exact checkpoint commit timestamp; endpoint readback lag can affect the estimate.

## Window timings in log

- Eight-batch completed windows: 95; mean logged `window_wall_seconds`: 14.451s; median: 14.291s.
- The log describes these as CPU wall time including begin/restore/data/wait/checkpoint, excluding actor initialization; they are not GPU kernel timings and do not capture all between-window elapsed time. The checkpoint-to-checkpoint rate is the observed end-to-end rate.
- `native_training_qualified: false` is a log field, not evidence of full-run qualification.
