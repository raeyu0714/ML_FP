# Hybrid six-case sweep — in-progress snapshot

- Job `cv-hybrid-sweep-34812767fee8`; source commit `8e029b19cad0f6c68a77847e3386d8e72732d760`.
- Parent Ray log captured UTC `2026-12-07T17:40:15.907429+00:00`; child files are a subsequent read-only snapshot exported from shared storage. Case D was running at export and its files are incomplete; E/F had not started.
- Overall sweep status: running. This is not a final ranking.
- Each completed case has three windows and independent checkpoint/input identity verification by the sweep. Throughput uses committed updates per cell after first window, including subsequent boundary waits.

## Cases

- Case | microbatch | prefetch | window | status | updates/hour | peak reserved bytes
- A | 1 | 0 | 32 | passed | 832.705 | 4527751168
- B | 1 | 1 | 32 | passed | 856.702 | 4731174912
- C | 2 | 1 | 32 | passed | 860.209 | 8896118784
- D | 4 | 1 | 32 | running | pending | pending

## Files

- `ray-parent.log`: Ray Jobs API driver output; `sweep-summary.json`: sweep report snapshot.
- Per-case `driver.log`, `output/training.jsonl`, and `output/windows.jsonl` contain loss, step/window timing, input identity, H2D and VRAM telemetry.
- `export-inventory.json` records per-file SHA-256 verified on export. Running files may have advanced while this snapshot was collected.

The timings are per-cell updates/hour, not aggregate across four cells. Changes to microbatch alter execution and recipe; no model-quality conclusion follows from throughput alone.
