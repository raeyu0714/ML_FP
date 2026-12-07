# Hybrid sweep snapshot v2

- Job `cv-hybrid-sweep-34812767fee8`, commit `8e029b19cad0f6c68a77847e3386d8e72732d760`.
- Parent Ray log captured UTC `2026-12-07T17:43:17.555052+00:00`; child files exported later and are an in-progress snapshot.
- Overall sweep status: running; F is running, so this is not the final result.
- Throughput is per-cell committed updates/hour after the initial window, including subsequent boundary waits.

## Cases

- A: microbatch 1, prefetch 0, window 32, passed; 832.705 updates/hour; peak reserved 4527751168 bytes
- B: microbatch 1, prefetch 1, window 32, passed; 856.702 updates/hour; peak reserved 4731174912 bytes
- C: microbatch 2, prefetch 1, window 32, passed; 860.209 updates/hour; peak reserved 8896118784 bytes
- D: microbatch 4, prefetch 1, window 32, passed; 922.632 updates/hour; peak reserved 17261658112 bytes
- E: microbatch 8, prefetch 1, window 32, oom; unavailable updates/hour; peak reserved unavailable bytes
- F: microbatch 4, prefetch 1, window 50, running; unavailable updates/hour; peak reserved unavailable bytes

Case E encountered CUDA out-of-memory; its error and partial logs are preserved. Case F uses the fastest successful prefetch case with window 50.

Each case directory includes available driver.log and detailed JSONL telemetry. `export-inventory.json` lists verified byte lengths and SHA-256 values. F logs may be incomplete or not yet present. The parent log and child export were taken at different times.

Microbatch changes the execution recipe; throughput alone does not establish model quality.
