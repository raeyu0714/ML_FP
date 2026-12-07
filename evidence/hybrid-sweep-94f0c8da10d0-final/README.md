# Hybrid sweep final logs

- Job `cv-hybrid-sweep-34812767fee8`; commit `8e029b19cad0f6c68a77847e3386d8e72732d760`.
- Terminal Ray status FAILED; sweep report status partial. Ray parent log retrieved UTC `2026-12-07T17:51:34.439981+00:00`.
- Cases A–D passed; E had CUDA OOM; F trained 3 windows and reached 102 steps per cell but sweep validation failed: `ValueError('Input schedule differs between cases')`. No valid F comparison or throughput was recorded.
- F window batches: 8, 47, 47; final cursor 90625.
- Sweep-reported best among passed cases: D; not a valid complete six-case ranking.
- Throughput is per-cell committed updates/hour after the initial window, including subsequent boundary waits.

## Cases

- A: microbatch 1, prefetch 0, window 32, passed; 832.705 updates/hour; peak reserved 4527751168 bytes
- B: microbatch 1, prefetch 1, window 32, passed; 856.702 updates/hour; peak reserved 4731174912 bytes
- C: microbatch 2, prefetch 1, window 32, passed; 860.209 updates/hour; peak reserved 8896118784 bytes
- D: microbatch 4, prefetch 1, window 32, passed; 922.632 updates/hour; peak reserved 17261658112 bytes
- E: microbatch 8, prefetch 1, window 32, oom; unavailable updates/hour; peak reserved unavailable bytes
- F: microbatch 4, prefetch 1, window 50, failed; unavailable updates/hour; peak reserved unavailable bytes

Each case directory contains all available driver logs and JSONL telemetry. Case E failed before JSONL output; that error is in its driver.log. `export-inventory.json` lists verified byte lengths and SHA-256 values for shared-storage exports. `ray-parent.log` is the complete Ray Jobs API driver output, not node/system logs.

Microbatch changes the execution recipe; throughput alone does not establish model quality.
