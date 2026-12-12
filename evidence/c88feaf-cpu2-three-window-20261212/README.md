# c88feaf CPU2 three-window Ray benchmark evidence

Tested source revision: `c88feaf43aa1d94c074a87bef0d0e9b360e66aec` (experiments/hybrid-context-matrix). Prior evidence branch base: `016c2e3720fdd684eaa4fe34bf31f778ca7fd5cf`. This evidence snapshot contains the complete available Ray driver `body.logs` strings for the final successful CPU2 run, the failed earlier replay, and the read-only CPU-capacity probe, plus the captured API response records and status detail. Logs are UTF-8 bytes copied without ANSI cleanup, filtering, or newline normalization. `source-integrity.json` gives exact byte lengths and SHA-256 digests. `detailed-metrics.json` contains the exact completed-window summary records parsed from logs; it does not fill missing timing values.

## Outcomes and limits

- Final run `coord-c88-cpu2-cleanboundary-abd7cad9a94f`: Ray reports `SUCCEEDED`; driver reports three 32-batch windows, then `paused_at_committed_boundary` (`window_cap`) at 18,120 committed optimizer updates, below the 100,000 target. This is a bounded benchmark segment, not completed training.
- Earlier replay `coord-c88-cpu2-resume-2fda202d1f93`: Ray reports `FAILED`; captured driver traceback ends `ValueError: Persisted active plan cursor/window/count mismatch`. Its preceding completed window reports `native_training_qualified: false`, so do not treat it as qualified native training.
- Capacity probe `coord-c88-ray-capacity-78ae39941e70`: captured cluster reports 4 CPUs on the GPU node and 1 GPU. The trainer reserves 1 CPU, leaving at most 3 on that node; 4 additional producer CPUs could not fit. No CPU4 producer benchmark measurements were made.
- RNG qualification: the successful run's qualification is limited to the exact behavior/flags and logs present; it does **not** establish exact RNG-state equivalence or deterministic replay. Window 1 is excluded from comparative interpretation; no window-1 timing is presented here.
- Captured artifacts are Ray driver logs and API response/detail records only. No node/system logs, GPU utilization telemetry, or unstated timings are claimed.

## Files

Each job directory includes `driver.log`, the full captured `ray-log-response.json`, and a reduced `job-detail.json` retaining status and metadata without duplicating its full entrypoint. `detailed-metrics.json` retains parsed completed-window summaries from raw logs.
