# 24 GB Ray live training evidence

{
  "snapshot_capture_utc": "2026-12-12T05:06:29.461140+00:00",
  "snapshot_consistency": "single API log response; live, non-atomic snapshot",
  "live_job": {
    "submission_id": "coord-c88-ram24-long-987c67e345af",
    "job_id": "05000000",
    "status": "RUNNING",
    "source_commit": "c88feaf43aa1d94c074a87bef0d0e9b360e66aec",
    "tested_branch": "experiments/hybrid-context-matrix",
    "training_step_events": 256,
    "committed_window_events": 8,
    "latest_committed_optimizer_updates": 18472,
    "first_committed_optimizer_updates": 18248,
    "target_optimizer_updates": 100000,
    "window_update_count": [
      32,
      32,
      32,
      32,
      32,
      32,
      32,
      32
    ]
  },
  "timing_notes": "Window scope is CPU wall including begin/restore/data/wait/checkpoint and excluding actor initialization; per-step wall and CUDA H2D timings are distinct. Model cell timings are async CPU-side step_seconds/wall_seconds, not CUDA kernel time. Raw full driver logs preserve each timing record.",
  "replay": {
    "submission_id": "coord-c88-ram24-replay-fc18b4f821e2",
    "status": "SUCCEEDED",
    "snapshot_log_capture_utc": "2026-12-12T05:06:32.563906+00:00"
  },
  "memory_limit_verification": {
    "submission_id": "ram24-worker-cgroup-9e1161a80d2c",
    "status": "SUCCEEDED",
    "capture_utc": "2026-12-12T05:06:35.002607+00:00",
    "memory_current_bytes": 10633093120,
    "memory_max_bytes": 25769803776,
    "limitation": "cgroup sample is worker memory only; no node-wide or supplier telemetry claimed"
  },
  "notes": [
    "Secrets-marker scan passed for bearer token, GitHub token, AWS key and private-key markers.",
    "Snapshot is bounded to data captured from API, no extra polling or live job control."
  ]
}

Files include the raw captured API detail/log responses, parsed JSONL timing events, and CSV per-step-per-context records (all available steps and model-cell timings). Source identity was confirmed as an ancestor of the tested branch at capture.
