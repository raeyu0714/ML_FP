# Ray decode-worker benchmark evidence (2026-12-12)

This evidence compares two completed Ray Jobs runs configured with 2 and 4 decode workers. Both logs report three 32-batch adapter windows; this report excludes window 1 and reports windows 2–3 only. The driver logs and original local API response records are included verbatim from the supplied captured responses.

## Files

- `workers-2/driver.log`, `workers-4/driver.log`: full `body.logs` strings, UTF-8 encoded without newline/ANSI cleanup or line filtering.
- `workers-*/ray-log-response.json`: the locally captured Ray API response records.
- `metrics.json`: per-window metrics parsed from the corresponding driver logs.

## Interpretation and limits

`window_wall_seconds` includes CPU wall time for begin/restore/data/wait/checkpoint and explicitly excludes actor initialization; it is not GPU kernel time. `window_updates_per_hour_excluding_boundary` is 32 batches per logged window wall time. `boundary_inclusive_updates_per_hour` adds the logged `boundary_prepare_seconds` for the boundary following that window; it is not a full end-to-end job throughput measure. Cell `step_seconds` are reported as observed; CUDA execution is asynchronous. H2D CUDA event time, H2D wall time, exposed wait, bytes and reuse counts are retained where logged. RSS is the decoder host process peak, not cluster-wide RSS. VRAM device-wide usage was not captured; CUDA peak allocated/reserved values appear on per-step records where available in full driver logs and are not represented as device-wide VRAM.

These are two captured completed runs, not a randomized/repeated controlled experiment. Window 1 is excluded as requested; results are only the two measured later windows per run. No Ray node/system logs or other telemetry are claimed or synthesized. The logs show the jobs paused successfully at a committed `window_cap` boundary after the three-window cap, before the 100,000-update target, so these are bounded benchmark segments, not completed full training.

## Integrity

Exact byte lengths and SHA-256 digests for every included driver log and source API response are recorded in `metrics.json`.
