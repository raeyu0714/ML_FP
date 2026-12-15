#!/usr/bin/env python3
"""Finish the existing four-arm 100k run with short, sequential Ray jobs.

Run OUTSIDE the GPU job, from the same client that submitted the successful R3
job. Reuse its exact entrypoint (including GPU task, bundle and environment).
In that entrypoint replace ONLY the --windows value with __HYBRID_WINDOWS__
(e.g. a Python string argument "0" becomes "__HYBRID_WINDOWS__"). Keep --resume,
the original run ID, recipe, data and journal. No fresh training or cleanup.

Example:
  python finish_coordinate_training.py --address "$RAY_DASHBOARD_URL" \
      --entrypoint-file r3_resume_entrypoint.txt --updates 37640 --cursor 128163
If the previous submission used runtime_env or entrypoint resources, pass
the same JSON JobSubmissionClient.submit_job options via --submit-options.
The wrapper submits one job at a time; no concurrent writers or blind retries.
"""
import argparse
import json
import re
import time
import uuid
from pathlib import Path

RUN_ID = "hybrid-coordinate-full-2cd6250fc351"
TARGET = 100000
CELLS = {"casp_context", "edm_context", "eloftr_context", "hybrid_native"}
MARKER = "__HYBRID_WINDOWS__"
TERMINAL = {"SUCCEEDED", "FAILED", "STOPPED"}


def records(log):
    """Read single-line pause and multiline completion JSON in Ray task logs."""
    lines = []
    for line in log.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        line = re.sub(r"^\s*\([^\n]*?pid=\d+[^\n]*?\)\s*", "", line)
        lines.append(line)
    decoder = json.JSONDecoder()
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("{"):
            continue
        try:
            value, _ = decoder.raw_decode(line.lstrip())
        except json.JSONDecodeError:
            # The final production receipt is pretty-printed.
            try:
                value, _ = decoder.raw_decode("\n".join(lines[i:]).lstrip())
            except json.JSONDecodeError:
                continue
        if isinstance(value, dict):
            yield value


def advance(log, updates, cursor):
    finals = [r for r in records(log) if r.get("status") in
              {"paused_at_committed_boundary", "paused_with_active_window", "completed"}]
    if not finals:
        raise RuntimeError("No application terminal record; Ray SUCCEEDED is not completion")
    r = finals[-1]
    if r["status"] == "completed":
        cells = r.get("cells", {})
        if (r.get("run_id") != RUN_ID or r.get("model_final_updates") != TARGET
                or r.get("next_batch_index") != cursor + TARGET - updates
                or set(cells) != CELLS
                or any(c.get("updates") != TARGET for c in cells.values())):
            raise RuntimeError("Invalid four-cell completion receipt")
        return TARGET, r["next_batch_index"], True
    if (r["status"] != "paused_at_committed_boundary"
            or r.get("reason") not in {"window_cap", "memory_headroom"}
            or r.get("target_optimizer_updates") != TARGET):
        raise RuntimeError("Unexpected pause; preserve journal and inspect: " + str(r))
    u, c = r.get("committed_optimizer_updates"), r.get("next_batch_index")
    if (type(u) is not int or type(c) is not int or not updates < u < TARGET
            or c - cursor != u - updates):
        raise RuntimeError("No forward progress or inconsistent cursor; do not retry")
    return u, c, False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--address", required=True, help="Existing Ray Jobs API/dashboard URL")
    p.add_argument("--entrypoint-file", required=True, type=Path)
    p.add_argument("--submit-options", type=Path, help="JSON of original submit_job kwargs")
    p.add_argument("--updates", required=True, type=int, help="Verified committed updates before launch")
    p.add_argument("--cursor", required=True, type=int, help="Verified journal cursor before launch")
    p.add_argument("--windows", type=int, default=50, help="Maximum windows per job (default 50)")
    p.add_argument("--log-dir", type=Path, default=Path("finish-coordinate-logs"))
    args = p.parse_args()
    if not 0 <= args.updates < TARGET or args.cursor < args.updates or not 1 <= args.windows <= 50:
        p.error("Expected unfinished verified cursor and 1..50 windows")
    template = args.entrypoint_file.read_text()
    if template.count(MARKER) != 1 or "--resume" not in template or "--windows" not in template:
        p.error("Reuse the R3 resume entrypoint with exactly one windows placeholder")
    if RUN_ID not in template:
        p.error("Entrypoint must explicitly refer to the existing coordinate run")
    options = json.loads(args.submit_options.read_text()) if args.submit_options else {}
    if not isinstance(options, dict) or set(options) & {"entrypoint", "submission_id", "job_id"}:
        p.error("submit-options must be original job options without entrypoint or job ID")
    entrypoint = template.replace(MARKER, str(args.windows))
    args.log_dir.mkdir(parents=True, exist_ok=True)
    from ray.job_submission import JobSubmissionClient
    client = JobSubmissionClient(args.address)
    updates, cursor = args.updates, args.cursor
    while updates < TARGET:
        job = f"coord-finish-{updates}-{uuid.uuid4().hex[:10]}"
        print(f"Submitting {job}: {updates}/{TARGET} cursor={cursor}", flush=True)
        client.submit_job(entrypoint=entrypoint, submission_id=job, **options)
        while True:
            raw = client.get_job_status(job)
            status = getattr(raw, "value", raw)
            if status in TERMINAL:
                break
            time.sleep(20)
        log = client.get_job_logs(job)
        (args.log_dir / (job + ".log")).write_text(log)
        if status != "SUCCEEDED":
            raise RuntimeError(f"{job} {status}; stop and preserve the existing journal")
        updates, cursor, done = advance(log, updates, cursor)
        print(f"Verified application record: {updates}/{TARGET} cursor={cursor}", flush=True)
        if done:
            print("Four-arm 100k training completed; verify receipt/checkpoints before evaluation.", flush=True)
            return
        # Let completed Ray job/task/actor teardown settle before allocating next.
        time.sleep(30)


if __name__ == "__main__":
    main()
