# CSCC Ray Jobs operations (observed deployment)

This describes the authenticated CSCC Ray Jobs integration used by this project, not a universal Ray cluster specification. Observed and verified on 2026-12-11. The repository is public: **never commit tokens, private keys, authorization headers containing real values, or credential-bearing request/log dumps**. Redact sensitive values before publication. GPU workloads and session creation can consume shared quota; check authorization, active jobs, and budget before submitting.

## Endpoint and credentials

- API base: `https://api.cscc.nthu.edu.tw/api/v1` (HTTPS default port **443**).
- Project: `P26000191`; Ray proxy prefix: `/projects/P26000191/ray`.
- Orchestration host credential file: `/var/lib/hermes-native/.config/cscc/ray-api-token` (mode-restricted; never publish the contents).
- TLS CA file: `/var/lib/hermes-native/.config/cscc/cscc-root-ca.pem`. These are paths on the orchestration host, not Ray worker filesystem paths. Verify locally before use and do not disable TLS validation.
- Request header: `Authorization: Bearer <token>`; POST JSON additionally uses `Content-Type: application/json`. The existing helper `/var/lib/hermes-native/cv-local-first/direct_api.py` reads both files locally and makes requests with a verified CA.
- Previously used request headers: `X-CSCC-GPUs: 1`, `X-CSCC-Queue: rtx-5090-preemptible-queue`, `X-CSCC-GPU-Model: rtx5090.gpu.nvidia.com`. These describe requested session resources/queue; they do not prove a worker has joined the Ray cluster. Session creation headers are not a way to resize an existing session.

The direct helper was observed to return HTTP 200 on `/auth/status`, `/projects/P26000191/ray/api/version`, and `/projects/P26000191/storage/bindings`. A response of 403 `admin access required` was observed for `/queues?project_id=P26000191`; do not infer platform-wide idle capacity from quota or session counts.

## Endpoint map

Paths below are relative to the API base above. Use the existing authenticated helper or another TLS-verifying client; no token value should appear in scripts, terminals, logs, git, or shell history.

- `GET /auth/status`: check credentials.
- `GET /projects/P26000191/quota/live`: project quota and usage; distinguish GPU-hour budget from instantaneous free GPUs.
- `GET /projects/P26000191/storage/bindings`: storage bindings.
- `GET /jobs?submit_type=ray`: session records. Confirm the specific project/session and its status.
- `GET /jobs/<SESSION_ID>`: session detail. `POST /jobs/<SESSION_ID>/cancel` with JSON `{}` cancels the named session; this stops jobs in that session. Only perform when authorized; read the exact session back and verify a terminal status.
- `GET /projects/P26000191/ray/api/version`: Ray endpoint version.
- `GET /projects/P26000191/ray/api/jobs/`: job list.
- `POST /projects/P26000191/ray/api/jobs/`: submit a Ray Job.
- `GET /projects/P26000191/ray/api/jobs/<SUBMISSION_ID>`: same-ID job detail.
- `GET /projects/P26000191/ray/api/jobs/<SUBMISSION_ID>/logs`: driver log. Logs may be empty during startup, may fail, and do not by themselves guarantee all worker/supplier telemetry.

The CSCC session ID and Ray submission ID are distinct. A Ray detail 404 after a session change does not alone prove an older workload stopped. Reconcile the original job, its session and durable journal before any retry. Treat timeout/unknown POST outcome and PENDING as nonterminal; never blindly resubmit. Save unique submission ID, exact non-secret payload, source identity and intent before POST; then retain the response and query the **same ID**.

## Submission structure

The following is a minimal **illustrative payload shape**, not a command to run production training. Choose an authorized unique ID and a real, reviewed entrypoint. This JSON does not contain a credential:

```json
{
  "submission_id": "example-unique-job-id",
  "entrypoint": "python -u /path/to/approved_driver.py",
  "entrypoint_num_cpus": 0,
  "entrypoint_num_gpus": 0,
  "entrypoint_resources": {},
  "runtime_env": {"env_vars": {"PYTHONDONTWRITEBYTECODE": "1"}},
  "metadata": {"purpose": "approved-experiment", "source_commit": "<full-commit>"}
}
```

A successful historical long-training pattern used a lightweight zero-CPU/zero-GPU job driver, `ray.init(address='auto')`, then a task with `@ray.remote(num_gpus=1, num_cpus=1)`. It first verified a pre-deployed archive SHA-256 and referenced the extracted content-addressed shared-storage bundle. A `RUNNING` driver alone does not establish that the GPU task has started or that optimizer updates have committed. Actual task CPU/GPU requirements depend on the workload.

On session creation, a previously observed two-GPU configuration used `X-CSCC-GPUs: 2` and `X-CSCC-Gang: true` on the new-session request; creation headers on an existing session did not resize it. This is a historical observation, not a general availability guarantee. Confirm the current API contract and resource authorization before using a different shape.

## Worker and storage verification

A session record can say `running` and request a GPU even if only the head node has registered. In an approved read-only Ray job use `ray.cluster_resources()`, `ray.available_resources()` and `ray.nodes()` to inspect **the actual current cluster**. Capture the timestamp; a prior session's worker count is not evidence about the current one. A resource listing does not prove a training task has acquired the GPU.

Shared storage such as `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results` is visible on the Ray environment when mounted; it is not necessarily mounted on the orchestration VPS. Verify the host that actually opens each file. `/home/VLLab_Rae/...` is worker-local unless independently established otherwise. See [Ray artifact locations](ray-artifact-locations.md) for historical data and model paths.

Avoid embedding source archives as huge shell arguments or environment variables: one submission failed with `OSError: [Errno 7] Argument list too long`, and later worker startup failures had unconfirmed root cause. Stage an immutable bundle through approved Ray Jobs, verify the archive and extracted files by SHA-256, then launch using the shared path. Do not modify previous checkpoints or run directories. For live logs label snapshots non-atomic and preserve full source hashes; never publish secrets.

## Reference identities (historical examples)

- Successful long-training resume job: `cv-hybrid-long-eee5e89d9629`; run `hybrid-sweep-94f0c8da10d0-d`. Its saved intent used a pre-deployed bundle and a GPU Ray task, not a fresh initialization.
- Fresh coordinate job: `coordinate-full-train-2cd6250fc351-r3`, commit `2cd6250fc351e1545af9c6147baf168988b15a3f`; the source bundle was pre-deployed and checked. Training logs and evidence are separate from API submission success.
- [Issue #4](https://github.com/raeyu0714/ML_FP/issues/4) records deployment failures; no unverified cause is implied.
