# R3 — bounded memory and interrupted-window recovery (Issue #5)

The 24 GiB worker also hit the original 1 GiB cgroup working-set reserve at committed optimizer update 30024 (cursor 120547). The issue reports 32 bound input identities and no committed cells in the active window. Do not discard the active journal or overwrite any of these identities.

R3 fixes the stale recovered plan after a successful durable advance. Before-commit failures retain the original journal; replay followed by additional windows is now supported by the corrected orchestration path. Full manifest retention is limited to one current window, RNG checkpoint cache to four entries, supplier signature cache to 16, model/data file signature cache to 32. Historical provenance remains on disk and its compact verified index is retained; evicted checkpoint references are revalidated on access. Production outcomes retain only the cursor; full summaries remain in windows.jsonl. Current batch references are dropped as soon as all workers return; ACK and journal checks remain unchanged.

Each committed window records memory.jsonl (actual cgroup current, anon, file, shmem, active/inactive file, working set, headroom, memory events, trainer/producer/supplier process RSS/PSS when available, live producer leases/object refs, cache counts and pinned buffer free-cache bytes). A bounded cgroup process inventory and optional Torch host allocator counters are captured periodically. Supplier metrics may be absent for reused already-staged windows. Shared memory and process PSS are diagnostics, not exclusive Ray object-store accounting. On a producer guard failure, look for journal/memory-guard-*.jsonl. Unused process heaps are collected/trimmed periodically, not global page caches. The original 1 GiB memory guard is unchanged.

Resume SAME run with the existing 24 GiB cgroup, all R2 flags, original model recipe, effective batch 8, microbatch 4, window 32, and 100k target. Deploy new immutable adapter bundle. Preserve the full active replay plan, input SHA identities and model/data checkpoints. Set:

```bash
export HYBRID_MEMORY_PROFILE_EVERY=4
export HYBRID_MEMORY_TRIM_EVERY=4
export HYBRID_MEMORY_PAUSE_MIB=3072
```

The optional earlier boundary stop (default 3 GiB headroom) is checked after committed windows, not a guarantee against a sudden intra-window spike. If reached, pause at the verified boundary with reason memory_headroom; do not blindly restart or bypass the original guard. Compare memory.jsonl by committed cursor, with producer/supplier/trainer PSS and cgroup anon/file/shmem. First run --resume --windows 100 for a bounded sustained check (including the recovered window); if successful and memory stabilizes, continue --resume --windows 0. If pressure recurs, retain full logs, memory.jsonl, guard evidence and the verified journal cursor; do not clear the active identities. A 100-window pass is not proof of stability for the remaining 70k updates.

CPU regression: from the repo root, `PYTHONPATH="$PWD/hybrid/live-f7171b9f1d08:$PWD/lg-tiny/v58-original/scripts" python hybrid/live-f7171b9f1d08/test_hybrid_memory_recovery.py`. Covers interrupted replay and additional commits, bounded caches, SHA rejection after eviction, and cgroup/pause arithmetic. The new regression and real Ray integration have not been executed by the author of this patch; report actual test outcomes. This patch bounds known retention sites and instruments other memory sources; it does not claim that all of the 24 GiB working set has been attributed or that the memory guard cannot recur.

---

# Data pipeline R2: exact integer affine, owned batch storage, asynchronous reclaim

Previous benchmark (evidence commit 016c2e3) with 4 decoder threads: 746.59 ms decode, 131.21 ms canonical hash, 37.77 ms defensive freeze, 464.33 ms exposed wait, 507.05 ms model worker, 175.64 ms/window-boundary amortized per update (121.66 ms reclaim), 2872.59 committed updates/hour over two windows. No H2D or Ray Object Get bottleneck.

Resume the SAME four-arm run, same journal, source paths, recipe, 100k target, effective batch 8, microbatch 4, window 32, all original supplier flags. Deploy a new immutable adapter bundle only after the prior job has stopped at a committed boundary. Add:

```bash
export HYBRID_DECODE_WORKERS=4 HYBRID_DECODE_CPUS=2 HYBRID_DATA_COLOCATE=1
export HYBRID_FAST_SHAKE=1 HYBRID_OWNED_BATCH_VIEW=1 HYBRID_ASYNC_RECLAIM=1
```

Test 3 committed windows with --resume --windows 3 (exclude window 1 for parity and initialization). Then --resume --windows 0 for remaining training. Optional: if Ray node actually has 4 spare logical CPU resources for producer in addition to the GPU task and supplier, test `HYBRID_DECODE_CPUS=4` for 3 windows; otherwise keep 2. Ray resource reservation is not a physical CPU quota change. Never schedule two writers to the same journal.

Changes:
- Audited author rand_shake is a nearest-neighbor integer translation of already-resized CPU tensors with zero fill. Replace its full affine grid/sample with contiguous output and slice copy, keep identical RNG draw, original author resize, flip, camera/depth semantics. First true batch remains original serial data. Compare entire SHA and RNG with the optimized probe; if mismatched, retry old parallel implementation and otherwise fall back to serial. Report fast_shake_active and fallback reason. No GPU resize/augmentation change or precision change in this resumed run.
- Transfer ownership of freshly collated CPU tensors into read-only contiguous NumPy views instead of a second full defensive copy. Non-tensor arrays retain the defensive copy. First batch in each producer window checks original copy hash; all original input identity hashes, finite checks, lease caps and Ray transport remain. Only the audited decoder/default collate path enables views; no mutation after transfer.
- After switching decoder away from a committed window, the existing strict path ownership/journal guard identifies its old hardlinked native_data directory. At most one background reclaim task is admitted. Await previous task before submitting another, drain at exit even on failure; never delete the active/initial window or manifest/acquisition files. Log critical reclaim wait and completed background duration separately; shared storage must accommodate one extra consumed window while cleanup runs.
- Optional explicit producer Ray CPU reservation (2 or 4). Keep 2 on constrained allocations, since larger reservations may make the actor unschedulable.

If regressions occur, stop at a committed boundary and disable the three R2 flags (0) to retain R1. Preserve the same recipe, RNG, optimizer and all model checkpoints. Report per-window decode/freeze/hash, actor RPC, H2D, wait, checkpoint/reclaim and boundary-inclusive updates/hour, RSS, peak CUDA memory, fast path qualification, node IDs, committed cursor and losses. Compare against 2873 updates/hour; no assumed speedup. A 21-case local CPU bytewise spot check of the slice-translation algorithm succeeded on Torch 2.10/torchvision 0.25; the full repository regression suite and actual production Torch 2.8/torchvision 0.23 Ray integration have not been executed. GPU resize remains a separate numerical/data-protocol experiment, not an in-place change to existing training lineage.

---

# Data-wait optimization: resume-safe parallel producer (opt-in)

The r3 live log at 1559 updates showed 1.563 s/step over the last 256 steps: ~1.001 s exposed data wait, ~0.504 s model worker, and only ~0.00024 s exposed H2D. The existing next-batch prefetch already works; the decoder/CPU/Ray supply rate is the problem. This patch changes engineering settings only, not model state, recipe, data protocol, original sampler, effective batch, microbatch, or window length.

On the next normal allocation or controlled committed-boundary stop of the existing run, deploy a new immutable adapter bundle and resume the SAME run/journal, not a fresh run. Keep the original source and all qualified path arguments, all four cells, --coordinate-full-train, --optimizer-updates 100000, --maximum-updates 190523, --start 90523, --next-window-updates 32, microbatch 4, Supplier V2, GPU prefetch and async ACK. Set:

```bash
export HYBRID_DECODE_WORKERS=2 HYBRID_DATA_COLOCATE=1
# Optional independent engineering comparison at a later committed boundary:
# export HYBRID_DECODE_WORKERS=4
```

The producer still reserves 2 Ray CPU resources. Two pair threads are the first setting; four may hide IO stalls but may also oversubscribe that reservation. The original next-batch pipeline and 512 MiB host lease bound are unchanged. Soft Ray node affinity requests the same node as the GPU task, not a guaranteed placement; compare actor/trainer node IDs in logs. Do not request multiple GPU jobs for the same journal or terminate a live allocation just to benchmark.

For the exact audited RoMa source (77f8d688...), deterministic image/depth IO, resize, geometry and augmentation for 8 pairs execute in parallel using isolated per-pair NumPy RandomState states derived in the original order. The first real batch is decoded once serially and once in an independent probe and compared by original input SHA-256, paths and data RNG checkpoint; the real batch remains the original serial one. Source mismatch or initial parity failure disables the parallel path and logs the reason; subsequent unexpected RNG/decode errors abort the uncommitted window rather than substituting data. Input hash uses the same canonical SHA without copying each contiguous tensor into a bytes object. The original per-batch leases and joint checkpoint transaction are preserved.

At every committed window, decode_pipeline_profile records separate decode/freeze/hash timings, actor RPC and Ray object retrieval, source/qualification/fallback state, producer node, RSS, and original stage timings (the latter are cumulative for the actor). Use the 2nd/3rd steady windows for comparison against the prior ~1 s data wait; exclude the first parity window. Compare total committed updates/hour including window boundaries, not only GPU worker time. For a short evaluation use --resume --windows 3, then resume --windows 0 from the new committed cursor; on a single uninterrupted resume use --windows 0 directly. For a fallback run set HYBRID_DECODE_WORKERS=0 and HYBRID_DATA_COLOCATE=0; the recipe and journal identity are unchanged.

CPU synthetic tests: from repository root, `PYTHONPATH="$PWD/hybrid/live-f7171b9f1d08:$PWD/lg-tiny/v58-original/scripts" python hybrid/live-f7171b9f1d08/test_hybrid_parallel_decode.py`. No real Ray/GPU or synthetic tests have been executed for this patch. The first actual parity comparison is an automatic runtime guard, not a claim of validated parallel throughput.

---

# Recommended experiment: fresh four-context 100k coordinate training

This supersedes the optional warm-start short-training plan below. Start a new run (not the existing 100k journal and not the 10k continuation). All four original context arms train jointly with their own XFeat backbone and both Tiny CNN refiners from the first optimizer update. Initial backbone is the original pinned pretrained XFeat, exactly as in the old 100k training; Attention and CNN refiners use the original fresh seed-53 constructors. No 100k Hybrid checkpoint is loaded. Same original constant AdamW learning rates: Tiny/backbone/refiners 1e-5, context 1e-4, weight decay 1e-4, gradient clip 1. XFeat BN remains in eval mode as in original training but backbone parameters receive gradients. Preserve the author coarse-to-fine detach. Supervise raw attention coordinate output, coarse and fine at every step using the existing author RobustLosses.

Use the same qualified production invocation and new content-addressed adapter bundle; replace old run/output/model/journal paths with a unique new run. Remove old --resume, --sweep and --coordinate-init-inventory flags for a fresh launch. Set:

```bash
--coordinate-full-train \
--context-arms hybrid_native,casp_context,edm_context,eloftr_context \
--start 90523 --optimizer-updates 100000 --maximum-updates 190523 \
--windows 0 --next-window-updates 32
```

```bash
export PYTHONHASHSEED=53 HYBRID_SUPPLIER_VERSION=v2
export HYBRID_PAIR_MICROBATCH=4 HYBRID_GPU_PREFETCH=1 HYBRID_ASYNC_ACK=1 HYBRID_PINNED_REUSE=1
export HYBRID_WINDOW_UPDATES=32 HYBRID_RUN_WALL_SECONDS=82800 HYBRID_DATA_STORE_BYTES=8589934592
export HYBRID_PRUNE_CHECKPOINTS=1 HYBRID_RETRY_INCOMPLETE_SUPPLY=1
```

Effective batch 8 pairs/cell, microbatch 4, same initial 8-batch supply and subsequent 32-batch windows. Four models (the former fifth Native joint arm is now redundant because all backbones train). Reuse original producer origin and ordered pool/RNG, supplier V2, CPU decode/async ack, shared input batch, H2D pinned reuse, one-batch prefetch and next-window prefetch. 100k updates and 800k pair exposures per cell, 3.2M cumulative exposures across four cells on the shared schedule, not distinct pairs. Keep initial and milestone checkpoint references at 1k, 5k, 10024, 20008, 50024, 75016 and 100000 committed updates with rolling retention. Resume only this new run with identical flags and --resume after an allocation cutoff. Exact completion: all four cells 100000 updates, joint data cursor 190523, no active window. Export loss/time/memory and data wait telemetry; do not claim the old throughput or full hiding until measured. If OOM stop rather than silently changing the recipe. No separate sweep required.

The full training flag uses the same coordinate-read implementation described below, but not its warm-start policy. Synthetic tests include a full-training gradient/constant-LR regression. Actual Ray launch, GPU memory and convergence remain unverified. The original evaluator does not yet support the new matching forward; use the coordinate implementation for subsequent evaluation rather than calling the old dense-correlation Hybrid forward.

---

# Coordinate-read Hybrid short training (new independent lineage)

Opt-in with `--coordinate-init-inventory` (no value needed: the original byte-identical, SHA-pinned model inventory is bundled). All four original 100k checkpoints are verified by SHA/size, identity, update count and strict state loading. The fifth cell `hybrid_native_joint` starts from Native's same checkpoint, and only unfreezes its backbone after the 1k warmup. All five keep the original Coarse and Fine CNN parameters. No Tiny stride-8 full dense correlation or exact softmax is called. CasP retains its original stride-16 regional top-k routing; Native and ELoFTR read at stride 16, EDM at stride 32. The A->B attention score computation jointly reads features and normalized target coordinates; B->A retains the original feature read. No new Q/K/V weights. This uses SDPA with padded head dimensions and explicit original scale; backend, memory and throughput must be measured, not assumed.

## Launch from the previous qualified long-run invocation

Use the same RTX 5090 Ray GPU resource, original qualified source snapshot, initial 8-update manifest, acquisition receipt, pinned initial data checkpoint and metadata/pool/weights paths, actor Python and supplier input/output parent. Stage this NEW content-addressed adapter bundle and update the script/adapter paths to it. Do not resume the old four-arm journal: use a unique new run ID and fresh output/journal/model paths. Replace the old managed flags with:

```bash
--coordinate-init-inventory \
--context-arms hybrid_native,casp_context,edm_context,eloftr_context,hybrid_native_joint \
--start 90523 --optimizer-updates 10000 --maximum-updates 100523 \
--windows 0 --next-window-updates 32
```

Use these exact prior winner environment settings (only checkpoint retention changes to keep storage bounded):

```bash
export PYTHONHASHSEED=53 HYBRID_SUPPLIER_VERSION=v2
export HYBRID_PAIR_MICROBATCH=4 HYBRID_GPU_PREFETCH=1 HYBRID_ASYNC_ACK=1 HYBRID_PINNED_REUSE=1
export HYBRID_WINDOW_UPDATES=32 HYBRID_RUN_WALL_SECONDS=82800 HYBRID_DATA_STORE_BYTES=8589934592
export HYBRID_PRUNE_CHECKPOINTS=1 HYBRID_RETRY_INCOMPLETE_SUPPLY=1
```

Effective batch 8, physical microbatch 4, original initial window 8, later windows 32 (last window truncated to exact target), one staged GPU batch shared by all five cells, next-window asynchronous supply, one-batch GPU prefetch, pinned buffer reuse, asynchronous ack and original joint model/data checkpoint resume. The five cells run serially on the same GPU with independent optimizer/RNG. Four source backbones differ, so features are not shared; only input batch is shared. Existing 100k weight files are never modified. The new short train replays the first 10k data batches from the previous qualified producer origin 90523 (not 10k unseen batches or old optimizer resume). Resume only this new run with identical recipe/paths and `--resume`, at its joint journal cursor; original checkpoints remain untouched.

Training budget is 10,000 new updates / cell (80,000 pair exposures each). Fresh AdamW; updates 1–1,000 use direct raw stride-8 coordinate supervision and no refiner execution. Updates 1,001–10,000 use the original author RobustLosses with direct raw warp supervision (`gm_flow` at scale 8), coarse scale 8 and fine scale 4. Raw confidence is constant zero, not a learned raw confidence head. Context LR 1e-4, Tiny/refiner LR 3e-5; both x0.1 at 5k. Backbone frozen for the four main arms; native_joint backbone trainable after 1k with backbone BN eval. Coarse/fine existing state is retained and the author detach before fine stage is preserved. No extra full dense correlation objective. Keep checkpoint milestones at the first committed window boundary at/after 500 and 2k (520 and 2024 with these windows), exact 1000, 5000 and 10000, plus initial and last two rolling checkpoints. `output/coordinate-milestones.jsonl` indexes actual SHA-verified checkpoint references. Export `training.jsonl`, `windows.jsonl`, journal, run descriptor, receipt, milestones, and driver log. No claim that data wait is hidden until telemetry confirms it. If interrupted or approaching the allocation cutoff, resume from the exact new journal; do not change microbatch mid-run. If OOM, stop and report before considering a separate recipe.

Synthetic regression tests are provided in `test_hybrid_coordinate_matching.py` (descriptor read parity, shared-coordinate read, gradients, no old dense path, phase/LR schedule). Run once before production launch with the same Python environment, e.g. `python test_hybrid_coordinate_matching.py` from the new bundle. The production Ray short train and tests have not been executed by the author of this patch. Final inference must use `hybrid_coordinate_matching.forward(model,a,b,cell)` (returns raw and scale8/4 stages), not the old `HybridTiny.forward`; the existing final-eval25 runner is intentionally unchanged. Independent dev metadata must be verified before checkpoint selection; do not use MegaDepth1500 as a tuning loop.

---

## Production overlap: deferred fused ACK + reusable pinned staging

Default `HYBRID_ASYNC_ACK=1` on the Hybrid Ray producer, with the original CPU lookahead enabled. After all four current-cell receipts are validated, defer that batch's acknowledgment. While the next batch computes, a dedicated producer task acknowledges BOTH previous consumer leases in one RPC before fetching the following batch. This retains the original two outstanding host leases and ordered decoder RNG, never prefetches beyond the active journal window, and drains all ACKs (including the final batch) before any model/data checkpoint. Any exception aborts the uncommitted window; explicit resume restores durable state. No new third host lease, no additional model concurrency. `HYBRID_ASYNC_ACK=0` restores old blocking two-RPC behavior.

Default `HYBRID_PINNED_REUSE=1` retains completed pinned CPU buffers by dtype/shape, bounded free pool <= staging byte cap. Copy directly from read-only NumPy source into pinned memory; release only after the CUDA event completes. `HYBRID_PINNED_REUSE=0` disables the pool. New logs include async ACK count, total RPC duration (may overlap compute), final drain wall, receipt wall and reused pinned bytes. Do not add overlapping RPC duration to end-to-end time. Model/data recipe, microbatch, supplier V2 and checkpoint format unchanged. Window cleanup remains synchronous to avoid removing data during an active/resumed read.

Resume D at 232 committed steps with microbatch4, GPU prefetch1, supplier v2, window32, --windows 0, --optimizer-updates 100000, --resume, 23h allocation. Preserve previous outputs and checkpoint lineage. This change is not yet runtime validated on Ray.

---

## Issue #3 hotfix

Use the cached ordered `pool_rows` count when publishing the sample record. Original V1 creates exactly one pool identity row per pool; the V2 initializer verifies that list against the original 338-pool identity. No sampling, model or optimizer recipe change. Added cold/warm sample serialization regression (mocked lightweight pool initialization), in addition to block parity. Resume the same D run using `HYBRID_RETRY_INCOMPLETE_SUPPLY=1` to quarantine only its failed unbound staging directory, not the journal or active supply. Resume acquisition now observes the existing allocation deadline. Run the supplier regression and journal fixture before retrying; verify actual Ray recovery separately.

---

## Persistent Supplier V2

Default `HYBRID_SUPPLIER_VERSION=v2`; set `v1` for the exact old implementation. V2 preserves original ordered 338 pools, seed53, weighted nonreplacement blocks, manifest schema, original fitted prefix rule, all endpoint SHA verification and hardlinks. Cache metadata/pools/weights and ordered sampler blocks within the supplier actor; after restart regenerate the same sequence once. Maintain exact generator state after the requested final block even on cached reads. Use the original supply function with bounded incremental logical bytes, full scans before/after, and batched acquisition receipt writes every 64 endpoints (always publish complete final receipt). Incomplete staging is never treated as committed. No original LG source/data mutation; the factory is reusable with the original supplier class, currently wired into Hybrid production only. No parallel SHA or multi-window queue in this change.

Test with the same matrix microbatch4 / prefetch ON / window32, compare v1/v2 on identical initial source and separate run roots; check manifest rows/blocks, ordered input content and SHA, all checkpoint readbacks, supplier wait and per-window receipt fields `supplier_v2_*`. Existing recipe unchanged; use exact same run ID/recipe on resume. Cold initialization may still be expensive; steady-state is the target. The actor logs `SUPPLIER_V2` and records phase times in supply-result.json. No speedup claimed until Ray test.

---

## Single-launch automatic sweep

Use the exact previous qualified-original launch command with the new bundle, remove `--resume` if present, and append `--sweep`. No separate Ray jobs or manual environment changes are needed. The wrapper runs A–E (1/OFF/32, 1/ON/32, 2/ON/32, 4/ON/32, 8/ON/32), then F with the fastest successful prefetch-enabled microbatch and window50. All use fresh isolated paths, identical input origin, effective batch8, four cells, three windows; the previous 72-step run is untouched. Each case runs in a fresh child Python process on the same allocated GPU. Full per-step logs are saved to each case's driver.log and output/training.jsonl; the parent prints case start/end and final winner. Case timeout is 45 minutes, total allocation <=23h. CUDA OOM marks a case infeasible and continues; other failures or timeout stop to avoid invalid comparisons. Checkpoint readback and common input prefix are verified. Ranking uses committed updates/hour after the initial window, including subsequent window-boundary waits; report includes per-cell time, VRAM and H2D wait. The output `sweep-summary.json` contains all cases and winner. This is a short throughput sweep, not automatic 100k training.

---

## CUDA double buffering (engineering-only, resume compatible)

Set `HYBRID_GPU_PREFETCH=1` (default for context matrix) to pin the CPU batch and enqueue asynchronous H2D on a dedicated CUDA stream. While the current four-cell batch trains, the existing one-batch CPU lookahead fetches and stages the next batch. At consumption, wait for its copy-completion event only; per-cell timing synchronizes the compute stream, not the whole device. Source pinned buffers are held until DMA completion; the GPU payload remains shared by all pending cells. Prefetch never crosses the journal window or advances producer leases early. `HYBRID_GPU_PREFETCH=0` restores synchronous baseline. `HYBRID_GPU_STAGE_MAX_BYTES` defaults to 512 MiB per batch, limited to 1 GiB. Existing producer limits allow only two outstanding batches; this is double buffering, not full-window GPU caching.

New per-step metrics: shared staging/enqueue CPU wall, CUDA copy event duration, exposed copy wait, copy-ready-before-consume, prefetch lead and bytes. Controller data_wait now includes any unfinished fetch/staging future, so judge overall step interval and window wall, not copy wait alone. The window log also records supplier wait, supply verification, decoder switch, reclamation, plan generation and journal binding; these are measured CPU wall durations, not CUDA activity. First-window acquisition done outside the loop is excluded.

Resume the existing 72-update matrix with unchanged recipe for synchronous vs asynchronous transfer tests. For microbatch 2/4/8 use independent fresh run IDs because the microbatch recipe is immutable; effective batch remains 8. Run `python -m unittest test_hybrid_cuda_prefetch.py test_hybrid_context_variants.py` on the actual GPU before throughput tests. No claim of demonstrated overlap or speedup until measured. Do not use the old source deployment bundle without including the new module.

---

## Per-step timing and CasP routing

Every executed effective batch emits one compact `training_step` JSON line to driver stdout and a detailed entry in `training.jsonl`. The 1-based `step` is relative to model origin 90523, not the absolute data cursor. Per-cell `step_seconds` measures synchronized wall time for one effective-batch optimizer update (forward/backward, objective, checks, optimizer); it is not pure GPU kernel time. Matrix `shared_h2d_wall_seconds` measures staging once, not once per cell. `step_wall_seconds` covers controller input wait, journal binding, shared worker and receipt/ack for the current batch; `step_interval_seconds` includes between-window checkpoint/supply overhead and prior logging, and is null on the first batch of an invocation. GPU peak memory is cumulative within the invocation. Replay may emit rows with some/all cells absent; only the window commit marks durable progress. Window log additionally records mean per-cell step time, computed update counts and window time per update.

CasP context already performs stride-16 cosine similarity, bidirectional top-8 routing, and region-selective cross-attention (4 queries x 32 selected tokens per region). It is a native 64D adaptation: average-pooled regions and hard top-k, no official pretrained routing/attention weights, no original candidate-ranking supervision, and no final restricted matching. The native TinyRoMa dense head remains shared across comparison arms. Timing change does not change these operators or checkpoint recipe.

---

# Shared-data context comparison (experimental branch)

This branch adds three **paper-inspired native 64D context adaptations**, not complete official model reproductions or pretrained weight transfers:

| Cell | Context change |
|---|---|
| hybrid_native | Existing pooled bidirectional cross attention |
| casp_context | Stride-16 top-8 regions, 4 stride-8 queries × 32 selected target tokens, shared bidirectional attention |
| edm_context | Derived stride-16/32 pyramid, deep self/cross attention, progressive gated injection |
| eloftr_context | Depthwise learned aggregation, max-pooled K/V, self attention with 2D RoPE, then cross attention |

All use the same TinyRoMa dense correlation/fine decoder, unfrozen XFeat, native RobustLosses, effective batch8, zero-initialized residual projection and independent AdamW/RNG state. CasP routing is non-differentiable and DOES NOT restrict final dense correlation; EDM uses a derived pyramid instead of the official backbone; Efficient LoFTR is a lightweight adaptation, not official AG-RoPE equivalence.

New run: use a new unique hybrid-* run ID and new output/journal/model directories, with original qualified initial 90523 source bundle. Use `--context-arms casp_context,edm_context,eloftr_context,hybrid_native --optimizer-updates 100000 --windows 0`. Set `HYBRID_PAIR_MICROBATCH=1`, `HYBRID_WINDOW_UPDATES=32`, keep 23-hour allocation. The optional existing-architecture control can be omitted to avoid duplicate work; compare separately at matched step count and disclose input schedule differences. **Never attach new cells to the existing Hybrid journal or load the current Hybrid checkpoint into a new context arm.** Resume the new matrix with the exact same arm list/run ID/recipe. Each batch is decoded once, staged once on GPU, and used serially by independent models. One optimizer step per cell per batch; shared supplier/journal and one checkpoint per cell per window. It saves duplicate input work but does not guarantee higher GPU model throughput. GPU memory and full native training must be validated on the RTX 5090.

Run `python -m unittest test_hybrid_context_variants.py` before a fresh matrix launch. Verify first joint window has all selected cells and exact cursor increments, finite losses, independent checkpoint hashes, shared input identity, and peak VRAM. Use official MegaDepth1500 pose AUC and matching full-pipeline latency at matched committed update counts. Keep existing Hybrid running or resume it separately; the matrix is an independent fresh lineage.

---

## Full-target run: issue #2

The original LG actor and Hybrid driver both imposed a 32 MiB data-endpoint store cap. The Hybrid-owned actor now widens its own store after the verified original constructor; the driver uses the same policy. Default 8 GiB total, 1 MiB per endpoint, 5 GiB filesystem reserve. The original LG source is unchanged. Each invocation is capped at 23 hours (82800 seconds), including a 900-second checkpoint/shutdown reserve. Stop admitting new windows after 81900 seconds; complete the current transaction if time permits, then resume in a new allocation toward the same 100k target. RPC timeout defaults to 3600s, with actor calls bounded by the allocation deadline in the main window loop. External Ray/cluster allocation limits still apply.

Resume the existing run with `--optimizer-updates 100000 --windows 0 --resume` and the original run ID/paths/recipe. Keep `HYBRID_WINDOW_UPDATES=32` (or the existing requested width); do not reset cursor or optimizer. The journal replays the exact active data window and skips the already durable cell update, then commits the data endpoint and advances jointly. Do not interpret an active cell's update count as the common cursor.

Overrides: `HYBRID_DATA_STORE_BYTES`, `HYBRID_RUN_WALL_SECONDS` (maximum 82800; remove the obsolete 2592000 setting), `HYBRID_RPC_TIMEOUT_SECONDS` (also CLI flags). All generations present at invocation start are protected. As in LG, the default rolling policy retains the latest two newly committed model/data generations from this invocation; reclaimed paths are logged, only after joint commit. To retain every new generation set `HYBRID_PRUNE_CHECKPOINTS=0`; the storage reserve still applies. No migration, deletion of existing checkpoints or model/optimizer/recipe change is required. Validate in the actual Ray environment.

---

# LG-style long-training window policy

- Production now uses the original LG v58 supply default of 8 effective batches per window (up to 50 via `--next-window-updates` or `HYBRID_WINDOW_UPDATES`). An old launcher passing `--window-updates 1` is automatically upgraded. The original supplier may fit fewer batches under its 2 GiB cap.
- On resume, the immutable original descriptor, model/optimizer/RNG, run ID, data cursor and existing active manifest are preserved. The new width applies only to future acquisition. A retained one-batch lookahead is consumed unchanged. No checkpoint migration or fresh training is required.
- One model/data checkpoint per fitted window; next-batch CPU prefetch and next-window supply lookahead are enabled.
- Committed supply provenance is validated once per driver startup and incrementally for newly appended entries; the cached prefix is compared by value, while active inputs and current checkpoint references still undergo normal validation. This removes repeated historical filesystem traversal; JSON ledger serialization still scales with its size.
- Like LG, consumed generated native bodies are reclaimed only after switching the producer to a verified next window. Original source data, active windows, manifest/acquisition receipts and existing older historical directories are retained. Set `HYBRID_RECLAIM_SUPPLY=0` to disable this cleanup.
- No model architecture, optimizer recipe or microbatch changes. Ray performance and recovery with the new window width require actual execution evidence.

---

# Hybrid runtime optimization and resume

The latest revision restores one-batch CPU/GPU overlap and next-window supplier lookahead using the original offline LG/Tiny supplier. The full supplier window length now uses the requested `window_updates`, not the initial eight-update bundle. No source data or LG weights are modified.

- `HYBRID_PAIR_MICROBATCH=1|2|4|8` sets physical pairs per forward/backward; effective batch remains eight. Fresh runs default to 2; explicit 1 reproduces the legacy recipe. Resume infers the original setting from the immutable recipe unless explicitly specified (mismatches are rejected). Test 4 or 8 only after measuring GPU peak memory. Values >1 create a distinct recipe; loss reduction and normalization may differ. No AMP/TF32 changes.
- Production `resume=True` / `--resume` (through the existing launcher) is wired to the immutable run descriptor, journal model/optimizer/RNG and data endpoint. It reuses the exact active supply/plan if interrupted mid-window and skips a durably committed cell during replay. A completed prefetched window may be reused; an incomplete unbound staging directory is rejected by default. After confirming the old driver/actors are stopped, set HYBRID_RETRY_INCOMPLETE_SUPPLY=1 on resume to preserve it under a unique .incomplete-* directory and reacquire the same cursor; bound active journal supplies are never moved or replaced. Use the same run ID, original inputs, output directories, optimizer target and microbatch. A run-level filesystem lock rejects concurrent drivers using the same journal. An interruption between marker-link updates is recoverable.
- Production writes per-invocation `training.jsonl` and `windows.jsonl` with data wait, worker wait, journal input binding, checkpoint timings and CUDA peak memory. Completed windows reclaim unreferenced old Hybrid checkpoint generations (keeps current/latest two and initial model); set `HYBRID_PRUNE_CHECKPOINTS=0` to retain all, subject to the data-store cap. Original LG data/checkpoints are never pruned. Supply manifests are hash-checked with stat-signature memoization.
- A positive window cap pauses at a committed boundary without writing a false completed receipt.
- This revision is a source-level implementation; qualified Ray/CUDA end-to-end execution and restart qualification are still required before claiming production readiness. Earlier fixture results below describe the previous implementation, not validation of this revision.

---

# Hybrid direct integration with retained LG producer

Isolated implementation at `/home/raeyu/agent/hybrid-lg-direct-integration`. The original producer/source tree and the separate adapter worktree were not edited. The copied Hybrid model/context/runtime uses independent `hybrid-*` run identity and no-overwrite checkpoint schema; it does not import or resume an LG checkpoint.

## Implementation

- `run_original_producer_hybrid.py` is the intended executable consumer. It imports the retained `build_native_decoder`/`DATA_PROTOCOL`, obtains original decoder batches and identities, and hands them to `HybridNativeRuntime.step()`. It preserves producer batches, pair ordering and the original decoder RNG stream; it does not create a Hybrid dataset or sampler. It uses a separately specified `--output-dir` for Hybrid-only checkpoints.
- `run_hybrid_native_batch.py` tests the model/loss/optimizer/checkpoint path on recovered real batch 90523 data, clearly separated from running the original decoder.
- `hybrid_native_runtime.py`, `hybrid_model.py`, and `tiny_joint_context.py` implement the independent Hybrid runtime/model and native Tiny context seam.

## Completed tests

- `/opt/cv-shared/bin/python -m py_compile /home/raeyu/agent/hybrid-lg-direct-integration/*.py` passed.
- `/opt/cv-shared/bin/python -I test_hybrid_resume_fixture.py` passed: cursor/resume advancement, duplicate and identity mismatch rejection, atomic no-overwrite.
- Real recovered original batch 90523 update passed using `/opt/cv-shared/bin/python`: all 32 image/depth assets SHA-verified, author dataset/collation contract used, one optimizer update, loss `1.3535696268081665`, grad norm `1.4899756908416748`; strict model/optimizer/runtime checkpoint readback passed. Checkpoint: `results/recovered-90523-execution/hybrid-checkpoint-next-90524.pt`, SHA-256 `dbe3998bd836249457389d6a167a4cecda659e59102b1b0bddb734a7e3f6e0c6`.

## Recovered-data NativeWindowDecoder fixture (2026-12-05)

The unchanged copied `NativeWindowDecoder` class was run from the producer path with its normal `plan → __call__ → author getitem → default_collate → verify paths` flow, using the exact eight recovered 90523 original manifest rows and 32 SHA-verified real image/depth files. The production `build_native_decoder` implementation was not changed; this isolated fixture injects only an author `MegadepthScene` row-backed dataset because the full MegaDepth pool/native metadata mount is unavailable. The decoder's data RNG state was synthesized from isolated seed 53 at batch 90523 to satisfy the class's required continuation-state contract; it is explicitly **not** the original producer's saved RNG endpoint and does not establish official pool/RNG qualification.

Full command completed one Hybrid/native Tiny optimizer update (loss `1.3434911519289017`, grad norm `1.2884845733642578`, cursor 90523→90524), and independently saved/reloaded the Hybrid checkpoint with strict state validation and `torch.load(weights_only=True)`. Receipt: `results/entrypoint-native-decoder-fixture-20261205-retry13/receipt.json`; checkpoint SHA-256 `7499c31a55fffb3fe9292d607170a4b7bb7ed57ab8a5a79425e31f0dedad77d3`; fixture RNG SHA-256 `f8b8eb7918225ccd24c1f514eb7c0c943c90f2b40943f99d6a18857c76595de3`.

## Original controller/journal transaction fixture (2026-12-05)

The CPU fixture `test_shared_controller_fixture.py` imports the copied original `SharedTrainingController` and `TrainingWindowJournal` v2 and runs two adjacent one-batch windows across the full 16-cell journal contract with deterministic fixture-only producer data and Hybrid-shaped worker adapters. It injects an interruption during checkpoint publication in the second window, verifies that already committed cells remain durable while the shared cursor and producer RNG endpoint stay at the prior window, then reconstructs workers and replays the same plan. Final checks assert cursor 90523→90525, data endpoint cursor/RNG committed jointly, and committed cell progress advanced exactly once. The test additionally verifies that all committed cells' update counts remain unchanged when the active window is replayed (the controller skips them) and that the pending worker restores its last durable checkpoint. This is transaction/recovery fixture evidence only: it does not run Ray, the original producer actor, Hybrid model optimization, official pools, or prove original producer RNG recovery.

Run with:

```bash
PYTHONHASHSEED=53 /opt/cv-shared/bin/python -I /home/raeyu/agent/hybrid-lg-direct-integration/test_shared_controller_fixture.py
```

Successful receipts are uniquely named under `results/shared-controller-fixture-20261205/`; their referenced temporary checkpoint trees are preserved. The recovered-data `NativeWindowDecoder` fixture above remains separate evidence using actual recovered image/depth files with synthetic seed-53 RNG, not the original producer state.

## HybridNativeRuntime on the shared controller (2026-12-05)

`test_hybrid_runtime_controller_fixture.py` now attaches the actual `HybridNativeRuntime` to the copied `SharedTrainingController` worker contract (`restore/consume/checkpoints`) and the joint model/data `TrainingWindowJournal`. The journal accepts an explicitly hashed single-cell contract named `hybrid_native`; it is not one of the legacy LG cells. Two adjacent windows ran through a real tiny Torch model and AdamW, with fixture objective/forward and fixture producer/data. The second window injected a failure before checkpoint publication; retry restored the preceding durable Hybrid checkpoint. Receipt records matching model/journal/data cursors 90525, two optimizer updates, persisted AdamW state, and changed model SHA. Successful run evidence is in `results/hybrid-runtime-controller-fixture-20261205/receipt.json` (additional receipts are PID-named to avoid overwriting).

The legacy 16-cell transaction fixture remains a separate regression. On 2026-12-05, `py_compile`, `test_shared_controller_fixture.py`, `test_hybrid_runtime_controller_fixture.py`, and `test_hybrid_resume_fixture.py` all passed using `/opt/cv-shared/bin/python -I` (fixture runs used `PYTHONHASHSEED=53`). The 16-cell test is not evidence of Hybrid optimization; the one-cell test is not evidence of official producer/Ray operation. Although real recovered decoder batches have separately updated Hybrid weights in the earlier fixture above, that recovered-data batch has not yet been wired through this shared controller transaction. Full producer/RNG recovery and official pool/Ray execution remain unqualified; no Ray job was submitted.


The entrypoint's qualified producer path calls `build_native_decoder` and streams batches, but it does not itself implement the original `WindowSupplier` acquisition/switch loop, the shared training journal/controller, or coupled Hybrid+producer checkpoint commits across windows. It accepts a bounded manifest and optional data RNG state; its Hybrid runtime/checkpoint cursor is separate. The original Ray orchestration's supplier acquire/switch and controller/journal commits remain in `ray_cv_shared_long.py` / `SharedTrainingController`; they have not been invoked or wired to this standalone Hybrid CLI. No safe minimal cross-window integration was added here because silently advancing the data stream without transactional Hybrid+journal commits would break the original resume contract. Full original-pool decoder testing still requires the qualified native metadata/pool mount and real saved data RNG state. No Ray job was submitted.


Recovered batch 90523 was run through the full `run_original_producer_hybrid.py --mode recovered-batch` CLI. It SHA-verified 32 image/depth assets, applied one Hybrid/native Tiny optimizer update (loss `1.3525266200304031`, grad norm `1.5008952617645264`, cursor 90523→90524), and strictly reloaded the isolated checkpoint; `torch.load(weights_only=True)` also passed. Receipt: `results/entrypoint-recovered-90523-final3/receipt.json`; checkpoint SHA-256 `badb6be476a23e0f3d6643089eef169aa287dc3693fca2105224f6d01ba15f4d`.

The mock CLI result is recorded as `results/entrypoint-mock-producer-20261205-retry2/receipt.json`; random synthetic inputs make loss/gradient values run-specific. It is not original decoder or Ray end-to-end. The exact official pool decoder still requires qualified native metadata and mount.


Searched the original source support tree and restored the verbatim `tiny_staged_manifest.py` from `/home/raeyu/agent/g2l-xfeat-wsp-20261202/scripts`; that repository also has the original `shared_window_controller.py` and producer test fixtures. The exact original `NativeWindowDecoder` is still not runnable locally because qualified `prep_scene_info` and corresponding verified native mount are missing.

`test_producer_batch_mock.py` passed: it supplied a producer-shaped mock batch directly to the real `HybridNativeRuntime.step`, performed one optimizer update (loss `2.3674607276916504`, grad norm `9.10114860534668`), wrote a temporary isolated Hybrid checkpoint and strictly reloaded it (`hybrid-native-window-checkpoint-v2`, SHA-256 `5b1d6a72d70a3cde040d97ab5a3728d2f812c4c94cdad0931d3e1a7b9fe08bec`, cursor 90524). It deliberately did **not** run the full `run_original_producer_hybrid.py` subprocess or original decoder; it validates only runtime handoff/checkpoint using a mock producer batch. The existing real recovered batch 90523 test above is separate evidence.

Latest mock fixture run: loss `0.7283555269241333`, grad norm `4.493596076965332`, checkpoint SHA-256 `ddf804d30c8e6f8d604eaa30bb3cf1d49be50da13f35cfb5d29886b3f2778a17`. Mock tensors are random, so these scalar values are run-specific diagnostics, not reproducible model-quality results.


```bash
/opt/cv-shared/bin/python -I /home/raeyu/agent/hybrid-lg-direct-integration/test_producer_batch_mock.py
/opt/cv-shared/bin/python -I /home/raeyu/agent/hybrid-lg-direct-integration/test_hybrid_resume_fixture.py
```

The production entrypoint requires an exact qualified original manifest/data mount, metadata hash inventory, optional saved decoder RNG state, original source root, and XFeat weights. No Ray job was submitted.

## Historical production integration audit (before the resume implementation)

The following audit describes the older revision, not the current CLI. Issue #1 fixed the obsolete unconditional `--resume` parser rejection. Qualified-original resume now reaches the production entrypoint; Ray execution remains unverified.

`hybrid_window_orchestrator.py` now imports `pathlib.Path`, fixing the reported adapter `NameError`. Initial window binding is a validation-only bind: it checks the live original producer's cursor/pool and verified window markers, then records the active manifest without forcing a redundant data-window switch. The source actor is constructed already bound to the initial manifest and saved RNG endpoint; later acquired windows still use the original `switch_window` API after the controller has drained leases. The original LG source checkout remains unchanged.

This Desktop cannot qualify the requested two-window original-pool GPU route. `/opt/cv-shared/bin/python` reports CUDA available with one device, but Ray is not installed. The configured shared mount resolves to a dataset path absent from this Desktop; `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results` is absent. The source snapshot required by the production CLI (`objects.git` plus `scripts/`) is also absent: the available source checkout has `scripts/` but no `objects.git`. Recovered local data contains the prior 90523 batch evidence, not the complete official pool, metadata mount and original data RNG checkpoint needed to build the production decoder. Existing recovered-data receipts remain explicitly limited evidence and are not being relabeled as a two-window production run.

The qualified-original path accepts an explicit Hybrid optimizer target (default 100,000) separately from the absolute data-cursor ceiling, and its orchestrator iterates supplier windows until that target or an explicit positive window cap. It fails closed rather than committing a supplier manifest prefix: every supplied manifest must fit the remaining target. A committed-supply journal extension now records exact manifest/acquisition/native-data provenance as cursor-ranged rows in `committed_supplies`. A window's row is atomically promoted with its model/data endpoint and cursor; active-window provenance remains separate until that transaction. Legacy v2 journals without this history remain readable, but boundary resume rejects them because the exact prior producer source cannot be reconstructed. The production resume adapter is still incomplete: do not pass `--resume` expecting continuation until the startup path restores the original producer against the recorded manifest and restores Hybrid model/optimizer/RNG from the committed checkpoint without fresh initialization. Active windows still require their exact active supply and replay protocol. The original supplier's `indexed_gzip` dependency must be installed and importable in `--actor-python`'s isolated runtime; a `PYTHONPATH` entry alone does not provision it.

No Ray job was submitted. The journal provenance contract is implemented and covered by local fixtures, but end-to-end production boundary resume remains unimplemented. The adapter contains preflight and supply-verification helpers; it still uses fresh-run Hybrid checkpoint/journal initialization and does not yet restore the existing model/optimizer/RNG checkpoint or enter orchestration from the committed cursor. Do not invoke `--resume` as a continuation path yet. The original accepted Ray run is untouched.

## Recovered NativeWindowDecoder → Hybrid → joint controller transaction (2026-12-05)

`test_native_decoder_controller_integration.py` is a reproducible CPU integration run combining the previously separate pieces: eight rows from recovered batch 90523 and 32 SHA-verified image/depth files flow through the unchanged `NativeWindowDecoder.plan → __call__ → author MegadepthScene getitem → default_collate → path verification`, then through the real `HybridTiny(native tiny_full) + HybridContext`, native `RobustLosses`, `HybridNativeRuntime`, controller worker contract, copied `SharedTrainingController`, and generalized `TrainingWindowJournal`. The thin `NativeDecoderControllerProducer` adapter wraps decoder `plan/call/checkpoint`; it does not reconstruct a dataset or augmentation path. It persists the decoder endpoint RNG in the journal's safe JSON data checkpoint. The single `hybrid_native` checkpoint was journal-committed and read back via `weights_only=True`; model and data cursors both advanced 90523→90524, one AdamW update was applied, and optimizer state persisted.

Receipt: `results/real-decoder-hybrid-controller-20261205/receipt.json` (uniquely named if a receipt already exists). Model checkpoint SHA and size, data endpoint SHA, manifest SHA, all 32 asset hashes, loss/update receipt, input identity digest, and journal cursor are recorded there. Reproduce with:

```bash
PYTHONHASHSEED=53 /opt/cv-shared/bin/python -I /home/raeyu/agent/hybrid-lg-direct-integration/test_native_decoder_controller_integration.py
```

This remains a recovered-data fixture: author dataset rows are recovered-row-backed, decoder RNG starts from isolated synthetic seed 53, and it is not official full-pool/RNG qualification, Ray execution, or the source `WindowSupplier` lifecycle. Inspection confirms `run_original_producer_hybrid.py` still has a standalone update loop and does not call `WindowSupplier` or `SharedTrainingController` across windows. The original `WindowSupplier` acquires bounded manifest/data windows and the Ray orchestrator externally switches producer windows; the isolated CLI has no acquisition/switch implementation. This integration establishes the minimal local decoder/controller/joint-checkpoint bridge for the recovered one-batch case, not that full acquisition/switch orchestration is connected. No Ray job was submitted.
