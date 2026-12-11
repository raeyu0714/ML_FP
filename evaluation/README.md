# Pre-training coordinate Hybrid latency benchmark

Before the fresh 100k run, measure the four exact coordinate-read architectures (Native, CasP, EDM, ELoFTR) at update 0, initialized by the production seed-53 constructors and pinned original pretrained XFeat weights. No old Hybrid 100k checkpoint is loaded for these four models. No training, no pose solver, no AUC, no extra dependencies/downloads.

Run on the same RTX 5090 / 4 CPU Ray worker used for the final-eval25 benchmark:

```bash
python -u evaluation/run_all.py --coordinate-latency \
  --output /mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/coordinate-latency-init \
  --cpu-threads 4 --latency-pairs 32 --warmup 2 --resume
```

Expected 12/12 model-mode records: four coordinate architectures × GPU, CPU1, CPU4. Same exact 32 evenly spaced real MegaDepth1500 image pairs, 768×1024, 4096 match cap, FP32 with TF32 disabled, same end-to-end latency boundary as the previous evaluation. The common dense output sampler is unchanged; untrained outputs may change the number of valid samples, so record mean matches and do not infer accuracy from timing. Each coordinate arm also measures a separate device-resident model-forward pass (RGB tensors to scale-8/4 flow and certainty, excluding IO/transfer/sampling), after the end-to-end pass. GPU synchronization brackets both timing boundaries; peak memory includes the whole measurement. Save mean, p50, p95, GPU peak allocated/reserved, process RSS, hardware/software environment, per-pair timings and separate forward_latency.json. No AUC is computed; blank accuracy columns are intentional.

Optional same-run controls: append `--models coordinate_native,coordinate_casp,coordinate_edm,coordinate_eloftr,xfeat_mnn,hybrid_native` for 18 records instead of 12 (use a different new output directory). Controls use their original verified weights and only end-to-end timings. Use the same immutable git revision on resume; don't overwrite final-eval25 or warp-ablation. Export comparison.csv, results.json, protocol.json, per-mode logs and environment records. Timing is not an estimate of 100k training throughput or eventual accuracy. The implementation uses the exact coordinate forward selected for training, not the old HybridTiny.forward. Actual execution is not yet verified.

---

# Zero-shot Hybrid warp ablation

Run four arms with the original verified Hybrid Native 100k checkpoint, strict weight loading, no training, unchanged XFeat/context and both Tiny refinement CNNs. Never modify the completed 25-model benchmark.

| Arm | Initial warp |
|---|---|
| hybrid_native | Original dense correlation + exact softmax, rerun contemporaneously |
| hybrid_warp_identity | Pixel-center identity warp, no Tiny correlation |
| hybrid_warp_attention | Trained pooled Hybrid Q/K, one extra A->B SDPA coordinate read averaged across heads, no Tiny correlation |
| hybrid_warp_mnn | Original pretrained XFeat MNN seeds, nearest displacement interpolation; no Tiny correlation |

The attention variant deliberately retains the original bidirectional descriptor context and adds a coordinate read rather than changing existing feature updates. The MNN variant includes a separate original XFeat detector pass and CPU nearest-seed interpolation in its measured end-to-end time; empty valid matches fall back to identity and are counted. These are inference ablations, not a claim that the trained CNN can recover from arbitrary initial warps.

Run in the same RTX 5090 / 4 CPU Ray worker environment:

```bash
python -m unittest discover -s evaluation -p test_hybrid_warp_ablation.py && \
python -u evaluation/run_all.py --warp-ablation \
  --output /mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-warp-ablation \
  --cpu-threads 4 --resume
```

Expected 12/12 model-mode records. Same MegaDepth1500 metadata, 768x1024, 4096-match cap, 32 latency samples, 2 warmup, GPU and CPU1/CPU4, shared dense output sampling, AUC@5/10/20, latency and peak memory. All arms run isolated single-pair smoke before full evaluation. No DINO download needed. Keep Git HEAD unchanged on interrupted resume. Save comparison.csv, results.json, protocol, pair records, environments and logs to the evidence branch. The original default invocation remains 25 models; the new aliases are opt-in only.

---

# Repair 2 — complete the remaining 16 models / 48 modes

The first repair completed all four official references. Evidence commit `135ef1d` has 27/75 passed modes. The remaining 16 self-trained LG/Tiny models failed at the outer checkpoint keys, not deserialization. This revision validates and unwraps the original shared-window envelope, reconstructs the schema-specific LG matcher (including training-only heads for method-v2), and verifies the frozen Tiny reference digest. No checkpoint is rewritten.

From the updated experiment branch, run this one command in the same original Ray GPU worker environment:

```bash
python -m unittest discover -s evaluation -p test_checkpoint_repair.py && \
python -u evaluation/run_all.py \
  --output /mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/final-eval-25 \
  --cpu-threads 4 --resume --repair-resume
```

Retains all 27 passed modes from the original evaluator and repair 1. Preserves both previous protocol archives, checks their individual evaluator provenance and the original inventory/hardware/software settings, and retries only failed modes. All 48 remaining modes run isolated single-pair smoke tests before full evaluation. No need to prepare the official dependencies again because their successful records are preserved. If any previously successful official record is missing, add `--prepare-deps` to enable preparation for that model.

The regression tests are synthetic envelope fixtures, not actual checkpoint or GPU validation. Keep the same Git HEAD for interrupted resumes. Final success requires 75/75 passed modes; upload full CSV, JSON, pair logs, environments, and any remaining error logs. The `tiny_corr__frozen` cell is intentionally a zero-update control. No additional training is needed.

---

# Repair and complete the existing 25-model evaluation

The previous run (evidence commit `bb9b037`, evaluator `79e040a`) passed 5 models / 15 modes and failed 20 models / 60 modes. Run the following **once** in the same Ray GPU allocation type and Python environment, on the updated experiment branch:

```bash
python -u evaluation/run_all.py \
  --output /mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/final-eval-25 \
  --cpu-threads 4 --resume --repair-resume --prepare-deps
```

The repair migration allows only the known previous evaluator commit and otherwise identical protocol, original inventory SHA, checkpoint identities, package/source versions, CPU/GPU model and thread counts. It archives the previous protocol and preserves passed results and pair logs; each unfinished mode performs an isolated one-pair smoke test before the full benchmark. No retraining. If interrupted, run the same command at the same Git commit. If the environment guard fails, restore the original environment rather than silently pooling incomparable results. Do not run two writers against the same output.

Repairs:
- Original self-trained LG/Tiny checkpoints contain NumPy RNG state. Full deserialization is restricted to the exact original SHA-pinned inventory and verified checkpoint bytes. Public and new checkpoints keep weights-only loading.
- Official TinyRoMa receives the full XFeat backbone; its constructor removes heads itself.
- LighterGlue validates every inference-relevant destination tensor; surplus source keys and explicitly unused/derived missing keys are recorded. Incomplete active weights still fail.
- RoMa outdoor searches local DINOv2 caches and can explicitly fetch the official weight before evaluation. RoMaV2 uses the exact DINOv3 architecture source commit and its inventoried full strict-load checkpoint. No implicit network in the inference children. If the cluster has no egress, stage the official DINOv2 file and a clean pinned DINOv3 Git checkout on shared storage, then set `MLFP_DINOV2_WEIGHTS` and `MLFP_DINOV3_SOURCE`. No substitute weights.
- Keep the full MegaDepth1500 protocol and aggregate the 25 rows in `comparison.csv`. Final exit 0 requires all 75 model/mode records to pass. Smoke failures retain `smoke.log`; do not treat missing metrics as zero.

Runtime compatibility and dependency availability must be verified on the actual Ray worker. No new benchmark measurements are claimed by this code change.

---

# Unified final MegaDepth1500 benchmark

Run once on a Ray GPU node with local G2L dependencies and the verified inventory from c871d54a4ad5c350101e3501c23f0c7ec11b8492. No retraining. 
```bash
python -u evaluation/run_all.py --output /mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/final-eval-25 --cpu-threads 8
```
Choose CPU count within actual allocation (omit for affinity/cgroup-derived count). Use same command with --resume after interruption. Default 25 models x 3 isolated subprocess modes. GPU accuracy on all 1500 pairs; common 32 evenly spaced pair latency subset for all devices, 2 warmup pairs, one measured execution per pair. --latency-pairs changes sample size. All external inputs RGB 768x1024; native coordinates restored before PoseLib. Official RoMa retains internal resolution and precision settings; RoMaV2 official mega1500 sample API, other dense methods shared confidence-weighted cap 4096 (not official balanced sampling); LG sparse paths retain native matching. Thus final measurements are a new controlled external-input protocol, not reproductions of published benchmark scores. PoseLib AUC in percent, threshold 2.5 native pixels, confidence .99999, max 1000, failure counts. CPU single/multi thread are intra-op parallelism for one pair, not concurrent pair throughput. GPU timed host wall with synchronization; includes decode/resize/H2D/model/sample/output D2H, excludes model construction and pose solver. GPU accuracy and CPU latency separate; no CPU AUC claimed.

Outputs comparison.csv, results.json, protocol.json, per-model/mode environment.json, pairs.jsonl, metrics.json and driver.log; model/metadata SHA verified. All failures reported separately; no zero-valued fabricated metrics. RoMa needs separate DINOv2 cached weights, RoMaV2 may need additional cached dependencies and a CPU-compatible installed version. No implicit torch.hub downloads, no substitution. Node-local paths require matching Ray node or explicit metadata override with exact SHA. Official LighterGlue uses upstream key mapping, checks loaded tensor equality and records missing/unexpected keys. Prior v58 training lineage is not independently validated by this inference benchmark.

Code has not been executed on the Ray node; API and environment compatibility must be established by actual run, errors retained per mode. Do not change protocol silently. If allocation expires use --resume with identical settings and same hardware. Completed model/mode units skipped, interrupted units rerun.
