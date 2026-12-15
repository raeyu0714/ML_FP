# ML_FP — Lightweight Image Matching

I2ML 2026 · Investigation Track · Group 27

本專題以 XFeat 的輕量 CNN 為基礎，研究跨圖特徵互動與粗細座標修正的效果，並提出兩代 Hybrid matcher：V1 Full Correlation 與 V2 Coordinate-read。兩代均比較 Native、CasP-inspired、EDM-inspired、Efficient LoFTR-inspired 四種 64D context adapters。

## Repository

| Path | Description |
|---|---|
| `hybrid/live-f7171b9f1d08/` | 最終 Hybrid training / matching runtime，含資料供應、Ray orchestration、resume 與共同訓練模組 |
| `lg-tiny/v58-original/` | 前置消融實驗的原始訓練與共同 runtime 相依檔；保留原路徑以相容既有 evaluator |
| `evaluation/` | MegaDepth1500 AUC / latency / VRAM、HPatches Correct@1/3/5，以及配對視覺化 |
| `checkpoints/` | 最終兩代各四個 100k checkpoint，SHA-256 manifest 與驗證工具 |

舊實驗、報告圖表、完整 logs 與原始結果保留於 [experiment branch](../../tree/experiments/hybrid-context-matrix)、[evidence branch](../../tree/evidence/coordinate-100k-eval-20261214) 及 [original main archive](../../tree/archive/main-before-final-cleanup-20261215)。Main 不再混放歷史紀錄。

## Final results

MegaDepth1500: pose AUC@5 (%), CPU single-thread latency (ms); HPatches: mean per-pair Correct@3 (%), mean correct matches per pair.

| Model | AUC@5 ↑ | Correct@3 ↑ | Correct / pair ↑ | CPU 1T (ms) ↓ |
|---|---:|---:|---:|---:|
| XFeat | 40.07 | 57.64 | 1274 | 603.60 |
| RoMa Outdoor | 69.83 | 93.24 | 3819 | 120383.33 |
| V1 Native | 47.51 | 85.64 | 3508 | 5249.20 |
| V1 CasP | 46.54 | 84.38 | 3456 | 5328.15 |
| V1 EDM | 49.13 | 85.25 | 3492 | 5231.48 |
| V1 ELoFTR | 50.75 | 85.10 | 3486 | 5385.06 |
| V2 Native | 41.55 | 80.72 | 3306 | 1167.40 |
| V2 CasP | 43.42 | 82.16 | 3365 | 1249.57 |
| V2 EDM | 39.29 | 79.24 | 3246 | 1080.10 |
| V2 ELoFTR | 43.13 | 79.94 | 3274 | 1294.13 |

V2 CasP 的 CPU 1T latency 相較 V1 CasP 降低 76.55%，Correct@3 下降 2.22 pp。相較 XFeat，Correct@3 提升 24.52 pp，CPU latency 仍約為 2.07 倍。Dense 與 sparse matcher 的採樣方式不同，點數上限相同但實際點數不一定相同；兩項 accuracy metric 來自不同資料集，不應互換。

完整 29 模型結果：[25-model MegaDepth](../../tree/d31ff4912f9753396361e29fee06342679ea3aa6/evidence/final-eval25-601-e71465daa38a/final-eval-25) · [V2 MegaDepth](../../tree/evidence/coordinate-100k-eval-20261214/evidence/final-eval-coordinate-100k-20261214) · [HPatches 29 models](../../tree/evidence/coordinate-100k-eval-20261214/evidence/hpatches-correct29-8f53bd0) · [Matching visualization](../../tree/evidence/coordinate-100k-eval-20261214/evidence/hpatches-four-models-8e39ca9).

## Checkpoints

八個 .pt 均為原始 100k training checkpoint（非重新序列化的 state_dict）。每個檔案的模型 ID、原始大小、SHA-256、來源 Git blob 均記錄在 [manifest.json](checkpoints/manifest.json)。

```bash
python checkpoints/verify.py
```

其他 21 個 baseline / ablation checkpoint **未包含在本 repo**；保留原始 Ray 路徑與 SHA inventory，詳見 [final29 inventory](evaluation/hpatches_final29_checkpoints.json)。原始 XFeat 權重、官方 RoMa / DINOv2 等第三方模型與資料集須另行準備。僅載入可信 checkpoint。

## Environment & evaluation

原始正式評估：RTX 5090 (32 GB), AMD EPYC 9654, 4 CPU allocated, Python 3.12.13, PyTorch 2.8.0, torchvision 0.23.0, CUDA 12.8, OpenCV 4.10.0.84, PoseLib 2.0.5. GPU accuracy / GPU latency / CPU 1T / CPU 4T. 固定外部輸入 768×1024、每對最多 4096 matches、32 latency pairs、2 warmups；實際計時包含影像解碼、resize、transfer、model、sampling、輸出座標，排除模型載入及 pose solver。

需使用原本 G2L Python/Ray 環境與已下載資料集，並保留 pinned 第三方 source：
- accelerated_features: `e92685f57f8318b18725c5c8c0bd28c7fe188d9a`
- RoMa: `77f8d68803526dcddfd9b7a46bc76125bdc25f15`
- RoMaV2: `95c9968145c8906b7b59383258e9f73b02853d89`（全部 baseline 評估才需要）

### Published eight Hybrid models

使用 repo 內 checkpoint，不需原始 coordinate completion receipt：

```bash
python checkpoints/verify.py
python -u evaluation/run_all.py --published-hybrid --output results/megadepth-hybrid --cpu-threads 4
python -u evaluation/eval_hpatches_correct.py --published-hybrid --output results/hpatches-hybrid
```

仍需原本 G2L、SHA-pinned XFeat backbone、MegaDepth1500 metadata 及資料（HPatches evaluator 亦沿用原本模型初始化與 metadata 檢查）。`--g2l` 可指定 G2L root；MegaDepth evaluator 可用 `--dataset-root` / `--metadata` 指定原始同 SHA 資料；HPatches 可用 `--hpatches` 指定根目錄。預設 Ray 路徑保留原始紀錄。新的 published mode 是此次整理新增的入口，尚未重新在 Ray 驗證。

### Reproduce original 29-model evaluation (Ray environment)

```bash
RECEIPT=/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-coordinate-full-2cd6250fc351/output/receipt.json
python -u evaluation/run_all.py --output results/megadepth-original25 --cpu-threads 4
python -u evaluation/run_all.py --coordinate-trained-receipt "$RECEIPT" --output results/megadepth-coordinate4 --cpu-threads 4
python -u evaluation/eval_hpatches_correct.py --coordinate-receipt "$RECEIPT" --output results/hpatches-all29
python -u evaluation/visualize_hpatches.py --coordinate-receipt "$RECEIPT" --output results/hpatches-visualization
```

HPatches 116 sequences / 580 pairs (285 illumination, 295 viewpoint); native target pixel homography transfer error ≤3 px. Macro precision averages every pair, empty pairs count zero. AUC uses all 1500 MegaDepth pairs and includes pose failures. Existing original external checkpoint inventories remain unchanged. All inference inputs are read-only.

## Training

最終 Hybrid entrypoint: `hybrid/live-f7171b9f1d08/run_hybrid_shared_windows.py` (qualified-original mode). Training uses the original G2L qualified source snapshot, sampler metadata, RGB/depth cache, initial manifest/acquisition/data checkpoint, pinned XFeat and dedicated immutable journal. 100k updates per arm, effective batch 8, microbatch 4, seed 53, 768×1024. V1 and V2 are separate fresh four-arm runs with unique run IDs. V1 uses Full Correlation; V2 adds `--coordinate-full-train` and initial-warp supervision.

```bash
python hybrid/live-f7171b9f1d08/run_hybrid_shared_windows.py --help
# Use the original qualified Ray invocation with its required path/hash arguments.
# V1 final four arms:
# --context-arms hybrid_native,casp_context,edm_context,eloftr_context
# V2 final four arms:
# --coordinate-full-train --context-arms hybrid_native,casp_context,edm_context,eloftr_context
# Common:
# --mode qualified-original --start 90523 --optimizer-updates 100000
# --maximum-updates 190523 --windows 0 --next-window-updates 32
```

完整原始 qualified 路徑與部署/恢復要求見 [training notes](../../blob/experiments/hybrid-context-matrix/hybrid/live-f7171b9f1d08/README.md)。不可將現有 checkpoint 當成新訓練初始化或混用 journal。資料、外部 source snapshot 與 Ray job config 不在此 repo，因此 main 不是獨立一鍵重訓包。

## References

- [XFeat](https://openaccess.thecvf.com/content/CVPR2024/html/Potje_XFeat_Accelerated_Features_for_Lightweight_Image_Matching_CVPR_2024_paper.html), CVPR 2024.
- [RoMa](https://openaccess.thecvf.com/content/CVPR2024/html/Edstedt_RoMa_Robust_Dense_Feature_Matching_CVPR_2024_paper.html), CVPR 2024.
- [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/), CVPR 2018.
- [HPatches](https://hpatches.github.io/), CVPR 2017.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017.
- [Efficient LoFTR](https://arxiv.org/abs/2403.04765), CVPR 2024.
- CasP and EDM inspired context adapters; see implementation in `hybrid_context_variants.py`. Native is our own pooled cross-attention. These are adaptations, not full reproductions of the original papers.
