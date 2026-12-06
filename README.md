# XFeat × RoMa: Toward Efficient Image Matching

**I2ML-2026 · Investigation Track**

研究如何在保留 XFeat 輕量化特徵提取的前提下，利用跨影像互動與粗到細定位提升影像配對準確率。

[Baseline](#1-baseline) · [實驗設定](#2-實驗設定) · [LightGlue](#3-cross-image-interaction) · [TinyRoMa](#4-coarse-to-fine-localization) · [Hybrid](#5-hybrid) · [實驗結果](#6-實驗結果) · [詳細數據](RESULTS_DETAILS.md)

## 1. Baseline

### XFeat — Sparse Feature Matching

<p align="center"><img src="assets/xfeat_architecture_ppt.svg" width="100%" alt="XFeat architecture"></p>

共享 CNN 提取多尺度特徵，選擇稀疏 keypoints 與 64D descriptors，再透過 MNN 建立配對。速度快，但搜尋受候選點限制。

### RoMa — Dense Coarse-to-Fine Matching

<p align="center"><img src="assets/roma_architecture_paper.svg" width="100%" alt="RoMa architecture"></p>

粗尺度全局匹配配合細尺度 warp refinement，可搜尋更廣的對應區域並細化連續座標，但運算成本較高。

### 2.3 Proposal Baseline Results

| Metric | XFeat | RoMa |
|:--|--:|--:|
| **AUC@5 (%) ↑** | 43.10 | **70.10** |
| AUC@10 (%) ↑ | 56.56 | **81.48** |
| AUC@20 (%) ↑ | 67.58 | **89.39** |
| Correct@3 (%) ↑ | 51.08 | **90.15** |
| Correct@5 (%) ↑ | 65.89 | **94.52** |
| CPU latency (s/pair) ↓ | **1.133** | 126.823 |
| GPU latency (ms/pair) ↓ | **59.55** | 326.56 |
| Peak GPU memory (GB) ↓ | **0.560** | 4.263 |

*來源：ML_Proposal_Final.pptx，第 7 頁；MegaDepth、單執行緒 CPU、RTX 5090。原簡報未完整記錄 split 與計時邊界，因此本表保留為 Proposal 基準，不與後續不同協定直接計算加速比。*


## 2. 實驗設定

<p align="center"><img src="assets/megadepth_a_c_pair_v2.jpg" width="75%" alt="MegaDepth training data"></p>

| Setting | Configuration |
|:--|:--|
| Training data | MegaDepth training scenes |
| Historical dev | 464 pairs（training-derived） |
| Official test | MegaDepth1500 |
| Native training resolution | 768 × 1024 |
| Effective batch size | 8 image pairs |
| Evaluated checkpoints | 100k optimizer updates |
| Proposal training budget | 250k updates |
| Backbone | Frozen / Unfrozen XFeat |

主要評估指標為 Pose AUC、Correct@3/5、latency 與 peak memory；各實驗的協定、分母與來源見[詳細數據](RESULTS_DETAILS.md)。

## 3. Cross-image Interaction

### LightGlue-style Matching

以 XFeat 為 backbone，逐步增加圖內 self-attention 與跨圖 cross-attention，研究特徵互動深度對匹配準確率與運算成本的影響。

| AUC@5 | CPU latency |
|:--:|:--:|
| <img src="assets/focus_int_auc.png" width="100%" alt="Interaction pilot AUC"> | <img src="assets/focus_int_cpu.png" width="100%" alt="Interaction pilot latency"> |

早期 pilot 由 I0 至 I6，增加互動深度通常能提升準確率，但 CPU 成本也隨之增加。[Pilot 原始數值](RESULTS_DETAILS.md)

### Training Loss

<p align="center"><img src="assets/v58_100k_loss_lg.svg" width="100%" alt="LightGlue-family training loss"></p>

## 4. Coarse-to-Fine Localization

### TinyRoMa-style Matching

以 XFeat coarse / fine features 進行 dense correlation、coarse matching 與 fine refinement，研究不同定位階段對連續座標估計的影響。

| AUC@5 | CPU latency |
|:--:|:--:|
| <img src="assets/focus_stage_auc.png" width="100%" alt="Localization pilot AUC"> | <img src="assets/focus_stage_cpu.png" width="100%" alt="Localization pilot latency"> |

早期 unfrozen pilot 的 AUC@5 由 L0 的 7.92% 提升至 L2 的 16.56%。[Pilot 原始數值](RESULTS_DETAILS.md)

### Training Loss

<p align="center"><img src="assets/v58_100k_loss_tiny.svg" width="100%" alt="Tiny-family training loss"></p>

*兩組 loss 圖均使用 v58 continuation 的實際 binned loss（batch 90,523–99,999，15 個 trainable cells），並非完整 0–100k 歷史。[Loss 數據](assets/v58_100k_loss_binned.json) · [驗證摘要](assets/v58_100k_loss_validation.json)*

## 5. Hybrid

### Architecture — Cross-image Context + Coarse-to-Fine

<p align="center"><img src="assets/hybrid_architecture.svg" width="100%" alt="Hybrid architecture: pooled bidirectional cross-attention and native TinyRoMa"></p>

Hybrid 在 XFeat 的 1/8 coarse feature 進入 TinyRoMa correlation 前，加入共享的雙向 Cross-Attention。2×2 pooling 降低 attention token 數，zero-initialized projection 以殘差形式更新兩張影像的 coarse features；原生 fine features 與 coarse-to-fine matcher 保持不變。

| Component | Configuration |
|:--|:--|
| Backbone | XFeat, unfrozen |
| Context | Bidirectional cross-attention, 4 heads, 64D |
| Added parameters | 20,928 |
| Coarse / fine matcher | Native TinyRoMa |
| Optimizer / loss | AdamW / native RobustLosses |
| Learning rate | Tiny 1e-5 / Context 1e-4 |
| Effective / physical batch | 8 / configurable 1, 2, 4, 8 (fresh default 2) |
| Training target | 100k Hybrid optimizer updates |

[Hybrid code](https://github.com/raeyu0714/ML_FP/tree/review/hybrid-live-f7171b9f1d08/hybrid/live-f7171b9f1d08) · [Runtime & resume](https://github.com/raeyu0714/ML_FP/blob/review/hybrid-live-f7171b9f1d08/hybrid/live-f7171b9f1d08/README.md)

## 6. 實驗結果

### MegaDepth1500 — 100k Checkpoints

| Model | Backbone | AUC@5 ↑ | AUC@10 ↑ | AUC@20 ↑ | ΔAUC@5 | Pose failures |
|:--|:--|--:|--:|--:|--:|--:|
| XFeat MNN (pair1 run) | Original | 42.96 | 56.69 | 67.79 | — | 0 |
| LG Pair1 | Unfrozen | 46.16 | 60.57 | 72.86 | +3.21 | 0 |
| XFeat MNN (other runs) | Original | 42.67 | 56.48 | 67.75 | — | 0 |
| LG Self1 | Frozen | 42.25 | 56.29 | 68.76 | −0.42 | 0 |
| LG Pair2 | Frozen | 46.70 | 61.65 | 74.13 | +4.03 | 5 |
| **LG Pair6** | Frozen | **54.78** | **69.41** | **80.53** | **+12.11** | 0 |

ΔAUC@5 為相對各自 same-run XFeat 對照的百分點差值。Pair1 為三次 solver passes 平均；其他模型各一次有效評估。所有 1,500 對均納入分母。

### Native Inference — RTX 5070 / CPU

| Model | GPU latency (ms) ↓ | CPU latency (ms) ↓ | GPU peak allocated (MiB) ↓ |
|:--|--:|--:|--:|
| XFeat MNN | 22.26 | 53.43 | 1,088.62 |
| LG Pair1 Unfrozen | 25.99 | 122.86 | 1,155.98 |
| TinyCorr scale-8 Unfrozen | **20.43** | **47.67** | **1,080.98** |
| RoMa outdoor | 256.73 | — | 2,660.13 |
| Hybrid | — | — | — |

16 對 historical-dev 影像，每對 1 次 warm-up、5 次計時；表中為每對 median 的 median。包含 decode/resize、transfer、inference 與 native output decode，不含 pose solver；不同模型 native workload 不完全相同。RoMa CPU 僅有單對 feasibility 測試（42.98 s）。

### Research Summary

LG Pair6 在 MegaDepth1500 的 AUC@5 提升 12.11 個百分點，是目前已評估模型中的最佳結果。TinyCorr 的 historical-dev 表現與完整 coarse-to-fine 的官方測試仍需區分。Hybrid 接下來以相同訓練預算的 Tiny-only、Self-context、Cross-context 及 frozen/unfrozen 對照檢驗互動與定位的互補性，並衡量 AUC、latency 與 peak memory。Hybrid AUC 與推論效率尚未有可核對的正式數據。

---

## Resources

| Resource | Content |
|:--|:--|
| [RESULTS_DETAILS.md](RESULTS_DETAILS.md) | 完整 pilot、historical-dev、官方 AUC、效率數據與實驗限制 |
| [Loss data](assets/v58_100k_loss_binned.json) | 100k continuation 的 binned loss |
| [Evaluation provenance](assets/v58_100k_eval_provenance.json) | Historical-dev 與 benchmark 來源 |
| [MegaDepth1500 provenance](assets/md1500_v58_provenance.json) | Test protocol 與 artifact hashes |
| [MegaDepth1500 pose evidence](assets/md1500_v58_pose_evidence.json) | 1,500 對逐筆姿態誤差 |

原始 training logs、完整資料與正式模型 checkpoints 尚未完整同步至本 repository。

**References:** XFeat · LightGlue · RoMa · TinyRoMa · MegaDepth
