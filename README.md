# RoMa 與 XFeat：影像配對的速度與準確度比較與改善

**I2ML 2026 · Investigation Track · Group 27**

## Motivation

影像配對是相機姿態估計及三維重建的重要基礎。XFeat 透過輕量 CNN 提取 64D descriptors，具有較低的推論成本；RoMa 使用強大的特徵提取與粗細座標修正，具有較高的配對準確度。

本研究以 XFeat 的輕量化特徵提取為基礎，探索跨圖特徵互動（Cross-image Interaction）與粗細座標修正（Coarse-to-Fine Refinement），並設計兩代 Hybrid 架構，在準確度與推論效率之間取得平衡。

## Dataset & Evaluation

| Dataset | 用途 | 規模 |
|---|---|---|
| MegaDepth | Training | 77,659 RGB images / 77,659 depth files；169 sampler scenes |
| MegaDepth1500 | Pose estimation | 1,500 image pairs |
| HPatches | Matching precision | 580 image pairs / 116 sequences |

主要訓練設定：768 × 1024、effective batch size 8、100k updates。測試環境為 NVIDIA RTX 5090 (32 GB) 與 AMD EPYC 9654，CPU 分別測量 single-thread 與 4-thread。

以下 AUC、Correct@3 單位為 %，C@3 / pair 為平均正確配對點數，GPU / CPU 為 ms，VRAM 為 MiB，Params 為 million。AUC 與 Correct@3 分別來自 MegaDepth1500 與 HPatches。

## Baseline

| Model | AUC@5 | AUC@10 | AUC@20 | Correct@3 | C@3 / pair | GPU | CPU 1T | CPU 4T | VRAM | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XFeat MNN | 40.07 | 54.56 | 66.74 | 57.64 | 1,274 | 52.93 | 603.6 | 438.3 | 144 | 1.545 |
| RoMa Outdoor | 69.83 | 81.37 | 89.20 | 93.24 | 3,819 | 289.29 | 120,383.3 | 55,246.1 | 4,357 | ≈415 |

RoMa 在兩種準確度指標皆表現較佳，但推論成本明顯高於 XFeat。此差距構成本研究的出發點。RoMa 參數量為包含 Frozen DINOv2 的約數。

## Experiment 1 — Cross-image Interaction

比較不同深度的圖內與跨圖互動，F 代表 Frozen XFeat，U 代表 Unfrozen XFeat。

| Model | AUC@5 | AUC@10 | AUC@20 | Correct@3 | C@3 / pair | GPU | CPU 1T | CPU 4T | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Head F | 39.74 | 53.75 | 65.88 | 71.14 | 779 | 37.50 | 1,089.3 | 461.5 | 490 |
| Head U | 34.37 | 48.17 | 61.84 | 72.69 | 360 | 43.21 | 1,405.8 | 662.2 | 498 |
| Self ×1 F | 37.90 | 52.11 | 65.43 | 70.68 | 899 | 39.48 | 1,545.1 | 638.1 | 496 |
| Self ×1 U | 39.99 | 54.66 | 68.30 | 69.69 | 892 | 44.76 | 1,810.9 | 879.9 | 503 |
| Self + Cross ×1 F | 40.19 | 54.84 | 68.19 | 65.49 | 1,149 | 40.13 | 1,905.5 | 889.3 | 496 |
| Self + Cross ×1 U | 44.26 | 58.78 | 71.46 | 64.62 | 1,184 | 46.68 | 2,221.5 | 998.7 | 504 |
| Self + Cross ×2 F | 43.03 | 57.98 | 70.77 | 64.49 | 1,244 | 43.07 | 2,757.1 | 1,163.0 | 497 |
| Self + Cross ×2 U | 46.74 | 61.79 | 74.70 | 65.96 | 1,274 | 46.51 | 3,036.4 | 1,409.1 | 505 |
| Self + Cross ×6 F | 50.83 | 66.13 | 78.08 | 69.06 | 1,405 | 53.35 | 6,020.5 | 2,462.0 | 499 |
| Self + Cross ×6 U | **52.74** | **68.03** | **79.44** | 67.59 | **1,410** | 54.34 | 6,237.9 | 2,652.7 | 507 |

跨圖互動深度增加可改善姿態估計與正確配對點數，但單點正確率並非單調增加，CPU 推論成本亦隨之增加。

## Experiment 2 — Coarse-to-Fine Refinement

比較 Correlation、Coarse refinement 與 Fine refinement。Correlation F 為 0-update control。

| Model | AUC@5 | AUC@10 | AUC@20 | Correct@3 | C@3 / pair | GPU | CPU 1T | CPU 4T | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Correlation F | 0.46 | 1.81 | 5.66 | 2.27 | 93 | 59.94 | 4,352.5 | 2,427.3 | 1,791 |
| Correlation U | 9.75 | 18.99 | 31.15 | 33.18 | 1,359 | 51.03 | 4,379.0 | 2,405.2 | 1,790 |
| + Coarse F | 8.32 | 18.00 | 33.19 | 44.16 | 1,809 | 54.61 | 4,809.0 | 2,543.3 | 1,798 |
| + Coarse U | 38.95 | 54.51 | 67.76 | 80.28 | 3,288 | 58.36 | 4,888.7 | 2,554.9 | 1,798 |
| + Coarse + Fine F | 33.57 | 47.67 | 60.05 | 72.74 | 2,979 | 57.05 | 4,989.2 | 2,581.6 | 1,799 |
| + Coarse + Fine U | **52.17** | **66.10** | **76.50** | **86.49** | **3,542** | 63.10 | 4,996.4 | 2,572.5 | 1,799 |

完整粗細修正顯著改善 AUC 與 Correct@3，因此兩代 Hybrid 均保留 Coarse 與 Fine Refinement。

## Four Context Attention Designs

| Design | 核心概念 |
|---|---|
| Native | Pooling 後進行雙向全域 Cross-attention |
| CasP-inspired | 選取 Top-8 候選區域，進行區域式跨圖互動 |
| EDM-inspired | 低解析度上下文資訊經 Gate 逐尺度注入 |
| Efficient LoFTR-inspired | 聚合 Q/K/V，再進行 Self-attention 與 Cross-attention |

Native 為本研究設計，其餘三種為參考相關論文的 64D adapters，而非完整原論文模型。

## Hybrid V1 — Full Correlation

整合 XFeat、跨圖 Attention、Full Correlation 與 Coarse-to-Fine Refinement。

| Model | AUC@5 | AUC@10 | AUC@20 | Correct@3 | C@3 / pair | GPU | CPU 1T | CPU 4T | VRAM | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XFeat MNN | 40.07 | 54.56 | 66.74 | 57.64 | 1,274 | 52.93 | 603.6 | 438.3 | 144 | 1.545 |
| Native | 47.51 | 61.60 | 72.70 | **85.64** | **3,508** | 63.80 | 5,249.2 | 2,832.5 | 1,803 | 3.775 |
| CasP | 46.54 | 60.61 | 72.11 | 84.38 | 3,456 | 68.41 | 5,328.1 | 3,032.8 | 1,803 | 3.775 |
| EDM | 49.13 | 62.77 | 73.41 | 85.25 | 3,492 | 60.91 | 5,231.5 | 2,837.3 | 1,803 | 3.817 |
| ELoFTR | **50.75** | **64.09** | **74.53** | 85.10 | 3,486 | 63.12 | 5,385.1 | 2,925.3 | 1,803 | 3.826 |

四種 Hybrid 均提升 XFeat 的 AUC 與 Correct@3，但 Full Correlation 帶來較大的 CPU 延遲與記憶體成本。

## Hybrid V2 — Coordinate-read

利用 Attention 直接取得初始配對座標，移除額外的 Full Correlation，保留粗細座標修正。

| Model | AUC@5 | AUC@10 | AUC@20 | Correct@3 | C@3 / pair | GPU | CPU 1T | CPU 4T | VRAM | Params (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XFeat MNN | 40.07 | 54.56 | 66.74 | 57.64 | 1,274 | 52.93 | 603.6 | 438.3 | 144 | 1.545 |
| Native | 41.55 | 55.81 | 67.38 | 80.72 | 3,306 | 42.66 | 1,167.4 | 461.5 | 130 | 3.775 |
| CasP | **43.42** | **57.74** | **69.40** | **82.16** | **3,365** | 55.49 | 1,249.6 | 644.9 | 155 | 3.775 |
| EDM | 39.29 | 53.39 | 65.61 | 79.24 | 3,246 | 40.33 | **1,080.1** | 456.8 | 131 | 3.817 |
| ELoFTR | 43.13 | 57.18 | 69.05 | 79.94 | 3,274 | **39.61** | 1,294.1 | 541.6 | 131 | 3.826 |

V2 大幅降低 V1 的 CPU 推論時間及 GPU 記憶體需求。CasP 在 V2 中具有最高 AUC@5 與 Correct@3。

## Matching Visualization

HPatches `v_artisans` (Image 1 → Image 6)，每種模型顯示 80 條配對線。綠色為正確配對，紅色為錯誤配對。

[![HPatches matching comparison](https://github.com/raeyu0714/ML_FP/blob/evidence/coordinate-100k-eval-20261214/evidence/hpatches-four-models-8e39ca9/matching_comparison.png?raw=true)](https://github.com/raeyu0714/ML_FP/tree/evidence/coordinate-100k-eval-20261214/evidence/hpatches-four-models-8e39ca9)

| Model | Precision@3 (single pair) | Correct / Total |
|---|---:|---:|
| XFeat | 53.49 | 775 / 1,449 |
| RoMa Outdoor | 99.32 | 4,068 / 4,096 |
| V1 ELoFTR | 95.29 | 3,903 / 4,096 |
| V2 ELoFTR | 97.02 | 3,974 / 4,096 |

此為單一圖片組的視覺化結果，非完整 HPatches 平均值；採用原始單組視覺化評分慣例。

## Conclusion

- 跨圖特徵互動提升姿態估計能力；粗細座標修正同時改善 AUC 與配對定位精度。
- V1 成功提升準確度，V2 則透過 Coordinate-read 降低額外 Correlation 成本。
- V2 CasP 相較 XFeat：AUC@5 **+3.36 pp**、Correct@3 **+24.52 pp**、CPU latency **2.07×**。
- V2 CasP 相較 V1 CasP：CPU latency **−76.55%**、Correct@3 **−2.22 pp**。

## Repository

| Directory | Contents |
|---|---|
| [training/](training/) | Final Hybrid V1 / V2 training and model code |
| [evaluation/](evaluation/) | Evaluation and matching visualization code |
| [checkpoints/](checkpoints/) | Eight final 100k Hybrid checkpoints |

完整實驗紀錄保留於 [evidence branch](https://github.com/raeyu0714/ML_FP/tree/evidence/coordinate-100k-eval-20261214)。Baseline 與其他消融模型權重、資料集及原始 Ray 依賴不包含在 main 的八個 checkpoints 中。

## References

- Potje et al. **XFeat: Accelerated Features for Lightweight Image Matching.** CVPR 2024.
- Edstedt et al. **RoMa: Robust Dense Feature Matching.** CVPR 2024.
- Oquab et al. **DINOv2: Learning Robust Visual Features without Supervision.** TMLR 2024.
- Li and Snavely. **MegaDepth: Learning Single-View Depth Prediction from Internet Photos.** CVPR 2018.
- Balntas et al. **HPatches: A Benchmark and Evaluation of Handcrafted and Learned Local Descriptors.** CVPR 2017.
- Vaswani et al. **Attention Is All You Need.** NeurIPS 2017.
- **CasP**, **EDM**, **Efficient LoFTR** — attention design inspirations.
- Lindenberger et al. **LightGlue: Local Feature Matching at Light Speed.** ICCV 2023.
