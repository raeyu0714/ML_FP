# XFeat × RoMa: Toward Efficient Image Matching

**I2ML-2026 · Investigation Track**

在維持 XFeat 輕量化特徵提取效率的前提下，研究跨影像特徵互動（Cross-image Interaction）與粗到細定位（Coarse-to-Fine Refinement）對影像配對準確率的影響，最後將兩種機制整合為 Hybrid Matcher。

[研究動機](#1-研究動機) · [Baseline](#2-baseline) · [實驗設計](#3-實驗設計) · [互動深度](#4-跨影像互動) · [粗到細定位](#5-粗到細定位) · [效率比較](#6-效率比較) · [Hybrid](#7-hybrid) · [詳細結果](RESULTS_DETAILS.md)

## 1. 研究動機

影像配對（Image Matching）旨在找出兩張不同視角影像中對應同一三維位置的像素，為相機姿態估計、Structure-from-Motion 與 3D 重建提供幾何資訊。

<p align="center">
  <img src="assets/xfeat_matching_clean.jpg" width="80%" alt="Image matching example">
</p>

現有方法面臨準確率與運算成本的取捨：

- **XFeat**：輕量 CNN 與稀疏特徵匹配，速度快，但搜尋受候選點限制。
- **RoMa**：全局搜尋與粗到細定位，能處理更複雜的影像關係，但運算成本較高。

本研究將問題拆成兩個面向：**如何找到正確對應區域**，以及**如何在區域內精確定位**。

## 2. Baseline

### 2.1 XFeat — Sparse Feature Matching

<p align="center"><img src="assets/xfeat_architecture_ppt.svg" width="95%" alt="XFeat architecture"></p>

共享 CNN 提取多尺度特徵，融合為 64 維 descriptor，並以 detector 選擇稀疏候選點，再透過 Mutual Nearest Neighbor（MNN）建立配對。

```text
Images → Shared CNN → Keypoints & Descriptors → MNN → Sparse Matches
```

其主要優勢是低延遲與低記憶體成本；若真實位置未被 detector 選入，後續 matcher 無法直接從候選集合外取得座標。

### 2.2 RoMa — Dense Coarse-to-Fine Matching

<p align="center"><img src="assets/roma_architecture_paper.svg" width="95%" alt="RoMa architecture"></p>

RoMa 使用粗尺度全局特徵進行匹配，再利用 fine features 與 warp refinement 細化座標。其全局搜尋有較大的對應範圍，但也需要更多運算及記憶體。[原始論文架構圖](assets/roma_paper_architecture.jpg)

```text
Images → Coarse Features → Global Matching → Fine Refinement → Dense Matches
```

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

RoMa 的 AUC@5 比 XFeat 高出 **27.00 個百分點**，但 GPU latency 約為 **5.48 倍**。因此，本研究希望在準確率與推論效率之間取得更好的平衡。

## 3. 實驗設計

### 3.1 Dataset & Training

使用 MegaDepth 的多視角 RGB、深度、相機內參與相對姿態，建立幾何監督並評估配對結果。

<p align="center"><img src="assets/megadepth_a_c_pair_v2.jpg" width="80%" alt="MegaDepth RGB and depth"></p>

| Setting | Configuration |
|:--|:--|
| Training data | MegaDepth training scenes |
| Historical development | 464 image pairs，training-derived（非獨立驗證集） |
| Official test | MegaDepth1500，1,500 image pairs |
| Native training resolution | 768 × 1024 |
| Batch size | 8 image pairs |
| Checkpoint evaluation | 100,000 optimizer updates |
| Full training budget (proposal) | 250,000 updates / 2,000,000 pair exposures |
| Backbone variants | Frozen / Unfrozen XFeat |

100k updates 對應固定 batch 8 時的 800,000 次 pair exposure，而非 800,000 組不同影像。完整 250k 訓練預算仍為研究規劃。

### 3.2 Research Questions

| 研究方向 | 改變的模組 | 核心問題 |
|:--|:--|:--|
| Interaction | LightGlue-style self / cross-attention | 影像間資訊交換能否提升特徵匹配能力？ |
| Localization | TinyRoMa-style correlation / refinement | 全局搜尋及粗到細細化如何影響座標定位？ |
| Hybrid | Cross-image context + native coarse-to-fine | 兩種機制能否互補？ |

### 3.3 Evaluation Metrics

AUC@5 / @10 / @20 評估配對經姿態 solver 後的幾何準確率；Correct@3 / @5 評估具幾何真值的配對點像素誤差。Latency 與 peak memory 用於衡量效率。

<p align="center"><img src="assets/auc5_explainer.svg" width="65%" alt="Pose AUC explanation"></p>

## 4. 跨影像互動

由基本匹配頭逐步增加圖內上下文與跨圖互動，觀察交互深度、準確率及成本的關係。

### 4.1 Pilot — Interaction Depth

| Architecture | Frozen AUC@5 | Unfrozen AUC@5 | Frozen CPU (s/pair) | Unfrozen CPU (s/pair) |
|:--|--:|--:|--:|--:|
| I0 · Matching head | 27.82% | 20.00% | 1.139 | 1.448 |
| I1 · Self context | 32.55% | 37.42% | 1.469 | 1.678 |
| I2 · Self + cross | 35.33% | 38.15% | 1.947 | 2.231 |
| I4 · Repeated interaction | 36.63% | 42.72% | 2.795 | 3.041 |
| I6 · Deep interaction | **46.85%** | **49.10%** | 6.128 | 6.390 |

| Accuracy | CPU latency |
|:--:|:--:|
| <img src="assets/focus_int_auc.png" width="100%" alt="Interaction AUC"> | <img src="assets/focus_int_cpu.png" width="100%" alt="Interaction CPU latency"> |

Pilot 顯示增加互動深度通常伴隨準確率上升，但 CPU 成本也增加。這些是早期 pilot，與以下 100k checkpoint 評估分開。

### 4.2 Training Loss — 100k Checkpoint

<p align="center"><img src="assets/v58_100k_loss_lg.svg" width="100%" alt="LightGlue-family continuation training loss"></p>

*LightGlue-family continuation loss；目前可重現的紀錄涵蓋 batch 90,523–99,999，並非完整 0–100k loss 歷史。[Loss evidence](assets/v58_100k_loss_binned.json)*

### 4.3 MegaDepth1500 — 100k Checkpoint Results

在原始 1,500 對測試影像上，使用 same-run XFeat MNN 作為對照。以下 AUC 皆為百分比，ΔAUC@5 為相對該次對照的百分點差值。

| Model | Backbone | AUC@5 ↑ | AUC@10 ↑ | AUC@20 ↑ | ΔAUC@5 | Pose failures |
|:--|:--|--:|--:|--:|--:|--:|
| XFeat MNN (pair1 run) | Original | 42.96 | 56.69 | 67.79 | — | 0 |
| LG Pair1 | Unfrozen | 46.16 | 60.57 | 72.86 | +3.21 | 0 |
| XFeat MNN (other runs) | Original | 42.67 | 56.48 | 67.75 | — | 0 |
| LG Self1 | Frozen | 42.25 | 56.29 | 68.76 | −0.42 | 0 |
| LG Pair2 | Frozen | 46.70 | 61.65 | 74.13 | +4.03 | 5 |
| **LG Pair6** | Frozen | **54.78** | **69.41** | **80.53** | **+12.11** | 0 |

Pair1 為三個 solver passes 的 AUC 平均；Self1、Pair2、Pair6 各為一次有效評估，不視為三次獨立實驗。所有 1,500 對（含失敗 pose）均納入 AUC。精確數值、solver 設定、seed 限制及逐 scene 結果見[詳細結果](RESULTS_DETAILS.md)與[原始逐對證據](assets/md1500_v58_pose_evidence.json)。

**觀察：** 在相同 frozen backbone 條件下，Self1 未提升 AUC@5，Pair2 與 Pair6 則優於各自的 XFeat 對照。Pair6 目前取得最高 AUC@5，提升 12.11 個百分點，支持進一步研究跨影像互動；尚需同預算 self/cross 消融才能隔離因果效果。

### 4.4 Historical-dev — Additional Diagnostics

<details>
<summary>464-pair checkpoint evaluation（點擊展開）</summary>

以下沿用原始 historical-dev evaluator 的 AUC 數值表示方式，不自行換算百分比；不可與 MegaDepth1500 的百分比表直接比較。

| Model | Backbone | AUC@5 | AUC@10 | AUC@20 | Pose failures / 464 |
|:--|:--|--:|--:|--:|--:|
| XFeat MNN | Original | 0.08145 | 0.13823 | 0.21862 | 0 |
| LG Head | Frozen | 0.03194 | 0.06187 | 0.11152 | 166 |
| LG Self1 | Frozen | 0.03057 | 0.05724 | 0.11229 | 143 |
| LG Pair1 | Frozen | 0.06238 | 0.11688 | 0.19523 | 85 |
| LG Pair2 | Frozen | 0.07953 | 0.12970 | 0.19912 | 138 |
| LG Pair6 | Frozen | 0.15481 | 0.23397 | 0.33297 | 73 |
| LG Head | Unfrozen | 0.00894 | 0.02728 | 0.07386 | 204 |
| LG Pair1 | Unfrozen | 0.09216 | 0.16364 | 0.24971 | 54 |

這是兩個 training-derived 場景的單次工程比較。Correct@3 / @5、match counts、分母與 checkpoint provenance 保留在[詳細結果](RESULTS_DETAILS.md)。

</details>

## 5. 粗到細定位

以 TinyRoMa-style 全局相關性與局部細化為研究對象，使用 XFeat backbone 的粗細尺度特徵，在不限制於稀疏 keypoint 候選的條件下估計連續座標。

對兩張影像的 coarse feature，相關性與座標期望可表示為：

$$
C(i,j)=\frac{F_A(i)^\top F_B(j)}{\sqrt{d}},\qquad
s_{ij}=\operatorname{softmax}_j C(i,j)
$$

$$
\hat p_B(i)=\sum_j s_{ij}p_B(j)
$$

以上為相關性與座標期望的核心概念，完整 matcher 另包含 confidence 與 refinement。

### 5.1 Pilot — Localization Stages

| Architecture | Frozen AUC@5 | Unfrozen AUC@5 | Frozen CPU (s/pair) | Unfrozen CPU (s/pair) |
|:--|--:|--:|--:|--:|
| L0 · Correlation + coordinate expectation | 5.59% | 7.92% | 1.507 | 1.525 |
| L1 · + Coarse refinement | 5.27% | 15.65% | 1.981 | 1.992 |
| L2 · + Fine refinement | **7.39%** | **16.56%** | 2.127 | 2.135 |

| Accuracy | CPU latency |
|:--:|:--:|
| <img src="assets/focus_stage_auc.png" width="100%" alt="Localization AUC"> | <img src="assets/focus_stage_cpu.png" width="100%" alt="Localization CPU latency"> |

Unfrozen pilot 中，L0→L1 提升 7.73 個百分點，L1→L2 再提升 0.91 個百分點。粗定位能力對後續 refinement 有重要影響。

### 5.2 Training Loss — 100k Checkpoint

<p align="center"><img src="assets/v58_100k_loss_tiny.svg" width="100%" alt="Tiny-family continuation training loss"></p>

*Tiny-family continuation loss，同樣僅涵蓋 batch 90,523–99,999；training loss 不等同於 validation loss 或 pose AUC。*

### 5.3 Historical-dev — Localization Evaluation

| Model | Training state | AUC@5 | AUC@10 | AUC@20 |
|:--|:--|--:|--:|--:|
| XFeat MNN | Original | 0.08145 | 0.13823 | 0.21862 |
| TinyCorr (scale-8) | Frozen, 0 updates | 0.00755 | 0.02127 | 0.04968 |
| TinyCorr (scale-8) | Unfrozen, 100k | 0.02055 | 0.04959 | 0.10976 |
| RoMa outdoor | Native reference | 0.64921 | 0.75096 | 0.82332 |

*464-pair historical-dev；原始 evaluator 數值，不另作單位換算。TinyCorr 使用探索性 scale-8 輸出與取樣協定，不是原生 TinyRoMa scale-4 match()；RoMa 與 XFeat 的輸入、輸出候選集合不同。四列均無 pose failure。*

TinyCorr 訓練後有所提升，但在此協定下仍低於 XFeat MNN。RoMa 則顯示完整 dense matching 路徑具備較強的幾何定位能力。這提供了 Hybrid 整合的研究動機，但尚不能單獨歸因於 fine refinement。

## 6. 效率比較

### RTX 5070 / CPU — Native Inference Benchmark

使用相同 historical-dev 的 16 對影像，每對先 warm-up 一次、計時五次。表中為每對 median 的 median。

| Model | GPU latency (ms) ↓ | CPU latency (ms) ↓ | GPU peak allocated (MiB) ↓ |
|:--|--:|--:|--:|
| XFeat MNN | 22.26 | 53.43 | 1,088.62 |
| LG Pair1 Unfrozen | 25.99 | 122.86 | 1,155.98 |
| TinyCorr scale-8 Unfrozen | **20.43** | **47.67** | **1,080.98** |
| RoMa outdoor | 256.73 | — | 2,660.13 |
| Hybrid | — | — | — |

計時包含 decode/resize、transfer、model inference 與 native output decode，不含模型載入、GT、correspondence sampling 或 pose solver；各模型 native resolution 與輸出工作量不同，因此不是等工作量或完整 end-to-end benchmark。RoMa CPU 只有獨立單對測試（42.98 s），不列為 16-pair median。

LG Pair1 在此 GPU benchmark 比 XFeat 多約 3.73 ms，CPU 時間則約為 2.30 倍。尚無 LG Pair6 的同協定 latency，因此不能從 AUC 表推定其效率。

[完整 CPU/GPU benchmark、peak reserved memory 與 RSS](RESULTS_DETAILS.md) · [Benchmark provenance](assets/v58_100k_eval_provenance.json)

## 7. Hybrid

### 7.1 Architecture — Cross-image Context + Coarse-to-Fine

Hybrid 保留 XFeat CNN 與 native TinyRoMa coarse/fine matcher，在 1/8 coarse feature 進入 correlation 前加入低解析度的雙向 Cross-Attention。

```text
Image A                         Image B
   │                               │
XFeat CNN                       XFeat CNN
   │                               │
   ├── Fine features (1/4) ────────┤───────────────┐
   │                               │               │
Coarse features (1/8)      Coarse features (1/8)    │
   │                               │               │
   └────── AvgPool + Cross-Attention               │
                 │                                 ││
      Projection + Upsample + Residual             ││
                 │                                 ││
          Dense Correlation                        ││
                 │                                 ││
       Coarse Matching (1/8)                       ││
                 │                                 ││
       Fine Refinement (1/4) ◄─────────────────────┘
                 │
          Flow + Certainty
```

在 768×1024 訓練解析度下，coarse feature 為 64×96×128，經 2×2 average pooling 後成為 3,072 個 64 維 token。雙向 attention 共享參數，以 zero-initialized projection 殘差注入原始 feature；原本的 dense correlation 與 coarse/fine matcher 保持不變。

| Component | Configuration |
|:--|:--|
| Backbone | XFeat, unfrozen |
| Context | Shared bidirectional cross-attention, 4 heads, 64D |
| Added parameters | 20,928 |
| Coarse / fine matcher | Native TinyRoMa |
| Optimizer | AdamW |
| Learning rate | Tiny 1e-5 / Context 1e-4 |
| Batch / microbatch | 8 pairs / 1 pair |
| Loss | Native RobustLosses |
| Training target | 100k fresh Hybrid optimizer updates |

### 7.2 Evaluation Plan

| Experiment | Image interaction | Localization |
|:--|:--|:--|
| XFeat MNN | None | Sparse MNN |
| Context-only | LightGlue-style | Sparse matching |
| Refinement-only | None | Native TinyRoMa |
| **Hybrid** | Pooled cross-attention | Native TinyRoMa |
| Hybrid Self control (planned) | Pooled self-attention | Native TinyRoMa |

Hybrid 的關鍵問題是跨影像資訊交換能否改善 dense correlation 的品質，同時控制新增成本。它目前沒有減少 native dense correlation 的搜尋規模。

### 7.3 Implementation Status

[Hybrid source code](https://github.com/raeyu0714/ML_FP/tree/review/hybrid-live-f7171b9f1d08/hybrid/live-f7171b9f1d08) · [Implementation and tests](https://github.com/raeyu0714/ML_FP/blob/review/hybrid-live-f7171b9f1d08/hybrid/live-f7171b9f1d08/README.md)

模型、native data handoff、單步 optimizer update 及 checkpoint/controller fixtures 已有測試紀錄。正式 Ray 多窗口訓練尚未完整驗證，production resume 尚未完成；100k Hybrid AUC 與 latency 待測量。

## 8. Research Summary

目前結果顯示：跨影像互動深度是提升 XFeat 匹配準確率的重要研究方向，LG Pair6 在 MegaDepth1500 上由同次 XFeat 對照的 42.67% 提升至 **54.78% AUC@5**。另一方面，TinyRoMa-style 全局搜尋與粗細定位提供了不同於稀疏候選匹配的座標輸出方式。

接下來將以同預算 TinyRoMa control、Hybrid Self / Cross 及 Frozen / Unfrozen 對照，驗證兩種機制是否互補，並同時測量 MegaDepth1500 AUC、完整 pipeline latency 與 peak memory。

---

## Reproducibility & Resources

| Resource | Description |
|:--|:--|
| [RESULTS_DETAILS.md](RESULTS_DETAILS.md) | 完整 pilot、100k checkpoint、correctness、timing 與 protocol |
| [100k loss evidence](assets/v58_100k_loss_binned.json) | 可重現的 continuation loss 數據 |
| [Loss validation](assets/v58_100k_loss_validation.json) | Loss evidence 驗證摘要 |
| [Historical-dev provenance](assets/v58_100k_eval_provenance.json) | Checkpoint、評估與 benchmark metadata |
| [MegaDepth1500 provenance](assets/md1500_v58_provenance.json) | 官方 test protocol 與 artifact identities |
| [MegaDepth1500 pair evidence](assets/md1500_v58_pose_evidence.json) | 1,500 對影像識別及 pose error |
| [Hybrid review branch](https://github.com/raeyu0714/ML_FP/tree/review/hybrid-live-f7171b9f1d08) | 最新 Hybrid 模型與訓練整合 |

重現 loss 圖：

```bash
python3 -I scripts/plot_verified_v58_loss.py assets/v58_100k_loss_binned.json --output-dir /tmp/v58-loss
```

完整原始資料、部分 evaluator、checkpoint 與 training log 位於外部訓練環境；本 repository 保存可發布的證據及其 provenance。不要提交 MegaDepth 原始資料、大型 checkpoints 或私密憑證。

### References

- XFeat — Accelerated Features for Lightweight Image Matching
- LightGlue — Local Feature Matching at Light Speed
- RoMa — Robust Dense Feature Matching
- TinyRoMa — Lightweight Dense Matching
- MegaDepth — Learning Single-View Depth Prediction from Internet Photos
