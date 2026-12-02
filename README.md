# XFeat × RoMa：影像配對 baseline、研究結果與 Hybrid 改善

> I2ML-2026 Investigation Track 專題 README  
> 本文件依照「先理解影像配對，再比較兩個 baseline，最後分析改善」的順序撰寫。互動深度與粗到細定位的數據來自已完成的 pilot；第 5.1 節收錄 Proposal 的 baseline 實測結果，正式統一協定重跑與最後 Hybrid 結果仍需完成。

## 1. 什麼是影像配對模型

影像配對（image matching）是給定兩張不同視角的影像，找出代表同一個三維場景位置的像素對應：

```text
Image A: pixel p_A  ─────────┐
                             ├─ same 3D point
Image B: pixel p_B  ─────────┘
```

一個配對模型通常包含：

1. **特徵提取**：把 RGB 影像轉成能描述局部結構的 feature map 或 descriptor。
2. **對應搜尋**：在另一張影像中找可能的對應位置。
3. **匹配判定與定位**：計算相似度、confidence，並輸出像素座標。
4. **幾何驗證**：把配對交給 RANSAC/PoseLib 等姿態 solver，估計相機相對姿態。

配對模型的結果會用在：

- 相機姿態估計
- Structure-from-Motion 與 3D 重建
- 視覺定位與地圖建立
- 影像拼接與跨視角搜尋

我們把錯誤分成兩種：

- **搜尋錯誤**：正確位置根本沒有被搜尋到。
- **定位錯誤**：已經在正確區域附近，但座標誤差仍超過像素門檻。

![配對示意圖](assets/xfeat_matching_clean.jpg)

*圖 1：圖片配對示意圖。*


## 2. 目標模型與兩個 baseline

本專案的兩個目標模型：

- **XFeat baseline**：代表輕量、稀疏候選、低延遲的配對路徑。
- **RoMa baseline**：代表全局 coarse matching、連續座標和 coarse-to-fine refinement 的配對路徑。

兩者先作為共同比較起點。只有在完成相同資料、相同解析度、相同姿態 solver 和相同計時邊界的 baseline 評估後，才開始加入新模組。

| 比較項目 | XFeat baseline | RoMa baseline |
|---|---|---|
| 特徵 | 輕量共享 CNN、多尺度特徵、64D descriptor | 粗尺度 foundation features 加專用 fine features |
| 搜尋介面 | detector 選出的稀疏候選點 | 粗特徵圖上的全局位置分布 |
| 座標輸出 | 從候選位置中選擇 | 連續 coarse 座標，再做局部細化 |
| 配對輸出 | sparse pairs，可做 mutual nearest filtering | dense / semi-dense correspondence 與 confidence |
| baseline 目的 | 測量效率與候選限制 | 測量完整搜尋與定位能力 |

## 3. 兩個 baseline 的架構與優缺點

### XFeat baseline

![XFeat baseline architecture](assets/xfeat_architecture_ppt.svg)

*圖 3：依照提供的 G2L_XFeat_architecture 簡報整理。x3 約 1/8、x4 約 1/16、x5 約 1/32；融合後產生 keypoint/reliability 與 64D descriptor。*

```text
Image A / Image B
  → shared XFeat CNN
  → x3 (1/8), x4 (1/16), x5 (1/32)
  → s = x3 + up(x4), deep feature d = x5
  → keypoint / reliability + 64D descriptor
  → sparse candidate points
  → descriptor similarity + mutual nearest filtering
  → matched pairs → pose / 3D geometry
```

**優點**

- CNN 和 descriptor 輕量，CPU 推論速度快。
- 只比較稀疏候選，記憶體與相似度計算量低。
- 適合低延遲或資源有限的部署。

**限制**

- 真實位置若不在候選集合，後端無法輸出集合外的座標。
- 重複紋理或弱紋理可能讓 detector 漏掉幾何有效位置。
- 候選覆蓋、descriptor 選擇和座標精度混在同一條稀疏介面，失敗來源不容易單獨修正。

### RoMa baseline

![RoMa baseline architecture](assets/roma_architecture_paper.svg)

*圖 4：依 RoMa 論文 Figure 2 重畫。粗特徵、細特徵、Transformer match decoder、warp refiner 和兩種 supervision 分開表示。*

![RoMa 論文架構原圖](assets/roma_paper_architecture.jpg)

*圖 5：RoMa 論文 Figure 2 原圖裁切，說明 coarse encoder、fine encoder、match decoder 和 loss 的角色。*

```text
Image A / Image B
  → frozen foundation coarse features
  → global coarse matching distribution
  → anchor probabilities / continuous coarse coordinate
  → specialized fine features
  → warp refinement
  → dense correspondence + confidence
  → pose / geometry evaluation
```

**優點**

- 不必先把真值限制在 detector 候選點中。
- 可以先搜尋全局粗位置，再輸出連續座標。
- coarse 與 fine 階段分工，能分別處理大範圍搜尋和局部定位。

**限制**

- 全局相關性和 dense/sami-dense 輸出需要較多計算、記憶體和資料搬移。
- coarse stage 若已經跑到錯誤區域，fine refinement 未必能救回來。
- 完整模型的速度和準確率不能只用參數量推算，必須在相同硬體實測。

## 相關性與連續座標公式

RoMa-style coarse matching 先對兩張影像的粗特徵建立位置相似度。對 A 圖位置 i 和 B 圖位置 j：

$$
C(i,j)=\frac{F_A(i)^\top F_B(j)}{\sqrt{d}}
$$

把同一個 A 圖位置對 B 圖所有位置的相似度轉成權重：

$$
s_{ij}=\frac{\exp(C(i,j))}{\sum_k\exp(C(i,k))}
$$

再用權重讀出 B 圖的連續座標：

$$
\hat p_B(i)=\sum_j s_{ij}p_B(j)
$$

這些公式只說明「相似度 → 位置分布 → 連續座標期望」；完整 RoMa baseline 還包含特徵編碼、match decoder、confidence 和 warp refinement。

## 4. 資料集、切割與訓練預算

### 為什麼使用 MegaDepth

MegaDepth 適合當作共同資料，因為：

- **多視角場景**：同一建築或場景有不同視角，能測大視角、遮擋和尺度變化。
- **幾何標註**：SfM/MVS 提供深度、相機和可見性，可計算像素級真值。
- **場景多樣**：網路照片涵蓋不同光線、相機、紋理和拍攝距離。
- **可比較兩個 baseline**：同一組 RGB、深度和相機條件能支援稀疏與密集配對。
- **可做 scene-disjoint 驗證**：驗證場景與訓練場景分開，降低記住建築外觀的風險。

MegaDepth 的限制是 MVS 深度可能有噪聲、空洞和不可重建區域；資料下載、解壓和前處理也很大。因此每次訓練要保存 manifest、有效 pair 數、深度完整性和資料 hash。

![MegaDepth RGB 與深度示例](assets/megadepth_a_c_pair_v2.jpg)

*圖 6：MegaDepth 同一場景的 RGB 影像與對應深度圖示例。*

### 訓練與驗證切割

| 部分 | 規劃 |
|---|---|
| 訓練 split | MegaDepth 官方訓練場景，依 scene 固定 manifest |
| validation split | 與訓練場景不重疊的 464 對 dev 影像 |
| 最終測試 split | 保留未參與選型的場景，模型選定後才開封 |
| 每對資料 | RGB、深度、相機參數、可見性與 pair metadata |
| 固定條件 | 輸入解析度、pair sampling、姿態 solver、solver seeds |

### 預計訓練曝光數

- 每個可訓練分支目標為 **2,000,000 次 image-pair exposure**。
- batch size 為 **8 對影像**；若每一步固定取 8 對，約等於 **250,000 optimizer steps**。
- exposure 是累計看到的影像對，不是 2,000,000 組互不重複影像，也不是 2,000,000 steps。
- XFeat 和 RoMa baseline 先以官方權重做 inference；需要訓練的改善分支再使用相同 exposure 預算。
- 每個分支保存 model、optimizer、scheduler/scaler、step、data progress、loss log 和 config，確保可中斷恢復。
- 若有效 pair 數不足，要記錄實際曝光和重複取樣規則，不能把縮減資料版寫成完整重現。

## 5. 研究結果

### 5.1 Baseline 首輪實測結果

以下數據來自 Proposal 簡報 `ML_Proposal_Final.pptx` 第 7 頁（Motivation & Baseline Comparison），資料集為 MegaDepth；CPU 使用單執行緒，GPU 使用 NVIDIA RTX 5090。簡報未列出完整 split、solver seeds 與計時邊界，因此保留正式統一協定重跑的要求，不直接將此表視為後續 pilot 的 matched control。

| 指標 | XFeat baseline | RoMa baseline | 評估規則 |
|---|---:|---:|---|
| Pose AUC@5 (%) ↑ | 43.10 | 70.10 | 0°–5° 姿態誤差曲線面積 |
| Pose AUC@10 (%) ↑ | 56.56 | 81.48 | 0°–10° 姿態誤差曲線面積 |
| Pose AUC@20 (%) ↑ | 67.58 | 89.39 | 0°–20° 姿態誤差曲線面積 |
| correct@3 (%) ↑ | 51.08 | 90.15 | 配對像素誤差小於 3 px |
| correct@5 (%) ↑ | 65.89 | 94.52 | 配對像素誤差小於 5 px |
| candidate / dense coverage | 未測量 | 未測量 | 幾何有效真值是否被搜尋介面涵蓋 |
| CPU latency (s/pair) ↓ | 1.133 | 126.823 | 單執行緒；計時邊界待確認 |
| CPU p50 / p95 s/pair | 未測量 | 未測量 | 相同 warm-up 和計時範圍 |
| GPU latency (ms/pair) ↓ | 59.55 | 326.56 | NVIDIA RTX 5090；batch 與同步方式待確認 |
| 峰值 GPU 記憶體 (GB) ↓ | 0.560 | 4.263 | NVIDIA RTX 5090 |
| 參數量 | 未測量 | 未測量 | 以實際 checkpoint 計算 |

RoMa 的 AUC@5 高出 XFeat **27.00 個百分點**，但 GPU latency 約為 XFeat 的 **5.48 倍**，峰值 GPU 記憶體約為 **7.61 倍**。這是後續研究在維持 XFeat 效率的同時提升準確度的動機。表中其餘未測量欄位為 Proposal 未提供的數據。

### 5.2 AUC@5 的解釋

AUC@5 是姿態誤差曲線在 0° 到 5° 範圍內的 area under curve，通常正規化成百分比，越高越好。

![AUC@5 示意](assets/auc5_explainer.svg)

*圖 7：橫軸是估計姿態誤差，縱軸是誤差不超過該值的影像對比例。AUC@5 累積 0–5° 的整段曲線，不是單一 5° 通過率。*

AUC、correct@3 和 coverage 是不同層級的指標，不能互換：

- AUC 評估配對交給姿態 solver 後的整體幾何結果。
- correct@3 / correct@5 評估單一配對點的像素誤差。
- coverage 評估搜尋介面是否包含幾何有效真值位置。

## 6. 已有研究結果：互動深度階梯

以下為原有互動深度 pilot，**非** v58 100k continuation、historical-dev 評估或 official MegaDepth1500 test。表格和圖保留原數值；training loss 不可用來推斷 AUC、correctness 或泛化。

| 分支 | Frozen AUC@5 | Unfrozen AUC@5 | Frozen CPU s/pair | Unfrozen CPU s/pair |
|---|---:|---:|---:|---:|
| I0：基本匹配頭 | 27.82% | 20.00% | 1.139 | 1.448 |
| I1：一層圖內上下文 | 32.55% | 37.42% | 1.469 | 1.678 |
| I2：一層圖內加跨圖互動 | 35.33% | 38.15% | 1.947 | 2.231 |
| I4：兩次重複互動 | 36.63% | 42.72% | 2.795 | 3.041 |
| I6：六次重複互動 | 46.85% | 49.10% | 6.128 | 6.390 |

![互動深度 AUC](assets/focus_int_auc.png)

![互動深度 CPU](assets/focus_int_cpu.png)

此 pilot 顯示互動深度增加通常伴隨 AUC 和 CPU 成本上升；仍需 matched control 與未見 scene 驗證。

## 7. 已有研究結果：粗到細定位階梯

以下 L0/L1/L2 結果為原有 pilot，**非** v58 100k continuation 或驗證集結果。

| 分支 | Frozen AUC@5 | Unfrozen AUC@5 | Frozen CPU s/pair | Unfrozen CPU s/pair |
|---|---:|---:|---:|---:|
| L0：global correlation + coordinate expectation | 5.59% | 7.92% | 1.507 | 1.525 |
| L1：L0 + coarse refinement | 5.27% | 15.65% | 1.981 | 1.992 |
| L2：L1 + fine refinement | 7.39% | 16.56% | 2.127 | 2.135 |

![粗細定位 AUC](assets/focus_stage_auc.png)

![粗細定位 CPU](assets/focus_stage_cpu.png)

在此 pilot 的 unfrozen 條件下，L0→L1 增加 7.73 個百分點、L1→L2 增加 0.91 個百分點；這不代表 fine stage 無效。

### v58 continuation 與評估摘要

以下結果各自標明資料範圍，不混合 pilot、training-derived historical-dev 與原始 MegaDepth1500 test。詳細 protocol、逐項指標、artifact hashes 和 caveats 保留於[詳細結果附錄](RESULTS_DETAILS.md)、[historical-dev provenance](assets/v58_100k_eval_provenance.md)及[機器可讀 provenance](assets/v58_100k_eval_provenance.json)。

#### Continuation loss（非完整訓練歷史）

Run `g2l-v58-target100k-a3bc66ea93c9` 的可重現圖表只涵蓋 batch 90523–99999 binned training objective。原始 log 不在 checkout；圖表不代表完整 100k-step run、validation loss 或 checkpoint audit。Binned evidence SHA-256：`e9069d361febb9ae55888e4af3506cf53933032a3f12d5520a5ba516aa2298de`；重現命令及驗證細節見[附錄](RESULTS_DETAILS.md)。

![v58 continuation loss — LightGlue family](assets/v58_100k_loss_lg.svg)

![v58 continuation loss — Tiny family](assets/v58_100k_loss_tiny.svg)

#### Historical-dev 品質評估（464 對；training-derived，非 blind validation / official test）

Pose AUC 為失敗納入的姿態誤差 recall 曲線正規化面積，單位為百分比；分母為該組全部 464 對，失敗視為無限誤差。Correct@3/5 的分母是 depth-known predicted matches，而非 pair 數。不同 correspondence populations 的點數與 precision 不可直接當作同一候選集合比較。

| Evaluation | Pose failures / 464 | AUC@5 / @10 / @20 |
|---|---:|---:|
| Frozen `lg_head` | 166 | 0.03194 / 0.06187 / 0.11152 |
| Frozen `lg_self1` | 143 | 0.03057 / 0.05724 / 0.11229 |
| Frozen `lg_pair1` | 85 | 0.06238 / 0.11688 / 0.19523 |
| Frozen `lg_pair2` | 138 | 0.07953 / 0.12970 / 0.19912 |
| Frozen `lg_pair6` | 73 | 0.15481 / 0.23397 / 0.33297 |
| Unfrozen `lg_head` | 204 | 0.00894 / 0.02728 / 0.07386 |
| Unfrozen `lg_pair1` | 54 | 0.09216 / 0.16364 / 0.24971 |
| Exploratory TinyCorr scale-8 frozen / unfrozen | 0 / 0 | 0.00755 / 0.02127 / 0.04968; 0.02055 / 0.04959 / 0.10976 |
| RoMa outdoor (single run) | 0 | 0.64921 / 0.75096 / 0.82332 |
| XFeat MNN comparator | 0 | 0.08145 / 0.13823 / 0.21862 |

TinyCorr scale-8 is not upstream scale-4 `match()`; RoMa outdoor uses dense sampled matches while XFeat MNN is sparse. Results are single runs on two training-derived scenes, not generalization estimates; no matched latency/memory claim is made. Full correctness tables, denominators, model protocols and audit limitations are in the [detail appendix](RESULTS_DETAILS.md).

#### 工程 benchmark 摘要（historical-dev 16-pair subset）

RTX 5070 CUDA: one warm-up and five repetitions per pair; time includes decode/resize, transfer, inference and native output decode, excluding model load, GT/meta reads, sampling and pose solver. Paths have different workloads and are not equal-work/full-pipeline comparisons.

| CUDA path | Median of pair medians (ms) | Peak allocated / reserved (MiB) |
|---|---:|---:|
| `lg_pair1__unfrozen` + XFeat extraction/decode | 25.99 | 1,155.98 / 1,250 |
| XFeat extraction + MNN | 22.26 | 1,088.62 / 1,240 |
| TinyCorr scale-8 + upsample | 20.43 | 1,080.98 / 1,246 |
| RoMa outdoor native `match()` | 256.73 | 2,660.13 / 4,862 |

Final CPU 16-pair medians: XFeat MNN 53.43 ms, pair1 122.86 ms, TinyCorr 47.67 ms. RoMa has only a single-pair feasibility run (42.980765 s; process high-water RSS 5,863,036 KiB), not a 16-pair benchmark. Full timing/RSS boundaries and earlier runs are in [benchmark provenance](assets/v58_100k_eval_provenance.json) and [detail appendix](RESULTS_DETAILS.md).

#### 原始 MegaDepth1500 test（與 historical-dev 分開）

原始 ordered test 共 1,500 對：`0015_0` 600 對、`0022_0` 900 對。Pose AUC 是姿態誤差 recall 曲線在指定閾值內的正規化面積，以下以百分比表示；不是「成功 pair 比例」。每個 AUC 的 recall 分母為該列全部 1,500 對，pose failure 計為無限誤差。Solver threshold 為 2.5 native pixels、confidence 0.99999、最多 1,000 iterations。無獨立 depth/visibility GT，因此 correct@3/5 不可用。逐 pair 誤差與 1,500 ordered image identities 見[compact evidence](assets/md1500_v58_pose_evidence.json)，checkpoint/source hashes 與限制見[provenance](assets/md1500_v58_provenance.json)。

| Checkpoint / same-run XFeat MNN | Pose failures / 1,500 | AUC@5 / @10 / @20 (%) |
|---|---:|---:|
| `lg_pair1__unfrozen`（passes 0/1/2 的 AUC 平均） | 每 pass 0 | 46.16495 / 60.57065 / 72.85746 |
| Pair1-run XFeat MNN | 每 pass 0 | 42.95962 / 56.68604 / 67.79102 |
| `lg_pair2__frozen`（one effective evaluation） | 5 | 46.70158 / 61.65167 / 74.13006 |
| Pair2-run XFeat MNN | 0 | 42.66940 / 56.48381 / 67.74868 |
| `lg_self1__frozen`（one solver pass；不主張 seed control） | 0 | 42.24589 / 56.29444 / 68.76394 |
| Self1-run XFeat MNN | 0 | 42.66940 / 56.48381 / 67.74868 |
| `lg_pair6__frozen`（one effective evaluation） | 0 | 54.78224 / 69.41153 / 80.52880 |
| Pair6-run XFeat MNN | 0 | 42.66940 / 56.48381 / 67.74868 |

Pair1 evaluator 將每 pass seed 傳入 PoseLib RANSAC options；PoseLib 2.0.5 接受此 option，但內部 RNG 使用及因果效果未獨立驗證。Pair2、pair6 三份輸出逐 byte 相同，各視為一次有效 evaluation；pair6 未傳 PoseLib seed。Self1 只有一次 solver pass，不主張 seed control。Pair2 per-scene 結果：

| Scene | Pairs | Pose failures（pair2 / XFeat） | Pair2 AUC@5 / @10 / @20 (%) | XFeat AUC@5 / @10 / @20 (%) |
|---|---:|---:|---:|---:|
| `0015_0` | 600 | 0 / 0 | 48.747 / 63.215 / 76.121 | 47.045 / 60.521 / 71.489 |
| `0022_0` | 900 | 5 / 0 | 45.393 / 60.664 / 72.858 | 39.808 / 53.848 / 65.309 |

Pair1 的 candidate 與同 run XFeat 均套用 non-finite/out-of-image mask；1,500 rows 兩臂均為零筆移除。XFeat 的 `out_of_bounds` 欄位在 evaluator 中硬編碼為 0，非獨立計數。另一次 XFeat bounds-filter ablation 使用錯誤 coordinate-size 上界，不適用於 historical comparison。以上 official-test 結果不與 historical-dev 數值混用。

## 8. 最後的 Hybrid：結合上下文與粗到細定位

Hybrid 是在兩條階梯都完成後才測的結合模型，目的不是直接把所有東西疊上去，而是檢查搜尋改善和定位改善是否互補。

```text
XFeat shared CNN
  → optional context block (I1 or selected depth)
  → global correlation (L0)
  → coarse refinement (L1)
  → fine refinement (L2)
  → final correspondence
  → fixed PoseLib evaluation
```

### Hybrid 消融矩陣

| 組合 | 上下文互動 | 全局／座標細化 | 目前狀態 |
|---|---|---|---|
| baseline | 無 | 無 | 已有 Proposal 實測；待統一協定重跑 |
| context-only | 選定的 I1 或最佳淺層 | 無 | 未測量 |
| refinement-only | 無 | L0→L1→L2 | 未測量 |
| full hybrid | 選定互動深度 | L0→L1→L2 | 未測量 |

Hybrid 必須與兩個 baseline 使用相同 validation split、exposure、輸入解析度、姿態 solver 和時間邊界。至少要同時回報 AUC、correct、coverage、CPU/GPU latency 和峰值記憶體，才能判斷改善是否值得。

## 9. 研究流程與停止規則

1. 固定 XFeat 與 RoMa baseline 的版本、權重、輸入解析度、manifest 和計時邊界。
2. 依統一協定重跑 baseline，核對第 5.1 節的 Proposal 數值並補齊缺少的指標。
3. 固定資料有效性：scene split、pair hash、深度完整性、相機幾何和有效 pair 數。
4. 依序分析 I0→I1→I2→I4→I6。
5. 依序分析 L0→L1→L2。
6. 只選通過成本和重現門檻的模組進入 Hybrid。
7. 對搜尋失敗、粗階段錯配、附近定位失敗和姿態 solver 失敗分開統計。
8. 只有在多個 scene 可重現、增益高於測量誤差且成本可接受時，才進入長訓和最終測試。

每個實驗開始前寫清楚：它要改變的架構決策、證據缺口、曝光預算、pass/stop 條件。實驗結束後更新方法、數據、限制和下一步。

## 10. 課程分工與交付

| 角色 | 工作 | 交付 |
|---|---|---|
| 資料與評估 | manifest、geometry sanity、AUC/correct、split | evaluation script、protocol |
| XFeat baseline | backbone、候選、descriptor、CPU profile | baseline report |
| RoMa baseline | coarse/fine pipeline、速度與記憶體 | baseline report |
| 改善模組 | I0–I6、L0–L2、Frozen/Unfrozen、Hybrid | model code、tables |
| 分析與簡報 | 圖表、限制、proposal、個人貢獻 | figures、slides、contribution log |

## Repository 結構

```text
ML_FP/
├── README.md
├── assets/
├── src/
├── scripts/
├── configs/
├── experiments/
├── figures/
└── requirements.txt
```

不要提交影像、深度、私密資料、API key、虛擬環境或大型 checkpoint。大型結果只記錄外部路徑、hash、step 和取得方式。

## 目前狀態

已完成：

- 影像配對問題、XFeat/RoMa baseline 架構與優缺點說明。
- MegaDepth 理由、資料切割與 2,000,000 exposure 預算。
- Proposal 的 XFeat／RoMa baseline 實測數據（第 5.1 節）。
- 100k v58 frozen LightGlue-family 與 unfrozen LG-head 在 historical-dev 的單次 paired evaluation（不含 Tiny/RoMa evaluation）。
- v58 continuation 的 90523–100000 區間 binned training loss 圖與來源 hash 摘要。

尚未完成：

- Tiny/RoMa 100k checkpoint 的 historical-dev evaluation；不可由 loss 推測其結果。
- XFeat/RoMa baseline 在完整統一協定下的正式重跑，以及尚缺指標的補測。
- Hybrid 的正式訓練與評估。
- 未見場景測試、多 seed 不確定度和完整 GPU/CPU/記憶體報告。

