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

## 6. 已有研究結果：互動深度階梯（pilot；非 100k）

本節保留原先的互動深度 pilot 數據；**它們不是** v58 100k continuation，也不是本節後列的 historical-dev 100k checkpoint evaluation。Loss 圖只覆蓋 batch 90523–99999，不能代表更早的訓練歷史或預測評估指標。另一組原始 MegaDepth1500 test pose 結果另列於 section 7，與 historical-dev 結果分開。

### Matched CUDA inference benchmark (RTX 5070; 16-pair historical-dev subset)

這是工程計時/記憶體測量，非 blind validation 或品質評估；使用 training-derived historical-dev manifest 的前 16 對，四個 model paths 共用相同 ordered pair IDs，每 pair/model 先 warm up 1 次，再計時 5 次。GPU 為 NVIDIA GeForce RTX 5070；CUDA calls 前後同步。計時包含 decode/resize、transfer、model inference 和 native output decoding，排除 model load、GT/depth/meta reads、correspondence sampling 與 pose solver。RoMa 保留 native 560×560 transform；其他模型為 256×320 native input/output path。路徑的候選數與 sampling 不統一，因此不是 equal-work workload，也不是 full-pipeline latency。

| CUDA native path | Median of per-pair medians (ms) | Max CUDA allocated (MiB) | Max CUDA reserved (MiB) |
|---|---:|---:|---:|
| `lg_pair1__unfrozen` + XFeat extraction/decode | 25.99 | 1,155.98 | 1,250 |
| XFeat extraction + MNN | 22.26 | 1,088.62 | 1,240 |
| TinyCorr unfrozen native scale-8 + upsample | 20.43 | 1,080.98 | 1,246 |
| RoMa outdoor native `match()` | 256.73 | 2,660.13 | 4,862 |

CUDA allocated/reserved columns are peak CUDA allocator statistics, **not** standalone matching-time values. Values are maxima across the 16 per-pair trials; the benchmark report also has a descriptive p95 of per-pair medians, but this README focuses on median-of-pair-medians. Process RSS is cumulative high-water mark and cannot provide per-model RSS. Provenance, input IDs, exact scope/boundary and result hash are recorded in [benchmark provenance](assets/v58_100k_eval_provenance.json). No matched latency or memory values are inferred for the 464-pair quality evaluations.

A separate CPU XFeat MNN benchmark completed on the same 16 ordered pairs, with one warm-up and five timed repetitions per pair. The two completed artifacts report median-of-pair-medians of **46.827 ms** (`cpu-xfeat.json`) and **48.374 ms** (`cpu-xfeat-fixed.json`). The timing includes decode/resize, transfer, XFeat inference and native MNN output; it excludes model load, GT/depth/meta reads, correspondence sampling, and pose solving. These are separate CPU runs, not a direct CPU/GPU comparison. CPU runs for other models remain in progress; RSS remains a cumulative process high-water mark and is not a per-model CPU memory comparison. Both result hashes and their relationship to the same pair IDs are recorded in benchmark provenance.

The final single-model CPU runs are listed separately below; each ran in an isolated process with one Torch/OpenCV thread, one warm-up and five timed repetitions over the same 16 ordered pairs. Median is the median of the 16 per-pair medians. `ru_maxrss` is Linux process high-water RSS, including the loaded model and dependencies; these max values are comparable only as isolated single-model subprocess invocations, not as per-pair allocations. Timings include decode/resize, input placement/transfer, inference and model-native output decode; exclude model loading, GT/depth/meta reads, correspondence sampling and pose estimation. Native output populations differ, so these are not equal-work comparisons.

| Final CPU path | Median of per-pair medians (ms) | Max process high-water RSS (MiB) |
|---|---:|---:|
| XFeat extraction + MNN | 53.43 | 810.55 |
| `lg_pair1__unfrozen` + XFeat extraction/decode | 122.86 | 957.63 |
| TinyCorr unfrozen native scale-8 + validated upsample | 47.67 | 721.86 |

CPU XFeat figures above identify the final run (`cpu-xfeat-final.json`); earlier exploratory XFeat CPU runs remain separately recorded, not combined. RoMa has a separate CPU feasibility measurement only: one ordered pair, one warm-up and one timed inference trial, **42.980765 s** with isolated process high-water RSS **5,863,036 KiB** (one thread). This one-pair result is not a 16-pair median and is not comparable to the repeated 16-pair model summaries above; no 16-pair RoMa CPU run was performed. Timing is inference-only under the documented boundary: decode/resize, transfer, RoMa native 560×560 inference/output decode included; model load, correspondence sampling and pose solver excluded. Provenance records the artifact hash and exact scope. Full per-run result hashes, IDs, pair/input checks and RSS scope are in [benchmark provenance](assets/v58_100k_eval_provenance.json).

The shared ordered pair-ID list SHA-256 is `de5648e06138d95feb54b2c9733b50221552d84e0cf7dfd6e766e6305ff83fa4`; the CUDA result artifact SHA-256 is `50b93963ca627c5f64cf15477b756097fbd5843bb0de62f3cf84caad1c7aa027`. All four CUDA paths have 16 records and five timed repetitions per record (plus one warmup); detailed per-pair records and source remain external.

Historical-dev quality results remain in their own tables below and are not conflated with this engineering benchmark. The separate official MegaDepth1500 pose comparison is reported in section 7 and uses a different test image set.

| 分支 | Frozen AUC@5 | Unfrozen AUC@5 | Frozen CPU s/pair | Unfrozen CPU s/pair |
|---|---:|---:|---:|---:|
| I0：基本匹配頭 | 27.82% | 20.00% | 1.139 | 1.448 |
| I1：一層圖內上下文 | 32.55% | 37.42% | 1.469 | 1.678 |
| I2：一層圖內加跨圖互動 | 35.33% | 38.15% | 1.947 | 2.231 |
| I4：兩次重複互動 | 36.63% | 42.72% | 2.795 | 3.041 |
| I6：六次重複互動 | 46.85% | 49.10% | 6.128 | 6.390 |

![互動深度 AUC](assets/focus_int_auc.png)

![互動深度 CPU](assets/focus_int_cpu.png)

解讀：pilot 數據和 v58 continuation 是不同實驗；training loss 不可推斷 AUC、correctness 或 baseline 比較。

## 7. 已有研究結果：粗到細定位階梯（pilot；非 100k）

本節保留粗到細定位 pilot。下方另列 v58 continuation 的 15 個 trainable cells 的實際 binned training loss；這些不是 L0/L1/L2 pilot 的重測結果，也不是驗證集指標。

| 分支 | Frozen AUC@5 | Unfrozen AUC@5 | Frozen CPU s/pair | Unfrozen CPU s/pair |
|---|---:|---:|---:|---:|
| L0：global correlation + coordinate expectation | 5.59% | 7.92% | 1.507 | 1.525 |
| L1：L0 + coarse refinement | 5.27% | 15.65% | 1.981 | 1.992 |
| L2：L1 + fine refinement | 7.39% | 16.56% | 2.127 | 2.135 |

![粗細定位 AUC](assets/focus_stage_auc.png)

![粗細定位 CPU](assets/focus_stage_cpu.png)

### v58 target-100k: 已驗證 continuation loss（非完整歷史）

Run ID：`g2l-v58-target100k-a3bc66ea93c9`。來源 training log SHA-256 為 `298bad49840d7ba81474372330ca4108029d6ffc2fa749c4a5a9ac9ff01dd16d`；記錄該 log 的原始檔案目前不在此 checkout 可存取的路徑，因此無法從原始訓練 log 重建。本 repo 納入可讀取的 binned evidence [`assets/v58_100k_loss_binned.json`](assets/v58_100k_loss_binned.json)（SHA-256 `e9069d361febb9ae55888e4af3506cf53933032a3f12d5520a5ba516aa2298de`）及驗證摘要 [`assets/v58_100k_loss_validation.json`](assets/v58_100k_loss_validation.json)，使圖表可由此 evidence 重現；來源 log hash 是 evidence 中的宣告 provenance，並非本 repo 內可重驗的原始 log。

loss 圖可用 repo 內的 binned evidence 及驗證/繪圖程式重現：`python3 -I scripts/plot_verified_v58_loss.py assets/v58_100k_loss_binned.json --output-dir /tmp/v58-loss`。
![v58 continuation loss — LightGlue family](assets/v58_100k_loss_lg.svg)

![v58 continuation loss — Tiny family](assets/v58_100k_loss_tiny.svg)

這些圖僅呈現 batch 90523–99999 continuation 區段的 binned training objective。它們不證明全部 100,000 steps 是由此 run 執行，不等同 validation loss，也不提供 checkpoint audit 結論。下方另列已實測的 frozen LightGlue-family、unfrozen LG-head/pair1、exploratory TinyCorr historical-dev 結果、獨立 RoMa historical-dev evaluation 及配對 XFeat MNN；這些是個別 evaluation，不由 loss 曲線推導。完整 matched CPU/GPU latency、peak memory 仍不可得；不得從 loss 曲線推算。

### v58 100k frozen LightGlue-family historical-dev evaluation

**Reproducibility boundary:** 對 binned loss evidence 的 hash、欄位/計數驗證與 SVG renderer 隨 repo 提供，命令如下：`python3 -I scripts/plot_verified_v58_loss.py assets/v58_100k_loss_binned.json --output-dir /tmp/v58-loss`。這能重現圖表，但原始 Ray `training.jsonl` 不在 checkout，無法重新解析或驗證 evidence 摘錄與其宣告 source-log hash 的對應。Historical-dev 評估值是依外部 result artifacts 的 stored aggregates 核對；必要的 pair records、evaluator、manifest/data、checkpoint/weights 及依賴環境未全部隨 repo 發布，故不是 GitHub clone 後即可完整重跑的 evaluation。可查 frozen pair6 的 evaluator/result hashes，及 unfrozen run-2 的 evaluator、protocol、manifest、checkpoint/weights、result/pairs hashes；這些 identity 和缺失輸入列於[本地 provenance 摘要](assets/v58_100k_eval_provenance.md)及[機器可讀 metadata](assets/v58_100k_eval_provenance.json)。未提供其他 frozen arms 的 evaluator hashes，不將 pair6 的程式身份推廣到其餘 arms。

| 100k frozen branch / baseline | Pose failures / 464 | Failure-inclusive AUC@5 / @10 / @20 | Predicted matches | Depth-known predicted matches | Correct@3 / precision | Correct@5 / precision |
|---|---:|---:|---:|---:|---:|---:|
| `lg_head__frozen` | 166 | 0.03194 / 0.06187 / 0.11152 | 11,278 | 9,192 | 6,664 / 0.7250 | 8,058 / 0.8766 |
| `lg_self1__frozen` | 143 | 0.03057 / 0.05724 / 0.11229 | 14,083 | 11,566 | 8,376 / 0.7242 | 10,119 / 0.8749 |
| `lg_pair1__frozen` | 85 | 0.06238 / 0.11688 / 0.19523 | 36,556 | 28,226 | 17,717 / 0.6277 | 22,964 / 0.8136 |
| `lg_pair2__frozen` | 138 | 0.07953 / 0.12970 / 0.19912 | 38,427 | 29,833 | 18,589 / 0.6231 | 24,239 / 0.8125 |
| `lg_pair6__frozen` | 73 | 0.15481 / 0.23397 / 0.33297 | 77,001 | 58,891 | 38,160 / 0.6480 | 48,718 / 0.8273 |
| `lg_head__unfrozen` | 204 | 0.00894 / 0.02728 / 0.07386 | 7,597 | 6,664 | 4,711 / 0.7069 | 5,738 / 0.8610 |
| Original XFeat MNN | 0 | 0.08145 / 0.13823 / 0.21862 | 147,186 | 57,015 | 21,319 / 0.3739 | 29,678 / 0.5205 |

Correct@3/5 precision 的分母是 depth-known predicted matches，不是 464 個 pairs；pose AUC 以所有 pair 為分母，失敗 pose 計作無限誤差。Pair6 在此 split 的三個 AUC 高於 MNN，但仍有 73 個 pose failures，且總輸出 matches 較少。這是兩個歷史場景的一次工程比較，沒有多次重跑的不確定度估計；checkpoint 在 768×1024 訓練、評估縮至 256×320。正確配對診斷依賴遷移後 native depth/pose 幾何，並非獨立 correspondence 標註。

### v58 100k unfrozen LightGlue-head and pair1 historical-dev evaluations

The unfrozen branches below are independent extended evaluations, each paired with the original XFeat MNN on the same 464-pair historical-dev manifest. This is training-derived development data from Kōtoku-in (256 pairs) and Villa_del_Principe_(Genoa) (208 pairs), not blind validation, external generalization evidence, or an official test. Pair1 IDs match the existing frozen pair1 run in identical order; the 464 pairs are unique, and the MNN per-pair match/pose/correctness outcomes match that prior run. Per-run source identities and missing-input boundaries are recorded in [provenance](assets/v58_100k_eval_provenance.json). Full data, evaluator, and checkpoints remain outside this publication checkout, so these results cannot be independently re-inferred from a GitHub clone.

| 100k unfrozen branch / comparator | Pose failures / 464 | Failure-inclusive AUC@5 / @10 / @20 | Predicted matches | Depth-known matches | Correct@3 / known precision | Correct@5 / known precision | Matching p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lg_head__unfrozen` | 204 | 0.00894 / 0.02728 / 0.07386 | 7,597 | 6,664 | 4,711 / 0.7069 | 5,738 / 0.8610 | Run-2 timing not claimed |
| `lg_pair1__unfrozen` | 54 | 0.09216 / 0.16364 / 0.24971 | 45,652 | 35,249 | 23,023 / 0.6532 | 29,276 / 0.8305 | 0.004183 / 0.004496 |
| Original XFeat MNN (pair1 run) | 0 | 0.08145 / 0.13823 / 0.21862 | 147,186 | 57,015 | 21,319 / 0.3739 | 29,678 / 0.5205 | 0.000208 / 0.000240 |

AUC uses all 464 pairs, counting failed poses as infinite error; correct@3/5 precision uses depth-known predicted matches as its denominator. Pair1 unfrozen AUC is higher than its matched MNN at all three thresholds; it has more correct@3, slightly fewer correct@5, higher known-match precision, 54 pose failures, fewer total matches, and a slower measured matching stage. These are single-run outcomes, not generalization, acceptance, or stable-latency claims.

The pair1 checkpoint is `lg_pair1__unfrozen`, 100k updates, SHA-256 `15e8f3b14eb9b4b31fc45108a4fa669f2a16d4d8efe5049306961e27bff7adcc`; original XFeat initialization SHA-256 `0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b`. The per-pair native/adapter score difference is at most `1e-6`, with identical decoded matches. Result SHA-256 `e1450f4a4c01e930712e014ae324fc4a31dad8f4ea4621525f932357926ee0d9`; pairs JSONL SHA-256 `d1c69c95d0f5b1812930a81762a5f5e2e5c88af7d5368eaa8e2b290d7bdb8a17`. The receipt states 250k planned full updates / 2M pair exposures; the evaluation documents a checkpoint at 100k updates and does not establish completion of the full recipe.

**Still unavailable:** matched CPU latency, full end-to-end CPU/GPU latency, peak GPU memory, coverage, and repeated-run uncertainty for these unfrozen evaluations; RoMa 100k historical-dev evaluation metrics also remain unavailable. Do not infer missing values from loss curves.

### Exploratory TinyCorr scale-8 historical-dev evaluation

這是 newly adapted scale-8 protocol：native bilinear flow/logit-certainty interpolation 後使用 pinned `threshold_balanced` sampler，**不是** upstream scale-4 `match()`、原始 RoMa Proposal benchmark，也不是前述 XFeat-MNN 的 sparse correspondence protocol。使用相同 464 個 training-derived historical-dev pairs（Kōtoku-in 256；Villa_del_Principe_(Genoa) 208），非 blind validation 或 official test。兩個 Tiny arms 每 pair 都抽樣 5,000 correspondences；certainties 在全部 464 pairs 對兩個 arms 均為 1.0。因採樣點數巨大且 certainty 無辨別力，Tiny 的 match counts/known precision 不與 XFeat MNN 的 count/precision 直接比較。

| Arm | Training state | Pose failures / 464 | Failure-inclusive AUC@5 / @10 / @20 | Sampled matches | Depth-known matches | Correct@3 / known precision | Correct@5 / known precision |
|---|---|---:|---:|---:|---:|---:|---:|
| `tiny_corr__frozen` | static control, 0 updates | 0 | 0.00755 / 0.02127 / 0.04968 | 2,320,000 | 476,152 | 23,216 / 0.04876 | 42,921 / 0.09014 |
| `tiny_corr__unfrozen` | trained checkpoint, 100k updates | 0 | 0.02055 / 0.04959 / 0.10976 | 2,320,000 | 405,063 | 76,593 / 0.18909 | 127,361 / 0.31442 |
| XFeat MNN comparator | original XFeat | 0 | 0.08145 / 0.13823 / 0.21862 | 147,186 | 57,015 | 21,319 / 0.37392 | 29,678 / 0.52053 |

Pose AUC uses all 464 pairs, with failed poses counted as infinity. Tiny point precision is correct count divided by the depth-supported known-GT count (476,152 frozen; 405,063 unfrozen); the XFeat MNN denominators are 57,015. All point sets are scored with depth-supported reprojection at ≤3/≤5 resized pixels. However, Tiny arms contribute exactly 5,000 sampled outputs per pair versus variable sparse XFeat MNN matches, and sampled certainty is constant 1.0; their match counts and point precision are not like-for-like with XFeat MNN. Tiny AUC is below the MNN comparator at all thresholds in this exploratory protocol.

Result SHA-256 `ee3112ea6580288a5a4e369767583662bfb92a4e7eb3417643b9b348de8437a9`; checkpoint SHA-256s: frozen static `ee386f48f44b63c37a02be713b4bcab63db2399f39a7977a1d42c507629d4915` (0 updates), unfrozen `716f51b0c2e79b3987c73a377d0e5038dbac05238f3bcf8dc9546546d91274b7` (100k updates). Pair IDs are 464/464 unique and in the same order as the existing historical-dev pair1 run. Source/report and hashes are in [compact provenance](assets/v58_100k_eval_provenance.json). No latency, memory, coverage, repeated-run uncertainty, or RoMa metrics are inferred here.

### RoMa outdoor 560×560 historical-dev evaluation (single run)

This is an independent 464-pair evaluation on the training-derived historical development split (Kōtoku-in 256; Villa_del_Principe_(Genoa) 208), **not** blind validation or an official test. RoMa outdoor used 560×560 coarse and upsample resolutions and 5,000 native `threshold_balanced` sampled correspondences per pair (sample threshold 0.05, KDE balancing); XFeat MNN used the existing grayscale 256×320 path, top-k 4096, detection threshold 0.05 and `min_cossim=-1`. These are different model inputs and correspondence-generation/sampling paths: the point totals and depth-known point precision are not directly comparable as if they shared a candidate population. Pose metrics are reported under the run's shared PoseLib adapter/protocol, but this is not a fair latency or memory benchmark.

| Arm | Pose failures / 464 | Failure-inclusive AUC@5 / @10 / @20 | Predicted matches | Depth-known matches | Correct@3 / known precision | Correct@5 / known precision |
|---|---:|---:|---:|---:|---:|---:|
| RoMa outdoor | 0 | 0.64921 / 0.75096 / 0.82332 | 2,320,000 | 1,433,809 | 1,382,313 / 0.96408 | 1,394,860 / 0.97284 |
| Matched XFeat MNN | 0 | 0.08145 / 0.13823 / 0.21862 | 147,186 | 57,015 | 21,319 / 0.37392 | 29,678 / 0.52053 |

AUC uses all 464 pairs, with failed poses treated as infinite error; point precision is correct count divided by depth-supported known-GT correspondences. These are single-run results. Do not interpret point counts/precision as a like-for-like sparse-vs-dense comparison. Although the stored run includes per-pair timings and process RSS, its RoMa match timing includes native transforms/inference, XFeat matching timing is not measured, and the execution setup has no matched timing boundary; no comparative latency or memory claim is made.

The independent follow-up audit reports all 5,000 smoke-pair correspondences within 1 px under its Sampson-pixel residual convention (maximum 0.58689 px), resolving the earlier discrepancy as a different residual metric. The exact installed PoseLib 2.0.5 inlier-mask finalization was not inspected, so this smoke diagnostic does not independently validate PoseLib's returned mask or all full-run poses. Compact hashes, pair-order checks, model/input protocol and this audit boundary are recorded in [provenance](assets/v58_100k_eval_provenance.json); the large `result.json` and `pairs.jsonl` remain external and are not copied into this repository. Repeated-run uncertainty, blind-scene generalization, and a fair latency/memory benchmark are unavailable.

### Official MegaDepth1500 test-set pose results (separate from historical-dev)

These are evaluations on the original ordered MegaDepth1500 test metadata (1,500 unique image-pair identities; scenes `0015_0` 600 and `0022_0` 900), not the training-derived 464-pair historical-dev split above. Both branches are paired with the XFeat MNN results from the same run and image order. Pose AUC values below are percentages; each denominator is all 1,500 pairs, with pose failures counted as infinite error. The shared solver uses a 2.5-native-pixel epipolar threshold, confidence 0.99999, and up to 1,000 iterations. The executed pair1 evaluator filters non-finite and out-of-image coordinates for both the candidate and XFeat MNN arms before pose estimation. Across the 1,500 readback rows, `matches_before_bounds` equals `matches` for both arms (zero removed). The XFeat `out_of_bounds` field is hardcoded to 0 in the evaluator, so it is not an independent mask count. The original test set has no independent depth/visibility ground truth, so correct@3/5 is unavailable and must not be inferred from these pose scores.

| v58 checkpoint / same-run XFeat MNN | Pose failures / 1,500 | AUC@5 / @10 / @20 (%) |
|---|---:|---:|
| `lg_pair1__unfrozen` 100k (mean of torch/NumPy seed passes 0, 1, 2) | 0 for each pass | 46.16495 / 60.57065 / 72.85746 |
| Pair1-run XFeat MNN (same seed passes) | 0 for each pass | 42.95962 / 56.68604 / 67.79102 |
| `lg_pair2__frozen` 100k (one effective evaluation) | 5 | 46.70158 / 61.65167 / 74.13006 |
| Pair2-run XFeat MNN (same effective evaluation) | 0 | 42.66940 / 56.48381 / 67.74868 |
| `lg_self1__frozen` 100k (one solver pass; no PoseLib seed control claimed) | 0 | 42.24589 / 56.29444 / 68.76394 |
| Self1-run XFeat MNN (same solver pass) | 0 | 42.66940 / 56.48381 / 67.74868 |
| `lg_pair6__frozen` 100k (one effective evaluation) | 0 | 54.78224 / 69.41153 / 80.52880 |
| Pair6-run XFeat MNN (same effective evaluation) | 0 | 42.66940 / 56.48381 / 67.74868 |

For pair1, each shown metric is the arithmetic mean of the three per-pass AUCs recomputed from all 1,500 pair records. The executed evaluator passed each pass seed in the PoseLib RANSAC options dictionary (`seed=seed`) as well as setting torch/NumPy seeds. Installed PoseLib 2.0.5 exposes `seed` in `RansacOptions` and accepts values in that field; this verifies option acceptance, not an independent audit of internal RNG consumption or a causal effect on estimator results. For pair6, the runner set torch/NumPy seeds but passed no per-pass PoseLib seed; its three saved outputs are byte-identical, and short `pair_id` is non-unique. Ordered image names plus ordered image SHA-256 values establish 1,500 unique pairs. Treat pair6 as **one effective evaluation**, not a three-seed estimate. The pair2 and pair6 frozen runs each have three byte-identical saved outputs and are reported as **one effective evaluation**; pair2's per-pair pose errors and failures are included in the compact evidence. For pair2, the summary reports five pose failures, and recomputation from all 1,500 records with failures counted as infinite agrees with its listed AUC. Its XFeat comparator has zero failures and reproduces the same-run XFeat metrics. Pair2's summary artifact SHA-256 is `5595c799d9862c8d0da3eb582eac41bb1642d37bb24bc2469613014ac624c36d` and its pair-record SHA-256 is `21c21d32029065bdb444607495d4ea6dbcbe33bb4c3a259b86a80d08adeebddb`. The `lg_self1__frozen` result is a single completed solver pass with zero failures; no PoseLib seed control is claimed. Its AUCs were independently recomputed from all 1,500 pair records, as were the same-run XFeat metrics. Self1 summary SHA-256: `423f1c22f3bcbcdd49de9e230eebbd5ccb5c24e6555116be218ff6a62fbd74d7`; pair-record SHA-256: `1a2e0a4a63d5e8220c04c24f6ad2391863521c020d33afb1dfe888fda5a17ca6`.

Per-scene breakdown for the **pair2 frozen** checkpoint and its same-run XFeat MNN comparator, recomputed from the same 1,500 source rows using failure-inclusive trapezoid AUC (failures count as infinite error):

| Scene | Pairs | Pair2 pose failures | Pair2 AUC@5 / @10 / @20 (%) | XFeat failures | XFeat AUC@5 / @10 / @20 (%) |
|---|---:|---:|---:|---:|---:|
| `0015_0` | 600 | 0 | 48.747 / 63.215 / 76.121 | 0 | 47.045 / 60.521 / 71.489 |
| `0022_0` | 900 | 5 | 45.393 / 60.664 / 72.858 | 0 | 39.808 / 53.848 / 65.309 |

These are scene subsets of the one effective pair2 evaluation, not independent-seed estimates. Scene membership, row counts, and failures were checked against the source pair records; per-pair pose errors and ordered pair identities are available in the published [compact evidence](assets/md1500_v58_pose_evidence.json).

Protocol and provenance: pair1 is the `lg_pair1__unfrozen` 100k checkpoint (SHA-256 `15e8f3b14eb9b4b31fc45108a4fa669f2a16d4d8efe5049306961e27bff7adcc`); pair2 is `lg_pair2__frozen` (SHA-256 `a2d21d538af620bcbc8b59a99e5ca64d8dfb91c0238c28165822c0b786a480e1`); self1 is `lg_self1__frozen` (SHA-256 `ff799d2eff057c3c26489f7494d11e86998a12079a46df48072f423919567030`); pair6 is `lg_pair6__frozen` (SHA-256 `aa5df1f261ac6cede6604bc62ce3f04e08cb88c60ada03bc725caebc3f3e25c2`). Both use 4,096-feature budget, XFeat top-k 4,096/detection threshold 0.05, LightGlue threshold 0.1, and same-run XFeat MNN (`min_cossim=-1`), float32 on RTX 5070. Data loader SHA-256 `a41c3ed4aa80a40d6e518fa37071c44d249640303f0ff0503a4750fe2fe21157`; metadata SHA-256 `6aa01108aa26b1d5f5f1aad58a35514a173febd525f71cdab312ef72edbcca19`. The Ray-host image audit reported 806/806 image hashes matched; this is a reported external audit, not a file included here. Pair-level pose errors and all 1,500 ordered image-name/SHA identities are published in the compact [`MegaDepth1500 pose evidence`](assets/md1500_v58_pose_evidence.json); run hashes, checkpoint/source identities, and limitations are in [machine-readable provenance](assets/md1500_v58_provenance.json). Original result artifacts and checkpoints remain external.

A separate XFeat bounds-filter ablation reported AUC@5 near 38.16%, but used an incorrect coordinate-size bound. It is invalid for historical comparison and is not used in the table; its result artifact SHA-256 is `5714c1648b26f1807d6f6cb8d81ca8be3e98c9cc7b68fda10cb02fef75d26d51` (the separate audit script SHA-256 is `15d19dc86b5c1302874ed23f5c237a06307913a9a1078fd3fd3369e81c5d1e78`). The pair1 mask and its zero removals are a separate property of the executed evaluator. Pair1 passed seeds to PoseLib's options; option acceptance is verified for installed PoseLib 2.0.5, while the estimator's internal RNG behavior and any causal seed effect are not independently established. Pair6 passed no PoseLib seed, and its byte-identical outputs are one effective evaluation. Historical-dev AUC/correctness tables above remain separate; none of their pair counts or point metrics are mixed into this official-test table.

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

