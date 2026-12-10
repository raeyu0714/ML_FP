# Ray artifact locations

Read-only inventory verified on 2026-12-10 by Ray jobs `cv-path-inventory-6bf26f495cd3`, `cv-path-metadata-26c9825ab106`, and `cv-final-paths-3b4f02611ebc`. These are filesystem paths in the Ray environment, not URLs. `/home/...` paths were verified only on the Ray node that ran the inventory; availability on other workers or sessions is not guaranteed. SHA-256 values refer to file bytes.

## v58 LG and Tiny experimental checkpoints

Separate experiments from the four-model Hybrid run below. The static `tiny_corr__frozen` is a zero-update control even though its filename says end100000; it is not a trained 100k checkpoint. Other files are the 15 trainable checkpoints in [v58 release](https://github.com/raeyu0714/ML_FP/releases/tag/v58-100k-checkpoints). Source result-file hash lineage is verified; complete independent optimizer/data lineage is not fully verified.

- `cell-lg_head__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_head__frozen-long-end100000.pt`
  - Bytes: 212181; SHA-256: `8ae703084692063f84f8c77c8c329839f422db85e45a51acf04b6d8e9c977883`
- `cell-lg_head__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_head__unfrozen-long-end100000.pt`
  - Bytes: 11540179; SHA-256: `351bc0c149a7e79a49b9f3d48aa81b09b7bae1c1a606d6372f62d3c324f9fada`
- `cell-lg_pair1__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_pair1__frozen-long-end100000.pt`
  - Bytes: 2364243; SHA-256: `6662c43fdb4793e84c7bf27fbf8695227f81d658a32aa1e381785aad84fc24a9`
- `cell-lg_pair1__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_pair1__unfrozen-long-end100000.pt`
  - Bytes: 13692315; SHA-256: `15e8f3b14eb9b4b31fc45108a4fa669f2a16d4d8efe5049306961e27bff7adcc`
- `cell-lg_pair2__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_pair2__frozen-long-end100000.pt`
  - Bytes: 4634995; SHA-256: `a2d21d538af620bcbc8b59a99e5ca64d8dfb91c0238c28165822c0b786a480e1`
- `cell-lg_pair2__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_pair2__unfrozen-long-end100000.pt`
  - Bytes: 15963067; SHA-256: `6c968f792899a7e194938121b3bddc792a85d0a9aef57916ad428112a480c8cf`
- `cell-lg_pair6__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_pair6__frozen-long-end100000.pt`
  - Bytes: 13718003; SHA-256: `aa5df1f261ac6cede6604bc62ce3f04e08cb88c60ada03bc725caebc3f3e25c2`
- `cell-lg_pair6__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_pair6__unfrozen-long-end100000.pt`
  - Bytes: 25046075; SHA-256: `f273a89c01297f9eb13cbef125f5247fe90320f5104fa2320ccc4e6f0e1ab272`
- `cell-lg_self1__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_self1__frozen-long-end100000.pt`
  - Bytes: 1343953; SHA-256: `ff799d2eff057c3c26489f7494d11e86998a12079a46df48072f423919567030`
- `cell-lg_self1__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu0/cell-lg_self1__unfrozen-long-end100000.pt`
  - Bytes: 12671995; SHA-256: `81fb0d7e75189bc5257c7a044ce5e4fd6602564ab94e11d97b1534e51f50dcb6`
- `cell-tiny_coarse__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu1/cell-tiny_coarse__frozen-long-end100000.pt`
  - Bytes: 27436187; SHA-256: `deb14377f4ab96c2d9dd3d1e3137de63c09e2a6fe5b58429604416fc04b9e905`
- `cell-tiny_coarse__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu1/cell-tiny_coarse__unfrozen-long-end100000.pt`
  - Bytes: 32520279; SHA-256: `1e0c2b18cd49d9fdc285941b0624123d7d3bbb7e23784431f418e0bb200237fa`
- `cell-tiny_corr__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu1/cell-tiny_corr__frozen-long-end100000.pt`
  - Bytes: 2579961; SHA-256: `ee386f48f44b63c37a02be713b4bcab63db2399f39a7977a1d42c507629d4915`
- `cell-tiny_corr__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu1/cell-tiny_corr__unfrozen-long-end100000.pt`
  - Bytes: 7664415; SHA-256: `716f51b0c2e79b3987c73a377d0e5038dbac05238f3bcf8dc9546546d91274b7`
- `cell-tiny_full__frozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu1/cell-tiny_full__frozen-long-end100000.pt`
  - Bytes: 29123731; SHA-256: `9d5b96bc92c3ca12a9ff699cddab018c085340b57df29629a0204f3a2282d6c4`
- `cell-tiny_full__unfrozen-long-end100000.pt`
  - Path: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/g2l-v58-target100k-a3bc66ea93c9/matrix/gpu1/cell-tiny_full__unfrozen-long-end100000.pt`
  - Bytes: 34207823; SHA-256: `237794def28d377611c4937d0aaf5cfecacec4b4f4e9f0d14aaf480663648663`

## RoMa and XFeat weights

Names are those of files found; no claim that these are the only RoMa variants or that they were used in a specific run.

- `roma_outdoor.pth` (baseline recovery, verified by Ray job `cv-roma-path-64cc5466de6b`): `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hermes-cv-baseline-recovery-v1-20261030/checkpoints-v1/roma_outdoor.pth`
  - Bytes: 445647516; SHA-256: `c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba`

- `tiny_roma_v1_outdoor.pth`: `/home/VLLab_Rae/G2L/model_cache/tiny_roma/tiny_roma_v1_outdoor.pth`
  - Bytes: 11432107; SHA-256: `3e2ac3481f754243eb3f5c8ea0358667561f1ce139c3edd03d7d21927ffba30c`
- `xfeat-lighterglue.pt`: `/home/VLLab_Rae/G2L/third_party/accelerated_features/weights/xfeat-lighterglue.pt`
  - Bytes: 10820795; SHA-256: `766102df37f11189efe5b0811d1f47c72b22629b79bfabfcfff9d2a2f84654b8`
- `xfeat.pt`: `/home/VLLab_Rae/G2L/third_party/accelerated_features/weights/xfeat.pt`
  - Bytes: 6247949; SHA-256: `0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b`
- `romav2.0.1.pt`: `/mnt/shared/shared-storage/VLLab_Rae/G2L/model_cache/torch/hub/checkpoints/romav2.0.1.pt`
  - Bytes: 1095883548; SHA-256: `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7`

## MegaDepth-1500 evaluation dataset

- Images root: `/mnt/shared/shared-storage/VLLab_Rae/G2L/datasets/Mega1500/megadepth_test_1500`
- Image subtree: `/mnt/shared/shared-storage/VLLab_Rae/G2L/datasets/Mega1500/megadepth_test_1500/Undistorted_SfM`
- Pair metadata: `/home/VLLab_Rae/G2L/third_party/accelerated_features/assets/megadepth_1500.json`
  - SHA-256: `6aa01108aa26b1d5f5f1aad58a35514a173febd525f71cdab312ef72edbcca19`
- Metadata contains 1,500 pair entries; 806 image files counted under the image root. This is a pair count, not a count of 1,500 unique images. The metadata path is node-local; no claim of persistent cross-node availability. This inventory did not check each pair reference against images.

## Four-model Hybrid run final checkpoints

Run `hybrid-sweep-94f0c8da10d0-d`: journal records each model at 100,000 updates, cursor 190523, no active window. All listed files including data state were independently re-hashed against the journal.

- `casp_context`: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-sweep-94f0c8da10d0/hybrid-sweep-94f0c8da10d0-d/journal/models/casp_context-190523-1796904811710013925.pt`
  - Bytes: 38149809; SHA-256: `c51b99afe84489a49cad3bdd0e0fd8693a0a42f84545945d24abbba8fad2d727`
- `edm_context`: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-sweep-94f0c8da10d0/hybrid-sweep-94f0c8da10d0-d/journal/models/edm_context-190523-1796904811952767331.pt`
  - Bytes: 38661137; SHA-256: `8a12affe0dd43e3e28757fe3e4ee629f9bd954634c5eab287391cf27921d025c`
- `eloftr_context`: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-sweep-94f0c8da10d0/hybrid-sweep-94f0c8da10d0-d/journal/models/eloftr_context-190523-1796904812227695144.pt`
  - Bytes: 38789905; SHA-256: `c6faeaeebd8fd5ce181eac6345ef82ed2ed09cee2209e40eb154fa2b6ad76ffd`
- `hybrid_native`: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-sweep-94f0c8da10d0/hybrid-sweep-94f0c8da10d0-d/journal/models/hybrid_native-190523-1796904812409657889.pt`
  - Bytes: 38149809; SHA-256: `5c75b119cee4ba1d5a6930ce52fa51361d9c73e3122db8297f4c35a33552f2c7`

Data state: `/mnt/shared/shared-storage/VLLab_Rae/G2L_Ray_results/hybrid-sweep-94f0c8da10d0/hybrid-sweep-94f0c8da10d0-d/journal/data-state/data-data_stream-hybrid-f0e8da6d56c14c28a7194e0318315a21-end190523-cf45839c0073.pt`
- Bytes: 15081; SHA-256: `21907c1d4cedae327c78a0d770d9d962996a755e598bac61a23e2429e0b2c073`
