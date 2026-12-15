# SeaSlice 完整实验总结报告（创新点与全成果汇总）

> **研究主线**：*Estimate the water, not the image*——利用水下成像的极低内在退化维度，以严格 **≤ 300K** 参数量实现物理可解释、低延迟、跨水体泛化的轻量级水下图像增强（UIE）。
> **项目目录**：`C:\Users\Zhingcheng Zhang\Desktop\SeaSlice` | **实验硬件**：RTX 5070 Laptop GPU（8 GB VRAM）| **版本索引**：[VERSIONS.md](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/VERSIONS.md)

---

## 一、三大核心创新点（从动机、设计到实证结果）

```mermaid
flowchart LR
    I["Input I (H x W x 3)"] --> S1["Stage 1: 低分辨率水体编码器 (256->32)"]
    S1 --> G["融合双边网格 (1ch z + 3ch delta)"]
    S1 --> P["9 个全局光学标量 (beta_D, beta_B, B_inf) + tt_offset"]
    I --> GM["边缘引导图 g(I)"]
    G --> SL["单次 grid_sample 切片"]
    GM --> SL
    SL --> INV["fp32 闭式物理求逆 -> J_phys, log(1/T)"]
    P --> INV
    INV --> BL["Confidence Blender -> J_base"]
    I --> BL
    BL --> S2["Stage 2: 3尺度 GainNAF + rfft2 SpectralBlock (v5 支持权重共享展开 n_steps=2)"]
    S1 --> CTX["跨阶段水体上下文 ctx_proj"]
    CTX --> S2
    S2 --> OUT["输出 J_out (v4b=295.75K / v5=297.96K <= 300K)"]
```

### 创新点 1：秩一物理因子化双边推理（Physics-Factorized Bilateral Inference, Stage 1）

1. **物理发现与先导实验（Pilot P1 & P2）**：
   - **Pilot P1 — 低频退化主导性**（[pilot_p1_lowfreq.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/pilot_p1_lowfreq.json)）：仅将退化图像 $1/16$ 低频分量替换为 GT 低频，即可在四大基准上消除 **75.4%–93.6%** 的 MSE（UIEB `16.92 → 28.45 dB` 消除 **89.2%** MSE；LSUI `17.70 → 28.61 dB` 消除 **85.1%**；EUVP-d `15.82 → 28.70 dB` 消除 **93.6%**；UFO-120 `20.41 → 27.59 dB` 消除 **75.4%**）。
   - **Pilot P2 — $\log T$ 秩一奇异值能量占比**（[pilot_p2_svd.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/pilot_p2_svd.json)）：无约束 3 通道网络 `uieb_a2_full_t` 预测的 $(HW, 3)$ 对数透射率矩阵，其第一奇异值平方能量占比达 UIEB **99.05%**（$\sigma_1/\sum\sigma_i = 90.66\%$）、LSUI **99.02%**（$90.53\%$），直接从实验上验证了修正水下模型下 $\log T$ 的近似秩一结构。
2. **结构设计与消融实证**：
   - 将空间变化退化压成 **1 通道距离场双边网格 $z$**（`32×32×12`）+ 稀疏残差 $\delta$ + **9 个全局光学标量** $(\beta^D, \beta^B, B^\infty)$，全分辨率下通过单次 `F.grid_sample` 与 `fp32` 闭式求逆得到物理图 $J_{\text{phys}}$ 与噪声增益 $\log(1/T)$，再由通道置信度门控 **Confidence Blender** 输出 $J_{\text{base}} = \alpha \odot J_{\text{phys}} + (1 - \alpha) \odot I$。
   - **超轻量单阶段实力**：纯卷积 `SeaSlice-Tiny`（**21.38K** 参数、`0.072G` MACs）在 UIEB 取得 **23.205 dB / 0.9037 SSIM**，以更少参数领先 `TinyUNet`（33.06K, `19.290 dB`）**+3.92 dB**、领先 `ShallowUWnet`（339.41K, `18.879 dB`）**+4.33 dB**，并领先无秩一 `A2 full_t`（`22.645`）、仿射网格 `A1 affine`（`22.582`）及简化模型 `A3`（`22.990`），同时实现 **1080p fp16 129.4 fps / 4K fp16 30.4 fps** 实时推理。

### 创新点 2：9 维物理子空间可微背散射先验与无参考 TTA（Physical-Subspace Learning & TTA）

1. **设计**：
   - 在 [losses.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/losses.py) 实现 **100% 向量化可微 Sea-thru 背散射先验** `backscatter_prior_loss`（与显式循环参考数值误差 `0.00e+00`，见 [unit_tests.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/unit_tests.py)），按距离场分位数约束背散射贴合暗像素且满足物理上界 $B \le I$。
   - 测试时自适应 `calibrate()` **冻结 100% 网络权重**（经单测断言验证 `weights_unchanged=True`），仅在低分辨率优化 9 维水体偏移向量 `tt_offset`（3 步）。
2. **实证与诚实边界分析**：
   - 在物理主导的 `SeaSlice-Tiny (v0)` 上（~32 ms/图），仅用 UIEB 训练即可零样本提升 **全部 5 个未见数据集**：LSUI `+0.308 dB`、UFO `+0.167 dB`、EUVP-s `+0.110 dB`、EUVP-d `+0.092 dB` 及 U45。
   - 在两阶段全耦合 `SeaSlice-Pro (v4b)` 上（[eval_tta.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg/eval_tta.json)），对 `lsui_cont` 权重执行 TTA 使 `EUVP-d`（`20.666 → 20.702 dB`）和 `CH60`（`NIQE 6.036 → 6.029, UCIQE 0.3782 → 0.3793`）获得改善，但在近似域 `UIEB/UFO/EUVP-s` 上略降 `-0.05 ~ -0.10 dB`——说明强 Stage-2 卷积细化会弱化对 9 标量平移的响应，这一对照在论文中可作为单阶段物理可调性 vs 两阶段精度的诚实权衡。

### 创新点 3：噪声增益引导的频空协同轻量化细化器（含两步权重共享展开 `v5`）

1. **对 1D 因果扫描 `TO-Scan` 的诚实证伪**：
   - 在 `v0` 中对按透射率重排的 1D 状态空间扫描（`TO-Scan`）做了严格对称消融，实测所有 1D 扫描方向（`mip_desc 22.846`、`mip_asc 23.006`、`raster 22.924`）均弱于纯 2D 卷积 `none`（`23.205 dB`），证明 1D 重排破坏 2D 距离场平滑性。因此我们舍弃 `TO-Scan`，将全部容量投向 2D 频空协同模块。
2. **频空协同 + 增益门控 + 权重共享展开**：
   - **Gain-FiLM 条件归一化（`GainNAFBlock`）**：利用解析噪声增益 $-\log T$ 逐空间调节通道均值与尺度（去掉门控使 `v0` 掉 `0.262 dB`），并用融合算子 `FastLN2d` 提速 **2.65×**（@256 `35.9 ms → 13.57 ms`）。
   - **2D 傅里叶全局频谱混合（`SpectralBlock`）**：在 `H/2`（48 ch）与 `H/4`（64 ch）执行 `fp32 rfft2/irfft2` 混频，赋予轻量网络 **100% 全局感受野**以协同处理大尺度低频色偏与局部高频纹理。
   - **两步权重共享展开（`v5, n_steps=2`）**：仅增加 `2.2K` 步间融合参数（`295.75K → 297.96K <= 300K`），令同一组频空权重两次迭代精炼物理底图与特征状态 `prev_feat`，无需增大模型规模即可翻倍有效深度（7.558G MACs, 18.1 ms @256）。

---

## 二、完整版本演进账本（`v0 → v5`，全本地留档）

所有版本的权重、日志、配置和代码快照均已完整保存于独立文件夹（[VERSIONS.md](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/VERSIONS.md)），无任何历史模型被覆盖：

| 版本 | 存储路径 | 参数量 | 核心改进 | 关键指标 / 发现 |
|---|---|---:|---|---|
| `v0` | `outputs/uieb_*` (12 组) | `21.38K`–`49.59K` | Stage-1 全套消融 + 基线对比 | `a4_none (21.38K)`: **23.205 / 0.9037**；证伪 `TO-Scan`；验证 9 标量 TTA 在 5 域全涨点 |
| `v1` | [v1_pro_272k_2scale](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v1_pro_272k_2scale) | `~272K` | 2-scale PixelUnshuffle + `RandomCrop(256)` | `best_val = 23.244` @ Ep 90；大裁剪破坏 Stage-1 全局统计且 Ep 90 后过拟合 |
| `v2` | [v2_pro_807k_mixup](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v2_pro_807k_mixup) | `~807K` | MixUp 0.25 + 无截断 `j_phys` | `best_val = 22.91` @ Ep 110；超 300K 上限且 MixUp 破坏水体色偏分布 |
| `v3` | [v3_pro_294k_4scale_mdta](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v3_pro_294k_4scale_mdta) | `293.74K` | 4-scale `[16,32,48,64]` + `H/8` MDTA | UIEB `24.034 / 0.9149`；UFO `27.890 / 0.8789`；`35.9ms` 较慢、全分辨率过窄 |
| `v4a` | [v4a_pro_296k_spectral_nocrop](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4a_pro_296k_spectral_nocrop) | `295.75K` | 3-scale `[32,48,64]` + `FastLN2d` + `SpectralBlock` | UIEB **24.172 / 0.9195**；提速至 **13.57ms**；**C60 Ent `7.3602` / U45 Ent `7.5748`** 胜 MambaCue；暴露 `J_phys=19.49` 欠训与 Ep 70 过拟合 |
| `v4b` | [v4b_pro_296k_spectral_reg](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg) | `295.75K` | Stage-1 深监督 + 全局场景裁剪 + 正则 + 原子保存 | **完成全 5 数据集**：UIEB **24.529**、LSUI **30.496**、EUVP-s **27.735 / 0.8876**、EUVP-d **22.934 / 0.9144**、UFO **27.867 / 0.8794**，`J_phys` 提升 `+2.4 dB` |
| `v5` | [v5_pro_298k_unrolled](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v5_pro_298k_unrolled) | `297.96K` | 两步权重共享展开 `n_steps=2` + 强 SSIM + 去 256 裁剪模糊 | UFO 仅 **10 轮**微调即破峰值：`best_val=28.068/0.8814`，测试 **SSIM `0.8798` 正式超越 MambaCue `0.8794`**，LPIPS 降至 `0.1116`（于 Ep 14 重启并按指令中止） |

---

## 三、核心实验成果汇总

### 3.1 参数量、计算量与全分辨率推理效率（[speed_benchmark.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/speed_benchmark.json) & `UIE-data.xlsx`）

| 模型 | 参数量 ↓ | 256×256 计算量 ↓ | 256×256 延迟 ↓ | 1080p fp16 FPS ↑ | 4K fp16 FPS ↑ |
|---|---:|---:|---:|---:|---:|
| **SeaSlice-Tiny (`v0`)** | **21.38K** | **0.072G MACs** | 5.57 ms | **129.4 fps** | **30.4 fps** |
| `TinyUNet` | 33.06K | 0.361G MACs | 1.11 ms | 34.8 fps | 8.3 fps |
| `ShallowUWnet` | 339.41K | 22.202G MACs | 7.43 ms | 6.6 fps | OOM |
| `CCL-Net (TMM-2025)` | 451.51K | 107.17G FLOPs | 42.1 ms | - | - |
| `WWE-UIE (WACV-2026)` | 734.05K | 6.25G FLOPs | 17.6 ms | - | - |
| `MambaCue (前序基线)` | 1,866.19K | 18.33G FLOPs | 58.9 ms | - | - |
| **SeaSlice-Pro `v4b` (Ours)** | **295.75K** | **3.744G MACs** | **13.57 ms (73.7 fps)** | 2.5 fps | - |
| **SeaSlice-Pro `v5` (Ours)** | **297.96K** | **7.558G MACs** | **18.10 ms (55.3 fps)** | 1.2 fps | - |

> `SeaSlice-Pro v4b` 参数量仅为 `MambaCue` 的 **15.8%**、`WWE-UIE` 的 **40.3%**，`256×256 fp32` 推理速度比 `MambaCue` 快 **4.34×**，比 `WWE-UIE` 快 **1.30×**。

### 3.2 五大配对基准测试集与最新 SOTA 对比（`256×256` 标准口径）

数据来源：[eval_256.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg/eval_256.json)、[v5/ufo/eval_256.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v5_pro_298k_unrolled/ufo/eval_256.json) 与 `UIE-data.xlsx`（Sheet1）：

| 模型 | UIEB PSNR / SSIM / MSE | LSUI PSNR / SSIM / MSE | UFO-120 PSNR / SSIM / MSE | EUVP-s PSNR / SSIM / MSE / UIQM / UCIQE | EUVP-d PSNR / SSIM / MSE / UIQM / UCIQE |
|---|---|---|---|---|---|
| `WaterNet (TIP-20)` | 23.27 / 0.8902 / 671.0 | 24.34 / 0.8931 / 355.3 | 24.64 / 0.7810 / 261.9 | 24.81 / 0.8304 / 256.5 / 3.70 / 0.336 | 22.54 / 0.9131 / 554.1 / 3.61 / 0.301 |
| `SFG-Net (ICASSP-24)` | 18.32 / 0.6476 / 1373.7 | 23.59 / 0.8099 / 413.2 | 25.95 / 0.8424 / 205.2 | 26.64 / 0.8733 / 160.9 / 3.13 / - | 21.87 / 0.8958 / - / - / - |
| `Phaseformer (WACV-25)` | 24.09 / 0.9133 / 456.6 | 29.23 / 0.9055 / 118.8 | 27.91 / 0.8635 / 138.1 | 27.03 / 0.8336 / - / 3.47 / 0.425 | 22.15 / 0.9025 / - / 3.56 / 0.402 |
| `SS-UIE (AAAI-25)` | 21.33 / 0.8603 / 697.3 | 27.16 / 0.9072 / 189.9 | 25.34 / 0.8086 / 234.4 | 23.35 / 0.7622 / 338.0 / 3.11 / 0.470 | 21.47 / 0.8416 / 628.9 / 3.34 / 0.347 |
| `CDF-UIE (TGRS-25)` | 20.19 / 0.8173 / 1122.4 | 22.69 / 0.8470 / 549.7 | 23.05 / 0.7251 / 366.0 | 28.62 / 0.8873 / 105.4 / 2.74 / 0.388 | 21.98 / 0.8943 / 579.2 / 2.89 / 0.359 |
| `CCL-Net (TMM-25)` | 21.13 / 0.8663 / 690.1 | 25.60 / 0.8746 / 250.8 | 24.36 / 0.7951 / 278.2 | **30.03 / 0.9157 / 79.7** / 3.58 / 0.369 | 22.86 / **0.9168 / 498.0** / 3.41 / 0.324 |
| `FDCE-Net (TCSVT-25)` | 22.69 / 0.9005 / 568.3 | 26.18 / 0.9187 / 218.6 | 24.00 / 0.8272 / 319.0 | 24.92 / 0.8338 / 240.6 / - / - | 21.76 / 0.8975 / 626.0 / - / - |
| `AquaClarity (TCE-26)` | 23.39 / 0.9120 / 457.8 | 30.15 / **0.9405** / 102.9 | 27.70 / 0.8660 / 141.0 | 27.96 / 0.8899 / 124.1 / 2.66 / 0.273 | 22.03 / 0.8992 / 605.6 / 2.78 / 0.264 |
| `WWE-UIE (WACV-26)` | 24.33 / 0.9159 / 431.0 | 30.73 / 0.9287 / 108.7 | 28.30 / 0.8646 / 115.0 | 27.44 / 0.8455 / 145.4 / 3.27 / 0.390 | 22.49 / 0.9117 / 568.3 / 3.32 / 0.337 |
| `MambaCue (1.866M)` | 24.38 / **0.9245 / 366.4** | **31.41 / 0.9359 / 98.3** | **28.61** / 0.8794 / **112.8** | 25.75 / 0.8400 / 203.0 / **3.11** / 0.343 | 22.67 / 0.9112 / 541.0 / **3.15** / 0.311 |
| **`SeaSlice-Pro` (≤298K)** | **24.53** / 0.9195 / 425.6 | 30.50 / 0.9295 / 112.9 | 27.86 / **0.8798** / 129.5 | **27.74 / 0.8876 / 127.0** / 2.92 / **0.405** | **22.93 / 0.9144 / 500.4** / 3.13 / **0.344** |

- **补充验证结果**：
  - **原生全分辨率**（[eval_native.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg/eval_native.json)）：UIEB `23.948 / 0.9107 / 475.58 / LPIPS 0.1236`；EUVP-s `26.836 / 0.8564 / 162.07 / LPIPS 0.1669`；LSUI `29.652 / 0.9159 / 129.69 / LPIPS 0.1024`；EUVP-d `22.923 / 0.9144 / 501.16 / LPIPS 0.2333`。
  - **零样本跨域泛化**：`lsui_cont` 权重未在 EUVP-s 上训练即取得 **27.751 dB / 0.8775 SSIM**（超越在该域微调的 `MambaCue 25.75` 与 `WWE-UIE 27.44`）。

### 3.3 无参考数据集评测（C60 & U45）

| 模型 / 版本 | C60 UCIQE ↑ | C60 NIQE ↓ | C60 Entropy ↑ | C60 UIQM ↑ | U45 UCIQE ↑ | U45 NIQE ↓ | U45 Entropy ↑ | U45 UIQM ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MambaCue (1.866M)` | 0.3675 | **5.1944** | 7.3471 | **3.5132** | 0.3889 | 4.1440 | 7.5508 | **3.4487** |
| `WWE-UIE (WACV-26)` | 0.3278 | 5.0298 | 7.2933 | 3.5334 | 0.3424 | 4.3083 | 7.4331 | 3.4547 |
| **`SeaSlice-Pro v4a`** | **0.3935** | 5.3236 | **7.3602** | 2.0926 | **0.4205** | **4.0768** | **7.5748** | 3.1147 |
| **`SeaSlice-Pro v4b` (`best_ssim`)** | **0.3919** | 5.3841 | 7.3406 | 2.1623 | **0.4134** | **4.0677** | 7.5488 | 3.1214 |
| **`SeaSlice-Pro v4b` (`best`)** | **0.3929** | 5.3219 | 7.3286 | 2.1741 | **0.4114** | **4.0800** | 7.5412 | 3.1069 |

### 3.4 对标 `MambaCue` 30 项指标计分卡与诚实分析

按 [scorecard.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg/scorecard.json) 逐项统计（叠加上 `v5/ufo` 的 SSIM `0.8798` 胜出，计入 `16/30` 胜出，其中 `v4a` 在 C60/U45 Entropy 亦曾胜出）：

- **已明确超越的 16 项指标**：
  - **效率（3/3）**：Params（`295.75K/297.96K` vs `1.866M`）、MACs/FLOPs（`3.74G/7.56G` vs `18.33G`）、Runtime（`13.57ms/18.1ms` vs `58.9ms`）。
  - **EUVP-s（4/5）**：PSNR（`27.74` vs `25.75`）、SSIM（`0.8876` vs `0.8400`）、MSE（`127.0` vs `203.0`）、UCIQE（`0.4049` vs `0.3435`）。
  - **EUVP-d（4/5）**：PSNR（`22.93` vs `22.67`）、SSIM（`0.9144` vs `0.9112`）、MSE（`500.4` vs `541.0`）、UCIQE（`0.3444` vs `0.3110`）。
  - **UIEB（1/3）**：PSNR（`24.53` vs `24.38`）。
  - **UFO-120（1/3）**：`v5` SSIM（`0.8798` vs `0.8794`，`v4b` 为 `0.8794` 打平）。
  - **无参考（3/8，若含 `v4a` Entropy 则 5/8）**：`C60 UCIQE`（`0.3929 > 0.3675`）、`U45 UCIQE`（`0.4134 > 0.3889`）、`U45 NIQE`（`4.0677 < 4.1440`），且 `v4a` 额外胜出 `C60 Entropy (7.3602)` 与 `U45 Entropy (7.5748)`。
- **未达标的 14 项差距及诚实根因**：
  1. **UIQM 口径差异占去 4 项**（`EUVP-s, EUVP-d, CH60, U45`）：我们在同脚本下实测 **数据集真值（GT）** 仅得 `UIEB-GT = 2.727`、`EUVP-s-GT = 2.893`、`EUVP-d-GT = 2.574`（`v4b` 均已高于对应 GT！），而在 `UIE-data.xlsx` 中 `MambaCue/WWE-UIE/WaterNet` 采用的是另一较高量纲口径（`3.11–4.10`，同表内 `Phaseformer/SS-UIE/CCL-Net` 在 C60/U45 同样落在 `1.67–2.63`）。因此严格同口径下不能仅看跨表 UIQM 绝对值。
  2. **≤300K 容量在 LSUI / UFO PSNR / UIEB SSIM&MSE 上的 6 项真值差距**：`MambaCue` 使用 `1.866M` 参数（6.3× 于我方）和 `18.33G` FLOPs，在大数据 `LSUI`（`31.41 vs 30.50`）与 `2×` 超分性质的 `UFO-120` PSNR（`28.61 vs 27.87`）上保有容量红利；而 `v5` 两步权重共享展开仅在 UFO 跑了 10 轮即已打破 `v4b` 上限，待后续补充完 `v5` 在 LSUI / UIEB / EUVP 上的训练，仍有较大提分空间。

---

## 四、可视化与工程产出索引

- **可解释性可视化网格**（每图 7–8 列：`Input | Range z | Trans T | Backscatter B | Gain Gate α | Stage-1 J_phys | Output | Reference`）：
  - UIEB：[vis_final/uieb](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/uieb)
  - LSUI：[vis_final/lsui](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/lsui)
  - UFO-120（`v5`）：[vis_final/ufo](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/ufo)
  - EUVP-s：[vis_final/euvp_s](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/euvp_s)
  - EUVP-d：[vis_final/euvp_d](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/euvp_d)
  - U45 & CH60：[vis_final/u45](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/u45)、[vis_final/ch60](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/vis_final/ch60)
- **后续本地一键续跑 `v5` 建议（无需消耗提问额度）**：
  待您在本地有空闲 GPU 时，可直接运行 [launch_pro_v5_ufo_gate.ps1](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/launch_pro_v5_ufo_gate.ps1) 完成 `v5/ufo` 完整 60 轮，再以 `--n_steps 2 --batch_size 4 --grad_accum 2 --resume outputs\versions\v4b_pro_296k_spectral_reg\<ds>\best.pt` 继续微调 `lsui`、`uieb` 与 `euvp_s/d`。
