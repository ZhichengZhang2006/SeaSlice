# SeaSlice 版本演进与三大核心创新点研究报告

> **核心研究主张**：*Estimate the water, not the image*（估计低维水体物理状态，而非回归高维图像像素）。
> **硬性工程约束**：模型总参数量严格限制在 **≤ 300K**（当前主干 `SeaSlice-Pro v4` 为 **295.75K**），在 **≥ 80%** 的评测指标上超越前序工作 `MambaCue`（`1.866M` 参数 / `18.33G` FLOPs / `58.9 ms/img`），并保持全历史模型分目录留档与主动防过拟合控制。

---

## 一、三大核心创新点（动机 → 机制设计 → 实证支撑）

```mermaid
flowchart LR
    I["Input I (H x W x 3)"] --> S1["Stage 1: 低分辨率水体编码器 (256->32)"]
    S1 --> G["融合双边网格 (1ch z + 3ch delta)"]
    S1 --> P["9 个全局水体标量 (beta_D, beta_B, B_inf) + tt_offset"]
    I --> GM["边缘感知引导图 g(I)"]
    G --> SL["单次 grid_sample 切片"]
    GM --> SL
    SL --> INV["fp32 闭式物理求逆 -> J_phys, log(1/T)"]
    P --> INV
    INV --> BL["Confidence Blender -> J_base"]
    I --> BL
    BL --> S2["Stage 2: 3尺度 GainNAF + rfft2 SpectralBlock (H, H/2, H/4)"]
    S1 --> CTX["跨阶段水体上下文 ctx_proj"]
    CTX --> S2
    S2 --> OUT["输出 J_out = J_base + Res (295.75K <= 300K)"]
```

### 创新点 1：秩一物理因子化双边推理（Physics-Factorized Bilateral Inference, Stage 1）

1. **动机与先导实验证据**
   - 现有 CNN / Transformer / Mamba 网络（如 `Ucolor`、`PUGAN`、`MambaCue`）在全分辨率上直接回归 $3HW$ 像素或 $6HW$ 透射率/背散射图，容量与水下退化的真实内在自由度严重失配。
   - **先导实验 P1 — 低频退化主导性**（[pilot_p1_lowfreq.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/pilot_p1_lowfreq.json)）：仅将退化图像的 $1/16$ 低频分量替换为 GT 低频，即可在 4 大数据集上直接消除 **75.4%–93.6%** 的 MSE：
     - UIEB（89 张）：PSNR `16.92 → 28.45 dB`（消除 **89.2%** MSE）
     - LSUI（428 张）：PSNR `17.70 → 28.61 dB`（消除 **85.1%** MSE）
     - EUVP-d（555 张）：PSNR `15.82 → 28.70 dB`（消除 **93.6%** MSE）
     - UFO-120（120 张）：PSNR `20.41 → 27.59 dB`（消除 **75.4%** MSE）
   - **先导实验 P2 — $\log T$ 秩一奇异值能量占比**（[pilot_p2_svd.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/pilot_p2_svd.json)）：对无约束 3 通道网络 `uieb_a2_full_t` 预测的 $(HW, 3)$ 对数透射率矩阵做 SVD，第一奇异值平方能量占比达：
     - UIEB-test（89 张）：$\sigma_1^2 / \sum \sigma_i^2 =$ **99.05%**（$\sigma_1 / \sum \sigma_i = 90.66\%$）
     - LSUI-test（428 张）：$\sigma_1^2 / \sum \sigma_i^2 =$ **99.02%**（$\sigma_1 / \sum \sigma_i = 90.53\%$）
2. **机制设计**
   - 基于修正水下成像模型，将空间变化退化压成 **1 通道距离场双边网格 $z$**（`32×32×12`）与稀疏残差 $\delta$（吸收人工光源等非均匀失配），外加 **9 个全局光学标量** $(\beta^D_{r,g,b}, \beta^B_{r,g,b}, B^\infty_{r,g,b})$。
   - 使用边缘引导图 $g(I)$ 通过单次 `F.grid_sample` 切片至全分辨率，并在 `fp32` 下闭式求逆得到 $J_{\text{phys}} = \mathrm{clamp}((I - B)/T, 0, 1)$ 与解析噪声增益 $\log(1/T)$。
   - **Physics Confidence Blender**：引入通道置信度混合门控 $\alpha \in (0, 1)$，令 $J_{\text{base}} = \alpha \odot J_{\text{phys}} + (1 - \alpha) \odot I$，防止低透射率死黑/过曝区直接破坏 Stage 2 输入。
3. **消融实证**
   - 在 **21.38K** 参数量下（`v0` 纯卷积 `uieb_a4_none`），UIEB 测试集达到 **23.205 dB / 0.9037 SSIM**，大幅超越无物理约束仿射网格 `A1 affine`（`22.582 dB`）、无秩一共享 `A2 full_t`（`22.645 dB`）、简化模型 `A3 simplified`（`22.990 dB`），以及同/更大参数纯图像基线 `TinyUNet`（33.06K, `19.290 dB`, **+3.92 dB**）与 `ShallowUWnet`（339.41K, `18.879 dB`, **+4.33 dB**）。

---

### 创新点 2：9 维物理子空间学习与无参考测试时自适应（9-Scalar Physical-Subspace Learning & TTA）

1. **动机**
   - 水下跨域退化的核心差异是**水体光学参数切换**（Jerlov 水型变化），而非场景物体结构变化。传统 TTA 更新 BN 统计量或卷积权重易发生特征漂移，且边缘计算开销高。
2. **机制设计**
   - 构造 **100% 向量化可微 Sea-thru 背散射先验损失** `backscatter_prior_loss`（与显式循环参考实现误差为 `0.00e+00`，见 [unit_tests.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/unit_tests.py)），按距离场分位数统计各深度段最暗像素并约束物理上界 $B \le I$，联合重退化一致性与稀疏 $\delta$ 约束。
   - **9 标量测试时校准（`calibrate()`）**：推理未知水域时，**冻结 100% 网络权重**，仅在低分辨率（`256×256`）对 `tt_offset`（9 个标量偏移量）执行 3 步无参考自适应更新（耗时约 `~32 ms/图`，[losses.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/losses.py)）。
3. **实证结果**
   - `unit_tests.py` 验证权重完全冻结（`weights_unchanged=True`）且偏移有效收敛。
   - 在 `SeaSlice-Tiny (uieb_a4_none)` 上仅训练 UIEB 后，零样本迁移到 **全部 5 个未见测试集** 均取得稳定正向提升：LSUI `+0.308 dB`（`21.361 → 21.669`）、UFO `+0.167 dB`、EUVP-s `+0.110 dB`、EUVP-d `+0.092 dB`，以及 U45 无参考指标同步改善。

---

### 创新点 3：噪声增益引导的频空协同轻量化细化器（Gain-Guided Spectral-Spatial Refiner, Stage 2）

1. **动机与对 1D Mamba 扫描（`TO-Scan`）的诚实证伪**
   - 物理逆解 $J=(I-B)/T$ 会将传感器噪声按解析已知倍数 $1/T$ 放大；同时残余大尺度色偏位于傅里叶低频域，细节纹理位于局部空间域。
   - 我们在 `v0` 中对“基于透射率排序的 1D 因果扫描 `TO-Scan`”做了严格对称消融，结果诚实表明 1D 序列扫描会破坏 2D 距离场空间平滑性，**所有扫描方向均弱于纯 2D 卷积**（`mip_desc 22.846`、`mip_asc 23.006`、`raster 22.924` vs `none 23.205 dB`）。因此我们果断舍弃 1D 扫描，将全部参数预算聚焦于 2D 频空协同细化。
2. **机制设计**
   - **Gain-FiLM 条件调制（`GainNAFBlock`）**：将解析噪声对数增益 $-\log T$ 通过零初始化 `1×1` 卷积注入 `NAFBlock` 归一化层，实现“近景保锐度、远景高增益区自适应去噪”；同时采用融合内核 `FastLN2d` 替代手写通道归一化以消除算子碎片延迟。
   - **傅里叶全局频谱混合（`SpectralBlock`）**：在 `H/2`（48 通道）与 `H/4` 瓶颈（64 通道）嵌入 `fp32` 2D `rfft2/irfft2` 频域混频块，以极低参数量获得 **100% 全局感受野**；并通过 `ctx_proj` 将 Stage-1 水体全局特征跨阶段注入瓶颈层。
   - 严格消融已验证增益门控（`a5_no_gate` 下降至 `22.943`）与残差结构（`a5_no_res` 下降至 `22.902`）的必要性。
3. **效率实证**
   - `SeaSlice-Pro v4` 总参数 **295,749（295.75K）**，仅为 `MambaCue`（`1.866M`）的 **15.8%**、`WWE-UIE`（`734K`–`1.713M`）的 **40.3%**；`MACs@256 = 3.744G`（为 MambaCue `18.33G` 的 **20.4%**）；`256×256 fp32` 推理仅需 **13.57 ms（73.7 fps）**，比 MambaCue（`58.9 ms`）快 **4.34×**，比 WWE-UIE（`17.6 ms`）快 **1.30×**（详见 [speed_benchmark.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/speed_benchmark.json)）。

---

## 二、完整版本演进与本地目录管理（`v0 → v4b`）

所有历史版本的训练日志、配置、权重及代码快照均已完整保留于本地独立目录（索引见 [VERSIONS.md](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/VERSIONS.md)）：

```mermaid
flowchart LR
    V0["v0: Tiny/Base 消融 (21.38K-49.59K)"] --> V1["v1: 2-Scale Refiner (~272K)"]
    V1 --> V2["v2: MixUp 扩参 (~807K, 废弃)"]
    V1 --> V3["v3: 4-Scale MDTA (293.74K)"]
    V3 --> V4A["v4a: 3-Scale Spectral-Spatial (295.75K)"]
    V4A --> V4B["v4b: Stage-1深监督 + 场景裁剪正则 (295.75K, 训练中)"]
```

### 2.1 各版本总览对比表

| 版本 | 本地存储目录 | 参数量 | 核心结构与训练配方 | 已验证核心指标（UIEB 优先） | 暴露问题与改进动因 |
|---|---|---:|---|---|---|
| **`v0`** | `outputs/uieb_*` (12 组) | `21.38K`–`49.59K` | Stage-1 双边网格全套消融 + 轻量化基线对照 | `a4_none (21.38K)`: **23.205 / 0.9037**；`base (49.59K)`: `23.149 / 0.8985`；`TinyUNet`: `19.290`；`ShallowUWnet`: `18.879` | 证明 Stage 1 远超同体量图像网络且 `TO-Scan` 无效，但纯单阶段细化天花板约 `23.2 dB` |
| **`v1`** | [v1_pro_272k_2scale](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v1_pro_272k_2scale) | `~272K` | 2-Scale PixelUnshuffle Refiner + 512px 上 50% `RandomCrop(256)` | `best_val = 23.244` @ Ep 90（`SSIM 0.9062`，测试约 `23.67 / 0.9092`） | 大比例局部裁剪破坏 Stage-1 全局水体统计，缺全分辨率细化分支，Ep 90 后过拟合 |
| **`v2`** | [v2_pro_807k_mixup](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v2_pro_807k_mixup) | `~807K` | 扩宽通道 + `MixUp 0.25` + `DropPath 0.1` + 未截断 `j_phys` | `best_val = 22.91` @ Ep 110（`SSIM 0.8985`） | 超出 ≤300K 红线；MixUp 破坏真实水体色偏分布；无截断求逆导致 MSE 尖峰 |
| **`v3`** | [v3_pro_294k_4scale_mdta](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v3_pro_294k_4scale_mdta) | `293.74K` | 严控 ≤300K；`fp32` 截断求逆 + Blender + 4 尺度 `[16,32,48,64]` + `H/8` MDTA + VGG19 | UIEB `24.034 / 0.9149 / MSE 433.34`；UFO `27.890 / 0.8789 / MSE 129.22` | `H/8` 占用约 110K 参数而全分辨率仅 16 通道；`35.9ms` 较慢；`bs=12` 触 7.56GB 引发 WDDM 降速 |
| **`v4a`** | [v4a_pro_296k_spectral_nocrop](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4a_pro_296k_spectral_nocrop) | `295.75K` | 3 尺度 `[32,48,64]` + `FastLN2d` + 2D `SpectralBlock`；修复 UFO 重采样与 UIQM；`bs=8` | UIEB **24.172 / 0.9195 / MSE 425.30**（超 Phaseformer & WWE-UIE SSIM/MSE）；**U45 3/4、C60 2/4 胜 MambaCue**；推理提速至 **13.57ms** | `w_phys=0.08` 导致 `J_phys` 仅 `19.49 dB`；固定 `256` D4 增强导致 712 张图 Ep 70 后过拟合 |
| **`v4b`** | [v4b_pro_296k_spectral_reg](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg) *(运行中)* | `295.75K` | **Stage-1 深监督**（`0.30*j_phys + 0.15*j_base`）+ `0.45*rmse` + `288→256` 全局保真裁剪 `(0.80–1.0)` + D4 + 强正则 + 早停/`best_ssim`/自动快照 | UIEB `v4b` 进行中（Ep 10 验证 `21.525 / 0.8815`，高于 `v4a` 同轮次 `21.35 / 0.8804`） | 目标压制高 MSE 离群图并消除 Ep 70 过拟合，随后扩展至全 5 个数据集 |

---

### 2.2 `v0` 全套 UIEB 消融基线实测明细

| 运行目录 (`outputs/...`) | 参数量 | Best Val PSNR (@Ep) | Test PSNR ↑ | Test SSIM ↑ | 结论作用 |
|---|---:|---:|---:|---:|---|
| `uieb_a4_none`（纯卷积主干） | **21.38K** | 23.087 @150 | **23.205** | **0.9037** | **最小且最强单阶段结构**，确立纯 2D 架构 |
| `uieb_seaslice_base`（加宽版） | 49.59K | 22.883 @110 | 23.149 | 0.8985 | 验证单纯扩宽 Stage 1 边际收益有限，需 Stage 2 细化 |
| `uieb_a4_mip_asc` | 24.55K | 22.677 @70 | 23.006 | 0.8980 | 因果扫描浑浊→清晰略好于清晰→浑浊，但仍弱于纯卷积 |
| `uieb_a3_simplified` | 24.45K | 22.708 @80 | 22.990 | 0.9006 | 简化退化模型 $\beta_D = \beta_B$ 损失 `0.215 dB` |
| `uieb_a5_no_gate` | 24.54K | 22.469 @70 | 22.943 | 0.8980 | 去掉噪声增益门控损失 `0.262 dB` |
| `uieb_a4_raster` | 24.55K | 22.679 @110 | 22.924 | 0.9003 | 光栅扫描消融对照 |
| `uieb_a5_no_res` | 24.55K | 22.498 @70 | 22.902 | 0.8979 | 去掉残差细化损失 `0.303 dB` |
| `uieb_seaslice_tiny` (`mip_desc`) | 24.55K | 22.733 @140 | 22.846 | 0.8997 | `TO-Scan` 完整证伪 |
| `uieb_a2_full_t`（无秩一约束） | 23.72K | 22.224 @140 | 22.645 | 0.9029 | 损失 `0.560 dB`，印证硬秩一参数化必要性 |
| `uieb_a1_affine`（纯仿射网格） | 25.31K | 22.077 @140 | 22.582 | 0.9036 | 损失 `0.623 dB`，印证物理参数化优于任意仿射 |
| `uieb_b1_tiny_unet` | 33.06K | 19.323 @100 | 19.290 | 0.8669 | 同体量图像回归 U-Net 比 `SeaSlice-Tiny` 低 **3.92 dB** |
| `uieb_b2_shallow_uwnet` | 339.41K | 19.050 @170 | 18.879 | 0.8483 | 15× 参数轻量化 UIE 基线反而低 **4.33 dB** |

---

### 2.3 `v3 → v4a → v4b` 关键工程与算法迭代解析

1. **从 `v3` 到 `v4a` 的三大重构**：
   - **重分配参数预算到全分辨率与频域**：将 Stage 2 从 4 尺度 `[16,32,48,64]` 收敛为 3 尺度 `[32,48,64]`，全分辨率通道加倍（`16 → 32`），以 `rfft2/irfft2` `SpectralBlock` 替代高开销 `H/8` `GainMDTABlock`。推理延时从 `35.9 ms` 骤降至 **`13.57 ms`**（提速 **2.65×**），UIEB 测试提升至 **`24.172 / 0.9195 / MSE 425.30`**，并在 U45 无参考评测中取得 `UCIQE=0.4205, NIQE=4.0768, Entropy=7.5748`（3 项指标超越 MambaCue）。
   - **消除 `bs=12` WDDM 显存分页**：将 `batch_size` 调为 `8`（训练峰值 ~`5.9 GB / 8151 MiB`），彻底避免系统内存分页导致的性能断崖。
   - **修复数据与指标实现细节**：修正 `UFO-120`（输入 `240×320`、GT `480×640`）先降采样再升采样的双重失真，并按 Panetta 2016 / FUnIE-GAN 口径校准 `UIQM`。

2. **`v4a` 诊断暴露的根因与 `v4b` 的针对性解决**：
   - **根因 A（Stage-1 饥饿）**：`v4a` 将 `w_phys` 降至 `0.08`，实测 UIEB-test 上 `J_phys = 19.485 dB`、`J_base = 18.542 dB`，Stage 1 未能提供干净的先验底图，导致 `MSE 1512–2938` 的 6 张高色偏离群图拉高平均 MSE 至 `425.3`。
     - **`v4b` 修复**：在 [losses.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/losses.py) 启用阶段深监督（`0.30 * Charb(j_phys, gt) + 0.15 * Charb(j_base, gt)`）并提高离群惩罚（`0.45 * rmse_loss + 0.35 * ssim_loss`）。
   - **根因 B（Ep 70 过拟合）**：`v4a` 仅使用固定 `256×256` 的 8 种 D4 离散变换，在仅有 712 张训练图的 UIEB 上，`train_l1` 从 Ep 70 的 `0.0485` 过拟合至 Ep 160 的 `0.0223`，验证集 `val_PSNR` 反而从 `23.647` 回落至 `23.28`。
     - **`v4b` 修复**：在 [data.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/seaslice/data.py) 对高清训练集先缓存 `288×288`，再按 `60%` 概率做 `scale=(0.80, 1.0)` 全局场景保留裁剪（保留水体全局统计，同时打破逐像素死记），配合 `drop_path=0.10, weight_decay=5e-4`；并在 [train.py](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/scripts/train.py) 中增加 `--patience` 早停、`best_ssim.pt`、Stage-1 `val_phys_psnr` 追踪与自动 `code_snapshot/` 归档（已保存至 [v4b code_snapshot](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/versions/v4b_pro_296k_spectral_reg/code_snapshot)）。

---

## 三、下一步执行路线（进行中）

1. 当前正在运行 `v4b` UIEB 从零训练（[status.json](file:///C:/Users/Zhingcheng%20Zhang/Desktop/SeaSlice/outputs/pro_uieb/status.json) 已跑至 **Ep 11/140**，Ep 10 验证 `21.525 / 0.8815`），完成后将直接归档至 `outputs/versions/v4b_pro_296k_spectral_reg/uieb`。
2. 随后将在 `v4b` 独立目录下依次完成 **UFO-120、EUVP-s、LSUI、EUVP-d** 训练，并汇总跨 5 个配对数据集 + C60/U45 无参考集 + `MambaCue` 30 项全指标计分卡与可视化对比网格。
