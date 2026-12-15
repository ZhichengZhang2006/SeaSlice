# SeaSlice-v15 (`SeaSliceTurboSpectralOrtho`) 论文后续实验设计方案

**核心问题 (Problem)**: 两阶段物理引导水下图像增强（UIE）中存在“容量–可控性–推理效率”三难困境（Capacity–Controllability–Efficiency Trilemma）：无约束两阶段 refiner（`v4b–v10`）存在严重的 Stage-2 光学劫持（`ORL = 0.79–0.92`, `PTR_sub = 0.53–0.76`）；单纯加入切空间正交投影（`v11`）虽将可控性拉回理想值（`PTR_sub = 1.0000`），却因弱 Stage-1 导致 `UIEB` 上限受限于 `22.67 dB`；`v14` 虽追平 SOTA 胜率（`19/30` vs `WWE-UIE (WACV-2026)`），却因 `FastLN2d` permute、双次 `slice_grid` 与循环式正交投影使 `@256 fp32` 延迟升至 `27.32 ms`（慢于 `WWE-UIE` 的 `17.583 ms`）。  
**方法论核心命题 (Method Thesis)**: `SeaSlice-v15`（`SeaSliceTurboSpectralOrtho`）通过“低算子调度 `PhysicsFrontEndTurbo` + 单次瓶颈闭环光学/6-DOF CCM 反馈 + 低分派 6-op `TurboBlock` 与 `4× FastSpectralBlock` 混合频域 U-Refiner + 向量化 `fp32` 光学切空间正交投影 `FastOrthoPhysProjector`”，在不扩大参数量与计算量的前提下同时实现实时轻量第一（`287,474` 参数、`4.353G` FLOPs、`14.04 ms @256 fp32`、`122.7 ms @1080p fp16`、`4583.3 MB @4K fp16` 非 OOM）、零光学劫持可控性（`ORL ≈ 0`, `PTR_sub = 1.0000`）与强对比竞争力。  
**日期 (Date)**: `2026-12-15`

---

## Claim Map（核心论文主张映射表）

> 本实验规划刻意控制在 `MAX_PRIMARY_CLAIMS = 2`，每条实验都必须直接改变审稿人对下列核心主张或反主张（Anti-claim）的判断。

| Claim | 为什么重要 (Why It Matters) | 最小充分证据 (Minimum Convincing Evidence) | 关联实验块 (Linked Blocks) |
|---|---|---|---|
| **C1（核心机理主张）**：瓶颈闭环光学 + 6-DOF CCM 反馈配合精确光学切空间正交投影，能彻底消除 Stage-2 光学劫持并突破表征瓶颈，同时支持零卷积 9-scalar `Stage-1 TTA` 控制 | 若不证明零劫持与表征增强可兼得，审稿人会质疑两阶段模型只是普通 U-Net 在覆盖物理公式，且物理分支可被完全删去 | 1) `ORL < 1e-4`、`PTR_sub ∈ [0.999, 1.001]`、`PTR_raw > 0.94`，明显优于 `v4b–v10`；<br>2) 去闭环/去 CCM/去正交消融均出现明确退化或劫持反弹；<br>3) `Stage-1 TTA` 在未见域产生稳定正向 PSNR/NIQE 增益且光学参数扫频呈现物理单调性 | Block 2, Block 3, Block 5 |
| **C2（工程效率–精度帕累托主张）**：单次双边网格切片 + 6-op `TurboBlock` + 频域 `FastSpectralBlock` + 向量化正交投影能在真实 eager GPU 延迟、参数量、FLOPs 与 4K 显存上形成对 SOTA 轻量基线的帕累托支配 | 论文定位为面向水下机器人（ROV/AUV）的实时轻量模型，若只有 FLOPs 少而实测延迟慢（如 `v14` 的 `27.32 ms`），轻量化优势将无法成立 | 1) `287,474` 参数、`4.353G` FLOPs、`14.04 ms @256 fp32` 全面优于 `WWE-UIE`（`734,051` 参数、`6.2507G` FLOPs、`17.583 ms`）；<br>2) `4K fp16` 显存 `4583.3 MB` 不 OOM；<br>3) 在严格单数据集 `best.pt` 协议下全数据集对比保持高胜率且无明显精度倒退 | Block 1, Block 2 (Simplicity Check), Block 4 |

**必须排除的竞争性解释 (Anti-claims to rule out)**:
1. *“性能提升只是参数/算力堆砌”* → 由 `v15`（`287.5K`, `4.353G`）对比 `WWE-UIE`（`734.1K`, `6.251G`）与更重 `v4b/v14` 排除。
2. *“正交投影与闭环物理层是装饰品，直接让 U-Refiner 学端到端就行”* → 由 Block 2 的 `A1 (w/o Ortho)` 与 `A2 (w/o Closed-Loop)` 及 Block 3 审计对比排除。
3. *“提速是以大幅牺牲有参考画质换来的”* → 由 `v15` 对比 `v13b` 和 `v14` 验证（`UIEB` 已测 `24.175 / 0.9168` 高于 `v13b` 的 `23.933 / 0.9140`）。
4. *“纯图像增强反而伤害水下目标检测等下游视觉任务”* → 由 Block 4 中 `Canny/SIFT` 与 `DUO YOLOv5s` 归因消融诊断澄清与解决。
5. **非前沿大模型声明 (Non-frontier explicit note)**: 本研究刻意不引入 LLM / VLM / Diffusion / RL 等重量级先验，因为水下嵌入式边缘端需 `< 15 ms` 单帧推理与 `4K` 可用显存；因此跳过“Frontier necessity check”，将预算集中于效率前沿与物理可控性隔离验证。

---

## Paper Storyline（论文叙事骨架）

- **Main paper must prove（正文必须坐实）**:
  1. 严格单数据集 `best.pt` 条件下，5 个有参考 + 3 个无参考基准的定量表现与 3 维度效率前沿对比（Main Table 1 & Table 2，vs `WWE-UIE` 及 8 个已发表基线）。
  2. 四个关键设计决策的严格消融 + `v13b → v14 → v15` 简洁性与效率演进（Table 3 & Fig. 3）。
  3. Stage-2 光学劫持审计（`ORL`, `PTR_sub`, `PTR_raw` across `v0–v15`）、零卷积 `Stage-1 TTA` 跨域迁移与物理分解可视化（Table 4 & Fig. 4）。
  4. 下游视觉任务验证：`U45 / CH60 / EUVP` Canny + SIFT 特征恢复与 `DUO` YOLOv5s 目标检测（Table 5 & Fig. 5，含针对此前 `v13b` 在 `DUO` 掉点问题的域偏移诊断与修复验证）。
- **Appendix can support（附录补充材料）**:
  - 3 随机种子稳健性（`UIEB`, `seeds = 42, 123, 2026`）、推理时 `ortho_ridge` 免重训敏感性扫描、多分辨率（`256 → 720p → 1080p → 4K`）吞吐与显存曲线、以及最差 5 张图像的 `UIQM` vs `PSNR/LPIPS` 失效分析案例。
- **Experiments intentionally cut（明确裁剪掉以节省算力与周额度的实验）**:
  - 不在全部 5 个数据集上重跑 4 个消融变体 × 3 个种子（16+ 次长训毫无边际收益，只在主干数据集 `UIEB` 跑全消融 + 仅把最核心的 `w/o Ortho` 与 `w/o Closed-Loop` 扩展到 `LSUI` 验证泛化）。
  - 不训练大扩散/Transformer 重型模型作为非对称基线，也不修改 `seaslice/metrics.py` 或樱桃挑选 `best_ssim.pt`。

---

## Experiment Blocks（核心实验模块详规）

### Block 1: 五有参考 + 三无参考主基准与效率帕累托前沿 (`Main Anchor Result`)
- **Claim tested**: C2（兼支撑 C1）
- **Why this block exists**: 建立 `v15` 在精度与实时轻量化双维度的主表对比证据，并与 `v14`、`v13b` 构成清晰消融级联。
- **Dataset / split / task**:
  - 有参考（严格单数据集训练 + `best.pt` 测试）：`UIEB (120ep)`, `UFO-120 (180ep)`, `LSUI (160ep)`, `EUVP-S (120ep)`, `EUVP-D (80ep)`，评测分辨率 `@256 fp32`（`scripts/eval.py`）。
  - 无参考（用 `UIEB best.pt` 迁移）：`U45 (45)`, `CH60 (60)`, `EUVP_unpaired (330)`。
- **Compared systems**: `SeaSlice-v15` vs `WWE-UIE (WACV-2026)`、`SeaSlice-v14`、`SeaSlice-v13b` 以及 `score_vs_wwe.py` 内置 8 个已发表轻量基线。
- **Metrics**: 主指标：`PSNR`, `SSIM`, `MSE`, `LPIPS`, `Params`, `FLOPs@256`, `Latency@256 fp32`, `1080p/4K fp16 VRAM`；无参考指标：`NIQE`, `UCIQE`, `UIQM`, `Entropy`。
- **Setup details**: 沿用 `outputs/launch_v15_all5.ps1`（`bs=8, val_bs=16, lr=1.5e-3, warmup=5, amp_dtype=bf16, drop_path=0.08, weight_decay=3e-4, val_every=5, seed=42`）。
- **Success criterion**: `v15` 在 3 项效率指标上全面保持 #1（`<17.583 ms`, `<6.25G`, `<300K` + 4K 非 OOM），且在 `score_vs_wwe.py --mode v15` 上超越 `v13b`（`15/30`）并逼近或追平 `v14`（`19/30`）。
- **Failure interpretation**: 若 `v15` 在某大数据集（如 `LSUI`）显著低于 `v14`（`>0.4 dB`），则 Block 2 需检验是 `intro` 去掉 opponent 特征还是单次 `slice_grid` 带来的容量损失。
- **Table / figure target**: Main Paper Table 1（定量对比）、Table 2（效率前沿）& Fig. 2（Params-Latency-PSNR 气泡图）。
- **Priority**: **MUST-RUN** *(正在运行中：`UIEB` 已完成，`UFO` 已续训至 Ep 70/180)*

### Block 2: 关键模块剥离消融与简洁性验证 (`Novelty Isolation & Simplicity Check`)
- **Claim tested**: C1 & C2（并排除 Anti-claim 1, 2, 3）
- **Why this block exists**: 将 `v15` 内部的四个创新模块逐一隔离，证明每项机制都贡献了不可替代的收益；同时通过对比 `v14` 与 `v13b` 证明没有过度设计。
- **Dataset / split / task**: 主消融在 `UIEB (120ep)` 运行；其中最核心的 `A1` 与 `A2` 视需要追加在 `LSUI (160ep)` 验证大数据集稳定性。
- **Compared systems**:
  - `Full SeaSlice-v15`（基准）
  - `A1 (w/o Ortho)`: `use_ortho=False`（去掉 `FastOrthoPhysProjector`，验证正交投影对可控性与抗过拟合的贡献）
  - `A2 (w/o Closed-Loop)`: 冻结 bottleneck 的 `dp=0, dgrid=0`（只用一次开环 Stage-1，验证闭环物理修正的必要增量）
  - `A3 (w/o 6-DOF CCM)`: 置零 `ccm_off=None`（验证跨通道 6 自由度颜色校正矩阵对消除水下红绿偏色的价值）
  - `A4 (w/o FastSpectralBlock)`: 将 4 个 `FastSpectralBlock` 替换为等价参数量的普通 `TurboBlock`（验证全局傅里叶频域混合而非纯粹局部 CNN 的作用）
  - *Simplicity Check（零额外训练成本）*: 直接对照 `v13b`（无频域无 CCM）、`v14`（双次切片 + `GainNAFBlock`）与 `v15`（单次切片 + `TurboBlock` + 向量化正交）。
- **Metrics**: `UIEB test PSNR / SSIM / LPIPS`, `U45 NIQE`, `ORL`, `PTR_sub`, `PTR_raw`, `fp32 @256 ms`。
- **Setup details**: 与 `launch_v15_all5.ps1` 完全同超参（`seed=42`, `120ep`, `bf16` train / `fp32` val & eval），通过最小化配置标志控制（建议给 `scripts/train.py` 与 `SeaSliceTurboSpectralOrtho` 加轻量消融参数开关，不改动默认推理图结构）。
- **Success criterion**: `A1` 去掉正交后 `ORL` 从 `<1e-4` 暴涨至 `>0.5` 且 `PTR_sub` 崩溃；`A2/A3/A4` 在 `UIEB` 上相比 `Full v15` 出现可观测退化（或无参考色偏恶化），且频域分支带来的延迟代价极低。
- **Failure interpretation**: 若某模块（例如 `A3 CCM` 或 `A4 Spectral`）去掉后 `UIEB/LSUI/U45` 均无退化且更快，论文应简化掉该模块，兑现“拒绝冗余复杂度”的原则。
- **Table / figure target**: Main Paper Table 3（消融矩阵）& Fig. 3（效率-精度演化阶梯图）。
- **Priority**: **MUST-RUN**

### Block 3: Stage-2 光学劫持审计、物理扫频与零卷积快速 TTA 泛化 (`Mechanism & Controllability Verification`)
- **Claim tested**: C1（直接证伪 Stage-2 只是在忽略 Stage-1 物理模型）
- **Why this block exists**: 这是区分 `SeaSlice` 与其他双阶段黑盒去雾网络的根本理论亮点，必须以量化因果指标与物理连续性证明闭环。
- **Dataset / split / task**:
  - 可控性审计：20 张 `UIEB` 测试图 `@256`（`scripts/measure_controllability.py`）；
  - 跨域零样本 + 快速 TTA：以 `v15/uieb/best.pt` 在 `LSUI, UFO, EUVP-s, EUVP-d`（4 个未见有参考域）及 `U45, CH60, EUVP_unpaired`（3 个无参考域）对比 `no-TTA` 与 `fast Stage-1 TTA`（已包含在 `launch_v15_all5.ps1` 的 `eval_uieb.json` 与 `eval_uieb_tta.json` 中）；
  - 9-scalar 光学参数单调扫频：固定网络权重，微调 `tt_offset` 中的衰减系数 `Δβ_D` 与后向散射 `ΔB^∞`，观察输出色彩与去雾强度的物理一致性（只需推理，耗时 `< 2 分钟`）。
- **Compared systems**: `tiny_v0`, `pro_v4b`, `v6–v10`, `v11`, `v12`, `v13b`, `v14`, `v15`（及 Block 2 的 `A1 w/o Ortho`）。
- **Metrics**: `ORL ↓`, `PTR_sub (理想 1.0)`, `PTR_raw`, TTA 前后 `ΔPSNR / ΔNIQE`。
- **Success criterion**: `v15` 保持 `ORL < 1e-4`、`PTR_sub ∈ [0.999, 1.001]`、`PTR_raw >= 0.94`，且在至少 3/4 未见有参考域和全部无参考域呈现稳定一致的 `Stage-1 TTA` 控制能力。
- **Failure interpretation**: 若 `v15` 的 `PTR_raw` 显著偏离（如 `<0.80`），说明正交投影尺度或 `alpha` 门控存在非线性干扰，需结合诊断检查。
- **Table / figure target**: Main Paper Table 4（跨代可控性审计表）& Fig. 4（物理扫频响应 + `ΔPSNR` TTA 条形图）。
- **Priority**: **MUST-RUN**

### Block 4: 下游视觉任务验证与 `DUO` 目标检测掉点深度归因 (`Downstream Utility & Domain-Shift Diagnosis`)
- **Claim tested**: C1 & C2（消除 Anti-claim 4：增强后边缘/关键点更丰富，同时解决此前 `v13b` 在 `DUO` 上 `mAP50 = 0.6775 < Original 0.7520` 的异常问题）
- **Why this block exists**: 用户已设定好明确的论文下游实验协议（`DUO 320/80 YOLOv5s 300ep @640` + `U45/CH60/EUVP Canny 5x5 [50,150] & SIFT`）。此前 `v13b/uieb/best.pt` 虽然 `Canny +190.52%`、`SIFT +145.81%`，但 `DUO YOLOv5s` 反而掉点 `0.0745`；若直接把未诊断的掉点结果放进论文会被审稿人质疑“过度增强破坏检测器先验特征”。
- **Dataset / split / task**:
  1. **Edge & Keypoint (`eval_downstream.py`)**: `U45 (45)`, `CH60 (60)`, `EUVP_unpaired (330)` 上 Canny (`5×5 Gaussian, [50, 150]`) 边缘像素密度提升与灰度 SIFT 有效关键点数量统计（原生分辨率 + `256×256`）。
  2. **Object Detection (`DUO 320 train / 80 test, YOLOv5s 300ep, bs=16, 640×640, 4 classes: holothurian, echinus, scallop, starfish`) 诊断对比**:
     - `Original (Raw DUO)`（重测确认基准）
     - `v15 (uieb/best.pt)`（标准跨数据集权重）
     - `v15 (uieb/best.pt + Stage-1 TTA)`（检验用无参考统计量做零卷积自适应抑制过曝/假纹理后是否恢复甚至反超 `mAP50`）
     - `v15 (lsui/best.pt)`（检验更大水下多样性训练集能否解决 `UIEB` 对 `DUO` 的域偏色迁移）
- **Metrics**: `Canny edge pixel gain (%)`, `SIFT keypoints gain (%)`, `DUO mAP@0.5`, `mAP@0.5:0.95`, 各类别 AP。
- **Success criterion**: `v15` 维持 `Canny > +150%` 与 `SIFT > +110%` 增益；同时至少一种合理推理配置（`uieb`, `uieb+TTA`, 或 `lsui`）能将 `DUO mAP50` 提升至 `>= Original`（或通过定量频率/过曝光诊断清晰界定适用边界，不带未解释负结果上桌）。
- **Failure interpretation**: 若所有增强版本在 `DUO` 上依然略低于在清晰/带色偏原图上直接微调 300 epoch 的 YOLOv5s（因 CNN 检测器本身会在 300 epoch 微调中适应固定色偏），则在消融中进一步比对“零微调直接迁移检测（Pretrained detector without adaptation）”或“增强图高频过锐化抑制（残差权重 `0.5× res_ortho`）”，客观呈现物理去雾对未重训检测器与微调检测器的差异。
- **Table / figure target**: Main Paper Table 5 & Fig. 5（边缘/SIFT/DUO 检测框对比图）。
- **Priority**: **MUST-RUN**

### Block 5: 物理分解可视化、失败案例分析与附录稳健性测试 (`Qualitative Diagnosis & Appendix Robustness`)
- **Claim tested**: C1 & C2 的严谨性与边界坦诚度
- **Why this block exists**: 一区/二区审稿人常要求看到物理中间量是否真有物理解释（而非退化成常值图），以及对无参考指标（特别是 `UIQM` 在 `v13b–v15` 上普遍低于 `WWE-UIE`）做出科学归因。
- **Sub-experiments**:
  1. **MUST-RUN（主文/补充图，零训练成本）**:
     - 物理分量分解可视化：`img → (z, T, B, j_base, res_ortho, j_out)`（覆盖绿水/蓝水/极浑浊三类典型退化）。
     - **Failure Analysis（针对 `UIQM` 权衡的定量归因）**：抽取 `score_vs_wwe.py` 中 `v15` 与 `WWE-UIE` 对比的典型样本，对比人类感知/参考真值（`PSNR/SSIM/LPIPS/NIQE`）与 `UIQM`（偏爱高对比度与过饱和锐化伪影）的相关性，解释为何保真模型通常得到更自然图像而 `UIQM` 略低。
  2. **NICE-TO-HAVE（附录稳健性，预算允许时运行）**:
     - `UIEB` 3 随机种子（`seed = 42, 123, 2026`，仅新增 2 次 `UIEB 120ep` 训练，约 `62 分钟`），报告均值±标准差。
     - 推理时 `ortho_ridge` 敏感性（免重训测试 `{1e-4, 1e-6, 1e-8}` 对 `ORL/PTR/PSNR` 的影响，耗时 `< 1 分钟`）。
     - `benchmark_speed.py` 全分辨率曲线（`256`, `720p`, `1080p`, `4K` 的延迟与 VRAM 对比图）。
- **Priority**: 分组标注——物理分解图与 Failure Analysis 为 **MUST-RUN**；3 种子与 `ridge` 扫描为 **NICE-TO-HAVE**。

---

## Run Order and Milestones（阶段顺序、停走门槛与预算规划）

> 硬件约束：单卡 `NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)`，以下耗时均为基于 `UIEB 31.05 min (120ep)` 与 `UFO Ep 70` 实测速度的工程估算。

| Milestone | 核心目标 (Goal) | 包含任务 (Runs) | 停/走决策门槛 (Decision Gate) | 预计耗时 | 风险与缓解 |
|---|---|---|---|---|---|
| **M1** *(进行中)* | 完成 `v15` 5 数据集主流程、6 组统一评测、可控性审计与 Excel 导出 | `R001–R006` (`launch_v15_all5.ps1` + `export_v15_excel.py`) | **Stop/Go Gate**: 5 数据集全走完后检查 `score_vs_wwe.py --mode v15`；目标 `>= 17/30`（全面反超 `v13b 15/30` 并逼近 `v14 19/30`）且 `ORL < 1e-4` | **~6.5 小时**（已用 ~1.1h，余 ~6.5h） | 笔记本休眠或重启中断 → `--auto_resume` + 每 5 epoch 原子保存 `checkpoint.pt` |
| **M2** | 机制诊断与零成本审计（可控性表 + 物理分解/扫频 + 失效案例） | `R011–R012`, `R016`（纯推理分析脚本，零重训） | **Gate**: `PTR_sub ≈ 1.0`, `PTR_raw > 0.94` 且扫频随 `Δβ_D, ΔB^∞` 单调变化 | **< 0.3 小时** | 只需读取现有 checkpoint |
| **M3** | 核心组件消融（验证 C1 每个模块不可删减） | `R007–R010` (`A1 w/o Ortho`, `A2 w/o Closed-Loop`, `A3 w/o CCM`, `A4 w/o Spectral` on `UIEB`) | **Gate**: 若 `A1` 出现明显劫持且 `Full v15` 在精度/泛化上优于单模块残缺版本，即冻结模型结构；仅视情况选 Top-2 消融加测 `LSUI` | **~2.2 小时**（4 次 UIEB × ~32m；若加 2 次 LSUI 则 +4h） | 严禁修改 `v15` 正式代码，消融通过开关参数控制 |
| **M4** | 下游视觉验证与 `DUO` 掉点归因解决 | `R013–R015` (`Canny/SIFT` + `DUO 320/80 YOLOv5s` 多配置对比) | **Gate**: `Canny/SIFT` 保持翻倍以上收益；针对 `DUO` 找到清楚且可解释的提升/边界结论（`uieb+TTA` 或 `lsui` 对比） | **~2.5 小时**（YOLOv5s 300ep 80 张测试/320 张训练每组约 45m） | 复用已校验过的 `eval_downstream.py` |
| **M5** *(可选附录)* | 审稿稳健性加分项 | `R017–R018` (`UIEB` 补充 2 个 seed + `ortho_ridge` 免重训扫描) | 若 M1–M4 已满足目标期刊强度且时间/额度紧张，可先整理主论文再补 M5 | **~1.1 小时** | 控制总 GPU 小时数 `< 14h` |

---

## Compute and Data Budget（算力与数据预算总结）

- **总预计 GPU 时长**:
  - **MUST-RUN 合计**：约 **11.5 GPU-hours**（含当前剩余 ~6.5h `v15` 主线 + ~2.2h 消融 + ~0.3h 机制审计/分解 + ~2.5h 下游验证）。
  - **含 NICE-TO-HAVE 附录扩展**：约 **12.6–16.6 GPU-hours**。
- **数据准备需求**: `UIEB, LSUI, UFO-120, EUVP-S, EUVP-D, U45, CH60, EUVP_unpaired, DUO` 均已就绪并已验证无损坏。
- **人工评估需求**: 无需额外大规模人工评分，但需对 Block 5 挑选的 4–6 组典型水下退化图做定性视觉核验。
- **最大工程瓶颈**: 单卡 `8 GB` 笔记本长时间顺序训练时的电源管理（睡眠/重启），继续坚持**单次稀疏 `schedule` 定时检查 + 可见窗口 `--auto_resume`**，不高频轮询浪费会话额度。

---

## Risks and Mitigations（风险与预案）

- **风险 1**：`v15` 在 `LSUI / UFO / EUVP` 全跑完后若某一项有参考指标比 `v14` 略低。  
  **预案**：保持严格 `best.pt` 诚实报告，利用效率帕累托图（`14.04 ms vs 27.32 ms`、`1080p 2.33×`、`4K -990 MB`）作为核心差异化叙事，并用 Block 2 消融明确标注“速度-精度最优折中”。
- **风险 2**：`DUO` 300 epoch 微调中，YOLOv5s 自身特征提取器在增强图与原始图上对比时，原图可能因为过度锐化敏感而占优（类似 `v13b` 的 `0.6775 vs 0.7520`）。  
  **预案**：按 Block 4 同步比较 `v15/uieb`、`v15/uieb + Stage-1 TTA` 与 `v15/lsui`（以及轻量残差衰减对照），查明是域色偏还是高频残差过冲导致。
- **风险 3**：Windows 下 `.xlsx` 生成后直接提交可能因 `sharedStrings.xml` / MIME 问题被 Excel 报错。  
  **预案**：继续沿用经过验证的 `export_v14_excel.py` 模板制作 `export_v15_excel.py`，强制通过 `openpyxl` + Microsoft Excel COM (`CorruptLoad = 0`) 双重零错误检验。

---

## Final Checklist（最终自检清单）
- [x] Main paper tables are covered (Tables 1–5 & Figs 2–5 mapped cleanly)
- [x] Novelty is isolated (`A1–A4` isolate Ortho, Closed-Loop, 6-DOF CCM, FastSpectral)
- [x] Simplicity is defended (`v13b → v14 → v15` evolutionary cascade)
- [x] Frontier contribution is justified or explicitly not claimed (Explicitly justified non-LLM/non-Diffusion due to `<15 ms` real-time edge constraint)
- [x] Nice-to-have runs are separated from must-run runs (`M1–M4` vs `M5`)
