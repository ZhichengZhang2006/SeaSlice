# SeaSlice-v15 后续实验执行追踪表 (Experiment Tracker)

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R001 | M1 | v15 UIEB 主训练 | `v15_turbo_spectral_ortho` | UIEB (120ep) | PSNR, SSIM, MSE, LPIPS | MUST | DONE | `best@45`: `24.1757 / 0.9168 / 427.46 / LPIPS 0.1027` (`31.05m`) |
| R002 | M1 | v15 UFO-120 主训练 | `v15_turbo_spectral_ortho` | UFO (180ep) | PSNR, SSIM, MSE, LPIPS | MUST | DONE | `best@155`: `27.4663 / 0.8745 / 142.55 / LPIPS 0.1233` (`72.49m`) |
| R003 | M1 | v15 LSUI 主训练 | `v15_turbo_spectral_ortho` | LSUI (160ep) | PSNR, SSIM, MSE, LPIPS | MUST | DONE | `best@145`: `29.5535 / 0.9259 / 130.56 / LPIPS 0.0885` (`164.55m`) |
| R004 | M1 | v15 EUVP-S 主训练 | `v15_turbo_spectral_ortho` | EUVP-S (120ep) | PSNR, SSIM, UIQM, UCIQE | MUST | DONE | `best@105`: `27.3930 / 0.8819 / 136.46 / LPIPS 0.1273` (`62.93m`) |
| R005 | M1 | v15 EUVP-D 主训练 | `v15_turbo_spectral_ortho` | EUVP-D (80ep) | PSNR, SSIM, UIQM, UCIQE | MUST | DONE | `best@40`: `22.6724 / 0.9119 / 550.69 / LPIPS 0.2413` (`106.77m`) |
| R006 | M1 | 6 组统一评测 + Scorecard + Excel | `v15` (`best.pt` + TTA) | 5 Paired + 3 Unpaired | 30 项 vs WWE + Excel COM | MUST | DONE | `17/30 (56.7%)`, ex-UIQM `17/26 (65.4%)`; `ORL=0.0, PTR_sub=1.0`; 已导出 `v15.xlsx` |
| R007 | M3 | 消融 A1: 去正交投影 | `v15 (use_ortho=False)` | UIEB (120ep) | PSNR, SSIM, ORL, PTR_sub | MUST | TODO | 验证 Stage-2 劫持是否反弹（M1 完成后跑） |
| R008 | M3 | 消融 A2: 去闭环反馈 | `v15 (dp=0, dgrid=0)` | UIEB (120ep) | PSNR, SSIM, LPIPS | MUST | TODO | 验证闭环修正对 Stage-1 上限的突破 |
| R009 | M3 | 消融 A3: 去 6-DOF CCM | `v15 (ccm_off=None)` | UIEB (120ep) | PSNR, SSIM, U45 NIQE | MUST | TODO | 验证跨通道颜色矩阵校正贡献 |
| R010 | M3 | 消融 A4: 去频域 Spectral | `v15 (TurboBlock 替换)` | UIEB (120ep) | PSNR, SSIM, `fp32 ms` | MUST | TODO | 验证全球面频域去雾不可替代性 |
| R011 | M2 | 可控性与 9-scalar 物理扫频 | `v15` vs `v0–v14`, `A1` | UIEB 20 imgs + 扫频 | ORL, PTR_sub, PTR_raw, ΔRGB | MUST | TODO | `measure_controllability.py` + 参数扫频图（<15m） |
| R012 | M2 | Simplicity / 效率阶梯对比 | `v13b` vs `v14` vs `v15` | 256 / 1080p / 4K | Params, FLOPs, ms, VRAM, Win% | MUST | TODO | 零重训成本整合 Table 2 & Fig. 3 |
| R013 | M4 | 下游边缘与关键点统计 | `v15/uieb/best.pt` | U45, CH60, EUVP | Canny gain %, SIFT gain % | MUST | TODO | 严格遵循 `5×5 [50,150]` 与灰度 SIFT 协议 |
| R014 | M4 | 下游目标检测基准验证 | Raw vs `v15/uieb/best.pt` | DUO (320/80, @640) | YOLOv5s mAP@0.5 / 0.5:0.95 | MUST | TODO | 300ep bs=16 官方默认超参复现与对比 |
| R015 | M4 | DUO 掉点域迁移诊断 | `uieb+TTA` vs `v15/lsui` | DUO (320/80, @640) | YOLOv5s mAP@0.5, AP 分布 | MUST | TODO | 定位并解决此前 `v13b` 掉点原因 |
| R016 | M2 | 物理分解 + UIQM 失效分析 | `v15/uieb/best.pt` | 典型水下 + worst-5 | `(z,T,B,j_base,res_ortho)` + NIQE/LPIPS | MUST | TODO | 解释 `UIQM` 与保真度指标背离现象 |
| R017 | M5 | 多随机种子稳定性验证 | `v15` (`seed=123, 2026`) | UIEB (120ep × 2) | Mean ± Std PSNR / SSIM | NICE | TODO | M1–M4 完成后按需补充 (~62m) |
| R018 | M5 | `ortho_ridge` 免重训敏感性 | `v15` (`1e-4, 1e-6, 1e-8`) | UIEB eval @256 | ORL, PTR_sub, PSNR | NICE | TODO | 纯推理检验数值鲁棒性 (<2m) |
