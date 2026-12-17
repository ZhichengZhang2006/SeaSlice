# SeaSlice 独立无参考验证 v1

使用 DUO 检测训练分区的 120 张真实图像，仅读 RGB，不读检测标注。DUO 测试分区、CH60、U45 和 EUVP 无配对测试集均不得用于候选选择。DUO 曾用于下游检测工作，这里只用作开发验证，不计入正式排名。

在任何模型评分之前，按脚本确定的 SHA-256 排序选图。与五个配对库所有划分的输入及参考图、三个无配对库的输入共 29,483 个文件交叉去重。仅用 256² RGB 散列和灰度 DCT 哈希做排除，不在这些图上计算候选性能。排除 RGB 相同或 63 位哈希汉明距离 ≤8 的图。所选图片间也执行同一检查，文件编号至少相隔 10。此规则无法证明没有同场景不同视角或相邻帧，每张图片等权，检查场景聚类后再解释不确定性。

固定 UIEB 的 best_audit.pt，禁止按无参考数据选轮次。单张 256²、CPU FP32、无 TTA，UIQM、UCIQE、Entropy 和 0/255 通道值占比均用量化 RGB，NIQE 和 URanker 用截断到 [0,1] 的浮点图。UIQM、UCIQE、URanker 越大越好，NIQE 越小越好。缺项、非有限值或哈希不一致均中止。原图仅作诊断，候选与同档 v16 比较。

将 [PyIQA 官方 URanker 权重](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/blob/main/URanker_ckpt-450eb36d.pth) 放在 outputs/external/，完整 SHA-256 在评分脚本中核验。DUO/DUO/images/train 与 UnderWaterDataset 使用共同父目录。先验证名单，再进行独立评分。不同运行目录用 --dest 区分。

```powershell
python scripts/freeze_nr_validation.py
python scripts/check_validation_only.py
python scripts/validate_nr.py raw outputs/evidence_suite/seed42/v16_p/uieb/best_audit.pt outputs/evidence_suite/seed42/v16_e/uieb/best_audit.pt outputs/evidence_suite/seed42/v15_turbo_spectral_ortho/uieb/best_audit.pt outputs/evidence_suite/seed42/v14_spectral_closedloop_ortho/uieb/best_audit.pt
```

新候选训练同时指定 --audit_val 和 --validation_only。仅用去重验证子集的 EMA PSNR 决定入选轮次，生成 VALIDATED.json。历史复核任务保留原流程。
