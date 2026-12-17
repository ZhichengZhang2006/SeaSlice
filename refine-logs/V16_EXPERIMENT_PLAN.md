# SeaSlice v16 本地训练与测试

2026-12-16 06:23:22 更新。24 项任务均已完成。[实验结论与训练后测速](../outputs/v16_suite/summary.md) · [独立评测明细](../outputs/v16_suite/results.md) · [验证集阶段指标](../outputs/v16_suite/validation_stages.json)。

2026-12-15 · 本机 RTX 5070 Laptop GPU 0 · PyTorch 2.7.0+cu128 · D:\Anaconda\envs\mmcv\python.exe

## 实验目的

用原有五个数据集评估两种模型配置的整体画质和计算开销。性能版 P 对照 v14，效率版 E 对照 v15，两版同时报告其他对照结果。五个数据集等权，按 PSNR、SSIM、LPIPS 分别汇总，并列出逐数据集结果、MSE、无参考画质、校准前后变化和光学可控性指标。一个数据集上的得失不单独决定架构取舍。

## 训练与评测

两版各自从头训练五个模型。顺序为 P 全套后 E 全套，单卡串行执行。所有数据来自 `D:\DataSet\UnderWaterDataset`，保留原始划分，不覆盖 v15 及更早的训练和评测记录。

| 数据集 | 训练 / 验证 / 测试 | 每版 epoch | 对应目录 |
|---|---|---:|---|
| UIEB | 712 / 89 / 89 | 120 | uieb |
| UFO-120 | 1200 / 300 / 120 | 180 | ufo |
| LSUI | 3423 / 428 / 428 | 160 | lsui |
| EUVP-S | 1748 / 218 / 219 | 120 | euvp_s |
| EUVP-D | 4440 / 555 / 555 | 80 | euvp_d |

训练、增强和损失沿用 v15。输入 256×256，batch 8，验证 batch 16，BF16，AdamW，初始目标学习率 0.0015，预热 5 轮，权重衰减 0.0003，DropPath 0.08，seed 42，VGG19 感知损失。首轮及每 5 轮验证，按验证 PSNR 选择 EMA `best.pt`，每 5 轮写入 `checkpoint.pt`。重启后从最近一次已保存的训练状态继续，原训练器不保存完整随机数状态。

每个模型训练结束后，原训练脚本先用本域测试集计算 PSNR、SSIM 和 MSE。每版五次训练均完成后另外执行以下任务。

1. 用 UIEB 权重分别在不开启校准和开启 Stage-1 TTA 时评测五个配对域与 U45、CH60、EUVP 三个无参考域。
2. 对其余四个本域最优权重进行独立评测，LSUI 另测迁移至 EUVP-S。配对域 256 FP32，含 LPIPS，无参考域原分辨率，含 NIQE。主表使用无校准本域结果。
3. 用 UIEB 权重测量 20 张图像、每张 5 个扰动的 ORL、PTR_sub、PTR_raw。固定残差路径对 PTR_sub 的影响需与 ORL 分开解释。
4. 汇总五域表现并列出 v14 和 v15。效率数据取自[同机合成输入测量](v16_design/profile.json)。WWE-UIE 为库内参考表，区分 27 项画质与 3 项效率，外部时间没有在本机复测。

原数据集划分存在部分重复，见[先前复核](audit_20261215/EXPERIMENT_AUDIT.md)。本轮保持相同协议，结果只反映既有划分和单种子表现。

## 运行与查看

PowerShell 7 从项目根目录启动，已有队列时只连接进度窗口。关闭观察窗口不会主动停止训练。后台任务运行时临时请求 Windows 避免空闲睡眠，退出时释放请求，屏幕可以正常熄灭。

```powershell
pwsh -NoProfile -File .\outputs\launch_v16_all5.ps1
```

[队列状态](../outputs/v16_suite/live.json) · [完整参数](../outputs/v16_suite/plan.json) · [队列日志与汇总目录](../outputs/v16_suite/) · [模型代码](../seaslice/v16.py)

每版的日志、TensorBoard、模型权重和独立评测写入 `outputs/versions/v16_p` 或 `outputs/versions/v16_e`。队列每版完成后更新 `outputs/v16_suite/results.md` 与 `results.json`，各版的完成标志为 `SUITE_DONE.flag`。最终以队列状态 `finished` 和全部评测文件检查为准。

首个 UIEB 批次的环境核验使用现有 mmcv 环境与真实图像，验证了两版 batch 8 的 BF16 前向、VGG19 损失、反向和读取保存的权重。两版参数分别为 281746、200834。LPIPS、NIQE 依赖均正常。2026-12-15 15:31:22 启动本地队列，PID 46060，可见 PowerShell 7 的 PID 为 92996。第一个第 5 轮断点和最优权重均已在 CPU 上严格重载。
