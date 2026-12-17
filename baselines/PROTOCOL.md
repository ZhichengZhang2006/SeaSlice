# 外部方法复现记录

2026-12-18。固定作者仓库提交，原始来源见 [sources.json](sources.json)。以下为候选清单与可执行性记录。正式排名至少需要五个完成五域重建与三库无参考评测的外部方法。未完成的方法保留缺测，不能作为被 SeaSlice 击败的方法。

## 本机同预算复现

共同使用 RGB 图像空间损失、EMA 和去重验证选模。只用 UIEB 选出的权重做无参考评测。保留作者模型的 RGB 输入范围与主输出，辅助预测头可能缺少作者配方中的监督。表中梯度连接数量只针对单次 64² 合成输入下主输出均方值反传，不能等同于有效容量。所有数值均为 CPU FP32 实现检查，不能据此推断 GPU 可训练性和论文成绩。每项模型需另行检查作者训练配方及已有权重的可比性。

| 来源 | 参数 | 主输出反传有梯度的参数 | 处理 |
|---|---:|---:|---|
| [WWE-UIE](https://github.com/chingheng0808/WWE-UIE/tree/fd0697558203f9f849800cc13b804116bb3f921c) | 见现有复核记录 | 待同协议检查 | 使用原始宽度 32，宽度 16 只作内部对照 |
| [PhaseFormer](https://github.com/Mdraqibkhan/Phaseformer/tree/6e759dc782e514c985672c545205dea86a3d21b5) | 1,783,800 | 1,759,605 | 输入映射至 [−1,1]，取首个输出后恢复到 [0,1] 标度 |
| [SFGNet](https://github.com/ChenzhaoNju/SFGNet/tree/374c86f872a3310e7839396fd52771e433b7eb89) | 1,854,776 | 1,297,702 | 使用推理分支第二个输出，不注入真值梯度。移除梯度算子写死的 CUDA 设备。18 个固定参数 |
| [FDCE-Net](https://github.com/Alexande-rChan/FDCE-Net/tree/18eadd1d8ee864a94d00164d0b72c21ba6e13a53) | 21,734,598 | 20,833,414 | 取第三个输出。作者代码引用未定义的 MultiScaleColorEncoder，本地以同文件提供的 MultiScaleColorDecoder 作为别名。须独立标注兼容改动 |
| [CDF-UIE](https://github.com/hpzhan66/CDF-UIE/tree/2abfc02467908825c33ff072cda5fa15ca2fa097) | 28,520,370 | 15,901,554 | InteractNet 的原尺寸首输出。低分辨率分支有 12,610,944 个参数未收到主输出梯度，需单列作者配方复核 |
| [AquaClarity](https://github.com/CXH-Research/AquaClarity/tree/187b733dd519a718b63e2674892a265f0f8ef466) | 40,472,913 | 40,470,321 | 使用作者 Model，保留原始单张 RGB 输出 |

## 其他来源

- [SS-UIE](https://github.com/LintaoPeng/SS-UIE/tree/88b23a1247d2d92ee7cf8dcad8f3b5079b6a20df) 依赖 mamba_ssm 及选择性扫描算子，需要独立检查本机兼容性。
- [CCL-Net](https://github.com/lewis081/CCL-Net/tree/10793c67b44a1f04c12b38216c6afdabee992dc9) 包含前后两阶段。需要复核预训练和两阶段预算，不能直接用其单阶段充当完整方法。
- [Water-Net](https://github.com/Li-Chongyi/Water-Net_Code/tree/1dbd59af235de2ed3d034f605f587ab199305bd7) 使用 TensorFlow。需单独处理其输入预处理和运行环境。

## 复核命令

```powershell
python scripts/prepare_external.py
python scripts/check_external.py
python scripts/check_validation_only.py external_phaseformer external_sfg external_fdce external_cdf external_aqua
```

准备脚本只读取已固定的网络定义，并将换行统一为 CRLF 后核验 SHA-256。适配器不执行上游训练或测试脚本。上游源码、数据及权重不随本仓库分发。现有 WWE-UIE 的许可与来源见 [单独说明](wwe_official/SOURCE.md)。

五项新模型的训练入口为 external_phaseformer、external_sfg、external_fdce、external_cdf、external_aqua。训练时同时使用 --audit_val --validation_only，关闭训练结束自动测试。正式评测名单需在运行前完成可比性检查并锁定。
