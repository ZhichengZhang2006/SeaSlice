# SeaSlice 版本记录

| 版本 | 范围 | 结果 | 复核依据 |
|---|---|---|---|
| [v0–v15](https://github.com/ZhichengZhang2006/SeaSlice/tree/ab2ffe719ddf6a0d26badc802544ca5ec31f0ffa) | 既有存档 | v14 为历史画质参照，v15 为速度参照 | [数据审计](refine-logs/audit_20261215/EXPERIMENT_AUDIT.md) |
| [v16.0.0](https://github.com/ZhichengZhang2006/SeaSlice/tree/v16.0.0) | P 和 E 各五域，seed 42 | [保留双版本](outputs/v16_suite/summary.md) | [10 份最佳权重 SHA-256](outputs/v16_suite/SHA256SUMS) |
| [v17.0.0-pilot.1](https://github.com/ZhichengZhang2006/SeaSlice/tree/v17.0.0-pilot.1) | E 半分辨率解码块替换，三个域 | [未通过扩训](outputs/v17_suite/decision.md) | [3 份最佳权重 SHA-256](outputs/v17_suite/SHA256SUMS) |

这两个标签是补建的历史版本。模型源码来自训练目录的快照。训练入口和模型注册以 v15 为基础恢复所需选项，保留实际运行参数、训练日志及按验证集选出的 EMA 权重。标签记录可加载的模型及结果，无法保证从头训练逐位复现。可恢复训练用的优化器状态和 TensorBoard 缓存保留在本地。

## 复核方式

在对应标签下使用 Python 及 PyTorch 2.7.0+cu128，数据目录为 D 盘 DataSet 下的 UnderWaterDataset。每个训练目录内的 args.json 为实际配置。下面的 PowerShell 命令从仓库根目录核对两版权重，适用于包含两个归档的研究分支。单独检出 v16 时只检查第一个清单。

```powershell
foreach ($manifest in 'outputs/v16_suite/SHA256SUMS','outputs/v17_suite/SHA256SUMS') {
    foreach ($line in Get-Content -LiteralPath $manifest) {
        $hash, $file = $line -split '  ',2
        if ((Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash -ne $hash) { throw $file }
    }
}
```

复核单组独立评测时使用新输出目录，避免覆盖归档。

```powershell
python scripts/eval.py --ckpt outputs/versions/v16_p/uieb/best.pt --paired uieb ufo lsui euvp_s euvp_d --unpaired u45 ch60 euvp_unpaired --eval_size 256 --lpips --niqe --out outputs/recheck/v16_p_uieb.json
```

[原始 v16 命令](outputs/v16_suite/plan.json) · [原始 v17 命令](outputs/v17_suite/plan.json) · [v17 预登记](refine-logs/V17_GATE.md) · [补证计划](refine-logs/SUBMISSION_EVIDENCE.md) · [新版本准入规则](RESEARCH_GOALS.md)

后续版本使用独立目录、提交和带注释的标签。实验版用预发布标签记录，正式版保留独立冻结版本。每次记录相对父版本的唯一关键变化、已知限制与是否扩训的理由，远端标签解析出的提交须与本地一致。
