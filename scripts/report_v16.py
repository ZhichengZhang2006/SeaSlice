"""Collect archived v14/v15 and completed v16 results without changing historical scores."""
import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_v16 import ROOT, EPOCHS, MODELS, OUT, VERSIONS, tasks, complete, write
from scripts.score_vs_wwe import _extract_standard_metrics, build_scorecard

HISTORY = {'v14': 'v14_spectral_closedloop_ortho', 'v15': 'v15_turbo_spectral_ortho'}
FIELDS = ['psnr', 'ssim', 'lpips', 'mse']
UNPAIRED = ['u45', 'ch60', 'euvp_unpaired']


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def aggregate(base):
    evaluations = {ds: load(base / f'eval_{ds}.json') for ds in EPOCHS}
    own = {ds: ev['paired'][ds] for ds, ev in evaluations.items()}
    avg = {f: round(mean(row[f] for row in own.values()), 6) for f in FIELDS}
    ui = evaluations['uieb']
    tta = load(base / 'eval_uieb_tta.json')
    transfer = {d:ui['paired'][d] for d in EPOCHS if d != 'uieb'}
    transfer_avg = {f:round(mean(r[f] for r in transfer.values()),6) for f in FIELDS}
    psnr_delta = {d: round(tta['paired'][d]['psnr'] - ui['paired'][d]['psnr'], 4) for d in EPOCHS}
    niqe_delta = {d: round(tta['unpaired'][d]['niqe'] - ui['unpaired'][d]['niqe'], 4) for d in UNPAIRED}
    return dict(average=avg, paired=own, unpaired=ui['unpaired'],
                uieb_transfer=transfer, transfer_average=transfer_avg,
                lsui_to_euvp_s=evaluations['lsui']['paired']['euvp_s'],
                ui_tta_delta_psnr=psnr_delta, ui_tta_delta_niqe=niqe_delta)


def score(model, profile):
    base = VERSIONS/model
    speed = {'params':profile['size'][model]['params'],
             'macs_256_G':profile['size'][model]['gflops_est']/2,
             'resolutions':{'fp32':{'256x256':{'ms':profile['256_fp32'][model]['median_ms']}}}}
    if any(load(base/d/'DONE.json')['params'] != speed['params'] for d in EPOCHS):
        raise ValueError('Architecture profile does not match trained model')
    metrics = _extract_standard_metrics(*(load(base / f'eval_{d}.json') for d in
                                        ['uieb','lsui','ufo','euvp_s','euvp_d']), speed)
    path = base/'scorecard_vs_wwe.json'
    result = build_scorecard(model, 'EMA best.pt by validation PSNR per dataset, no TTA',
                             metrics, str(path))
    result['speed_source'] = 'refine-logs/v16_design/profile.json, synthetic input, not a remeasurement of WWE'
    result['quality_wins'] = sum(test[-1]=='WIN' for test in result['checks'] if test[0]!='EFF')
    write(path, result)
    return {k:result[k] for k in ['wins','total','quality_wins']}


def render(all_results):
    lines = ['# SeaSlice v16 实验结果', '',
             '每个版本分别在五个数据集上训练，按验证集 PSNR 选择 EMA best.pt。主表使用 256 × 256、FP32、无 TTA 的独立测试。五套数据集等权。', '',
             '| 版本 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MSE ↓ | 参数量 | 256 FP32 ms | 1080p AMP ms |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, row in all_results.items():
        avg = row['average']
        lines.append(f"| {key} | {avg['psnr']:.4f} | {avg['ssim']:.5f} | {avg['lpips']:.5f} | "
                     f"{avg['mse']:.2f} | {row['params']:,} | {row['ms256']:.2f} | {row['ms1080']:.2f} |")
    lines += ['', '速度沿用 [同机随机输入前向测量](../../refine-logs/v16_design/profile.json)，不包含 TTA、图像读写或显示。'
              '历史和当前版本采用原数据划分，已知存在部分跨划分重复。结果用于同协议比较，仅包含单个训练种子。']
    lines += ['', '## 固定权重的跨数据集测试', '',
              '每个版本固定 UIEB 权重，关闭 TTA，直接测试另外四个配对数据集。平均值只含这四个数据集，等权计算。'
              '末列单独列出 LSUI 权重迁移到 EUVP-S 的结果。各单项及平均 PSNR 单位为 dB。', '',
              '| 版本 | UFO | LSUI | EUVP-S | EUVP-D | 平均 PSNR ↑ | 平均 SSIM ↑ | 平均 LPIPS ↓ | LSUI → EUVP-S |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,row in all_results.items():
        avg = row['transfer_average']
        items = ' | '.join(f"{r['psnr']:.4f}" for r in row['uieb_transfer'].values())
        lines.append(f"| {key} | {items} | {avg['psnr']:.4f} | {avg['ssim']:.5f} | "
                     f"{avg['lpips']:.5f} | {row['lsui_to_euvp_s']['psnr']:.4f} |")
    for key, row in all_results.items():
        if 'scorecard' not in row:
            continue
        sc = row['scorecard']
        lines += ['', f'## {key}', '', '| 数据集 | 图像数 | 最优轮次 | PSNR | 相对 v14 | 相对 v15 | SSIM | LPIPS | MSE |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for ds, r in row['paired'].items():
            p = r['psnr']
            diff = [p-all_results[v]['paired'][ds]['psnr'] for v in HISTORY]
            lines.append(f"| {ds} | {r['n']} | {row['epochs'][ds]} | {p:.4f} | {diff[0]:+.4f} | {diff[1]:+.4f} | "
                         f"{r['ssim']:.4f} | {r['lpips']:.4f} | {r['mse']:.3f} |")
        lines += ['', f"五次训练及训练末尾测试合计 {row['train_min']:.1f} 分钟。与仓库 WWE-UIE 参考表比较，"
                  f"画质胜项 {sc['quality_wins']}/27，计入三项效率后 {sc['wins']}/30。不同硬件的时间仅供参考。",
                  '', 'UIEB 权重在原始分辨率无参考图像上的结果如下。', '',
                  '| 数据集 | 图像数 | UIQM | UCIQE | Entropy | NIQE ↓ | TTA 后 NIQE 变化 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for ds,r in row['unpaired'].items():
            lines.append(f"| {ds} | {r['n']} | {r['uiqm']:.4f} | {r['uciqe']:.4f} | {r['entropy']:.4f} | "
                         f"{r['niqe']:.4f} | {row['ui_tta_delta_niqe'][ds]:+.4f} |")
        lines += ['', '同一 UIEB 权重开启 Stage-1 TTA 后的 PSNR 变化（dB）为 '+
                  '，'.join(f'{d} {v:+.4f}' for d,v in row['ui_tta_delta_psnr'].items())+'。',
                  '', 'UIEB 前 20 张、每张 5 个扰动的光学诊断均值为 '+
                  '，'.join(f'{k} {row["optics"][k]:.6g}' for k in ('orl_mean','ptr_sub_mean','ptr_raw_mean'))+
                  '。ORL 保存至小数点后六位。固定残差校准会让 PTR_sub 接近 1。']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    args = parser.parse_args()
    os.chdir(ROOT)
    raw = load(ROOT/'refine-logs/v16_design/profile.json')
    profile = {k:{name.lower().replace('-', '_'):v for name,v in rows.items()}
               for k,rows in (('size',raw['size']),('256_fp32',raw['256_fp32']['results']),
                              ('1080p_amp_fp16',raw['1080p_amp_fp16']['results']))}
    data = {k:aggregate(VERSIONS/v) for k,v in HISTORY.items()}
    for m in MODELS:
        if not all(complete(t) for t in tasks() if t[0]==m):
            if m==args.model:
                raise RuntimeError(f'Incomplete run for {m}')
            continue
        base = VERSIONS/m
        info = {d:load(base/d/'DONE.json') for d in EPOCHS}
        data[m] = aggregate(base)
        data[m].update(scorecard=score(m,profile), epochs={d:r['best_epoch'] for d,r in info.items()},
                       train_min=round(sum(r['total_min'] for r in info.values()),2),
                       optics=next(r for r in load(base/'controllability_audit.json')['results'] if r['model']==m))
    for name, row in data.items():
        row.update(params=profile['size'][name]['params'], ms256=profile['256_fp32'][name]['median_ms'],
                   ms1080=profile['1080p_amp_fp16'][name]['median_ms'])
    write(OUT/'results.json', data)
    (OUT/'results.md').write_text(render(data), encoding='utf-8')
    print('Saved', OUT/'results.md', data[args.model]['average'])


if __name__=='__main__':
    main()
