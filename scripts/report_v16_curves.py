"""Export v16 TensorBoard scalar series to a standalone HTML report with native SVG."""
import math
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_v16 import EPOCHS, ROOT, MODELS, OUT, VERSIONS, load

NAMES = {'uieb':'UIEB', 'ufo':'UFO-120', 'lsui':'LSUI', 'euvp_s':'EUVP-S', 'euvp_d':'EUVP-D'}
METRICS = [('val/psnr','验证 PSNR · dB',3), ('val/ssim','验证 SSIM',4),
           ('val/phys_psnr','物理基础图 PSNR · dB',3), ('train/loss','训练损失',5)]
COLORS = ['#096c80','#c05125']
STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f6;color:#183544;font:15px/1.6 'Segoe UI','Microsoft YaHei',sans-serif}
main{max-width:1260px;margin:auto;padding:32px 4%}
h1{font-size:clamp(23px,3.2vw,34px);margin:0 0 5px;letter-spacing:-.02em}
h2{font-size:19px;margin:0}
p,small{color:#536b78;margin:4px 0 12px}
b{font-weight:650}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:16px;margin:18px 0}
article{background:white;padding:19px 20px 10px;border:1px solid #d9e4e8;border-radius:13px;min-width:0}
header,.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.row{margin:8px 0 2px;font-size:14px}
svg{display:block;width:100%;height:auto;font-variant-numeric:tabular-nums}
text{fill:#55717e;font-size:12px}
.hot:hover{fill:#0c6884;fill-opacity:.1}
input{position:absolute;opacity:0;width:1px}
label{display:inline-block;padding:6px 13px;cursor:pointer;border-radius:7px;color:#3c5766;margin:6px 2px 0 0;background:#e3ebef}
input:checked+label{background:#183f54;color:white}
input:focus-visible+label{outline:3px solid #54a3ca}
.view{display:none}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
td,th{text-align:right;padding:7px 0;border-bottom:1px solid #e6ecef}
td:first-child,th:first-child{text-align:left}
a{color:#096c80}
"""


def extract(model, ds):
    directory = ROOT / VERSIONS / model / ds
    events = EventAccumulator(str(directory/'tb'), size_guidance={'scalars':0}).Reload()
    best = load(directory/'DONE.json')['best_epoch']
    record = {}
    for key, _, _ in METRICS:
        rows = {v.step:v.value for v in events.Scalars(key)}
        expected = list(range(1,EPOCHS[ds]+1)) if key == 'train/loss' else [1,*range(5,EPOCHS[ds]+1,5)]
        if sorted(rows) != expected or not all(map(math.isfinite, rows.values())):
            raise ValueError(f'Invalid TensorBoard series in {directory}: {key}')
        record[key] = rows
    if max(record['val/psnr'].values()) - record['val/psnr'][best] > 1e-5:
        raise ValueError(f'Best epoch mismatch in {directory}')
    return best, record


def plot(series, ds, key, label, decimals):
    steps = sorted(series[0][1][key])
    values = [r[key][i] for _,r in series for i in steps]
    lo,hi = min(values),max(values)
    pad = max(1e-5,(hi-lo)*.075)
    lo,hi = lo-pad,hi+pad
    def x(i):
        return 56+438*(i-1)/(steps[-1]-1)
    def y(v):
        return 174-150*(v-lo)/(hi-lo)
    pieces = [f'<article><header><h2>{NAMES[ds]}</h2><small>{steps[-1]} 轮</small></header><div class="row">']
    for (best,r),color,name in zip(series,COLORS,'PE'):
        pieces.append(f'<b style="color:{color}">v16-{name}　{r[key][best]:.{decimals}f} @ {best}</b>')
    pieces += ['</div>',f'<svg viewBox="0 0 516 211" role="img" aria-label="{NAMES[ds]} {label}">']
    for j in range(5):
        v = lo + (hi-lo)*j/4
        pieces += [f'<path d="M56 {y(v):.1f}h438" stroke="#e0e9ed"/>',
                   f'<text x="48" y="{y(v)+4:.1f}" text-anchor="end">{v:.{2 if hi>1 else 3}f}</text>']
    for i in [1,*[steps[-1]*j//4 for j in range(1,5)]]:
        pieces.append(f'<text x="{x(i):.1f}" y="196" text-anchor="middle">{i}</text>')
    for (best,r),color,dash in zip(series,COLORS,('none','5 3')):
        coords = ' '.join(f'{x(i):.1f},{y(r[key][i]):.1f}' for i in steps)
        pieces += [f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.1" stroke-dasharray="{dash}"/>',
                   f'<circle cx="{x(best):.1f}" cy="{y(r[key][best]):.1f}" r="5" stroke="white" stroke-width="1.7" fill="{color}"/>']
    for j,i in enumerate(steps):
        a = (x(i)+x(steps[j-1]))/2 if j else 51
        b = (x(i)+x(steps[j+1]))/2 if j<len(steps)-1 else 499
        hint = ' · '.join(f'v16-{n} {r[key][i]:.{decimals}f}' for (_,r),n in zip(series,'PE'))
        pieces.append(f'<rect class="hot" x="{a:.2f}" y="18" width="{b-a:.2f}" height="163" fill="transparent"><title>第 {i} 轮 · {hint}</title></rect>')
    return ''.join(pieces)+'</svg></article>'


def main():
    runs = {ds:[extract(m,ds) for m in MODELS] for ds in EPOCHS}
    css = STYLE + ''.join(f'#m{i}:checked ~ .v{i}{{display:grid}}' for i in range(len(METRICS)))
    content = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
               '<meta name="viewport" content="width=device-width, initial-scale=1">',
               f'<title>SeaSlice v16 · 训练曲线</title><style>{css}</style><main>',
               '<h1>SeaSlice v16　训练曲线</h1>',
               '<p>10 组训练已完成　·　共 1,320 轮　·　RTX 5070 Laptop　·　Seed 42　·　<a href="summary.md">查看实验结论</a></p>',
               '<p>实线为性能版 P，虚线为效率版 E。横轴为训练轮次。圆点和图上方数值对应验证 PSNR 最高的轮次。悬停可读同轮的两版数值。</p>']
    for i,(_,label,_) in enumerate(METRICS):
        content.append(f'<input id="m{i}" type="radio" name="metric" {"checked" if not i else ""}><label for="m{i}">{label}</label>')
    for i,(key,label,decimals) in enumerate(METRICS):
        content.append(f'<section class="view v{i}">')
        content.extend(plot(s,ds,key,label,decimals) for ds,s in runs.items())
        content.append('<article><h2>最优权重的独立测试</h2><p>各自训练，关闭 TTA，PSNR 单位为 dB</p><table><tr><th>数据集</th><th>v16-P</th><th>v16-E</th><th>P − E</th></tr>')
        scores=load(ROOT/OUT/'results.json')
        for ds in [*runs,None]:
            p,e=[scores[m]['paired'][ds]['psnr'] if ds else scores[m]['average']['psnr'] for m in MODELS]
            content.append(f'<tr><td>{NAMES.get(ds,"等权平均")}</td><td>{p:.3f}</td><td>{e:.3f}</td><td>{p-e:+.3f}</td></tr>')
        content.append('</table></article></section>')
    content.append('<p>数据来自本地 TensorBoard。损失每轮记录，验证在第 1 轮及之后每 5 轮记录。各图采用独立纵轴，原始数值未经平滑。</p></main></html>')
    (ROOT/OUT/'curves.html').write_text('\n'.join(content), encoding='utf-8')


if __name__=='__main__':
    main()
