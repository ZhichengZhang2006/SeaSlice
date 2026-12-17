"""Fixed native test views and the largest LSUI error changes on the evaluation device."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_evidence import base, MAIN, DOMAINS, OUT, q
from scripts.report_v16 import HISTORY
from scripts.common import build_model
from seaslice.data import PairedDataset, PAIRED_SPLITS
from seaslice.metrics import calc_psnr, calc_ssim, calc_mse_u8, tensor_to_uint8

DEST=OUT/'figures'
LABELS={'v14':'v14','v15':'v15','wwe_local':'WWE-32','wwe_width16':'WWE-16',
        'v16_p':'P','v16_e':'E'}


def networks(domain,archive):
    for key in LABELS:
        if archive and key.startswith('wwe'):
            continue
        model=HISTORY.get(key,key)
        path=base(model,42,archive=archive)/domain/('best.pt' if archive else 'best_audit.pt')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['args']['model']==model and ck['args']['dataset']==domain
        net=build_model(model)
        net.load_state_dict(ck['ema'])
        yield key,net.cuda().eval()


@torch.inference_mode()
def render(domain,indices,archive=False):
    data=PairedDataset(*PAIRED_SPLITS[domain]['test'],train=False,cache_in_ram=False,
                       eval_size=256 if archive else 0)
    nets=dict(networks(domain,archive))
    rows=[]
    for i in indices:
        x,gt,name=data[i]
        h,w=x.shape[-2:]
        assert gt.shape==x.shape
        target=tensor_to_uint8(gt)
        row=dict(dataset=domain,index=i,name=name,height=h,width=w,metrics={})
        panels=[tensor_to_uint8(x)]
        # All networks see the same reflected border of 0 to 3 pixels.
        batch=F.pad(x[None].cuda(),(0,(-w)%4,0,(-h)%4),mode='reflect')
        for key,net in nets.items():
            y=net(batch)[0][0,:,:h,:w]
            assert y.shape==gt.shape and torch.isfinite(y).all()
            p=tensor_to_uint8(y)
            panels.append(p)
            row['metrics'][key]=dict(psnr=calc_psnr(p,target),ssim=calc_ssim(p,target),
                                     mse=calc_mse_u8(p,target),endpoint=float(((p==0)|(p==255)).mean()))
        panels.append(target)
        labels=['input']+[LABELS[key] for key in nets]+['reference']
        strip=Image.fromarray(np.concatenate(panels,axis=1))
        if w>360:
            strip=strip.resize((360*len(panels),round(h*360/w)),Image.Resampling.LANCZOS)
        row.update(labels=labels,file=f'{domain}_{i}.png')
        strip.save(DEST/row['file'])
        print(domain,i,name,h,w,flush=True)
        rows.append(row)
    return rows


def main():
    torch.set_num_threads(3)
    DEST.mkdir(exist_ok=True)
    native={d:render(d,[j*q.N[d]//4 for j in range(4)]) for d in DOMAINS}
    q.write(OUT/'native.json',native)
    replay=q.read(OUT/'paired_images.json')
    a,b=[replay['order'].index(k) for k in ('v16_e','v15')]
    lsui=[r for r in replay['rows'] if r['dataset']=='lsui']
    assert len(lsui)==q.N['lsui']
    delta=lambda r:r['scores'][a][3]-r['scores'][b][3]
    idx=sorted((i for i,r in enumerate(lsui) if not r['overlap']),key=lambda i:delta(lsui[i]))
    cases=render('lsui',[idx[-1],idx[-2],idx[0]],archive=True)
    for r in cases:
        s=lsui[r['index']]
        assert r['name']==s['image']
        r['delta_mse_e_minus_v15']=delta(s)
    q.write(OUT/'lsui_cases.json',cases)


if __name__=='__main__':
    main()
