"""Reconstruct colour correction and isolate residual gain on validation data."""
from pathlib import Path
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.report_v16 import HISTORY, MODELS, VERSIONS, EPOCHS, ROOT, write
from scripts.common import build_model
from seaslice.data import PairedDataset, PAIRED_SPLITS


def db(y, ref):
    return -10 * (y.float().clamp(0,1)-ref).square().mean((1,2,3)).clamp_min(1e-10).log10()


def reconstruct(x, aux, ccm):
    raw = ((x-aux['B'])/aux['T']).clamp(-.25,1.25)
    rgb = raw*aux['w_wb'][:,:,None,None]+aux['o_wb'][:,:,None,None]
    m = .30*ccm.tanh()[:,:,None,None]
    rgb += m[:,::2]*raw[:,[1,0,0]] + m[:,1::2]*raw[:,[2,2,1]]
    rgb = rgb.clamp(-.25,1.25)
    base = aux['gate']*rgb+(1-aux['gate'])*x
    torch.testing.assert_close(base,aux['j_base'],atol=1e-5,rtol=1e-5)
    return rgb


@torch.inference_mode()
def main():
    device=sys.argv[1] if len(sys.argv)>1 else 'cuda'
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    results={}
    labels={**HISTORY,**{v:v for v in MODELS}}
    out=ROOT/'outputs/evidence_suite'
    out.mkdir(exist_ok=True)
    path=out/('stages.json' if device=='cuda' else 'stages_cpu.json')
    for ds in EPOCHS:
        data=PairedDataset(*PAIRED_SPLITS[ds]['val'],train=False,cache_in_ram=True,eval_size=256,return_u8=True)
        loader=DataLoader(data,batch_size=16,shuffle=False)
        for key,model in labels.items():
            ck=torch.load(ROOT/VERSIONS/model/ds/'best.pt',map_location='cpu',weights_only=True)
            net=build_model(model)
            net.load_state_dict(ck['ema'])
            net.eval().to(device)
            rows=[]
            for x,y,_ in loader:
                x,y=x.to(device).float()/255,y.to(device).float()/255
                _,_,_,ccm,base,aux,res=net._run_backbone(x)
                rgb=reconstruct(x,aux,ccm)
                final=base.float()+net.ortho(res.float(),aux)
                rows.append(torch.stack([db(z,y) for z in (aux['j_phys'],rgb,base,final)],dim=1).cpu())
            a=torch.cat(rows).numpy().astype(np.float64)
            v=a.mean(axis=0)
            assert abs(v[0]-ck['val_phys_psnr'])<.03 and abs(v[3]-ck['val_psnr'])<.03,(model,ds,v,ck['val_psnr'])
            row=dict(zip(('phys','color','base','output'),v.tolist()))
            row.update(color_gain=v[1]-v[0],blend_gain=v[2]-v[1],residual_gain=v[3]-v[2],
                       epoch=ck['epoch'],count=len(a),delta_archive=v[3]-ck['val_psnr'])
            results.setdefault(key,{})[ds]=row
            print(ds,key,v.round(4),'residual',round(row['residual_gain'],4),flush=True)
            write(path,results)
    for k,r in results.items():
        r['macro']={name:float(np.mean([d[name] for d in r.values()])) for name in r['uieb'] if name not in ('count','epoch')}
        print(k,r['macro'])
    write(path,results)


if __name__=='__main__':
    main()
