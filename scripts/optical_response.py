"""Audit held-out residual alignment with actual finite-difference base responses."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_evidence import MAIN, DOMAINS, base, OUT, q
from scripts.common import build_model
from seaslice.data import PAIRED_SPLITS, PairedDataset


def alignment(j, r):
    # Project a three-channel residual on nine measured directions, using
    # a 9x9 double-precision Gram system. Truncate relative singular values below 1e-4.
    j=j.flatten(1).double()
    r=r.flatten().double()
    w,u=torch.linalg.eigh(j@j.T)
    keep=w>w[-1]*1e-8
    if not keep.any() or r.norm()==0:
        raise ValueError('Degenerate response or residual')
    a=u[:,keep].T@(j@r)
    return ((a.square()/w[keep]).sum()/r.square().sum()).item(), int(keep.sum())


@torch.inference_mode()
def probe(net, x, h):
    grid,guide,p,ccm,b,aux,raw=net._run_backbone(x)
    projected=net.ortho(raw.float(),aux)
    residual=projected if net.ortho_phys else raw
    y=b+residual
    rows,clipped,transfer=[],[],[]
    for axis in torch.eye(9,device=x.device):
        def offset(t):
            return net.invert_fast_tta(x,(grid,guide,p,ccm),t*axis)[0]
        a,c=offset(h),offset(-h)
        rows.append((a-c)/(2*h))
        clipped.append((a.clamp(0,1)-c.clamp(0,1))/(2*h))
        a,c=offset(.05),offset(-.05)
        db=a-c
        dy=(a+residual).clamp(0,1)-(c+residual).clamp(0,1)
        transfer.append((db*dy).sum()/db.square().sum().clamp_min(1e-18))
    j=torch.cat(rows)
    pre,rank=alignment(j,raw)
    post,_=alignment(j,projected)
    residual_clipped=y.clamp(0,1)-b.clamp(0,1)
    visible,visible_rank=alignment(torch.cat(clipped),residual_clipped)
    assert torch.allclose(net(x)[0],y.clamp(0,1),atol=2e-5,rtol=1e-5)
    return dict(**{f'axis_{i}':v.item() for i,v in enumerate(transfer)},
                raw=pre,after_projector=post,actual=post if net.ortho_phys else pre,
                visible=visible,rank=rank,visible_rank=visible_rank,
                clipped_transfer=torch.stack(transfer).mean().item(),
                saturation=((y<0)|(y>1)).float().mean().item())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(exist_ok=True,parents=True)
    audit={}
    for ds in DOMAINS:
        data=PairedDataset(*PAIRED_SPLITS[ds]['test'],train=False,cache_in_ram=False,eval_size=256)
        for model in MAIN if args.check else (*MAIN,*(m+'_no_ortho' for m in MAIN)):
            path=base(model,42,archive=args.check)/ds/('best.pt' if args.check else 'best_audit.pt')
            ck=torch.load(path,map_location='cpu',weights_only=True)
            net=build_model(model)
            net.load_state_dict(ck['ema'])
            net.eval().to(args.device)
            rows=[]
            for i in range(1 if args.check else len(data)):
                x,_,name=data[i]
                x=x[None].to(args.device)
                row=probe(net,x,.01)
                if i%10==0:
                    alt=probe(net,x,.005)
                    row['half_step_actual']=alt['actual']
                    row['half_step_visible']=alt['visible']
                rows.append(dict(name=name,**row))
            summary={k:float(np.mean([r[k] for r in rows if k in r])) for k in rows[0] if k!='name'}
            print(ds,model,len(rows),summary,flush=True)
            audit.setdefault(ds,{})[model]=dict(rows=rows,mean=summary)
            if not args.check:
                q.write(OUT/'optics.json',audit)


if __name__=='__main__':
    main()
