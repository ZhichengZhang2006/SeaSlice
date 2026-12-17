"""Paired, stratified bootstrap and independent comparison on all original test images."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_evidence import q, OUT, base, MAIN
from scripts.report_v16 import HISTORY
from scripts.common import build_model
from seaslice.data import PairedDataset, PAIRED_SPLITS
from seaslice.metrics import calc_psnr,calc_ssim,calc_mse_u8,tensor_to_uint8,LPIPSMetric


def stats(rows,models):
    rng=np.random.default_rng(20261216)
    summary={}
    for name in ('all','excluded_overlap'):
        scores={}; draws={}; counts={}
        for ds in q.EPOCHS:
            a=np.array([r['scores'] for r in rows if r['dataset']==ds and (name=='all' or not r['overlap'])])
            assert np.isfinite(a).all()
            scores[ds]=a.mean(0)
            counts[ds]=len(a)
            # Shared indices preserve model and metric pairing.
            draws[ds]=np.vstack([a[rng.integers(len(a),size=(100,len(a)))].mean(1) for _ in range(100)])
        assert sum(counts.values())==(1411 if name=='all' else 1378)
        scores['macro']=np.mean(list(scores.values()),axis=0)
        draws['macro']=np.mean(list(draws.values()),axis=0)
        groups={}
        for ds,point in scores.items():
            means={m:point[i].tolist() for i,m in enumerate(models)}
            pairs={}
            for m in MAIN:
                i=list(models).index(m)
                for j,n in enumerate(models):
                    if m==n:
                        continue
                    delta=draws[ds][:,i]-draws[ds][:,j]
                    pairs[m+' minus '+n]=dict(delta=(point[i]-point[j]).tolist(),
                                              ci95=np.percentile(delta,[2.5,97.5],axis=0).tolist())
            groups[ds]=dict(means=means,pairs=pairs)
        summary[name]=dict(counts=counts,groups=groups)
    q.write(OUT/'paired_stats.json',dict(fields=['psnr','ssim','lpips','mse'],**summary))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    models={**HISTORY,**{m:m for m in (*MAIN,'wwe_local')}}
    if q.read(Path('outputs/v17_suite/gate.json')).get('expand'):
        models['v17_e']='v17_e'
    with open('refine-logs/audit_20261215/overlap_256.csv',encoding='utf-8-sig') as f:
        overlaps={(r['dataset'],r['image']) for r in csv.DictReader(f) if r['split']=='test'}
    lp=LPIPSMetric('cuda')
    assert lp.fn is not None
    rows=[]
    comparisons=[]
    fields=['psnr','ssim','lpips','mse']
    for d in q.EPOCHS:
        nets=[]
        for m in models.values():
            ck=torch.load(base(m,42,archive=True)/d/'best.pt',map_location='cpu',weights_only=True)
            assert ck['args']['model']==m and ck['args']['dataset']==d
            net=build_model(m)
            net.load_state_dict(ck['ema'])
            nets.append(net.cuda().eval())
        data=PairedDataset(*PAIRED_SPLITS[d]['test'],train=False,cache_in_ram=False,eval_size=256)
        assert len(data)==q.N[d]
        for x,gt,n in DataLoader(data,batch_size=1):
            x,gt=x.cuda(),gt.cuda()
            truth=tensor_to_uint8(gt[0])
            scores=[]
            endpoint=[]
            for net in nets:
                out,_=net(x)
                p=tensor_to_uint8(out[0])
                scores.append([calc_psnr(p,truth),calc_ssim(p,truth),lp(out,gt),calc_mse_u8(p,truth)])
                endpoint.append(float(((p==0)|(p==255)).mean()))
            rows.append(dict(dataset=d,image=n[0],overlap=(d,n[0]) in overlaps,
                             scores=scores,endpoint_fraction=endpoint))
        got=np.mean([r['scores'] for r in rows if r['dataset']==d],axis=0)
        for m,v in zip(models.values(),got):
            prefix='original' if m=='wwe_local' and d in ('uieb','euvp_s') else 'eval'
            ref=q.read(base(m,42,archive=True)/f'{prefix}_{d}.json')['paired'][d]
            print(m,d,v,flush=True)
            original=np.array([ref[k] for k in fields])
            comparisons.append(dict(dataset=d,model=m,reference=original.tolist(),replay=v.tolist(),
                                    difference=(v-original).tolist(),
                                    within_001=bool(np.allclose(v,original,atol=.001,rtol=0))))
        q.write(OUT/'archive_drift.json',dict(fields=fields,comparisons=comparisons))
        q.write(OUT/'paired_images.json',dict(order=list(models),rows=rows))
        del nets
    stats(rows,models)
    # Preserve the original check, but collect all differences before flagging drift.
    failed=[(c['dataset'],c['model']) for c in comparisons if not c['within_001']]
    if failed:
        raise ValueError(f'Review archive_drift.json before using paired results: {failed}')


if __name__=='__main__':
    main()
