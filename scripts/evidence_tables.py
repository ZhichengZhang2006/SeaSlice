"""Validate checkpoint selection, seed pairing and cross-machine replication.
Run with --partial during training. Completed tables require all planned jobs.
"""
import argparse
import math
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_evidence import DOMAINS, MAIN, OUT, V15, pair, q, schedule

FIELDS=('psnr','ssim','lpips','mse')
SEEDS=(42,123,3407)
RETAINED={'uieb':88,'euvp_s':214,'ufo':299,'lsui':412,'euvp_d':547}
SERVER=OUT.parent/'server_evidence_1217'


def scores(r):
    return np.asarray([r[f] for f in FIELDS],dtype=float)


def verify(job):
    m,d,s=job
    tasks=pair(*job)
    folder=tasks[0][-1].parent
    done=q.read(tasks[0][-1])
    info=q.read(folder/'args.json')
    assert done['retained_val']==RETAINED[d] and done['dataset']==d and done['model']==m
    assert info['seed']==s and info['audit_val'] and info['epochs']==q.EPOCHS[d]
    for field,value in dict(lr=.0015,batch_size=8,warmup_epochs=5,drop_path=.08,
                            weight_decay=.0003,amp_dtype='bf16',gpu_aug=True,use_vgg=True,
                            size=256,eval_size=256,aug_size=256,patience=0,val_every=5).items():
        assert info[field]==value,(job,field,info[field])
    for task in tasks[1:]:
        ck=torch.load(task[3][2],map_location='cpu',weights_only=True)
        audit=Path(task[3][2]).name=='best_audit.pt'
        assert ck['args']==info
        assert ck['epoch']==done['audit_epoch' if audit else 'best_epoch']
        if audit:
            assert ck['retained']==RETAINED[d] and ck['val_psnr']==done['audit_val_psnr']
        assert all(torch.isfinite(v).all() for v in ck['ema'].values())
        ev=q.read(task[-1])
        assert ev['model_args']==info and not ev['tta'] and ev['eval_size']==256
        assert all(np.isfinite(scores(row)).all() for row in ev['paired'].values())
    return dict(model=m,dataset=d,seed=s,params=done['params'],retained=RETAINED[d],
                audit_epoch=done['audit_epoch'],original_epoch=done['best_epoch'],
                paired=q.read(tasks[1][-1])['paired'])


def derive(rows):
    data={(r['model'],r['dataset'],r['seed']):scores(r['paired'][r['dataset']]) for r in rows}
    report=dict(fields=FIELDS,verified=len(rows),planned=len(list(schedule())),runs=rows,
                local_minus_server=[],seed_summary=[],contrasts=[],fixed_uieb=[])
    for r in rows:
        m,d,s=r['model'],r['dataset'],r['seed']
        ref=q.read(SERVER/f'seed{s}'/m/f'eval_{d}.json')
        if ref:
            assert ref['model_args']['seed']==s and ref['model_args']['dataset']==d
            report['local_minus_server'].append(dict(model=m,dataset=d,seed=s,
                delta=(data[m,d,s]-scores(ref['paired'][d])).tolist()))
        if d=='uieb' and set(r['paired'])==set(q.EPOCHS):
            other=[scores(v) for k,v in r['paired'].items() if k!=d]
            report['fixed_uieb'].append(dict(model=m,seed=s,mean=np.mean(other,0).tolist()))
    for d in (*DOMAINS,'macro'):
        domains=DOMAINS if d=='macro' else [d]
        def series(m,seeds):
            return np.stack([np.mean([data[m,z,s] for z in domains],0) for s in seeds])
        for m in (*MAIN,V15):
            if all((m,z,s) in data for z in domains for s in SEEDS):
                a=series(m,SEEDS)
                report['seed_summary'].append(dict(model=m,dataset=d,seeds=SEEDS,
                    values=a.tolist(),mean=a.mean(0).tolist(),sd=a.std(0,ddof=1).tolist()))
        for m in MAIN:
            for n in (V15,*[m+'_'+t for t in ('no_preview','no_feedback','generic','no_ortho')]):
                seeds=[s for s in SEEDS if all((key,z,s) in data for key in (m,n) for z in domains)]
                if not seeds:
                    continue
                diff=series(m,seeds)-series(n,seeds)
                report['contrasts'].append(dict(model=m,minus=n,dataset=d,seeds=seeds,
                    values=diff.tolist(),mean=diff.mean(0).tolist(),
                    sd=diff.std(0,ddof=1).tolist() if len(seeds)>1 else None))
    return report


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(2)
    rows=[]
    for job in schedule():
        if not all(q.complete(t) for t in pair(*job)):
            if args.partial:
                continue
            raise RuntimeError(f'Missing or incomplete: {job}')
        rows.append(verify(job))
    report=derive(rows)
    if not args.partial:
        assert len(report['seed_summary'])==9 and len(report['contrasts'])==30
        assert len(report['fixed_uieb'])==12
        assert all(len(r['seeds'])==3 for r in report['contrasts'] if r['minus']==V15)
    file=OUT/('verified_partial.json' if args.partial else 'verified.json')
    q.write(file,report)
    print(file,len(rows),'verified,',len(report['local_minus_server']),'replicated across devices')


if __name__=='__main__':
    main()
