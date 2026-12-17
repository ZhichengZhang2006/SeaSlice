"""From repo root, evaluate stored EMA weights. Run check_splits.py before this script."""
from pathlib import Path
import csv
import sys
sys.path.insert(0, str(Path.cwd()))
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from scripts.common import build_model
from seaslice.data import PAIRED_SPLITS, PairedDataset
from seaslice.metrics import calc_psnr, tensor_to_uint8
from seaslice.exp_models import OrthoPhysProjector

def model_for(folder, ds):
    ck = torch.load(folder/ds/'best.pt', map_location='cpu', weights_only=True)
    assert ck['args']['dataset'] == ds and ck['args']['model'] == folder.name
    assert ck['epoch'] == json.loads((folder/ds/'DONE.json').read_text())['best_epoch']
    net = build_model(folder.name)
    net.load_state_dict(ck['ema'])
    net.tt_offset.zero_()
    return net.eval().cuda()

torch.set_num_threads(2)
print(torch.cuda.get_device_name(), torch.__version__)
rng = np.random.default_rng(20261215)
folder = Path("refine-logs/audit_20261215")
summary = {}
samples = []
def interval(arr):
    return np.percentile(rng.choice(arr,(10000,len(arr)),replace=True).mean(1),[2.5,97.5]).tolist()
with torch.inference_mode():
    for ds in ['lsui','uieb','ufo','euvp_s','euvp_d']:
        dataset = PairedDataset(*PAIRED_SPLITS[ds]['test'],train=False,cache_in_ram=False,eval_size=256)
        models = [model_for(next(Path('outputs/versions').glob(v+'_*')),ds) for v in ('v14','v15')]
        values = []
        for inp, gt, names in DataLoader(dataset, batch_size=1, shuffle=False):
            x = inp.cuda()
            target = tensor_to_uint8(gt[0])
            row = []
            for net in models:
                out,aux=net(x)
                row.append(calc_psnr(tensor_to_uint8(out[0]),target))
                row.append(calc_psnr(tensor_to_uint8(aux['j_base'][0]),target))
            values.append(row)
            samples.append([ds, names[0], *row])
        v14,b14,v15,b15=np.array(values).T
        delta = v15-v14
        summary[ds]={'n':len(delta),'v14':v14.mean(),'v15':v15.mean(),'delta':delta.mean(),'ci95_images':interval(delta),'v15_win':int((delta>0).sum()),'median_delta':np.median(delta),'v14_base':b14.mean(),'v15_base':b15.mean(),'base_delta':(b15-b14).mean(),'mean_refinement_gain14':(v14-b14).mean(),'mean_refinement_gain15':(v15-b15).mean()}
        print(ds, json.dumps(summary[ds]),flush=True)
        if ds != 'uieb': continue
        # Reproduce the original 20x5 paired perturbations twice at fixed weights.
        net=models[1]
        projector=OrthoPhysProjector(ridge=1e-3).cuda()
        torch.manual_seed(202612)
        shifts=[]
        for _ in range(5):
            dt = torch.rand(9, device='cuda')*2-1
            shifts.append(dt*(0.05 / dt.abs().max().clamp(min=1e-8)))
        for on in [True,False]:
            net.ortho_phys=on
            orls,subs,raws,errs,visible=[],[],[],[],[]
            for i in range(20):
                x=dataset[i][0].unsqueeze(0).cuda()
                net.tt_offset.zero_()
                with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                    y0,a=net(x)
                state=projector.prepare(a)
                r=a['j_raw']-a['j_base']
                orls.append(projector.optical_energy_ratio(r,state))
                for dt in shifts:
                    net.tt_offset.copy_(dt)
                    with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                        y,b=net(x)
                    dy=b['j_raw']-a['j_raw']
                    db=b['j_base']-a['j_base']
                    py=projector.parallel_component(dy,state)
                    pb=projector.parallel_component(db,state)
                    subs.append(((py*pb).sum()/pb.square().sum()).item())
                    raws.append(((py*db).sum()/db.square().sum()).item())
                    errs.append(((dy-db).norm()/db.norm()).item())
                    visible.append((((y-y0)*db).sum()/db.square().sum()).item())
            key='uieb_ortho_'+str(on)
            summary[key]={'orl_mean':np.mean(orls),'orl_max':np.max(orls),'ptr_sub':np.mean(subs),'ptr_raw':np.mean(raws),'max_relative_change_error_preclip':np.max(errs),'mean_post_clip_response':np.mean(visible)}
            print(key,json.dumps(summary[key]),flush=True)
            net.tt_offset.zero_()
        net.ortho_phys=True
with (folder/'overlap_256.csv').open(encoding='utf8') as f:
    exclude = {(row['dataset'],row['image']) for row in csv.DictReader(f) if row['split']=='test'}
with (folder/'paired_psnr.csv').open('w',encoding='utf8',newline='') as f:
    w = csv.writer(f)
    w.writerow(['dataset','name','v14','base14','v15','base15','overlap_train_or_val_input_or_gt'])
    for row in samples:
        w.writerow(row+[int(tuple(row[:2]) in exclude)])
for ds in PAIRED_SPLITS:
    kept = [row[2:] for row in samples if row[0]==ds and tuple(row[:2]) not in exclude]
    v14,b14,v15,b15=np.array(kept).T
    delta = v15-v14
    summary[ds]['excluded_overlap'] = {'n':len(delta),'v14':v14.mean(),'v15':v15.mean(),'delta':delta.mean(),
        'ci95_images':interval(delta),'v15_win':int((delta>0).sum()),'median_delta':np.median(delta),
        'v14_base':b14.mean(),'v15_base':b15.mean(),'base_delta':(b15-b14).mean(),
        'mean_refinement_gain14':(v14-b14).mean(),'mean_refinement_gain15':(v15-b15).mean()}
    print(ds,summary[ds]['excluded_overlap'])
summary['environment'] = {'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__, 'cuda_build':torch.version.cuda,
    'bootstrap_seed':20261215,'bootstrap_draws':10000,'seed_training':42,'evaluation':'EMA, RGB uint8, FP32, 256x256, no TTA'}
(folder/'recheck.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
