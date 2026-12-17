"""Same-device batch-one inference with trained weights. Interleave all models."""
from pathlib import Path
from hashlib import sha256
import sys
import time
import numpy as np
import torch
from torch.nn.functional import interpolate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_evidence import MAIN, OUT, q, base
from scripts.report_v16 import HISTORY
from scripts.common import build_model
from seaslice.fourier import MATRIX
from seaslice.data import PairedDataset, PAIRED_SPLITS


@torch.inference_mode()
def benchmark(models, output_file, settings, *, validation_weights=None):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    nets={}
    source={}
    for key,m in models.items():
        if validation_weights is not None:
            file = validation_weights[m]
        else:
            file=base(m,42,archive=True)/'uieb/best.pt' if m=='v17_e' else base(m,42)/'uieb/best_audit.pt'
        ck=torch.load(file,map_location='cpu',weights_only=True)
        assert ck['args']['dataset']=='uieb' and ck['args']['model']==m
        net=build_model(m)
        net.load_state_dict(ck['ema'])
        nets[key]=net.cuda().eval()
        source[key]=dict(path=str(file),epoch=ck['epoch'],params=sum(p.numel() for p in net.parameters()),
                         trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
        if validation_weights is not None:
            source[key].update(checkpoint=sha256(file.read_bytes()).hexdigest(), path=file.name)
    split = 'val' if validation_weights is not None else 'test'
    dataset=PairedDataset(*PAIRED_SPLITS['uieb'][split],train=False,cache_in_ram=False)
    if validation_weights is not None:
        import csv
        with open('refine-logs/audit_20261215/overlap_256.csv', encoding='utf-8-sig') as f:
            excluded = {r['image'] for r in csv.DictReader(f) if r['dataset']=='uieb' and r['split']=='val'}
        dataset.pairs = [p for p in dataset.pairs if p[2] not in excluded]
        assert len(dataset) == 88
    n=len(nets)
    samples=[dataset[i*len(dataset)//(2*n)] for i in range(2*n)]
    report=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),models=source,split=split,
                images=[v[2] for v in samples],tf32=False,batch=1,
                fourier_backend='matrix DFT' if MATRIX else 'torch.fft',
                protocol='Synced wall time, inputs resident, two balanced cycles, opposite order. Peak allocation above pre-forward baseline.')
    for label,h,w,amp,warmup,iters in settings:
        records={k:[] for k in nets}
        for i,(sample,_,_) in enumerate(samples):
            x=interpolate(sample[None],size=(h,w),mode='bilinear',align_corners=False).cuda()
            keys=list(nets) if i<n else list(reversed(nets))
            order=keys[i%n:]+keys[:i%n]
            for position,k in enumerate(order):
                model=nets[k]
                for _ in range(warmup):
                    with torch.autocast('cuda',enabled=amp,dtype=torch.float16):
                        model(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before=torch.cuda.memory_allocated()
                start=time.perf_counter()
                for _ in range(iters):
                    with torch.autocast('cuda',enabled=amp,dtype=torch.float16):
                        model(x)
                torch.cuda.synchronize()
                ms=1000*(time.perf_counter()-start)/iters
                peak=(torch.cuda.max_memory_allocated()-before)/2**20
                with torch.autocast('cuda',enabled=amp,dtype=torch.float16):
                    y=model(x)[0]
                assert y.shape==x.shape and torch.isfinite(y).all()
                del y
                records[k].append(dict(position=position,ms=ms,peak_increment_mib=peak))
            print(label,i+1,{k:round(r[-1]['ms'],2) for k,r in records.items()},flush=True)
            del x
        summary={k:dict(median_ms=float(np.median([t['ms'] for t in v])),
                        max_increment_mib=max(t['peak_increment_mib'] for t in v),
                        q25_q75_ms=np.percentile([t['ms'] for t in v],[25,75]).tolist()) for k,v in records.items()}
        for k, row in summary.items():
            row["sustained_fps"] = 1000 / float(np.mean([t["ms"] for t in records[k]]))
        report[label]=dict(warmup=warmup,iters=iters,records=records,summary=summary)
        q.write(OUT/output_file,report)


def main():
    models={**HISTORY,**{m:m for m in (*MAIN,'wwe_local','wwe_width16')}}
    if q.read(Path('outputs/v17_suite/gate.json')).get('expand'):
        models['v17_e']='v17_e'
    small=('256_fp32',256,256,False,10,32)
    benchmark(models,'matched_latency.json',[small,('1080p_amp',1080,1920,True,3,6)])
    # Separate matched blocks keep the main reference timing order unchanged.
    for m in MAIN:
        group={m+s:m+s for s in ('','_no_preview','_generic','_no_feedback','_no_ortho')}
        benchmark(group,f'latency_controls_{m}.json',[small])


if __name__=='__main__':
    main()
