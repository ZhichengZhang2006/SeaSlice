"""Supplementary experiments on local CUDA. Fixed jobs, separate directories per seed."""
from pathlib import Path
import sys
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_v17 import q, run, execute, PILOT
from scripts.report_v16 import HISTORY

OUT=ROOT/'outputs/evidence_suite'
V15='v15_turbo_spectral_ortho'
MAIN=('v16_p','v16_e')
DOMAINS=('uieb','euvp_s')


def schedule():
    for ds in DOMAINS:
        for m in (*MAIN,V15,HISTORY['v14'],'wwe_local','wwe_width16'):
            yield m,ds,42
    for suffix in ('no_preview','no_ortho','no_feedback','generic'):
        for ds in DOMAINS:
            for m in MAIN:
                yield f'{m}_{suffix}',ds,42
    for seed in (123,3407):
        for ds in DOMAINS:
            for m in (*MAIN,V15):
                yield m,ds,seed
    for ds in ('ufo','lsui','euvp_d'):
        yield 'wwe_local',ds,42


def base(model,seed,archive=False):
    if archive and seed==42 and model in (*MAIN,*HISTORY.values(),'v17_e'):
        return q.VERSIONS/model
    return Path('outputs/evidence_suite')/f'seed{seed}'/model


def pair(model,ds,seed):
    directory=base(model,seed)
    args=q.TRAIN.copy()
    args[args.index('--seed')+1]=str(seed)
    train=['scripts/train.py','--model',model,'--dataset',ds,'--epochs',str(q.EPOCHS[ds]),
           *args,'--audit_val','--out_dir',str(directory/ds)]
    target=directory/f'eval_{ds}.json'
    ckpt='best_audit.pt' if ds in DOMAINS else 'best.pt'
    targets=list(q.EPOCHS) if ds=='uieb' and model in (*MAIN,*HISTORY.values(),'wwe_local','wwe_width16') else [ds]
    test=['scripts/eval.py','--ckpt',str(directory/ds/ckpt),'--paired',*targets,
          '--unpaired','--eval_size','256','--lpips','--niqe','--out',str(target)]
    jobs=[(model,ds,'train',train,directory/ds/'DONE.json'),(model,ds,'eval',test,target)]
    if model=='wwe_local' and ds in DOMAINS:
        legacy=directory/f'original_{ds}.json'
        jobs.append((model,ds,'eval',['scripts/eval.py','--ckpt',str(directory/ds/'best.pt'),
            '--paired',ds,'--unpaired','--eval_size','256','--lpips','--niqe','--out',str(legacy)],legacy))
    return jobs


def summarize():
    lines=['# SeaSlice supplementary runs', '',
           '| Model | Seed | Dataset | Epoch | PSNR | SSIM | LPIPS | MSE |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    results={}
    for model,ds,seed in schedule():
        tasks=pair(model,ds,seed)
        if not all(q.complete(t) for t in tasks):
            continue
        done=q.read(tasks[0][-1])
        data=q.read(tasks[1][-1])
        assert data['model_args']['seed']==seed
        r=data['paired'][ds]
        results.setdefault(model,{}).setdefault(str(seed),{})[ds]=r
        epoch=done['audit_epoch'] if ds in DOMAINS else done['best_epoch']
        lines.append(f"| {model} | {seed} | {ds} | {epoch} | {r['psnr']:.4f} | {r['ssim']:.4f} | {r['lpips']:.4f} | {r['mse']:.3f} |")
    q.write(OUT/'results.json',results)
    (OUT/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def work(state):
    jobs=list(schedule())
    assert len(jobs)==len(set(jobs))
    q.write(OUT/'plan.json',[t[3] for job in jobs for t in pair(*job)])
    for job in jobs:
        model,ds,seed=job
        state['seed']=seed
        tasks=pair(*job)
        args=q.read(tasks[0][-1].parent/'args.json')
        if args and (args['seed']!=seed or args['model']!=model or args['dataset']!=ds or not args.get('audit_val')):
            raise ValueError(f'Incompatible saved run {job}')
        execute(tasks,state)
        summarize()
        if (OUT/'STOP_AFTER_JOB').exists():
            return 'Stopped at a completed job for review'
    assert all(q.complete(t) for job in jobs for t in pair(*job))
    for name in REPORTS:
        q.update(state,phase='analysis',model='suite',dataset=name,step=state['step']+1,
                 detail=name,child=None)
        subprocess.run([sys.executable,'-u',f'scripts/{name}.py'],check=True)
    return 'Supplementary experiments complete'


REPORTS=('optical_response','paired_evidence','benchmark_evidence','evidence_examples')

if __name__=='__main__':
    run(OUT,sum(len(pair(*job)) for job in schedule())+len(REPORTS),work)
