"""Serial local GPU queue. Run from repository root in the mmcv environment."""
import ctypes
from datetime import datetime
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_v16 as q

PILOT = ('uieb', 'ufo', 'euvp_s')
MODEL = 'v17_e'
OUT = ROOT/'outputs/v17_suite'


def gate():
    import torch
    sys.path.insert(0, str(ROOT/'refine-logs/v16_design'))
    from profile_model import measure, profile_size
    from scripts.common import build_model
    from seaslice.data import PAIRED_SPLITS, PairedDataset
    torch.set_num_threads(3)
    size = profile_size(build_model(MODEL))
    nets, scores = {}, {}
    for model in ('v16_e', MODEL):
        scores[model] = {}
        for ds in PILOT:
            ck = torch.load(q.VERSIONS/model/ds/'best.pt', weights_only=True, map_location='cpu')
            args = ck['args']
            assert args['model']==model and args['dataset']==ds and args['seed']==42
            scores[model][ds] = {k:ck[k] for k in ('val_psnr','val_ssim','epoch')}
            if ds=='uieb':
                net = build_model(model)
                net.load_state_dict(ck['ema'])
                nets[model] = net.cuda().eval()
    data = PairedDataset(*PAIRED_SPLITS['uieb']['val'], train=False, cache_in_ram=False)
    inputs = [torch.nn.functional.interpolate(data[i][0][None], size=(1080,1920),
              mode='bilinear', align_corners=False).cuda() for i in (0,22,44,66)]
    times = [measure(nets,1080,1920,True,3,6,inputs[i:i+2])['results'] for i in (0,2)]
    latency = {m:median(t for run in times for t in run[m]['ms']) for m in nets}
    ratio = latency[MODEL]/latency['v16_e']
    delta = {k:[scores[MODEL][d][k]-scores['v16_e'][d][k] for d in PILOT]
             for k in ('val_psnr','val_ssim')}
    checks = dict(psnr=mean(delta['val_psnr'])>=.05, wins=sum(d>0 for d in delta['val_psnr'])>=2,
                  ssim=mean(delta['val_ssim'])>=-.0005, params=size['params']<=220000,
                  cost=size['gflops_est']<=2.85, latency=ratio<=1.2)
    result = dict(scores=scores, delta=delta, mean_delta={k:mean(v) for k,v in delta.items()},
                  size=size, timing=times, ms=latency, ratio=ratio, checks=checks, expand=all(checks.values()))
    q.write(OUT/'gate.json', result)
    print(result,flush=True)


def execute(jobs, state):
    for task in jobs:
        m,d,phase,args,target=task
        q.update(state,step=state['step']+1,model=m,dataset=d,phase=phase,child=None,
                 statusFile=str((target.parent/'status.json').resolve()), detail='Preparing')
        if not q.complete(task):
            q.launch(task,state)
        else:
            print('Verified existing',target,flush=True)


def candidate(state):
    jobs=list(q.tasks([MODEL]))
    pilot=[t for d in PILOT for t in jobs if t[1]==d and t[2]=='train']
    extra=[t for t in jobs if t not in pilot]
    q.write(OUT/'plan.json',dict(pilot=[t[3] for t in pilot],conditional=[t[3] for t in extra]))
    execute(pilot,state)
    q.update(state,step=4,phase='gate',dataset='validation',child=None,detail='Checking accuracy and 1080p latency')
    path=OUT/'gate.json'
    if not path.exists() or any(t[-1].stat().st_mtime>path.stat().st_mtime for t in pilot):
        subprocess.run([sys.executable,'-u',__file__,'--gate'],check=True)
    g=q.read(path)
    lines=['# v17-E', f"Expand = {g['expand']}", str(g['mean_delta']), str(g['ms']), str(g['checks'])]
    if g['expand']:
        q.update(state,total=4+len(extra))
        execute(extra,state)
        assert all(q.complete(t) for t in jobs)
        for d in q.EPOCHS:
            lines.append(f"{d} {q.read(q.VERSIONS/MODEL/f'eval_{d}.json')['paired'][d]}")
    (OUT/'results.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    return 'Expanded suite finished' if g['expand'] else 'Pilot complete. Expansion criteria not met.'


def run(folder, count, work):
    os.chdir(ROOT)
    q.OUT=folder
    folder.mkdir(exist_ok=True, parents=True)
    lock_path=ROOT/'outputs/v16_suite/queue.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=lock_path.open('a+b')
    lock.seek(0)
    if os.name=='nt':
        import msvcrt
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),started=datetime.now().isoformat(timespec='seconds'),
               total=count,step=0,phase='init',model='',dataset='',child=None)
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    os.environ.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1')
    q.update(state,status='running',detail='Checking GPU')
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        subprocess.run([sys.executable,'-c','import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'],check=True)
        detail=work(state)
        q.update(state,status='finished',detail=detail,child=None)
        print(detail,flush=True)
    except BaseException as exc:
        traceback.print_exc()
        q.update(state,status='failed',detail=str(exc),child=None)
        sys.exit(1)
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()


if __name__=='__main__':
    if '--gate' in sys.argv:
        gate()
    else:
        run(OUT,4,candidate)
