"""Local, sequential SeaSlice v16 P/E training and evaluation. Run from the project root."""
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('outputs/v16_suite')
VERSIONS = Path('outputs/versions')
EPOCHS = {'uieb': 120, 'ufo': 180, 'lsui': 160, 'euvp_s': 120, 'euvp_d': 80}
MODELS = ('v16_p', 'v16_e')
N = {'uieb': 89, 'ufo': 120, 'lsui': 428, 'euvp_s': 219, 'euvp_d': 555,
     'u45': 45, 'ch60': 60, 'euvp_unpaired': 330}
TRAIN = ['--batch_size', '8', '--val_bs', '16', '--lr', '1.5e-3', '--warmup_epochs', '5',
         '--size', '256', '--aug_size', '256', '--eval_size', '256', '--gpu_aug',
         '--amp_dtype', 'bf16', '--use_vgg', '--drop_path', '0.08', '--weight_decay', '3e-4',
         '--val_every', '5', '--seed', '42', '--auto_resume', '--save_ckpt_every', '5']


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for _ in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(.1)
    tmp.replace(path)


def tasks(models=MODELS):
    for model in models:
        base = VERSIONS / model
        for ds, epochs in EPOCHS.items():
            args = ['scripts/train.py', '--model', model, '--dataset', ds, '--epochs', str(epochs),
                    *TRAIN, '--out_dir', str(base / ds)]
            yield model, ds, 'train', args, base / ds / 'DONE.json'
        for ds in ('uieb', 'uieb_tta', 'ufo', 'lsui', 'euvp_s', 'euvp_d'):
            source = ds.split('_tta')[0]
            cross = source == 'uieb'
            paired = list(EPOCHS) if cross else (['lsui', 'euvp_s'] if source == 'lsui' else [source])
            unpaired = ['u45', 'ch60', 'euvp_unpaired'] if cross else []
            target = base / f'eval_{ds}.json'
            args = ['scripts/eval.py', '--ckpt', str(base / source / 'best.pt'),
                    '--paired', *paired, '--unpaired', *unpaired, '--eval_size', '256',
                    '--lpips', '--niqe', '--out', str(target)]
            if ds.endswith('_tta'):
                args.extend(['--tta', '--tta_mode', 'stage1'])
            yield model, ds, 'eval', args, target
        target = base / 'controllability_audit.json'
        yield model, 'uieb', 'optics', ['scripts/measure_controllability.py', '--ckpt', model,
                                      str(base / 'uieb/best.pt'), '--out', str(target)], target


def complete(task):
    model, ds, phase, args, target = task
    data = read(target)
    if not data:
        return False
    if phase == 'train':
        status = read(target.parent / 'status.json')
        return (data.get('model') == model and data.get('dataset') == ds
                and status.get('epoch') == EPOCHS[ds] and data.get('best_epoch', 0) > 0
                and all(math.isfinite(data.get(k, math.nan)) for k in ('test_psnr','test_ssim','test_mse'))
                and all((target.parent / name).is_file() for name in ('best.pt','last.pt','checkpoint.pt')))
    if phase == 'optics':
        return any(row.get('model') == model and row.get('n_images') == 20 and
                   all(math.isfinite(row[k]) for k in ['orl_mean','ptr_sub_mean','ptr_raw_mean'])
                   for row in data.get('results', []))
    if (data.get('model_args', {}).get('model') != model or data.get('eval_size') != 256
            or data.get('tta') != ds.endswith('_tta') or data.get('ckpt') != args[2]):
        return False
    for group, end, metrics in [('paired','--unpaired',('psnr','ssim','mse','lpips','uiqm','uciqe')),
                                ('unpaired','--eval_size',('niqe','entropy','uiqm','uciqe'))]:
        names = args[args.index('--'+group)+1:args.index(end)]
        for name in names:
            row = data.get(group, {}).get(name, {})
            if row.get('n') != N[name] or not all(math.isfinite(row.get(k, math.nan)) for k in metrics):
                return False
    return True


def update(state, **kwargs):
    state.update(kwargs, updated=datetime.now().isoformat(timespec='seconds'))
    write(OUT/'live.json', state)


def launch(task, state, validator=None):
    model, ds, phase, args, target = task
    cmd = [sys.executable, '-u', *args]
    target.parent.mkdir(parents=True, exist_ok=True)
    print(datetime.now().isoformat(), subprocess.list2cmdline(cmd), flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding='utf-8', errors='replace') as proc:
        update(state, child=proc.pid, detail='Loading model and data')
        last = 0
        try:
            for line in proc.stdout:
                line = line.replace('\x1b[A', '').strip()
                if not line:
                    continue
                if line.startswith('Ep ') or line.startswith(ds + ':'):
                    if time.monotonic() - last >= 1 and line.startswith('Ep '):
                        last = time.monotonic()
                        update(state, detail=re.sub(r'\|.*?\|', '', line))
                    continue
                print(line, flush=True)
                if line.startswith(('===', '[', 'RuntimeError', 'ValueError')):
                    update(state, detail=line[:190])
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise RuntimeError(f'{model} {phase} {ds} failed, exit {proc.returncode}')
    if not (validator or complete)(task):
        raise RuntimeError(f'Incomplete or invalid results: {target}')


def main():
    import msvcrt
    import ctypes
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'queue.lock').open('a+b')
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print('An existing v16 queue owns the GPU.')
        return
    os.environ.update(CUDA_VISIBLE_DEVICES='0', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    steps = list(tasks())
    state = dict(pid=os.getpid(), started=datetime.now().isoformat(timespec='seconds'),
                 total=len(steps), step=0, phase='init', model='', dataset='', child=None)
    update(state, status='running', detail='Checking local CUDA device')
    # A temporary execution request expires with this process. The display may turn off.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        subprocess.run([sys.executable, '-c', 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'], check=True)
        write(OUT / 'plan.json', [step[3] for step in steps])
        for i, task in enumerate(steps, start=1):
            model, ds, phase, _, target = task
            update(state, step=i, model=model, dataset=ds, phase=phase, child=None, detail='Preparing')
            if not complete(task):
                launch(task, state)
            else:
                print('Verified existing', target, flush=True)
            if phase == 'optics':
                subprocess.run([sys.executable, 'scripts/report_v16.py', model], check=True)
                (target.parent / 'SUITE_DONE.flag').write_text(datetime.now().isoformat())
        if not all(complete(t) for t in steps):
            raise RuntimeError('Some results are missing')
        update(state, status='finished', child=None, detail='All training and evaluation jobs complete')
        print('All jobs complete', flush=True)
    except BaseException as exc:
        traceback.print_exc()
        update(state, status='failed', child=None, detail=str(exc))
        sys.exit(1)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()


if __name__ == '__main__':
    main()
