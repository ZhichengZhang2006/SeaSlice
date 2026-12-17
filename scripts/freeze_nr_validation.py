"""Freeze a disjoint, input-only DUO subset before scoring any model."""
from pathlib import Path
from hashlib import sha256
import json,sys
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from seaslice.data import (PAIRED_SPLITS, UNPAIRED_SPLITS, _list_images,
                            _read_rgb_np, _resize_to_square, DATASET_ROOT)

DEST=Path('refine-logs/duo_validation_v1.json')
DUO=Path(DATASET_ROOT).parent/'DUO/DUO/images/train'


def fingerprint(path):
    a=_resize_to_square(_read_rgb_np(str(path)),256)
    grey=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    freq=cv2.dct(cv2.resize(grey,(32,32),interpolation=cv2.INTER_AREA).astype('float32'))[:8,:8].flatten()[1:]
    ph=int.from_bytes(np.packbits(freq>np.median(freq)).tobytes(),'big')
    return sha256(a.tobytes()).hexdigest(),ph


def main():
    cv2.setNumThreads(1)
    folders=[p for db in PAIRED_SPLITS.values() for pair in db.values() for p in pair]+list(UNPAIRED_SPLITS.values())
    files=[Path(folder)/n for folder in folders for n in _list_images(folder)]
    assert len(files)>=2*(890+1620+4279+2185+5550)+435
    with ThreadPoolExecutor(3) as pool:
        keys=list(pool.map(fingerprint,files))
    print('indexed',len(keys),flush=True)
    exact=set(k for k,_ in keys)
    hashes=[h for _,h in keys]
    images=sorted(_list_images(str(DUO)),key=lambda n:sha256(('SeaSlice-DUO-v1/'+n).encode()).digest())
    chosen=[]
    for n in images:
        path=DUO/n
        k,h=fingerprint(path)
        if k in exact or any(bin(h^t).count('1')<=8 for t in hashes):
            continue
        if any(abs(int(path.stem)-int(Path(row['file']).stem))<10 for row in chosen):
            continue
        chosen.append(dict(file=n,sha256=sha256(path.read_bytes()).hexdigest(),rgb256=k,phash=hex(h)))
        hashes.append(h)
        exact.add(k)
        if len(chosen)==120:break
    assert len(chosen)==120
    result=dict(dataset='DUO/images/train',version=1,excluded_files=len(keys),
                index_digest=sha256(''.join(sorted(k for k,_ in keys)).encode()).hexdigest(),
                images=chosen)
    if DEST.exists():
        assert json.loads(DEST.read_text())==result,'Existing lock differs, inspect dataset provenance'
    else:
        with DEST.open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2)
    print('verified',DEST,len(chosen))


if __name__=='__main__':
    main()
