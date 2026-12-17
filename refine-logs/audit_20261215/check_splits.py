"""Match exact pixel duplicates after the configured 256px OpenCV resize. Run from repo root."""
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json, sys, csv
sys.path.insert(0, str(Path.cwd()))
import cv2
from seaslice.data import PAIRED_SPLITS, _match_pairs, _resize_to_square, _read_rgb_np

out = Path("refine-logs/audit_20261215")
cv2.setNumThreads(1)
def digest(f):
    return sha256(_resize_to_square(_read_rgb_np(f),256).tobytes()).hexdigest()
def identify(triple):
    x,y,n=triple
    return n, digest(x), digest(y)

rows = {}
with ThreadPoolExecutor(4) as pool:
    for d,parts in PAIRED_SPLITS.items():
        rows[d] = {s:list(pool.map(identify, _match_pairs(*paths))) for s,paths in parts.items()}
        print(d, {s:len(r) for s,r in rows[d].items()}, flush=True)

def keep_key(item,k):
    return item[1:] if k=='pair' else item[1 if k=='input' else 2]
def compare(a,b):
    return {k:sum(keep_key(item,k) in seen for item in b)
            for k in ['input','GT','pair'] for seen in [{keep_key(item,k) for item in a}]}

reports={}
with (out/'overlap_256.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.writer(f)
    w.writerow(['dataset','split','image','input_sha256','gt_sha256','same_input_in_earlier_splits','same_gt_in_earlier_splits'])
    for d,r in rows.items():
        previous_x,previous_y = defaultdict(list),defaultdict(list)
        report = {a+'->'+b:compare(r[a],r[b]) for a,b in combinations(['train','val','test'],2)}
        for s in ['train','val','test']:
            n_hit=0
            for name,x,y in r[s]:
                if x in previous_x or y in previous_y:
                    w.writerow([d,s,name,x,y,'|'.join(previous_x.get(x,[])),'|'.join(previous_y.get(y,[]))])
                    n_hit+=1
            if s=='test':
                report['test_input_or_gt_seen_in_train_or_val']=n_hit
                report['unique_test_inputs']=len(set(z[1] for z in r[s]))
            for name,x,y in r[s]:
                previous_x[x].append(s+'/'+name)
                previous_y[y].append(s+'/'+name)
        reports[d]=report
        print(d,report)
reports['cross_dataset_train_test'] = {a+'->'+b:compare(r['train'],q['test']) for a,r in rows.items() for b,q in rows.items() if a!=b}
print(reports['cross_dataset_train_test'])
(out/'split_counts.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf8')
