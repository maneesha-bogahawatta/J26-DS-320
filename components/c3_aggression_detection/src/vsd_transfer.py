"""Frozen VSD audio ranker on XD segment proxies. No fitting or selection on XD."""
import json
import numpy as np
from src.vsd_rank import OUT,features,alarms,classify
from src import xd_audio_windows as aw
from src.foundation_io import sha256,write_json,write_csv


def signature(emb):
    # Approximate near-copy screen across four successive 1 s embeddings.
    z = emb.astype(np.float32)
    z /= np.maximum(1e-8,np.linalg.norm(z,axis=1,keepdims=True))
    return np.hstack([z[j:len(z)-3+j] for j in range(4)])/2


def run():
    model = aw.Sound().session
    plan = aw.ROOT/'plan.json'
    rows = json.loads(plan.read_text())['rows']
    data = []
    for r in rows:
        if sha256(r['video'])!=r['digest']:
            raise ValueError('Modified input')
        audio,ready = aw.decode(r['video'],r['stop'])
        xs = []
        for t in range(1,int(np.ceil(r['stop']))):
            x = aw.past(audio,ready,t)
            if x is None:
                xs.append(None)
            else:
                xs.append(model.run(['output_1'],{model.get_inputs()[0].name:x})[0][0])
        if any(x is None for x in xs[1:]) or len(xs)<4:
            raise ValueError('Audio gap '+r['key'])
        lag = int(xs[0] is None)
        data.append((r,np.stack(xs[lag:]),lag))
    fits = json.loads((OUT/'fit.json').read_text())['fits']
    weights = np.mean([f['weights'] for f in fits],axis=0)
    threshold = np.mean([f['threshold'] for f in fits])
    train = json.loads((OUT/'index.json').read_text())['rows']
    bank = np.vstack([signature(np.load(OUT/(k+'.npy'))) for k,v in train.items() if v['ticks']>=4])
    result = []
    for r,emb,lag in data:
        sig = signature(emb)
        similarity = float((sig@bank.T).max())
        ts = [t+lag for t in alarms(features(emb)@weights,threshold)]
        first = ts[0] if ts else None
        status = 'control' if r['onset'] is None else classify(first,r['onset'])
        result.append(dict(key=r['key'],group=r['group'],onset=r['onset'],status=status,
                           alarms=len(ts),first=first,seconds=len(sig),similarity=similarity))
    neg = [r for r in result if r['status']=='control']
    n = sum(r['alarms'] for r in neg)
    seconds = sum(r['seconds'] for r in neg)
    stats = {s:sum(e['status']==s for e in result) for s in ('timely','early','late','silent')}
    stats.update(alarms=n,seconds=seconds,per_hour=n*3600/seconds,max_similarity=max(e['similarity'] for e in result))
    write_csv(OUT/'transfer.csv',result)
    write_json(OUT/'transfer.json',dict(stats=stats,fit=sha256(OUT/'fit.json'),plan=sha256(plan),code=sha256(__file__)))
    print(stats)


if __name__=='__main__':
    run()
