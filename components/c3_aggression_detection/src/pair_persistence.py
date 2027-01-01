"""Compare isolated peaks with sustained evidence for the exact same pair."""
import numpy as np
from src import pair_rank_trial as trial,pair_rank as pr
from src.foundation_io import sha256,write_json,write_csv

ROOT=trial.ROOT/'persistence_v2'
read=trial.read


def sequence(z,model):
    tracker=pr.dyad.Tracker()
    last={}
    old_scores={}
    results=[]
    rows=z['observed']
    offsets=z['offsets']
    for t,c,i,j in zip(z['times'],z['segment'],offsets[:-1],offsets[1:],strict=True):
        current=tracker.step(float(t),int(c),rows[i:j])['pairs']
        now={pair:x[pr.INDEX] for pair,(x,n) in current.items()}
        scores={pair:pr.score(model,np.r_[x,x-last[pair]][None]) for pair,x in now.items() if pair in last}
        shared=set(old_scores)&set(scores)
        sustained=max((min(scores[p],old_scores[p]) for p in shared),default=None)
        change=max((scores[p]-old_scores[p] for p in shared),default=None)
        results.append((float(t),max(scores.values(),default=None),sustained,change))
        last,old_scores=now,scores
    return results


def select(seq,index,level):
    times=[]
    for row in seq:
        if row[index] is not None and row[index]>level and (not times or row[0]-times[-1]>=5-1e-9):
            times.append(row[0])
    return times


def main():
    write_json(ROOT/'plan.json',dict(code=sha256(__file__),source=sha256(trial.ROOT/'events.json'),
            primary='same pair minimum of two adjacent scores',secondary='same pair score increase',
            calibration='maximum development negative',posthoc=True))
    directories=(trial.rp.det.OUT,trial.dr.OLD.extra.ROOT,trial.rp.ROOT)
    paths={k:(d/(k+'.npz'),h) for d in directories for k,h in read(d/'hashes.json').items()}
    main_rows=read(trial.ROOT/'events.json')
    restart=read(trial.rp.ROOT.parent/'plan.json')['rows']
    output=[]
    later=[]
    patterns=[]
    for fold in range(5):
        model=read(trial.ROOT/f'fold{fold}.json')
        def compute(k):
            p,h=paths[k]
            if sha256(p)!=h:
                raise ValueError('Corrupt cache')
            with np.load(p,allow_pickle=False) as z:
                return sequence(z,model)
        dev=[v for k in model['dev'] if not k.startswith('pos_') for v in compute(k)]
        levels={j:max(v[j] for v in dev if v[j] is not None) for j in (1,2,3)}
        if abs(levels[1]-model['level'])>1e-8:
            raise ValueError('Dev drift')
        keys={r['key'] for r in main_rows+restart if r['fold']==fold}
        if keys&set(model['train']+model['dev']):
            raise ValueError('Leakage')
        features={k:compute(k) for k in sorted(keys)}
        def times(seq):
            return {name:select(seq,j,levels[j]) for j,name in enumerate(('peak','sustained','change'),1)}
        for r in main_rows:
            if r['fold']!=fold:
                continue
            seq=[v for v in features[r['key']] if r['contact'] is None or v[0]<r['contact']]
            a=times(seq)
            if a['peak']!=r['ranking']:
                raise ValueError('Candidate mismatch')
            for t in a['peak']:
                patterns.append(dict(key=r['key'],t=t,previous_above=any(
                    v[0]==t and v[2] is not None and v[2]>levels[1] for v in seq)))
            output.append(dict(**r,**a))
        for r in restart:
            if r['fold']!=fold:
                continue
            all_alarms=times(features[r['key']])
            for window in r['episodes']:
                entry=dict(key=r['key'],**window)
                for mode,alarms in all_alarms.items():
                    t=next((x for x in alarms if window['clear']<=x<window['contact']),None)
                    entry[mode]=trial.rp.rc.v1.ref.classify(window['contact'],None if t is None else t+.2)
                later.append(entry)
    table=[dict(**trial.first_hits(output,mode),restart_hits=sum(x[mode]=='timely' for x in later))
           for mode in ('peak','sustained','change')]
    write_csv(ROOT/'comparison.csv',table)
    write_json(ROOT/'control_peaks.json',patterns)
    write_json(ROOT/'events.json',output)
    write_csv(ROOT/'restarts.csv',later)
    print(table,patterns)


if __name__=='__main__':
    main()
