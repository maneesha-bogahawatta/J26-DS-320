"""Out-of-window normal calibration. Preserve original five trained heads."""
import cv2
import torch
import io
import csv
from src import motion_tiles as m
from src.transition_agreement import merge
from src.foundation_io import write_json,write_csv,write_new,sha256

OUT=m.OUT/'background'


def extract():
    cv2.setNumThreads(1)
    ns=m.prior.n.ns
    rows=ns.plan()
    if rows!=m.read(ns.OUT/'plan.json')['rows']:
        # JSON stores interval tuples as lists.
        import json
        if json.loads(json.dumps(rows))!=m.read(ns.OUT/'plan.json')['rows']:
            raise ValueError('Training plan changed')
    engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    cache={}
    for r in rows:
        k=r['key']
        path=OUT/(k+'.pt')
        if not path.exists():
            pieces=[]
            for a,b in r['windows']:
                times=[a+.4*j for j in range(int((b-a)*2.5))]
                obs=m.fc.extract(dict(r,times=times),engine)
                _,x,_=m.regions(torch.from_numpy(obs['v']),torch.tensor(obs['valid']),
                               torch.tensor(obs['segment']),torch.tensor(times,dtype=torch.double))
                pieces.append(x)
            buf=io.BytesIO()
            torch.save(dict(digest=r['digest'],tiles=torch.cat(pieces) if pieces else torch.empty(0,9,12,12)),buf)
            write_new(path,buf.getvalue())
        saved=torch.load(path,weights_only=True,map_location='cpu')
        if saved['digest']!=r['digest']:
            raise ValueError('Media drift')
        cache[k]=saved['tiles']
        print(k,len(cache[k]),flush=True)
    write_json(OUT/'hashes.json',{k:sha256(OUT/(k+'.pt')) for k in cache})
    return cache


def run():
    torch.set_num_threads(1)
    write_json(OUT/'plan.json',dict(code=sha256(__file__),posthoc=True,
        cutoff='max of dev normal and expanded normal training sections',strict=True))
    cache=extract()
    events=m.read(m.OUT/'events.json')
    with (m.OUT/'counterfactuals.csv').open() as f:
        proposals=list(csv.DictReader(f))
    levels=[]
    for i in range(5):
        s=torch.load(m.OUT/f'fold{i}.pt',weights_only=True,map_location='cpu')
        if set(cache)-set(s['train']):
            raise ValueError('Overlap')
        nets=[]
        for state in s['models']:
            net=m.network()
            net.load_state_dict(state)
            nets.append(net.eval())
        scores=m.predict(nets,torch.cat(list(cache.values())))
        level=max(s['level'],scores.max().item())
        levels.append(level)
        for r in events:
            if r['fold']!=i:
                continue
            points=[q for q in proposals if q['key']==r['key'] and int(q['fold'])==i]
            if len(points)!=sum(v>s['level'] for v in r['values']):
                raise ValueError('Proposal count')
            accepted=[float(q['t']) for q in points if float(q['score'])>level
                      and max(float(q['repeat']),float(q['reverse']))<=0]
            r['calibrated']=merge(accepted)
            r['combined']=merge(r['contrast'],accepted)
    write_json(OUT/'levels.json',levels)
    hours=sum(r['seconds'] for r in m.read(m.prior.pc.OUT/'plan.json')['rows'])/3600
    summary=[]
    for name in ('calibrated','combined'):
        pos=[r for r in events if r['contact'] is not None]
        neg=[r for r in events if r['contact'] is None]
        def status(r):
            return m.prior.cohort.classify(r['contact'],next(iter(r[name]),None))
        counts=[sum(len(r[name]) for r in neg if r['fold']==i) for i in range(5)]
        summary.append(dict(model=name,**{s:sum(status(r)==s for r in pos) for s in ('timely','premature','late','no_precontact')},
          rescued=sum(r['silent'] and status(r)=='timely' for r in pos),counts=counts,
          assigned=sum(len(r[name]) for r in neg if r['assigned'])/hours,
          mean=sum(counts)/(5*hours),worst=max(counts)/hours))
    write_csv(OUT/'summary.csv',summary)
    print(levels,summary)


if __name__=='__main__':
    run()
