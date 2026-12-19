"""Do held-out scores rank imminent contact above earlier moments with similar visibility?"""
import numpy as np
import torch

from src import local_flow_trial as t
from src.foundation_io import write_json,write_csv,sha256


def ordering(values,lead,visible):
    def concordance(a,b):
        if not len(a) or not len(b):
            return None
        return float((np.mean(a[:,None]>b)+.5*np.mean(a[:,None]==b)))
    window=(lead>=1)&(lead<=3)
    earlier=lead>3
    return dict(all_pairs=concordance(values[window],values[earlier]),
                supported_pairs=concordance(values[window&visible],values[earlier&visible]),
                target=int(window.sum()),target_supported=int((window&visible).sum()),
                early=int(earlier.sum()),early_supported=int((earlier&visible).sum()))


def run():
    torch.set_num_threads(1)
    protocol,_,cache,_,visual,local,_=t.prepare(False)
    if protocol!=t.RAW.read(t.ROOT/'protocol.json'):
        raise ValueError('Protocol drift')
    heads=t.RAW.read(t.ROOT/'frozen.json')
    results=t.RAW.read(t.ROOT/'results.json')
    comparison=[]
    detail=[]
    for i in range(5):
        keys=protocol['plan']['folds'][i][2]
        for mode in t.MODES:
            path=t.ROOT/f'{mode}{i}.pt'
            if sha256(path)!=heads[path.name]:
                raise ValueError('Changed checkpoint')
            m=torch.load(path,weights_only=True,map_location='cpu')
            if set(keys)&set(m['train']+m['dev']):
                raise ValueError('Overlapping recording')
            _,scores=t.infer(m,keys,cache,visual,local)
            for k,s in zip(keys,scores,strict=True):
                with np.load(t.flow.OUT/(k+'.npz'),allow_pickle=False) as z:
                    visible=z['features'][:,0]>0
                    lead=cache[k][3]['contact_s']-z['times']
                comparison.append(dict(source=k,fold=i,mode=mode,
                                      **ordering(np.array(s),lead,visible)))
    summary={}
    for mode in t.MODES:
        rr=[r for r in comparison if r['mode']==mode]
        if len(set(r['source'] for r in rr))!=26:
            raise ValueError('Missing sources')
        grouped={}
        for name in ('all_pairs','supported_pairs'):
            eligible=[r[name] for r in rr if r[name] is not None]
            grouped[name]=dict(recordings=len(eligible),average=float(np.mean(eligible)),
                               median=float(np.median(eligible)))
        matched=[r['all_pairs'] for r in rr if r['supported_pairs'] is not None]
        grouped['same_sources_unrestricted']=float(np.mean(matched))
        summary[mode]=grouped
    for mode,rows in results['records'].items():
        for r in rows:
            first=next(iter(r['warnings']),None)
            lead_s=r['contact_s']-first if r['contact_s'] is not None and first is not None else None
            detail.append(dict(mode=mode,source=r['source'],fold=r['fold'],contact_s=r['contact_s'],
                               first_warning=first,lead_s=lead_s,decision=t.audit.outcome(r),total=len(r['warnings'])))
    write_json(t.ROOT/'ordering.json',summary)
    write_csv(t.ROOT/'ordering.csv',comparison)
    write_csv(t.ROOT/'first_warnings.csv',detail)
    print(summary)


if __name__=='__main__':
    run()
