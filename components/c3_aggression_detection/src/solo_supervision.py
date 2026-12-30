"""Offline role attribution from publisher side labels and linked tracks."""
from collections import Counter
import numpy as np
from src import solo_pose as solo, dyad_supervision as sup
from src.foundation_io import sha256

iv=sup.inp.iv


def workbook():
    events=iv.workbook()
    import xlrd
    sheets=xlrd.open_workbook(str(iv.DATA/'labels.xls')).sheets()
    for e in events:
        j,i=map(int,e['uid'].split('-'))
        s=sheets[j]
        if s.cell_value(1,9-j)!='Main actor (left=0, right=1)' or s.cell_value(i,1-j)!=e['key']:
            raise ValueError('Role column mismatch')
        value=s.cell_value(i,9-j)
        if value not in (0,1,-1,''):
            raise ValueError('Unexpected actor')
        e['side']=int(value) if value in (0,1) else None
    return events


def main_id(frames,event,pair,fps):
    # Use only for retrospective training or scoring. Reject conflicting sides.
    votes=set()
    if event['side'] is None:
        return None
    for f in frames:
        if not event['start']<=round(f['t']*fps)<=min(event['end'],event['start']+1.2*fps):
            continue
        selected=sup.assign(f,np.array(event['box']))
        if not selected or selected[1]!=pair:
            continue
        a,b=sorted(pair,key=lambda i:sum(f['boxes'][i][[0,2]]))
        left,right=f['boxes'][a],f['boxes'][b]
        if (right[0]+right[2]-left[0]-left[2])*.5<.1*max(left[3]-left[1],right[3]-right[1]):
            continue
        votes.add((a,b)[event['side']])
    return next(iter(votes)) if len(votes)==1 else None


def labels(frames,events,fps,obs):
    _,pairs=sup.targets(frames,events,fps)
    actors={e['uid']:main_id(frames,e,pairs[e['uid']],fps) for e in events
            if e['uid'] in pairs and e['action'] in sup.PHYSICAL}
    rows=[]
    for j,(t,people) in enumerate(obs):
        if t+3>frames[-1]['t'] or any(e['start']/fps-1<t<=e['end']/fps for e in events):
            continue
        ahead=[e for e in events if 1<=e['start']/fps-t<=3]
        if not ahead:
            rows.extend(dict(j=j,i=i,kind='quiet',x=x,uid=None) for i,x in people.items())
            continue
        if len(ahead)!=1:
            continue
        e=ahead[0]
        uid=e['uid']
        pair=pairs.get(uid)
        if pair is None:
            continue
        actor=actors.get(uid)
        physical=e['action'] in sup.PHYSICAL
        if physical and actor not in people:
            continue
        for i in pair:
            if i in people:
                kind=('main' if actor==i else 'partner') if physical else 'social'
                rows.append(dict(j=j,i=i,kind=kind,x=people[i],uid=uid))
    return rows,dict(physical=len([e for e in events if e['action'] in sup.PHYSICAL]),
            sided=sum(e['side'] is not None for e in events if e['action'] in sup.PHYSICAL),
            attributed=sum(a is not None for a in actors.values()),
            usable=len({r['uid'] for r in rows if r['kind']=='main'}))


def data():
    bank=sup.prepare()
    events=workbook()
    counts=Counter()
    for k,v in bank.items():
        with np.load(sup.inp.UT/(k+'.npz')) as z:
            fps=float(z['fps'])
        v['obs']=list(solo.observe(v['frames']))
        v['rows'],stats=labels(v['frames'],[e for e in events if e['key']==k],fps,v['obs'])
        counts.update(stats)
    return bank,dict(counts)
