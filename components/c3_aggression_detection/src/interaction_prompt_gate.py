"""Causal visual checks at frozen order-ranker proposals. Exploratory only."""
from pathlib import Path
import torch
from torch.nn import functional as F
from src import ubi_clock_joint as j, common_controls as common, dyad_features as df, caption_bridge as cb
from src.foundation_io import sha256,write_csv,write_json

u=j.u
read=u.read
OUT=j.OUT/'interaction_gate'
PAIRS=[
    ('two people confronting each other face to face','two people calmly talking face to face'),
    ('two people moving aggressively towards each other','two people walking past each other'),
    ('a person raising a fist towards another person','a person waving hello to another person'),
    ('two people squaring up to fight','two people standing together peacefully')]
MODES=('linked','language','rising','grounded')


def axes():
    text=[dict(text=prefix+p) for prefix in ('a photo of ','security camera footage of ')
          for pair in PAIRS for p in pair]
    vectors=cb.encode(text).reshape(2,len(PAIRS),2,-1)
    return F.normalize(vectors[:,:,0]-vectors[:,:,1],dim=2).mean(0)


def signals(rows,scenes,times,x,axes):
    if len(rows)!=len(scenes) or len(rows)!=len(x) or len(x)!=len(times) or not torch.isfinite(x).all():
        raise ValueError('Misaligned source')
    tracker=df.Tracker()
    start=0
    similarity=F.normalize(x.double())@axes.T
    out={}
    for i,t in enumerate(times):
        if i and (scenes[i]!=scenes[i-1] or t-times[i-1]>.6):
            start=i
        frame=tracker.step(t,scenes[i],rows[i])
        linked=any(n and z[0]<=.25 for z,n in frame['pairs'].values())
        margin=similarity[i]
        language=bool((margin>0).sum()>=3)
        rising=False
        if i-start>=4:
            base=similarity[max(start,i-7):i-1].mean(0)
            rising=bool(((margin>0)&(margin>base)).sum()>=3)
        out[t]=dict(people=len(frame['boxes']),linked=linked,language=language,rising=rising,
                    grounded=linked and rising,votes=int((margin>0).sum()))
    return out


def run():
    torch.set_num_threads(1)
    original=j.OUT/'events.json'
    write_json(OUT/'protocol.json',dict(script=sha256(__file__),prior=sha256(original),prompts=PAIRS,
        source='redid',primary='grounded',geometry='linked within one mean body height',
        vote='3/4 positive and increasing',posthoc=True,unchanged_player=True))
    axis=axes()
    write_json(OUT/'axes.json',axis.tolist())
    plan,_,bank,labels=u.tr.fit.prepare()
    bank.update(u.tr.fit.d.backgrounds())
    rows=read(original)
    sources=u.rec.m.fc.sources()
    controls={r['key']:r for r in read(common.pc.OUT/'plan.json')['rows']}
    tracker={}
    points=[]
    for r in rows:
        k,i=r['key'],r['fold']
        train,dev,held=u.tr.fit.d.dt.partitions(plan,i)
        if k in train+dev or r['contact'] is not None and (k not in held or labels[k]!=r['contact']):
            raise ValueError('Split drift')
        if r['redid'] and k not in tracker:
            source=sources[k]
            context=controls.get(k,dict(key=k,digest=source['digest'],cohort='main'))
            x,t=bank[k]
            if t!=source['times'] or context['digest']!=source['digest'] or (r['contact'] and max(t)>=r['contact']):
                raise ValueError('Source drift')
            scenes,obs=common.load_pose(context,t)
            tracker[k]=signals(obs,scenes,t,x,axis)
        for t in r['redid']:
            points.append(dict(key=k,fold=i,t=t,**tracker[k][t]))
        for n in MODES:
            r[n]=[t for t in r['redid'] if tracker[k][t][n]]
            r[n+'_union']=u.rec.merge(r['motion_only_guard'],r[n])
    result=u.rec.evaluate(rows,['motion_only_guard','redid',*MODES,*[n+'_union' for n in MODES]])
    write_csv(OUT/'points.csv',points)
    write_json(OUT/'results.json',result)
    write_json(OUT/'events.json',rows)
    for r in result:
        print(r['model'],r['timely'],r['premature'],r['counts'],r['mean'],r['worst'])


if __name__=='__main__':
    run()
