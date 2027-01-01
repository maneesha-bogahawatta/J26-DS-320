"""Exploratory corroboration of visual candidates by same-recording sound."""
import json
from pathlib import Path
import numpy as np
from src import xd_audio_windows as aw
from src.foundation_io import sha256,write_json,write_csv

ROOT=aw.ROOT/'sound'
METHODS=('crowd','ready','sound_motion','sound_proposal','augmented')


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def clock(stop):
    # Mirror the existing 15 Hz observation sampler on a 24 FPS source.
    sample=0.
    last=-np.inf
    for i in range(round(stop*24)):
        t=i/24
        if t+1e-9>=sample:
            while sample<=t+1e-9:
                sample+=1/15
            if t-last>=.4-1e-8:
                yield t
                last=t


def strength(scores):
    if scores is None:
        return None
    cue=max(scores[k] for k in ('Screaming','Yell','Shout'))
    distraction=max(scores[k] for k in ('Music','Cheering','Laughter'))
    return float(cue) if cue>distraction else 0.


def corroborate(video,audio):
    result={k:[] for k in METHODS}
    last=-np.inf
    for row,s in zip(video,audio,strict=True):
        t=row['t']
        if t!=s['t'] or t<=last:
            raise ValueError('Audio clock mismatch')
        last=t
        score=strength(s['scores'])
        cue=score is not None and score>=.35
        motion=cue and row['ready']
        supporting=cue and row['support'] and (row['actor'] or row['watch'] or row['ready'])
        for key,fire in zip(METHODS,(row['crowd'],row['ready'],motion,supporting,row['crowd'] or supporting),strict=True):
            if fire and (not result[key] or t-result[key][-1]>=5-1e-9):
                result[key].append(t)
    return result


def extract():
    roster=aw.ROOT/'plan.json'
    write_json(ROOT/'plan.json',dict(roster=sha256(roster),code=sha256(__file__),decoder=sha256(aw.__file__),
        threshold=.35,primary='sound_motion',exploratory=True,training=False,
        model=aw.MODEL_SHA,mapping=sha256(aw.ROOT/'yamnet_class_map.csv'),audio_lag=.125))
    model=aw.Sound()
    for r in read(roster)['rows']:
        k=r['key']
        dest=ROOT/(k+'.json')
        if sha256(r['video'])!=r['digest']:
            raise ValueError('Recording changed')
        if not dest.exists():
            audio,ready=aw.decode(r['video'],r['stop'])
            seq=[]
            for t in clock(r['stop']):
                clip=aw.past(audio,ready,t)
                seq.append(dict(t=t,scores=None if clip is None else model(clip)))
            write_json(dest,seq)
        print(k,len(read(dest)),flush=True)


def combine():
    results=[]
    for r in read(aw.ROOT/'plan.json')['rows']:
        key=r['key']
        audio=read(ROOT/(key+'.json'))
        video=read(aw.ROOT/(key+'.json'))
        alerts=corroborate(video,audio)
        reference=[strength(x['scores']) for x in audio if 1<=r['stop']-x['t']<=3 and x['scores'] is not None]
        results.append(dict(key=key,positive=r['onset'] is not None,pair=r['pair'],seconds=r['stop'],
            ticks=len(video),available=sum(s['scores'] is not None for s in audio),
            reference_ticks=len(reference),reference_peak=max(reference,default=None),**alerts))
    pos=[r for r in results if r['positive']]
    neg=[r for r in results if not r['positive']]
    if len(pos)!=22 or len(neg)!=22 or [r['pair'] for r in pos]!=[r['pair'] for r in neg]:
        raise ValueError('Pair drift')
    table=[]
    for m in METHODS:
        leads=[r['seconds']-r[m][0] for r in pos if r[m]]
        n=sum(len(r[m]) for r in neg)
        table.append(dict(method=m,timely=sum(1<=l<=3 for l in leads),early=sum(l>3 for l in leads),
            late=sum(l<1 for l in leads),silent=len(pos)-len(leads),alarms=n,rate=n*3600/sum(r['seconds'] for r in neg)))
    write_json(ROOT/'events.json',results)
    write_csv(ROOT/'summary.csv',table)
    print(table)
    print([(sum(r['available'] for r in g),sum(r['ticks'] for r in g),
            sum(r['reference_peak'] is not None and r['reference_peak']>=.35 for r in g)) for g in (pos,neg)])


if __name__=='__main__':
    extract()
    if (aw.ROOT/'summary.csv').exists():
        combine()
