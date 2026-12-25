"""Causal paired comparison of the repeated-bout watch and the motion veto."""
import math
import cv2
from src import field_cache, entry_veto, bout_watch, semantic_union
from src.foundation_io import sha256,write_json,write_csv

ROOT=bout_watch.ROOT/'union'
read=bout_watch.d.read


def timer(signals,proposals,delay=3.):
    """Alert at the first *observed* tick after expiry. No backward timestamp adjustment."""
    start=last=segment=None
    outputs=[]
    for t,scene,*_ in signals:
        if last is not None and t<=last:
            raise ValueError('Timestamp')
        if last is None or t-last>.5 or segment!=scene:
            start=None
        if start is not None and t-start>=delay-1e-9:
            outputs.append(t)
            start=None
        if t in proposals:
            start=t
        last,segment=t,scene
    return outputs


def union(a,b):
    return semantic_union.merge(a,b,lambda t:True)


def run():
    cv2.setNumThreads(1)
    watch=bout_watch.ROOT/'events.json'
    ref=bout_watch.d.OUT/'crossing/results.json'
    sensors=bout_watch.field_fusion.ROOT/'events.json'
    write_json(ROOT/'plan.json',dict(script=sha256(__file__),inputs=[sha256(p) for p in (watch,ref,sensors)],
          primary='veto_guarded',timer_s=3.,delay_s=.2,cooldown_s=5.,exploratory=True))
    bank={x['key']:x for x in read(ref)}
    sensed={x['key']:x for x in read(sensors)}
    sources=field_cache.sources()
    results=[]
    variants=('V1','veto','actor_veto','watch','timer','guarded','timer_guarded',
              'veto_watch','veto_timer','veto_guarded','veto_timer_guarded','fast_watch','fast_guarded')
    for w in read(watch):
        k=w['key']
        r=bank[k]
        if any(w[a]!=r[a] for a in ('cohort','contact','seconds')) or r['fold']!=sensed[k]['fold']:
            raise ValueError('Mismatched sources')
        item={a:r[a] for a in ('key','fold','cohort','contact','seconds','V1','veto','actor_veto')}
        seq=sensed[k]['signals']
        if r['times']!=[v[0] for v in seq]:
            raise ValueError('Clock drift')
        item['watch']=w['appearance']
        item['timer']=timer(seq,w['repeat'])
        meta=sources[k]
        ticks=sorted(set(item['timer']+item['watch']))
        raw=entry_veto.b.extract(meta['video'],meta['digest'],meta.get('start',0.),ticks)
        stats={t:entry_veto.b.evidence(raw[t]) for t in ticks}
        item['motion']=[dict(t=t,stats=stats[t]) for t in ticks]
        for m,n in (('watch','guarded'),('timer','timer_guarded')):
            item[n]=[t for t in item[m] if entry_veto.accept(True,stats[t])]
        for m in ('watch','timer','guarded','timer_guarded'):
            item['veto_'+m]=union(item['veto'],item[m])
        for m in ('watch','guarded'):
            item['fast_'+m]=union(item['actor_veto'],item[m])
        results.append(item)
    pos=[r for r in results if r['cohort']=='fight']
    neg=[r for r in results if r['cohort'] in ('main','extra','fresh')]
    if len(pos)!=26 or len(neg)!=68 or len(set(r['key'] for r in results))!=113:
        raise ValueError('Roster')
    table=[]
    seconds=sum(r['seconds'] for r in neg)
    for m in variants:
        leads=[r['contact']-r[m][0] for r in pos if r[m]]
        false=sum(len(r[m]) for r in neg)
        early=sum(t<r['contact']-3.2 for r in pos for t in r[m])
        duration=seconds+sum(max(0.,r['contact']-3.2) for r in pos)
        table.append(dict(method=m,raw=sum(1<=v<=3 for v in leads),hits200=sum(1.2<=v<=3.2 for v in leads),
              early_first=sum(v>3.2 for v in leads),late=sum(v<1.2 for v in leads),silent=26-len(leads),
              alarms=false,rate=false*3600/seconds,premature_all=early,offtarget_rate=(early+false)*3600/duration,
              more19=None if m.startswith('veto') or m=='V1' else sum(len(r[m]) for r in results if r['cohort']=='actor_only')))
    write_csv(ROOT/'summary.csv',table)
    write_json(ROOT/'results.json',results)
    print((ROOT/'summary.csv').read_text())


if __name__=='__main__':
    run()
