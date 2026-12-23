"""Fresh V1 challenge. No fitting. Fixed short and longer complete UBI validation controls."""
from pathlib import Path
import json
import argparse
import hashlib
from src import dyad_confirm as cf, new_source_cpu as cpu
from src.foundation_io import sha256,write_json

ROOT=cf.dr.inp.ROOT/'controls'
read=cf.dr.read


def available():
    prior=set()
    for f in Path('outputs').glob('**/benchmark.json'):
        if ROOT in f.parents:
            continue
        for r in read(f).get('contexts',[]):
            prior.update((r.get('group'),r.get('video_id'),r.get('content_sha256')))
    earlier=set(cf.dr.rp.streams()[0])
    selected=[]
    for r in cpu.p.load_locked(cpu.p.LOCKED):
        if (r['split']!='val' or r['annotation_status']!='weak' or json.loads(r['intervals']) or
                not r['video_id'].startswith('n_') or r['video_id'] in earlier or
                {r['video_id'],r['leakage_group'],r['content_sha256']}&prior or not Path(r['video']).is_file()):
            continue
        selected.append(dict(video_id=r['video_id'],video=r['video'],group=r['leakage_group'],duration=float(r['duration_s']),
                             content_sha256=r['content_sha256'],role='evaluation',onset=None))
    return sorted(selected,key=lambda r:hashlib.sha256(('entry-19:'+r['video_id']).encode()).digest())


def plan():
    pool=available()
    short=[v for v in pool if v['duration']==16.][:10]
    long=[next(v for v in pool if v['duration']==s) for s in (368.,528.)]
    all_rows=short+long
    if any(len({v[key] for v in all_rows})!=12 for key in ('video_id','group','content_sha256')):
        raise ValueError('Insufficient unique groups')
    p=cf.dr.OLD.base.dt.b.DEFAULT/'0'/'v1'/'experimental_head.pt'
    if sha256(p)!=read(p.parents[1]/'receipt.json')['sha']:
        raise ValueError('Model receipt')
    write_json(ROOT/'plan.json',dict(stages=[short,long[:1],long[1:]],pool=len(pool),locked=sha256(cpu.p.LOCKED),
            selection='stable SHA order by duration',primary='V1 entry',reference='V1',fold=0,
            v1=sha256(p),code=sha256(__file__),gate=sha256(cf.__file__),detector=cf.dr.inp.det.SHA,
            primary_controls='All three stages',manual=False,used_for_fit=False))


def extract(stage):
    if not (ROOT/'plan.json').exists():
        plan()
    protocol=read(ROOT/'plan.json')
    if (protocol['locked']!=sha256(cpu.p.LOCKED) or protocol['gate']!=sha256(cf.__file__)
            or protocol['code']!=sha256(__file__)):
        raise ValueError('Protocol changed')
    folder=ROOT/str(stage)
    rows=[{k:v for k,v in r.items() if k!='duration'} for r in protocol['stages'][stage]]
    if (folder/'features/encoding.json').is_file():
        cf.dr.OLD.base.dt.it.study.bundle(folder)
        return
    cpu.export_roster(rows,read(cpu.p.SOURCE),folder)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',type=int,choices=(0,1,2))
    extract(p.parse_args().stage)
