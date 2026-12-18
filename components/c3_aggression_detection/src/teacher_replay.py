"""Paired, exploratory checks on the frozen CPU results, including scene controls."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from src import actor_student as student, direction_trial as dt, semantic_union as u
from src.direction_trial import ROOT, OUT, raw, ir, it, sp, write_json, sha256

DEST = ROOT/'checks'
STREAMS = ('V1','change','union','V1_change','union_change','expanded')
FILTERS = ('all','context','still','motion')


def replay_row(row, streams, passes):
    # Independent merge. A vetoed proposal does not start a shared cooldown.
    warnings = []
    for t in sorted(set(t for stream in streams for t in stream)):
        if passes(t) and (not warnings or warnings[-1]+5 <= t+1e-9):
            warnings.append(t)
    result = u.row_for(row,row,warnings)
    # Branch-specific model coverage cannot represent the merged policy.
    result.pop('covered',None)
    result.pop('decisions',None)
    return result


def relative(x):
    # No static similarity. Contrast the most recent 3 samples with the previous 5.
    v = torch.cat([x.new_zeros(1,x.size(1)),x.cumsum(0)])
    i = torch.arange(1,len(x)+1)
    j = (i-3).clamp_min(0)
    k = (j-5).clamp_min(0)
    d = (v[i]-v[j])/(i-j)[:,None] - (v[j]-v[k])/(j-k).clamp_min(1)[:,None]
    d[:3] = 0
    return d / d.norm(dim=1,keepdim=True).clamp_min(.05)


def match(rows, expected):
    refs = {r['source']:r for r in expected}
    if len(rows)!=len(refs) or set(refs)!={r['source'] for r in rows}:
        raise ValueError('Incomplete replay')
    for r in rows:
        for field in ('warnings','fold','contact_s','start_s','end_s'):
            if r[field]!=refs[r['source']][field]:
                raise ValueError('Replay disagreement '+field+' '+r['source'])


def restore(folder, name, i):
    return torch.load(folder/f'{name}{i}.pt',weights_only=True,map_location='cpu')


def run(out):
    roster,plan,video,cache,semantic,signed = dt.prepare()
    frames = {r['key']:r for r in raw.read(ROOT/'frames.json')}
    looks = {k:u.smooth(F.normalize(v[2])) for k,v in cache.items()}
    motion = {k:relative(F.normalize(v[2])) for k,v in cache.items()}
    vbank = {k:it.representation(v[2]) for k,v in video.items()}
    reports = {s+'_'+f:[] for s in STREAMS for f in FILTERS}
    refs = {k:[] for k in ('V1','vj','clip','change','signed','unsigned')}
    static_pass, event_scores, threshold = {}, {}, []
    for i in range(5):
        fit,dev,ids = dt.partitions(plan,i)
        pos = [k for k in fit if cache[k][3]['contact_s'] is not None]
        neg = [k for k in fit if k not in pos]
        # Student used only positive training examples. Include all unused normal
        # training sources in an additional threshold stress test.
        student_head = restore(student.DEST,'change',i)
        used, axes = student.learn(fit,cache)
        if used!=student_head['used'] or not torch.equal(axes['contrast'],student_head['axis']):
            raise ValueError('Teacher drift')
        dev_data,dev_scores = student.predict(cache,dev,student_head)
        more_data,more_scores = student.predict(cache,neg,dict(student_head,train=used))
        level,_ = sp.calibrate((dev_data[0]+more_data[0],dev_data[1]|more_data[1]),dev_scores+more_scores)
        threshold.append(dict(fold=i, original=student_head['level'], expanded=level))
        data,scores = student.predict(cache,ids,student_head)
        replay = dict(V1=ir.v1(video,ids,i),change=raw.evaluate(data,scores,student_head['level'])[1],
                      expanded=raw.evaluate(data,scores,level)[1])
        for name,folder,inputs,bank,head in [
            ('vj',ir.DEFAULT,video,vbank,'interval'), ('clip',OUT,cache,semantic,'interval'),
            ('signed',dt.DEST,cache,signed,'signed'), ('unsigned',dt.DEST,cache,
             {k:signed[k].abs() for k in ids},'unsigned')]:
            m = restore(folder,head,i)
            if set(m['train']) & set(dev+ids):
                raise ValueError('Training overlap')
            replay[name] = raw.evaluate(*it.score(inputs,bank,ids,m),m['level'])[1]
        for name in refs:
            refs[name].extend(dict(r,fold=i) for r in replay[name])
        pairs = [(u.library(pos,view,frames),u.library(neg,view,frames)) for view in (looks,motion)]
        sources = {name:{r['source']:r for r in rows} for name,rows in replay.items()}
        for k in ids:
            times = frames[k]['times']
            appearance = u.context_score(looks[k],*pairs[0]).numpy()
            change = u.context_score(motion[k],*pairs[1]).numpy()
            static_pass[k] = bool(appearance[0]>0)
            base = dict(sources['change'][k],fold=i)
            w = {name:rows[k]['warnings'] for name,rows in sources.items()}
            union = [w['clip'],w['vj']]
            streams = dict(V1=[w['V1']],change=[w['change']],union=union,
                           V1_change=[w['V1'],w['change']],union_change=union+[w['change']],
                           expanded=[w['expanded']])
            passing = dict(all=lambda t:True, still=lambda t:static_pass[k],
                           context=lambda t:u.gate(times,appearance,0.,t),
                           motion=lambda t:u.gate(times,change,0.,t))
            for name,proposals in streams.items():
                for mode,gate in passing.items():
                    reports[name+'_'+mode].append(replay_row(base,proposals,gate))
            event_scores[k] = dict(fold=i,times=times,change=scores[ids.index(k)],
                                   motion=change.tolist(),appearance=appearance.tolist(),streams=w)
    a = raw.read(dt.DEST/'comparison.json')['records']
    c = raw.read(OUT/'comparison.json')
    d = raw.read(student.DEST/'comparison.json')
    j = raw.read(ir.DEFAULT/'comparison.json')['records']['interval']
    jx = raw.read(ir.NORMAL/'all_variants_recount.json')['interval_transfer_20261219_interval']['extra_rows']
    prior = raw.read(ROOT/'union.json')['records']
    for name in a:
        match(refs[name],a[name])
    match(refs['vj'],j+jx)
    match(refs['clip'],c['records']['interval']+c['additional']['interval'])
    match(refs['change'],d['records']['change'])
    match(reports['union_all'],prior['union'])
    match(reports['union_context'],prior['nearest'])
    summary = {k:dt.audit(rows,plan,roster) for k,rows in reports.items()}
    out.mkdir(exist_ok=False,parents=True)
    write_json(out/'traces.json',event_scores)
    write_json(out/'results.json',dict(exploratory=True, frozen_replays=list(refs),
        script=sha256(Path(__file__)),static_pass=static_pass,calibration=threshold,
        summary=summary,records=reports))
    for k,s in summary.items():
        print(k,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],s['pre_window_alarms'])


if __name__=='__main__':
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEST)
    run(parser.parse_args().out)
