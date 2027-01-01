"""Time-local case/control retrieval, no appearance or clip identity in the veto."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src import actor_student as student, direction_trial as dt, teacher_replay as tr
from src.direction_trial import ROOT, raw, sha256, write_json, sp
from src import semantic_union as u

DEST = ROOT/'motion_check'
MODES = ('actor','placebo','contrast')
POLICIES = ('all','centroid','matched')


def fit_references(fit, cache, frames, motion):
    positive, early, normal = [], [], []
    for k in fit:
        t = cache[k][3]['contact_s']
        if t is None:
            normal.append(k)
            continue
        positive.append(k)
        before = [i for i,s in enumerate(frames[k]['times']) if t-s>3]
        if len(before)>3:
            early.append(motion[k][before])
    return dict(train=fit, positive=u.library(positive,motion,frames),
                negative=u.library(normal,motion,frames), earlier=early)


def margins(query, refs):
    score = u.context_score(query,refs['positive'],refs['negative'])
    good = (query @ refs['positive'].T).topk(3,dim=1).values.mean(1)
    # Match training prefixes from the same source population, taking one best
    # distractor per source. The comparison is intentionally conservative.
    hard = torch.stack([(query @ z.T).amax(1) for z in refs['earlier']],dim=1)
    bad = hard.topk(3,dim=1).values.mean(1)
    return dict(centroid=score,matched=torch.minimum(score,good-bad))


def run(out):
    roster,plan,_,cache,_,_ = dt.prepare()
    frames = {r['key']:r for r in raw.read(ROOT/'frames.json')}
    motion = {k:tr.relative(F.normalize(x[2])) for k,x in cache.items()}
    out.mkdir(exist_ok=False,parents=True)
    write_json(out/'protocol.json',dict(script=sha256(Path(__file__)),plan=plan,exploratory=True,
                modes=MODES,policies=POLICIES))
    for i in range(5):
        fit,dev,_ = dt.partitions(plan,i)
        used,axes = student.learn(fit,cache)
        heads = {}
        for name in MODES:
            m = dict(train=fit,used=used,axis=axes[name],change=True)
            m['level'],m['dev'] = sp.calibrate(*student.predict(cache,dev,m))
            heads[name] = m
        torch.save(dict(refs=fit_references(fit,cache,frames,motion),heads=heads,
                        vision=sp.HASHES['vision'],dev=dev),out/f'fold{i}.pt')
    rr = {a+'_'+p:[] for a in MODES for p in POLICIES}
    for i in range(5):
        fit,dev,ids = dt.partitions(plan,i)
        state = tr.restore(out,'fold',i)
        if fit!=state['refs']['train'] or dev!=state['dev']:
            raise ValueError('Wrong split')
        values = {k:margins(motion[k],state['refs']) for k in ids}
        for name,m in state['heads'].items():
            _,rows = raw.evaluate(*student.predict(cache,ids,m),m['level'])
            for r in rows:
                k = r['source']
                for rule in POLICIES:
                    allow = lambda t:rule=='all' or u.gate(frames[k]['times'],values[k][rule].numpy(),0.,t)
                    rr[name+'_'+rule].append(tr.replay_row(dict(r,fold=i),[r['warnings']],allow))
    old = raw.read(tr.DEST/'results.json')['records']
    tr.match(rr['contrast_centroid'],old['change_motion'])
    tr.match(rr['contrast_all'],old['change_all'])
    summary = {k:dt.audit(v,plan,roster) for k,v in rr.items()}
    write_json(out/'results.json',dict(summary=summary,records=rr,exploratory=True))
    for k,s in summary.items():
        print(k,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],s['pre_window_alarms'])


if __name__=='__main__':
    torch.set_num_threads(3)
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEST)
    run(parser.parse_args().out)
