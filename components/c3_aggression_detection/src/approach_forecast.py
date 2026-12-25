"""Physical approach cues and cross-fitted semantic changes for first warning."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

from src import approach_inputs as inputs, approach_geometry as geometry
from src import actor_student, direction_trial as dt, semantic_pilot as sp
from src import interval_transfer as it
from src.foundation_io import sha256, write_json
from src.teacher_replay import relative

OUT = inputs.OUT/'forecast'
MODES = ('geometry','change','joint')
raw = it.raw


def load_data(observations=True, fit_only=False):
    plan = raw.read(sp.OUT/'plan.json')
    roster,splits = it.b.split_plan()
    if (plan['folds']!=splits or plan['controls']!=it.b.assign(splits[0][3])
            or sha256(sp.ROOT/'hashes.json')!=plan['features']):
        raise ValueError('Reference drift')
    rows = raw.read(inputs.OUT/'sources.json')['sources']
    if rows!=inputs.sources():
        raise ValueError('Source list changed')
    visual,events,proxy = {},{},[]
    main = [r for r in rows if r['role'] not in ('walk','proxy')]
    axes = torch.load(sp.OUT/'axes.pt',weights_only=True,map_location='cpu')
    cache,_ = sp.load(main,raw.read(sp.ROOT/'hashes.json'),axes,[r['key'] for r in main])
    for r in rows:
        k = r['key']
        if r['role'] in ('walk','proxy'):
            proxy.append(k)
            with np.load(sp.ROOT/'transfer'/(k+'.npz'),allow_pickle=False) as d:
                if (str(d['source'])!=r['digest'] or str(d['vision'])!=sp.HASHES['vision']
                        or not np.array_equal(d['times'],r['times'])):
                    raise ValueError('External transfer drift')
                x = torch.from_numpy(d['x']).double()
            label = dict(kind=r['role'],contact_s=r['end'] if r['role']=='proxy' else None,
                         frame_interval_s=1/float(30 if r['role']=='proxy' else 25))
            c = dict(video_id=k,start=r['start'],end=r['end'],records=[dict(t_s=t,segment_id=0) for t in r['times']])
            cache[k] = (c,list(range(len(x))),x,label)
        visual[k] = F.normalize(cache[k][2])
    if len(cache)!=108 or len(proxy)!=23:
        raise ValueError('Missing sources')
    if observations:
        hashes = {} if fit_only else raw.read(inputs.OUT/'hashes.json')
        required = {k for i in range(5) for split in dt.partitions(plan,i)[:2] for k in split}
        for r in rows:
            k = r['key']
            if fit_only and k not in required:
                continue
            path = inputs.OUT/(k+'.npz')
            if not fit_only and sha256(path)!=hashes[k]:
                raise ValueError('Detector cache drift')
            with np.load(path,allow_pickle=False) as z:
                if (str(z['digest'])!=r['digest'] or str(z['weights'])!=inputs.SHA
                        or not np.array_equal(z['times'],r['times'])
                        or not np.array_equal(z['idx'],sp.frame_numbers(r['times'],float(z['fps'])))):
                    raise ValueError('Detection provenance')
                events[k] = torch.from_numpy(geometry.trace(z))
                for record,cut in zip(cache[k][0]['records'],z['segment'],strict=True):
                    record['segment_id'] = int(cut)
    return plan,roster,cache,proxy,visual,events,axes


def across_segments(c):
    starts = [0]+[i for i in range(1,len(c['records']))
                    if c['records'][i]['segment_id']!=c['records'][i-1]['segment_id']
                    or c['records'][i]['t_s']-c['records'][i-1]['t_s']>1.]
    return [slice(a,b) for a,b in zip(starts,starts[1:]+[len(c['records'])])]


def innovations(x,axes):
    # Difference from the last 12 samples removes the initial image offset.
    n = torch.arange(len(x))
    integral = torch.cat([x.new_zeros(1,x.size(1)),x.cumsum(0)])
    delta = x-(integral[n]-integral[(n-12).clamp_min(0)])/n.clamp(1,12)[:,None]
    delta[0] = 0.
    # Restrict to the teacher direction, mean text probe and approach-vs-walking probe.
    return torch.cat(((delta@axes.T)*8,relative(x)@axes.T),dim=1).clamp(-2.,2.)


def combine(s,g,mode):
    if mode=='change':
        return s
    if mode=='geometry':
        return g
    if mode!='joint':
        raise ValueError('Unknown model')
    cue = torch.maximum(g[:,4],g[:,5])
    return torch.cat([s,g,s[:,0:1]*torch.stack([cue,g[:,8],g[:,10],g[:,11]],1)],1)


def projection(fit,cache,text):
    used,v = actor_student.learn(fit,cache)
    return used,torch.stack([v['contrast'],F.normalize(text.mean(0),dim=0),F.normalize(text[2],dim=0)])


def fitting_bank(fit,cache,visual,events,text):
    used,axes = projection(fit,cache,text)
    bank = {}
    for k in fit:
        # A source's own publisher boxes must not create its training score.
        local = axes
        if k in used:
            others = [j for j in fit if j!=k]
            restricted,local = projection(others,cache,text)
            if k in restricted:
                raise ValueError('Self-inclusion')
        bank[k] = torch.cat([innovations(visual[k][sl],local) for sl in across_segments(cache[k][0])])
    return used,axes,bank


def train(cache,bank,keys):
    """Maximize survival to the lead interval with two-of-three causal confirmation."""
    lengths = [len(bank[k]) for k in keys]
    z = torch.cat([bank[k] for k in keys])
    pre,hit,valid,case = [],[],[],[]
    for k in keys:
        c,_,_,l = cache[k]
        times = z.new_tensor([r['t_s'] for r in c['records']])
        onset = l['contact_s']
        case.append(onset is not None)
        lead = onset-times if onset is not None else torch.full_like(times,float('inf'))
        ok = torch.zeros_like(times,dtype=torch.bool)
        for sl in across_segments(c):
            ok[sl.start+2:sl.stop] = True
        pre.append((lead>3.) & ok)
        # Allow 200 ms delivery slack at the lower boundary.
        hit.append((lead>=1.2) & (lead<=3.) & ok)
        valid.append(ok)
    pad = lambda x:torch.nn.utils.rnn.pad_sequence(x,batch_first=True)
    before,target,observed = map(pad,(pre,hit,valid))
    cases = torch.tensor(case)
    weights = torch.where(cases,.5/cases.sum().double(),.5/(~cases).sum().double())
    if not observed.any(1).all() or not target[cases].any(1).all() or not target[~cases].sum()==0:
        raise ValueError('Missing eligible times')
    w = z.new_zeros(z.size(1),requires_grad=True)
    bias = z.new_tensor(-4.,requires_grad=True)
    opt = torch.optim.LBFGS([w,bias],max_iter=90,line_search_fn='strong_wolfe')
    # Apply smoothing separately at each cut, then use the median in the last three steps.
    starts = [sum(lengths[:i]) for i in range(len(keys))]
    floor = torch.tensor([starts[i]+sl.start for i,k in enumerate(keys)
                          for sl in across_segments(cache[k][0]) for _ in range(sl.stop-sl.start)])
    idx = torch.arange(len(z))
    taps = torch.maximum(idx[:,None]-torch.arange(5),floor[:,None])
    coeff = z.new_tensor([.5,.25,.125,.0625,.0625])

    def closure():
        opt.zero_grad()
        value = z@w+bias
        smooth = value[taps]@coeff
        confirmed = smooth[taps[:,:3]].median(1).values
        logits = pad(confirmed.split(lengths))
        losses = it.first_loss(logits,before,target)
        losses = torch.where(cases,losses,(F.softplus(logits)*before).sum(1))
        objective = weights@losses+.01*w.square().sum()
        objective.backward()
        return objective

    opt.step(closure)
    return dict(train=keys,beta=w.detach(),bias=bias.detach(),centre=torch.zeros_like(w))


def infer(keys,m,cache,visual,events):
    data = {}
    for k in keys:
        change = torch.cat([innovations(visual[k][sl],m['axes']) for sl in across_segments(cache[k][0])])
        data[k] = combine(change,events.get(k),m['mode'])
    return it.score(cache,data,keys,m)


def calibrate(data,scores):
    # Enumerate first threshold crossings on development clips only, respecting cuts.
    curves = []
    for c,values in zip(data[0],scores,strict=True):
        strength = np.full(len(values),-1.)
        for sl in across_segments(c):
            s = np.array(values[sl],dtype=float)
            if len(s)<3:
                continue
            for i in range(1,len(s)):
                s[i] = .5*s[i]+.5*s[i-1]
            strength[sl.start+2:sl.stop] = np.median(np.lib.stride_tricks.sliding_window_view(s,3),axis=1)
        onset = data[1][c['video_id']]['contact_s']
        curves.append((strength,None if onset is None else onset-np.array([r['t_s'] for r in c['records']])))
    low = np.nextafter(max(s.max() for s,t in curves if t is None),np.inf)
    candidates = np.unique(np.concatenate([[low]]+[s[s>=low] for s,t in curves if t is not None]))
    def objective(level):
        leads = [t[np.argmax(s>=level)] for s,t in curves if t is not None and s.max()>=level]
        return (sum(1.2<=v<=3. for v in leads),sum(1<=v<=3 for v in leads),-sum(v>3 for v in leads),-float(level))
    level = float(max(candidates,key=objective))
    stats,_ = raw.evaluate(data,scores,level)
    if stats['false_alarms'] or stats['timely']!=objective(level)[1]:
        raise ValueError('Crossing mismatch')
    return level,stats


def run(out,visual_only=False,fit_only=False,evaluate=False):
    torch.set_num_threads(1)
    modes = ('change',) if visual_only else MODES
    plan,roster,cache,external,visual,events,text = load_data(not visual_only,fit_only)
    protocol=dict(modes=list(modes),script=sha256(Path(__file__)),folds=plan,
               geometry=sha256(Path(geometry.__file__)),proxy_fold=0,training_only_boxes=True,
               delay_margin=.2,exploratory=True,manual_labels_added=False,cut_detection=not visual_only)
    required = {k for i in range(5) for split in dt.partitions(plan,i)[:2] for k in split}
    protocol['training_hashes'] = {} if visual_only else {k:sha256(inputs.OUT/(k+'.npz')) for k in required}
    if not evaluate:
        fit_models(out,protocol,plan,cache,visual,events,text,modes)
    if fit_only:
        return
    if raw.read(out/'protocol.json')!=protocol:
        raise ValueError('Frozen protocol changed')
    expected = raw.read(out/'frozen.json')
    for i in range(5):
        for mode in modes:
            name = f'{mode}{i}.pt'
            if sha256(out/name)!=expected[name]:
                raise ValueError('Frozen checkpoint changed')
    evaluate_models(out,plan,roster,cache,external,visual,events,modes)


def fit_models(out,protocol,plan,cache,visual,events,text,modes):
    out.mkdir(exist_ok=False,parents=True)
    write_json(out/'protocol.json',protocol)
    for i in range(5):
        fit,dev,_ = dt.partitions(plan,i)
        used,axes,semantic = fitting_bank(fit,cache,visual,events,text)
        for mode in modes:
            bank = {k:combine(semantic[k],events.get(k),mode) for k in fit}
            m = dict(**train(cache,bank,fit),axes=axes,used=used,dev_sources=dev,mode=mode)
            m['level'],m['dev'] = calibrate(*infer(dev,m,cache,visual,events))
            torch.save(m,out/f'{mode}{i}.pt')
            print(i,mode,m['dev']['timely'],m['dev']['premature'],round(m['level'],5),flush=True)
    write_json(out/'frozen.json',{p.name:sha256(p) for p in out.glob('*.pt')})


def evaluate_models(out,plan,roster,cache,external,visual,events,modes):
    results = {k:[] for k in modes}
    proxy = {}
    for i in range(5):
        fit,dev,ids = dt.partitions(plan,i)
        for mode in modes:
            m = torch.load(out/f'{mode}{i}.pt',weights_only=True,map_location='cpu')
            if m['train']!=fit or m['dev_sources']!=dev or set(m['used'])-set(fit):
                raise ValueError('Fold mismatch')
            _,rr = raw.evaluate(*infer(ids,m,cache,visual,events),m['level'])
            results[mode].extend(dict(r,fold=i) for r in rr)
            if i==0:
                s,rows = raw.evaluate(*infer(external,m,cache,visual,events),m['level'])
                for r in rows:
                    r['action_proxy_s']=r.pop('contact_s')
                proxy[mode] = dict(summary=s,records=rows,verified_contact_recall=None)
    results['V1'] = raw.read(dt.DEST/'comparison.json')['records']['V1']
    stats = {k:dt.audit(rr,plan,roster) for k,rr in results.items()}
    write_json(out/'results.json',dict(summary=stats,records=results,transfer=proxy))
    for k,s in stats.items():
        print(k,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'],s['pre_window_alarms'])
    for k,p in proxy.items():
        s=p['summary']
        print('proxy',k,s['timely'],s['premature'],s['false_alarms'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--visual-only',action='store_true')
    stage=p.add_mutually_exclusive_group()
    stage.add_argument('--fit-only',action='store_true')
    stage.add_argument('--evaluate',action='store_true')
    args = p.parse_args()
    run(args.out or (inputs.OUT/'nocut' if args.visual_only else OUT),args.visual_only,args.fit_only,args.evaluate)
