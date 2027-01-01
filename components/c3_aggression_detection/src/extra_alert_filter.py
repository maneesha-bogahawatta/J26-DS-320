"""Causal visual filter on the order-independent motion branch. CPU only."""
from pathlib import Path
import torch
import cv2
import numpy as np
from torch.nn import functional as F
from src import movement_order_trial as mo, region_specificity as spatial
from src.foundation_io import sha256, write_json

OUT = Path('outputs/extra_alert_filter_v2')
fc, read, w = mo.fc, mo.read, spatial.w


def candidates(r, root, hashes, models, expected, contact):
    path = root/(r['key']+'.npz')
    if sha256(path)!=hashes[r['key']]:
        raise ValueError('Changed motion cache')
    times = np.asarray(r['times'])
    if contact is not None and times.max()>=contact:
        raise ValueError('Post-event frame')
    with np.load(path,allow_pickle=False) as z:
        idx = z['idx']
        if (str(z['digest'])!=r['digest'] or
            not np.array_equal(idx, fc.d.extra.sf.frame_numbers(times,float(z['fps'])))):
            raise ValueError('Changed frame clock')
        ids,tiles,xy = mo.trial.rec.m.regions(*(torch.from_numpy(z[k]) for k in ('v','valid','segment')),
                                             torch.from_numpy(times))
    t = times[ids.numpy()]
    x = mo.representation(mo.describe(tiles),None)
    item = x,None,torch.ones(len(x),dtype=torch.bool),t
    picks = {}
    for i,model in enumerate(models):
        train = r['key'] in model['train']
        if not train and i not in expected:
            continue
        head = model['heads']['bag']
        weights = {k:torch.tensor(head[k],dtype=torch.double) for k in ('w','mu','std')}
        score = mo.rank.scores(weights,item).numpy()
        def mark(j,role):
            key = int(ids[j])
            if key not in picks:
                picks[key] = dict(index=int(idx[key]),xy=xy[j].tolist(),t=float(t[j]),roles={})
            picks[key]['roles'][str(i)] = role
        if train:
            # A single highest-motion example per recording and role.
            lead = contact-t if contact is not None else np.full_like(t,np.inf)
            for name,mask in [('target',(lead>=1)&(lead<=3)),('earlier' if contact else 'normal',lead>3)]:
                valid = np.flatnonzero(mask)
                if len(valid):
                    mark(valid[score[valid].argmax()],name)
        else:
            alerts = mo.trial.rec.merge(t[score>head['level']].tolist())
            if alerts!=expected[i]:
                raise ValueError('Original alert mismatch '+r['key'])
            for tick in alerts:
                mark(int(np.searchsorted(t,tick)),'proposal')
    return [picks[j] for j in sorted(picks)]


def evidence(r, proposals, encoder, axes):
    if not proposals:
        return []
    if sha256(r['video'])!=r['digest']:
        raise ValueError('Media drift')
    frames = fc.view.frames(r['video'],[p['index'] for p in proposals])
    for (idx,im),p in zip(frames,proposals,strict=True):
        if idx!=p['index']:
            raise ValueError('Frame drift')
        def project(xy):
            vec = w.pc.cp.vm.am.encode(w.focus(im,xy,0),*encoder)
            return (F.normalize(torch.from_numpy(vec).double(),dim=0)@axes.T).tolist()
        p['local'] = project(p['xy'])
        p['away'] = project(spatial.opposite(p['xy']))
    return proposals


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    base = read(mo.OUT/'plan.json')
    if sha256(mo.__file__)!=base['code'] or sha256(mo.rank.__file__)!=base['rank']:
        raise ValueError('Training code drift')
    axes_file = w.tiles.gate.OUT/'axes.json'
    axes = torch.tensor(read(axes_file),dtype=torch.double)
    encoder = w.pc.vision()
    models = [read(mo.OUT/f'fold{i}.json') for i in range(5)]
    held = read(mo.OUT/'results.json')['rows']
    test = {r['key']:{r['fold']:r['alarms']['bag']} for r in held}
    for i,m in enumerate(models):
        mo.trial.check_split(m['train'],m['dev'],[r for r in held if r['fold']==i],
                             read(fc.d.dt.OUT/'plan.json')['folds'][i][2])
    src = fc.sources()
    extras = list(mo.external.roster())
    other = {r['key']:r['alarms']['bag'] for r in read(mo.OUT/'transfer.json')['rows']}
    if (len(extras)!=24 or len({r['digest'] for r in list(src.values())+extras})!=len(src)+24
            or set(src)&set(other) or {r['key'] for r in extras}!=set(other)):
        raise ValueError('Transfer overlap')
    write_json(OUT/'plan.json',dict(code=sha256(__file__),axes=sha256(axes_file),
        heads=[sha256(mo.OUT/f'fold{i}.json') for i in range(5)],primary='ridge',
        comparator='spatial',ridge=1.,cutoff=0.,positive='top in target',negative='normal and earlier peaks',
        exploratory=True))
    data = {}
    for root,sources in [(fc.ROOT,list(src.values())),(mo.external.OUT,extras)]:
        hashes = read(root/'hashes.json')
        for r in sources:
            k = r['key']
            expected = {0:other[k]} if k in other else test.get(k,{})
            if not expected and not any(k in m['train'] for m in models):
                continue
            c = r.get('label',{}).get('contact_s',r.get('contact'))
            picks = candidates(r,root,hashes,models,expected,c)
            path = OUT/'evidence'/(k+'.json')
            if not path.exists():
                write_json(path,dict(digest=r['digest'],items=evidence(r,[dict(p) for p in picks],encoder,axes)))
            obs = read(path)
            if obs['digest']!=r['digest'] or [{x:v for x,v in p.items() if x not in ('local','away')}
                    for p in obs['items']]!=picks:
                raise ValueError('Observation mismatch')
            data[k] = obs['items']
            if len(data)%20==0:
                print(len(data),'sources',sum(map(len,data.values())),'crops',flush=True)
    write_json(OUT/'features.json',data)
    print(len(data),'complete')


if __name__=='__main__':
    run()
