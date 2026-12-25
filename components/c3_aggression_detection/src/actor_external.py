"""External proxy only. UT activity boundaries must stay separate from first contact."""
from pathlib import Path
import cv2
import numpy as np
import torch
from src import actor_monitor as online, semantic_frames as sf, motion_check as mc
from src.direction_trial import ir, raw, b, it

DATA = Path('data/ut_interaction_20261218')
INPUT = Path('outputs/ut_transfer_20261218')
DEST = sf.ROOT/'transfer'


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True,parents=True)
    models = [mc.DEST/f'fold{i}.pt' for i in range(5)]
    settings = dict(primary_fold=0,other_folds='sensitivity_only',verified_contact=False,
        activity_start_proxy=True, checkpoints=[sf.sha256(p) for p in models],
        encoder=sf.HASHES['vision'],labels=sf.sha256(DATA/'labels.xls'),
        monitor=sf.sha256(Path(online.__file__)),script=sf.sha256(Path(__file__)),
        sources=[sf.sha256(INPUT/k/'inputs/benchmark.json') for k in ('1','2','controls')])
    plan = DEST/'plan.json'
    if not plan.exists():
        sf.write_json(plan,settings)
    if raw.read(plan)!=settings or raw.read(INPUT/'comparison.json')['labels']!=settings['labels']:
        raise ValueError('Input drift')
    trained = {r['digest'] for r in raw.read(sf.ROOT/'frames.json')}
    states = [torch.load(p,map_location='cpu',weights_only=True) for p in models]
    cfg = raw.read(sf.WEIGHTS/'preprocessor_config.json')
    mean,std = [np.array(cfg['image_'+k],dtype=np.float32) for k in ['mean','std']]
    model = sf.session('vision')
    video, codes = {}, {}
    for part in ('controls','1','2'):
        cs,d,e = it.study.bundle(INPUT/part)
        for c in cs:
            k = c['video_id']
            path = DATA/(k+'.avi')
            digest = sf.sha256(path)
            if digest in trained or digest!=c['source_sha256'] or k in video or c['start']!=0.:
                raise ValueError('Source mismatch '+k)
            trained.add(digest)
            times = [x['t_s'] for x in c['records']]
            if not times or max(times)>=c['end'] or len(set(x['segment_id'] for x in c['records']))!=1:
                raise ValueError('Invalid temporal boundary')
            idx,x = b.P.features_for(c,d,e,pose=False)
            is_control = part=='controls'
            video[k] = (c,idx,torch.from_numpy(x).double(),
                        dict(contact_s=None if is_control else c['end'],
                             frame_interval_s=1/c.get('fps',25.),kind='walk' if is_control else 'action_proxy'))
            p = DEST/(k+'.npz')
            if not p.exists():
                view = dict(video=str(path),digest=digest,times=times,key=k)
                z,ids,fps = sf.extract(view,model,mean,std)
                with p.with_suffix('.tmp').open('wb') as f:
                    np.savez(f,x=z,source=digest,times=times,vision=sf.HASHES['vision'],idx=ids,fps=fps)
                p.with_suffix('.tmp').replace(p)
            with np.load(p,allow_pickle=False) as a:
                if (str(a['source'])!=digest or str(a['vision'])!=settings['encoder']
                        or not np.array_equal(times,a['times'])
                        or not np.array_equal(sf.frame_numbers(times,float(a['fps'])),a['idx'])):
                    raise ValueError('Feature drift')
                codes[k] = torch.from_numpy(a['x'])
            print(k,len(times),flush=True)
    keys = list(video)
    if len(keys)!=23:
        raise ValueError('Incomplete transfer set')
    records = {}
    for i,state in enumerate(states):
        if set(keys)&set(state['refs']['train']+state['dev']):
            raise ValueError('Training overlap')
        ref = ir.v1(video,keys,i)
        records[f'V1_{i}'] = ref
        rows = []
        for row in ref:
            k = row['source']
            monitor = online.Monitor(state)
            warnings = []
            for r,code in zip(video[k][0]['records'],codes[k],strict=True):
                if monitor.update(r['t_s'],code,r['segment_id'])['warning']:
                    warnings.append(r['t_s'])
            rows.append(dict(source=k,kind=row['kind'],contact_s=row['contact_s'],start_s=0.,
                             end_s=row['end_s'],warnings=warnings))
        records[f'actor_{i}'] = rows
    summary = {k:raw.summarize(v) for k,v in records.items()}
    for name,s in summary.items():
        if s['events']!=20 or s['controls']!=3 or abs(s['control_seconds']-121.8)>1e-5:
            raise ValueError('Exposure mismatch')
        print(name,s['timely'],s['premature'],s['late'],s['silent'],s['false_alarms'])
    for rows in records.values():
        for row in rows:
            row['action_start_proxy_s'] = row.pop('contact_s')
    sf.write_json(DEST/'results.json',dict(verified_first_contact_recall=None,primary_fold=0,
                  activity_proxy_summary=summary,records=records))


if __name__=='__main__':
    run()
