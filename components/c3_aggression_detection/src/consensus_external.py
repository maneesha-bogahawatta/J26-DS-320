"""Run both frozen overlap models on new first-event proxy prefixes."""
import io
import torch
import numpy as np
from src import consensus_trial as c, va30_player as player
from src.foundation_io import sha256,write_json,write_new

a,v=c.a,c.u.v
OUT=c.OUT/'external'


def main():
    torch.set_num_threads(1)
    v.cv2.setNumThreads(1)
    rows=list(player.groups(True))
    levels=a.read(c.OUT/'results.json')['levels'][0]
    models={name:a.read(c.OUT/(name+'.json')) for name in levels}
    excluded={k for m in models.values() for k in [*m['ticks'],*m['negative']]}
    weights={name:torch.tensor(m['weights'],dtype=torch.double) for name,m in models.items()}
    write_json(OUT/'plan.json',dict(script=sha256(__file__),levels=levels,rows=rows,
        encoder=v.sf.HASHES['vision'],models={n:sha256(c.OUT/(n+'.json')) for n in models}))
    cfg=a.read(v.sf.WEIGHTS/'preprocessor_config.json')
    mean,std=[np.array(cfg['image_'+k],dtype=np.float32) for k in ('mean','std')]
    model=v.sf.session('vision')
    report=[]
    for r in rows:
        k=r['key']
        if k in excluded:
            raise ValueError('Training overlap')
        path=a.ROOT/(k+'.mp4')
        if sha256(path)!=r['digest']:
            raise ValueError('Wrong recording')
        t=player.ut.ticks(r['fps'],r['onset'])
        ids=np.rint(np.array(t)*r['fps']).astype(int)
        cache=OUT/(k+'.npz')
        if not cache.exists():
            guard=v.SceneChangeGuard()
            x,segments=[],[]
            for j,frame in v.iv.frames(path,ids):
                if j!=ids[len(x)] or j/r['fps']>=r['onset']:
                    raise ValueError('Frame drift')
                guard.update(frame)
                segments.append(guard.cuts)
                x.append(v.actor_teacher.encode(frame,model,mean,std))
            buf=io.BytesIO()
            np.savez(buf,x=np.stack(x),segments=segments,ids=ids,digest=r['digest'],encoder=v.sf.HASHES['vision'])
            write_new(cache,buf.getvalue())
        with np.load(cache) as z:
            if (str(z['digest'])!=r['digest'] or str(z['encoder'])!=v.sf.HASHES['vision'] or
                not np.array_equal(z['ids'],ids) or len(z['x'])!=len(ids)):
                raise ValueError('Cache drift')
            features=c.tr.features(torch.from_numpy(z['x']),z['segments'].tolist(),t)
        lead=r['onset']-torch.tensor(t,dtype=torch.double)
        for name,w in weights.items():
            scores=c.tr.scores(features,w)
            warnings=c.tr.alarms(scores.tolist(),t,levels[name])
            target=scores[(lead>=1)&(lead<=3)&torch.isfinite(scores)]
            earlier=scores[(lead>3)&torch.isfinite(scores)]
            diff=target[:,None]-earlier[None,:]
            record=dict(key=k,model=name,hash=sha256(cache),ticks=len(t),target=len(target),
                rank=float(((diff>0).double()+.5*(diff==0)).mean()) if diff.numel() else None,
                warnings=warnings,first=player.classify(r['onset']-warnings[0] if warnings else None))
            report.append(record)
            print(record,flush=True)
    write_json(OUT/'results.json',report)


if __name__=='__main__':
    main()
